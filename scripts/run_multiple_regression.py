"""Regress log wage on schooling, experience, gender, location and province."""
from pathlib import Path

import numpy as np
import pandas as pd

from lfsreg.mlr import multiple_ols

ROOT = Path(__file__).resolve().parents[1]
# Punjab (code 2) is the comparison group, so it gets no column.
PROVINCES = {1: "KP", 3: "Sindh", 4: "Balochistan"}


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build X: intercept, numeric predictors and province dummies."""
    X = pd.DataFrame({"intercept": 1.0}, index=df.index)
    for name in ["school_years", "experience", "female", "urban"]:
        X[name] = df[name].astype(float)
    for code, name in PROVINCES.items():
        X[name] = (df["Province"] == code).astype(float)
    return X


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    X = design_matrix(df)
    y = df["log_wage"]

    print("Design matrix X, first 5 rows:")
    print(X.head().to_string(index=False))
    print(f"Size of X: {X.shape[0]:,} rows x {X.shape[1]} columns\n")

    fit = multiple_ols(X, y)
    check = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0]

    table = pd.DataFrame(
        {
            "coefficient": fit["beta"],
            "numpy_check": check,
            "percent_effect": 100 * (np.exp(fit["beta"]) - 1),
        },
        index=X.columns,
    )
    table.loc["intercept", "percent_effect"] = np.nan

    print(table.round(4).to_string())
    print(f"\nR-squared   : {fit['r2']:.4f}")
    print(f"Adjusted R2 : {fit['adj_r2']:.4f}")
    table.to_csv(ROOT / "reports" / "tables" / "multiple_regression.csv")


if __name__ == "__main__":
    main()