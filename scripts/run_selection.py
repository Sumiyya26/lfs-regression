"""Stepwise selection on a pool of demographic and regional predictors."""
from pathlib import Path

import numpy as np
import pandas as pd

from lfsreg.selection import information_criterion, stepwise

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ["S4C3", "S4C7", "S4C11", "Quarter"]


def build_pool(df: pd.DataFrame) -> pd.DataFrame:
    """19 candidate predictors (the last one is random noise as a control)."""
    rng = np.random.default_rng(824)
    return pd.DataFrame({
        "school_years": df["school_years"],
        "school_years_sq": df["school_years"] ** 2,
        "experience": df["experience"],
        "experience_sq": df["experience"] ** 2,
        "female": df["female"],
        "female_x_school": df["female"] * df["school_years"],
        "urban": df["urban"],
        "urban_x_school": df["urban"] * df["school_years"],
        "KP": (df["Province"] == 1).astype(float),
        "Sindh": (df["Province"] == 3).astype(float),
        "Balochistan": (df["Province"] == 4).astype(float),
        "married": (df["S4C7"] == 2).astype(float),
        "widowed_or_divorced": df["S4C7"].isin([3, 4]).astype(float),
        "household_head": (df["S4C3"] == 1).astype(float),
        "trained": df["S4C11"].isin([1, 2]).astype(float),
        "quarter_2": (df["Quarter"] == 2).astype(float),
        "quarter_3": (df["Quarter"] == 3).astype(float),
        "quarter_4": (df["Quarter"] == 4).astype(float),
        "random_noise": rng.normal(size=len(df)),
    })


def fit_summary(X, y, columns):
    design = np.column_stack([np.ones(len(y))] + [X[c].to_numpy(float) for c in columns])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    sse = np.sum((y - design @ beta) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    n, p = design.shape
    return 1 - sse / sst, 1 - (sse / (n - p)) / (sst / (n - 1))


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    before = len(df)
    df = df.dropna(subset=NEEDED).reset_index(drop=True)
    print(f"Workers: {len(df):,} ({before - len(df):,} dropped for missing codes)")
    for col in NEEDED:
        print(f"{col} codes:", df[col].value_counts().sort_index().to_dict())

    X, y = build_pool(df), df["log_wage"].to_numpy()
    phase1 = ["school_years", "experience", "experience_sq", "female", "urban",
              "KP", "Sindh", "Balochistan", "female_x_school"]

    rows = []
    for name, cols in [("Phase 1 model", phase1), ("All 19 candidates", list(X.columns))]:
        r2, adj = fit_summary(X, y, cols)
        rows.append({"model": name, "variables": len(cols),
                     "AIC": information_criterion(X, y, cols, "aic"),
                     "BIC": information_criterion(X, y, cols, "bic"),
                     "R2": r2, "adj_R2": adj})

    for criterion in ["aic", "bic"]:
        for direction in ["forward", "backward", "both"]:
            result = stepwise(X, y, direction, criterion)
            cols = result["selected"]
            r2, adj = fit_summary(X, y, cols)
            rows.append({"model": f"{direction} ({criterion.upper()})",
                         "variables": len(cols),
                         "AIC": information_criterion(X, y, cols, "aic"),
                         "BIC": information_criterion(X, y, cols, "bic"),
                         "R2": r2, "adj_R2": adj})
            dropped = [c for c in X.columns if c not in cols]
            print(f"\n{direction} using {criterion.upper()}: {len(cols)} variables")
            print("  order of steps:", ", ".join(f"{a} {v}" for a, v, _ in result["path"][1:]))
            print("  left out:", ", ".join(dropped) or "none")

    summary = pd.DataFrame(rows).set_index("model")
    print("\n" + summary.round(4).to_string())
    summary.to_csv(ROOT / "reports" / "tables" / "stepwise_summary.csv")


if __name__ == "__main__":
    main()