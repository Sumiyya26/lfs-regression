"""Breusch-Pagan test, robust standard errors and VIF for the wage model."""
from pathlib import Path

import numpy as np
import pandas as pd

from lfsreg.distributions import t_p_value
from lfsreg.features import add_nonlinear_terms
from lfsreg.hetero import breusch_pagan, robust_se, vif
from lfsreg.inference import coefficient_tests
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    X = add_nonlinear_terms(design_matrix(df))
    y = df["log_wage"]

    bp = breusch_pagan(X, y)
    print(f"Breusch-Pagan: LM = {bp['lm']:.2f}, df = {bp['df']}, p = {bp['p_value']:.4g}")

    usual = coefficient_tests(X, y)
    groups = df["EBCode"].nunique()
    print(f"Clusters: {groups:,} (average {len(df) / groups:.1f} workers)\n")
    cluster = robust_se(X, y, df["EBCode"])

    table = pd.DataFrame(
        {
            "beta": usual["beta"],
            "se_usual": usual["se"],
            "se_robust": robust_se(X, y),
            "se_cluster": cluster,
            "p_cluster": [t_p_value(t, groups - 1) for t in usual["beta"] / cluster],
        },
        index=X.columns,
    )
    print(table.to_string(float_format=lambda v: f"{v:.4g}"))
    table.to_csv(ROOT / "reports" / "tables" / "robust_se.csv")

    centred = X.copy()
    centred["experience"] = X["experience"] - X["experience"].mean()
    centred["experience_sq"] = centred["experience"] ** 2
    vifs = pd.DataFrame(
        {"VIF": vif(X), "VIF_centred_experience": vif(centred)}, index=X.columns[1:]
    )
    print("\n" + vifs.round(2).to_string())
    vifs.to_csv(ROOT / "reports" / "tables" / "vif.csv")


if __name__ == "__main__":
    main()