"""t-tests, confidence intervals and the F-test for the province dummies."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfsreg.inference import coefficient_tests, partial_f_test
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]


def percent(b):
    return 100 * (np.exp(b) - 1)


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    X, y = design_matrix(df), df["log_wage"]

    r = coefficient_tests(X, y)
    table = pd.DataFrame(
        {k: r[k] for k in ["beta", "se", "t", "p_value", "ci_low", "ci_high"]},
        index=X.columns,
    )
    print(table.to_string(float_format=lambda v: f"{v:.4g}"))
    table.to_csv(ROOT / "reports" / "tables" / "inference.csv")

    provinces = ["KP", "Sindh", "Balochistan"]
    f = partial_f_test(X, X.drop(columns=provinces), y)
    print(f"\nProvince F-test: F({f['df1']}, {f['df2']}) = {f['f']:.2f}, "
          f"p-value = {f['p_value']:.4g}")

    t = table.drop(index="intercept")
    effect = percent(t["beta"])
    errors = [effect - percent(t["ci_low"]), percent(t["ci_high"]) - effect]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.errorbar(effect, t.index, xerr=errors, fmt="o", capsize=5)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Effect on monthly wage (%) with 95% confidence interval")
    ax.set_title("How certain are the effects?")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "confidence_intervals.png", dpi=200)


if __name__ == "__main__":
    main()