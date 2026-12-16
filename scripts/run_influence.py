"""Find influential workers and test how much they change the results."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfsreg.features import add_nonlinear_terms
from lfsreg.influence import influence_measures, refit_without
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    X = add_nonlinear_terms(design_matrix(df))
    y = df["log_wage"]
    n = len(y)

    m = influence_measures(X, y)
    for name, cut in [("leverage", "cut_leverage"), ("cooks", "cut_cooks"),
                      ("dffits", "cut_dffits")]:
        flagged = np.sum(np.abs(m[name]) > m[cut])
        print(f"{name:<9} cut-off {m[cut]:.5f}: {flagged:,} workers "
              f"({100 * flagged / n:.1f}%) above it")
    print(f"Largest Cook's distance: {m['cooks'].max():.4f}")

    order = np.argsort(m["cooks"])[::-1]
    top = df.iloc[order[:10]][["wage", "school_years", "experience", "female", "Province"]]
    print("\nTen most influential workers:")
    print(top.assign(cooks=m["cooks"][order[:10]].round(4)).to_string())

    base = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)[0]
    table = pd.DataFrame({"all_data": base}, index=X.columns)
    for k in [10, 50, 200]:
        table[f"without_top_{k}"] = refit_without(X, y, order[:k])
        table[f"shift_pts_{k}"] = 100 * (np.exp(table[f"without_top_{k}"]) - np.exp(base))
    table.loc["intercept", [c for c in table if c.startswith("shift")]] = np.nan
    print("\nCoefficients before and after removing influential workers")
    print("(shift_pts = change in the wage effect, in percentage points):")
    print(table.round(4).to_string())
    table.to_csv(ROOT / "reports" / "tables" / "influence_refit.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    a.vlines(np.arange(n), 0, m["cooks"], linewidth=0.4)
    a.axhline(m["cut_cooks"], color="red", linestyle="--", label="4 / n")
    a.set(title="Cook's distance", xlabel="Worker (row number)", ylabel="Cook's distance")
    a.legend()

    b.scatter(m["leverage"], m["studentized"], s=3, alpha=0.2)
    b.axvline(m["cut_leverage"], color="red", linestyle="--")
    b.set(title="Leverage vs studentized residual",
          xlabel="Leverage", ylabel="Studentized residual")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "influence_plots.png", dpi=150)
    print("Saved influence_plots.png")


if __name__ == "__main__":
    main()