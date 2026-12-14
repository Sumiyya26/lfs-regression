"""Residual analysis of the final Phase 1 wage model."""
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfsreg.features import add_nonlinear_terms
from lfsreg.residuals import residual_table, skewness_kurtosis
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    X = add_nonlinear_terms(design_matrix(df))
    r = residual_table(X, df["log_wage"])

    kinds = pd.DataFrame({k: r[k] for k in ["raw", "standardized", "studentized", "external"]})
    print(kinds.describe().round(4).to_string())

    z = r["studentized"]
    n = len(z)
    for limit, expected in [(2, 4.55), (3, 0.27)]:
        share = 100 * np.mean(np.abs(z) > limit)
        print(f"|studentized| > {limit}: {share:.2f}% (normal: {expected}%)")
    skew, kurt = skewness_kurtosis(z)
    print(f"Skewness: {skew:.3f} (normal 0)   Kurtosis: {kurt:.3f} (normal 3)")
    print(f"Largest leverage: {r['leverage'].max():.5f}   Average: {X.shape[1] / n:.5f}")

    spread = pd.Series(r["raw"]).groupby(pd.qcut(r["fitted"], 5, labels=False)).std()
    print("Residual SD from lowest to highest fitted fifth:",
          ", ".join(f"{v:.3f}" for v in spread))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.8))
    a.scatter(r["fitted"], r["raw"], s=3, alpha=0.1)
    a.axhline(0, color="black")
    a.set(title="Residuals vs fitted", xlabel="Fitted log wage", ylabel="Residual")

    theory = np.array([NormalDist().inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
    b.scatter(theory, np.sort(z), s=5)
    b.plot([-4, 4], [-4, 4], color="black")
    b.set(title="Normal Q-Q plot", xlabel="Normal quantiles", ylabel="Studentized residuals")

    c.hist(z, bins=80, density=True)
    grid = np.linspace(-4, 4, 200)
    c.plot(grid, [NormalDist().pdf(v) for v in grid], color="black")
    c.set(title="Histogram and normal curve", xlabel="Studentized residual")

    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "residual_plots.png", dpi=150)
    print("Saved residual_plots.png")


if __name__ == "__main__":
    main()