"""Regress log monthly wage on years of schooling."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfsreg.ols import simple_ols

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    x, y = df["school_years"], df["log_wage"]
    fit = simple_ols(x, y)

    print(f"Observations : {fit['n']:,}")
    print(f"Intercept    : {fit['intercept']:.4f}")
    print(f"Slope        : {fit['slope']:.4f}")
    print(f"Return/year  : {100 * (np.exp(fit['slope']) - 1):.2f} %")
    print(f"R-squared    : {fit['r2']:.4f}")
    print(f"Adjusted R2  : {fit['adj_r2']:.4f}")

    check_slope, check_intercept = np.polyfit(x, y, 1)
    print(f"NumPy check  : intercept {check_intercept:.4f}, slope {check_slope:.4f}")

    means = df.groupby("school_years")["log_wage"].mean()
    line_x = np.array([x.min(), x.max()])
    plt.scatter(means.index, means.values, label="Average at each level")
    plt.plot(line_x, fit["intercept"] + fit["slope"] * line_x, label="Fitted line")
    plt.xlabel("Years of schooling")
    plt.ylabel("Log monthly wage")
    plt.legend()
    plt.savefig(ROOT / "reports" / "figures" / "simple_regression.png", dpi=150)
    print("Plot saved in reports/figures")


if __name__ == "__main__":
    main()