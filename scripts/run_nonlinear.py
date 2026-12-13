"""Add experience squared and gender x schooling to the wage model."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfsreg.features import add_nonlinear_terms, linear_combination, turning_point
from lfsreg.inference import coefficient_tests, partial_f_test
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    base = design_matrix(df)
    X, y = add_nonlinear_terms(base), df["log_wage"]

    r = coefficient_tests(X, y)
    table = pd.DataFrame(
        {k: r[k] for k in ["beta", "se", "t", "p_value", "ci_low", "ci_high"]},
        index=X.columns,
    )
    print(table.to_string(float_format=lambda v: f"{v:.4g}"))
    table.to_csv(ROOT / "reports" / "tables" / "nonlinear_model.csv")
    b = table["beta"]

    for name, matrix in [("Old model", base), ("New model", X)]:
        fit_sse = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
        r2 = 1 - np.sum(fit_sse**2) / np.sum((y - y.mean()) ** 2)
        print(f"{name} R-squared: {r2:.4f}")

    f = partial_f_test(X, base, y)
    print(f"F-test for the two new terms: F = {f['f']:.2f}, p = {f['p_value']:.4g}")
    peak = turning_point(b["experience"], b["experience_sq"])
    print(f"Experience turning point: {peak:.1f} years")

    print("\nFemale vs male gap at each schooling level:")
    for years in [0, 5, 10, 12, 16]:
        w = pd.Series(0.0, index=X.columns)
        w["female"], w["female_x_school"] = 1, years
        gap = linear_combination(X, y, w)
        print(f"  {years:>2} years: {100 * (np.exp(gap['estimate']) - 1):6.2f}%  "
              f"(p = {gap['p_value']:.4g})")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))

    exp = np.arange(0, 51)
    male = b["intercept"] + 10 * b["school_years"]
    curve = male + b["experience"] * exp + b["experience_sq"] * exp**2
    left.plot(exp, np.exp(curve))
    left.set_title("Experience (man, rural Punjab, 10 school years)")
    left.set_xlabel("Years of experience")
    left.set_ylabel("Predicted typical monthly wage (Rs.)")

    school = np.arange(0, 17)
    start = b["intercept"] + 10 * b["experience"] + 100 * b["experience_sq"]
    for label, female in [("Male", 0), ("Female", 1)]:
        line = start + female * b["female"] + school * (
            b["school_years"] + female * b["female_x_school"])
        right.plot(school, np.exp(line), label=label)
    right.set_title("Schooling by gender (10 years of experience)")
    right.set_xlabel("Years of schooling")
    right.legend()

    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "nonlinear_effects.png", dpi=200)


if __name__ == "__main__":
    main()