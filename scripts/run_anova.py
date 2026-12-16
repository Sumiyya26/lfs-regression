"""ANOVA decomposition and Type I vs Type III sums of squares."""
from pathlib import Path

import pandas as pd

from lfsreg.anova import (anova_table, block_table, dummies, industry_section,
                          occupation_group)
from lfsreg.features import add_nonlinear_terms
from run_multiple_regression import design_matrix

ROOT = Path(__file__).resolve().parents[1]
pd.options.display.float_format = "{:,.4g}".format


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "wage_data.csv.gz")
    print(f"Workers before checking codes: {len(df):,}")
    df = df.dropna(subset=["S5C12", "S5C13"])
    df = df.assign(occupation=df["S5C12"].map(occupation_group),
                   industry=df["S5C13"].map(industry_section))
    df = df.dropna(subset=["industry"]).reset_index(drop=True)
    print(f"Workers with usable occupation and industry codes: {len(df):,}\n")
    print(df["occupation"].value_counts().to_string(), "\n")
    print(df["industry"].value_counts().to_string(), "\n")

    y = df["log_wage"]
    base = add_nonlinear_terms(design_matrix(df)).drop(columns="intercept")
    occ, ind = dummies(df["occupation"], "occ"), dummies(df["industry"], "ind")
    blocks = {"Base model": base, "Occupation": occ, "Industry": ind}

    full = pd.concat([pd.Series(1.0, index=df.index, name="intercept"), base, occ, ind], axis=1)
    table = anova_table(full, y)
    print("ANOVA table (base model + occupation + industry):")
    print(table.to_string(), "\n")
    table.to_csv(ROOT / "reports" / "tables" / "anova_table.csv")

    a = block_table(blocks, y, ["Base model", "Occupation", "Industry"])
    b = block_table(blocks, y, ["Base model", "Industry", "Occupation"])
    print("Type I and Type III, occupation added before industry:")
    print(a.to_string(), "\n")
    print("Type I and Type III, industry added before occupation:")
    print(b.to_string())
    a.to_csv(ROOT / "reports" / "tables" / "anova_blocks_occupation_first.csv")
    b.to_csv(ROOT / "reports" / "tables" / "anova_blocks_industry_first.csv")


if __name__ == "__main__":
    main()