"""Build the wage analysis dataset from the converted LFS file."""
import numpy as np
import pandas as pd

# Our assumption: years of schooling for each education code (S4C9).
YEARS_OF_SCHOOLING = {
    1: 0, 2: 0, 3: 2, 4: 5, 5: 8, 6: 10, 7: 12, 8: 16,
    9: 17, 10: 16, 11: 16, 12: 14, 13: 16, 14: 16, 15: 18, 16: 21,
}

# Extra columns that later phases need.
KEEP = [
    "PCode", "EBCode", "HHNo", "SNo", "Weights", "Province", "Region", "Quarter",
    "S4C3", "S4C5", "S4C6", "S4C7", "S4C9", "S4C11", "S5C11", "S5C12", "S5C13",
    "S5C15", "S5C24", "S7C1", "S7C2",
]
PAY = ["S7C33", "S7C43"]  # last week's pay, last month's pay (cash + kind)
NEEDED = KEEP + PAY


def monthly_wage(df: pd.DataFrame) -> pd.Series:
    """Use monthly pay; if absent, convert weekly pay (x 52 / 12)."""
    return df["S7C43"].fillna(df["S7C33"] * 52 / 12)


def build_wage_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep paid employees aged 15-64 with a positive wage and add variables.

    Parameters
    ----------
    raw : pandas.DataFrame
        Converted survey data with numeric codes.

    Returns
    -------
    pandas.DataFrame
        One row per paid employee. The row count after each filter is printed.
    """
    print(f"All persons:              {len(raw):>8,}")
    df = raw[raw["S4C6"].between(15, 64)]
    print(f"Aged 15-64:               {len(df):>8,}")
    df = df[df["S5C11"].isin([3, 5])]
    print(f"Employees and apprentices:{len(df):>8,}")
    df = df.assign(wage=monthly_wage(df))
    df = df[df["wage"] > 0]
    print(f"With a positive wage:     {len(df):>8,}")
    df = df.assign(school_years=df["S4C9"].map(YEARS_OF_SCHOOLING))
    df = df.dropna(subset=["school_years"])
    print(f"With known education:     {len(df):>8,}")

    df = df.assign(
        log_wage=np.log(df["wage"]),
        experience=(df["S4C6"] - df["school_years"] - 6).clip(lower=0),
        female=(df["S4C5"] == 2).astype(int),
        urban=(df["Region"] == 2).astype(int),
    )
    columns = KEEP + ["wage", "log_wage", "school_years", "experience", "female", "urban"]
    return df[columns].reset_index(drop=True)