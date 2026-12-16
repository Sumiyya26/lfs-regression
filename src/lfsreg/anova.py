"""ANOVA table, Type I and Type III sums of squares, and category groupings."""
import numpy as np
import pandas as pd

from lfsreg.distributions import f_p_value

INDUSTRY_SECTIONS = [  # (first division, last division, name)
    (1, 3, "Agriculture"), (5, 9, "Mining and utilities"),
    (10, 33, "Manufacturing"), (35, 39, "Mining and utilities"),
    (41, 43, "Construction"), (45, 47, "Trade"), (49, 53, "Transport"),
    (55, 56, "Accommodation and food"), (58, 68, "Information, finance, property"),
    (69, 82, "Professional and admin services"), (84, 84, "Public administration"),
    (85, 85, "Education"), (86, 88, "Health and social work"),
    (90, 99, "Other services"),
]


def occupation_group(code):
    """Major occupation group (first digit of the 4-digit code)."""
    return f"Occupation {int(code) // 1000}"


def industry_section(code):
    """Broad industry from the 2-digit division inside the 4-digit code."""
    division = int(code) // 100
    for low, high, name in INDUSTRY_SECTIONS:
        if low <= division <= high:
            return name
    return None


def dummies(labels: pd.Series, prefix: str) -> pd.DataFrame:
    """0/1 columns for each category; the most common one is the reference."""
    reference = labels.value_counts().idxmax()
    out = pd.get_dummies(labels, dtype=float).drop(columns=reference)
    out.columns = [f"{prefix}: {c}" for c in out.columns]
    return out


def sse(X, y) -> float:
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.sum((y - X @ beta) ** 2))


def anova_table(X, y) -> pd.DataFrame:
    """Regression / residual / total decomposition with the overall F-test."""
    y = np.asarray(y, float)
    n, p = np.asarray(X).shape
    sst = float(np.sum((y - y.mean()) ** 2))
    sse_full = sse(X, y)
    ssr = sst - sse_full
    f = (ssr / (p - 1)) / (sse_full / (n - p))
    return pd.DataFrame(
        {"df": [p - 1, n - p, n - 1], "SS": [ssr, sse_full, sst],
         "MS": [ssr / (p - 1), sse_full / (n - p), np.nan],
         "F": [f, np.nan, np.nan],
         "p_value": [f_p_value(f, p - 1, n - p), np.nan, np.nan]},
        index=["Regression (SSR)", "Residual (SSE)", "Total (SST)"],
    )


def block_table(blocks: dict, y, order=None) -> pd.DataFrame:
    """Type I (in the given order) and Type III sums of squares for blocks.

    blocks maps a name to the columns of that block (no intercept column;
    one is always included). Type I is what a block adds to the blocks
    listed before it. Type III is what it adds when all others are in.
    """
    y = np.asarray(y, float)
    n = len(y)
    names = list(order or blocks)
    ones = np.ones((n, 1))

    def stack(keys):
        return np.column_stack([ones] + [blocks[k] for k in keys])

    full = stack(names)
    p = full.shape[1]
    sse_full = sse(full, y)
    mse = sse_full / (n - p)

    rows = []
    for i, name in enumerate(names):
        type1 = sse(stack(names[:i]), y) - sse(stack(names[: i + 1]), y)
        type3 = sse(stack([k for k in names if k != name]), y) - sse_full
        df = np.asarray(blocks[name]).reshape(n, -1).shape[1]
        f = (type3 / df) / mse
        rows.append({"block": name, "df": df, "type_I_SS": type1,
                     "type_III_SS": type3, "F_type_III": f,
                     "p_type_III": f_p_value(f, df, n - p)})
    return pd.DataFrame(rows).set_index("block")