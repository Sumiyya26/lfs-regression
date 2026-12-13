"""Ordinary least squares written from scratch."""
import numpy as np


def simple_ols(x, y) -> dict:
    """Fit y = b0 + b1*x by least squares.

    Parameters
    ----------
    x, y : array-like of equal length
        Predictor and response, without missing values.

    Returns
    -------
    dict
        intercept, slope, r2, adj_r2 and n.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    x_dev = x - x.mean()
    slope = np.sum(x_dev * (y - y.mean())) / np.sum(x_dev**2)
    intercept = y.mean() - slope * x.mean()

    residuals = y - (intercept + slope * x)
    sse = np.sum(residuals**2)             # unexplained variation
    sst = np.sum((y - y.mean()) ** 2)      # total variation
    r2 = 1 - sse / sst
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - 2)  # one predictor

    return {"intercept": intercept, "slope": slope, "r2": r2, "adj_r2": adj_r2, "n": n}