"""Multiple linear regression in matrix form, written from scratch."""
import numpy as np


def multiple_ols(X, y) -> dict:
    """Fit y = X b + error by solving the normal equations (X'X) b = X'y.

    Parameters
    ----------
    X : array-like, shape (n, p)
        Design matrix. The first column must be all ones (intercept).
    y : array-like, shape (n,)
        Response.

    Returns
    -------
    dict
        beta, r2, adj_r2, n and p (number of columns, intercept included).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape

    # Same answer as inv(X'X) X'y, but numerically safer than inverting.
    beta = np.linalg.solve(X.T @ X, X.T @ y)

    sse = np.sum((y - X @ beta) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p)

    return {"beta": beta, "r2": r2, "adj_r2": adj_r2, "n": n, "p": p}