"""Leverage and the different kinds of residuals."""
import numpy as np


def leverage(X) -> np.ndarray:
    """Diagonal of the hat matrix, without building the n x n matrix.

    With X = QR, H = QQ', so h_ii is the sum of squares of row i of Q.
    """
    Q, _ = np.linalg.qr(np.asarray(X, float))
    return np.sum(Q**2, axis=1)


def residual_table(X, y) -> dict:
    """Fitted values and raw, standardized and studentized residuals."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    raw = y - fitted
    s = np.sqrt(np.sum(raw**2) / (n - p))
    h = leverage(X)

    internal = raw / (s * np.sqrt(1 - h))
    external = internal * np.sqrt((n - p - 1) / (n - p - internal**2))

    return {
        "fitted": fitted, "raw": raw, "standardized": raw / s,
        "studentized": internal, "external": external, "leverage": h,
    }


def skewness_kurtosis(values):
    """Both are about 0 and 3 for normally distributed data."""
    z = np.asarray(values, float)
    z = (z - z.mean()) / z.std()
    return np.mean(z**3), np.mean(z**4)