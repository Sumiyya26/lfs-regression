"""Breusch-Pagan test, robust standard errors and VIF, written from scratch."""
import math

import numpy as np


def chi2_p_value(x, df):
    """Upper-tail probability of a chi-square value."""
    a, z = df / 2, x / 2
    if z <= 0:
        return 1.0
    front = math.exp(-z + a * math.log(z) - math.lgamma(a))
    if z < a + 1:  # series for the lower part
        term = total = 1 / a
        k = a
        while term > total * 1e-15:
            k += 1
            term *= z / k
            total += term
        return 1 - front * total
    tiny = 1e-300  # continued fraction for the upper part
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return front * h


def _residuals(X, y):
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def _r_squared(X, y):
    return 1 - np.sum(_residuals(X, y) ** 2) / np.sum((y - y.mean()) ** 2)


def breusch_pagan(X, y) -> dict:
    """Regress squared residuals on X; LM = n * R-squared (Koenker version)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    lm = len(y) * _r_squared(X, _residuals(X, y) ** 2)
    df = X.shape[1] - 1
    return {"lm": lm, "df": df, "p_value": chi2_p_value(lm, df)}


def robust_se(X, y, clusters=None) -> np.ndarray:
    """HC1 standard errors, or cluster-robust ones if clusters are given."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    e = _residuals(X, y)
    bread = np.linalg.inv(X.T @ X)
    scores = X * e[:, None]

    if clusters is None:
        factor = n / (n - p)
    else:
        _, group = np.unique(np.asarray(clusters), return_inverse=True)
        summed = np.zeros((group.max() + 1, p))
        np.add.at(summed, group, scores)  # add the scores within a cluster
        scores = summed
        g = len(summed)
        factor = g / (g - 1) * (n - 1) / (n - p)

    covariance = factor * bread @ (scores.T @ scores) @ bread
    return np.sqrt(np.diag(covariance))


def vif(X) -> np.ndarray:
    """VIF of every column except the intercept (the first column)."""
    X = np.asarray(X, float)
    return np.array([
        1 / (1 - _r_squared(np.delete(X, j, axis=1), X[:, j]))
        for j in range(1, X.shape[1])
    ])