"""Cook's distance, DFFITS and refitting without influential points."""
import numpy as np

from lfsreg.residuals import residual_table


def influence_measures(X, y) -> dict:
    """Leverage, Cook's distance, DFFITS and the cut-offs often used for them."""
    X = np.asarray(X, float)
    n, p = X.shape
    r = residual_table(X, y)
    h = r["leverage"]

    cooks = r["studentized"] ** 2 / p * h / (1 - h)
    dffits = r["external"] * np.sqrt(h / (1 - h))

    return {
        "leverage": h, "cooks": cooks, "dffits": dffits,
        "studentized": r["studentized"],
        "cut_leverage": 2 * p / n,
        "cut_cooks": 4 / n,
        "cut_dffits": 2 * np.sqrt(p / n),
    }


def refit_without(X, y, drop) -> np.ndarray:
    """Coefficients after removing the rows listed in drop (positions)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    keep = np.ones(len(y), dtype=bool)
    keep[np.asarray(drop, dtype=int)] = False
    return np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]