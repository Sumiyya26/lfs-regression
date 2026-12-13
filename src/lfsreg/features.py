"""Polynomial and interaction terms, and combinations of coefficients."""
import numpy as np
import pandas as pd

from lfsreg.distributions import t_p_value
from lfsreg.mlr import multiple_ols


def add_nonlinear_terms(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with experience squared and female x schooling."""
    return X.assign(
        experience_sq=X["experience"] ** 2,
        female_x_school=X["female"] * X["school_years"],
    )


def linear_combination(X, y, weights) -> dict:
    """Estimate, standard error and p-value of weights'beta.

    Needed when an effect is a sum of coefficients, such as the gender gap
    at a given schooling level: b_female + years * b_interaction.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    weights = np.asarray(weights, float)
    fit = multiple_ols(X, y)
    df = fit["n"] - fit["p"]

    variance = np.sum((y - X @ fit["beta"]) ** 2) / df
    covariance = variance * np.linalg.inv(X.T @ X)

    estimate = weights @ fit["beta"]
    se = np.sqrt(weights @ covariance @ weights)
    return {"estimate": estimate, "se": se, "p_value": t_p_value(estimate / se, df)}


def turning_point(b_linear, b_square) -> float:
    """Peak of b1*x + b2*x^2 (meaningful as a peak only if b2 < 0)."""
    return -b_linear / (2 * b_square)