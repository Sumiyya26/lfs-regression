"""Standard errors, t-tests, confidence intervals and the partial F-test."""
import numpy as np

from lfsreg.distributions import f_p_value, t_critical, t_p_value
from lfsreg.mlr import multiple_ols


def _sse(X, y, beta):
    return np.sum((y - X @ beta) ** 2)


def coefficient_tests(X, y) -> dict:
    """t-test and 95% confidence interval for every coefficient."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    fit = multiple_ols(X, y)
    beta, df = fit["beta"], fit["n"] - fit["p"]

    variance = _sse(X, y, beta) / df
    se = np.sqrt(variance * np.diag(np.linalg.inv(X.T @ X)))
    t = beta / se
    margin = t_critical(df) * se

    return {
        "beta": beta, "se": se, "t": t, "df": df,
        "p_value": np.array([t_p_value(v, df) for v in t]),
        "ci_low": beta - margin, "ci_high": beta + margin,
    }


def partial_f_test(X_full, X_reduced, y) -> dict:
    """Test whether the columns dropped from X_full are jointly zero."""
    X_full = np.asarray(X_full, float)
    X_reduced = np.asarray(X_reduced, float)
    y = np.asarray(y, float)

    full = multiple_ols(X_full, y)
    reduced = multiple_ols(X_reduced, y)
    sse_full = _sse(X_full, y, full["beta"])
    sse_reduced = _sse(X_reduced, y, reduced["beta"])

    df1 = full["p"] - reduced["p"]
    df2 = full["n"] - full["p"]
    f = ((sse_reduced - sse_full) / df1) / (sse_full / df2)
    return {"f": f, "df1": df1, "df2": df2, "p_value": f_p_value(f, df1, df2)}