"""p-values for t and F distributions, written from scratch."""
import math


def _beta_fraction(a, b, x, max_iter=10_000, tol=1e-14):
    """Continued fraction of the incomplete beta function (Lentz method)."""
    tiny = 1e-300

    def safe(v):
        return v if abs(v) > tiny else tiny

    c = 1.0
    d = 1.0 / safe(1.0 - (a + b) * x / (a + 1))
    result = d
    for m in range(1, max_iter + 1):
        even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        for term in (even, odd):
            d = 1.0 / safe(1.0 + term * d)
            c = safe(1.0 + term / c)
            result *= d * c
        if abs(d * c - 1.0) < tol:
            return result
    raise RuntimeError("Continued fraction did not converge")


def incomplete_beta(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1 - x) / b


def t_p_value(t, df):
    """Two-sided p-value of a t statistic."""
    return incomplete_beta(df / 2, 0.5, df / (df + t * t))


def f_p_value(f, df1, df2):
    """Upper-tail p-value of an F statistic."""
    return incomplete_beta(df2 / 2, df1 / 2, df2 / (df2 + df1 * f))


def t_critical(df, alpha=0.05):
    """t value leaving alpha/2 in each tail, found by bisection."""
    low, high = 0.0, 1000.0
    for _ in range(100):
        mid = (low + high) / 2
        if t_p_value(mid, df) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2