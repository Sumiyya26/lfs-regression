import numpy as np

from lfsreg.ols import simple_ols


def test_recovers_exact_line():
    x = np.array([0, 5, 8, 10, 16])
    fit = simple_ols(x, 2 + 0.5 * x)

    assert np.isclose(fit["intercept"], 2)
    assert np.isclose(fit["slope"], 0.5)
    assert np.isclose(fit["r2"], 1)