import numpy as np

from lfsreg.mlr import multiple_ols


def test_recovers_known_coefficients():
    X = np.column_stack(
        [np.ones(5), [0, 1, 2, 3, 4], [1, 0, 0, 1, 1]]
    )
    true_beta = np.array([2.0, 0.5, -1.0])

    fit = multiple_ols(X, X @ true_beta)

    assert np.allclose(fit["beta"], true_beta)
    assert np.isclose(fit["r2"], 1)