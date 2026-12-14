import numpy as np

from lfsreg.residuals import leverage, residual_table

X = np.column_stack([np.ones(6), [1, 2, 3, 4, 5, 20]])


def test_leverage_matches_hat_matrix():
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    assert np.allclose(leverage(X), np.diag(H))
    assert np.isclose(leverage(X).sum(), 2)  # equals number of columns


def test_residuals_sum_to_zero():
    result = residual_table(X, [2, 4, 5, 4, 6, 30])
    assert np.isclose(result["raw"].sum(), 0)