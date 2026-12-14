import numpy as np

from lfsreg.hetero import breusch_pagan, chi2_p_value, robust_se, vif


def test_chi_square_table_values():
    assert np.isclose(chi2_p_value(3.841459, 1), 0.05, atol=1e-5)
    assert np.isclose(chi2_p_value(14.06714, 7), 0.05, atol=1e-5)


def test_detects_growing_spread():
    x = np.linspace(1, 10, 200)
    X = np.column_stack([np.ones(200), x])
    y = 2 + x + x * np.tile([0.5, -0.5], 100)

    assert breusch_pagan(X, y)["p_value"] < 0.001
    assert robust_se(X, y).shape == (2,)


def test_vif_of_unrelated_columns_is_one():
    X = np.column_stack([np.ones(4), [1, -1, 1, -1], [1, 1, -1, -1]])

    assert np.allclose(vif(X), 1)