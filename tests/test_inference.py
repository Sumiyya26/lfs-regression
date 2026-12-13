import numpy as np

from lfsreg.distributions import f_p_value, t_critical, t_p_value
from lfsreg.inference import partial_f_test


def test_matches_statistical_tables():
    assert np.isclose(t_p_value(2.228139, 10), 0.05, atol=1e-5)
    assert np.isclose(f_p_value(3.708265, 3, 10), 0.05, atol=1e-5)
    assert np.isclose(t_critical(40000), 1.960, atol=1e-3)


def test_partial_f_finds_useful_column():
    x = np.arange(20.0)
    noise = np.tile([0.1, -0.1], 10)
    X_full = np.column_stack([np.ones(20), x])

    result = partial_f_test(X_full, X_full[:, :1], 1 + 2 * x + noise)

    assert result["df1"] == 1
    assert result["p_value"] < 0.001