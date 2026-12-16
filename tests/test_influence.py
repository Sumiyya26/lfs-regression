import numpy as np

from lfsreg.influence import influence_measures, refit_without

X = np.column_stack([np.ones(8), [1, 2, 3, 4, 5, 6, 7, 20]])
y = np.array([2.0, 3.1, 3.9, 5.2, 5.8, 7.1, 8.0, 9.0])


def test_cooks_distance_matches_leave_one_out():
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.sum((y - X @ beta) ** 2) / (n - p)

    brute = []
    for i in range(n):
        change = beta - refit_without(X, y, [i])
        brute.append(change @ X.T @ X @ change / (p * s2))

    assert np.allclose(influence_measures(X, y)["cooks"], brute)


def test_dffits_matches_leave_one_out():
    n, p = X.shape
    m = influence_measures(X, y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    for i in range(n):
        beta_i = refit_without(X, y, [i])
        keep = np.arange(n) != i
        s_i = np.sqrt(np.sum((y[keep] - X[keep] @ beta_i) ** 2) / (n - 1 - p))
        brute = (X[i] @ (beta - beta_i)) / (s_i * np.sqrt(m["leverage"][i]))
        assert np.isclose(m["dffits"][i], brute)