import numpy as np
import pandas as pd

from lfsreg.selection import information_criterion, stepwise


def make_data():
    rng = np.random.default_rng(1)
    n = 500
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    y = 2 + 3 * X["a"] - 2 * X["b"] + 0.1 * X["c"] + rng.normal(size=n)
    return X, y.to_numpy()


def test_information_criterion_formula():
    X, y = make_data()
    design = np.column_stack([np.ones(len(y)), X["a"]])
    sse = np.sum((y - design @ np.linalg.lstsq(design, y, rcond=None)[0]) ** 2)

    expected = len(y) * np.log(sse / len(y)) + 2 * 2
    assert np.isclose(information_criterion(X, y, ["a"], "aic"), expected)


def test_bic_finds_the_true_variables_in_every_direction():
    X, y = make_data()
    for direction in ["forward", "backward", "both"]:
        assert set(stepwise(X, y, direction, "bic")["selected"]) == {"a", "b"}


def test_bic_is_stricter_than_aic():
    X, y = make_data()
    aic = stepwise(X, y, "forward", "aic")["selected"]
    bic = stepwise(X, y, "forward", "bic")["selected"]

    assert "c" in aic and "c" not in bic  # the weak variable passes AIC only