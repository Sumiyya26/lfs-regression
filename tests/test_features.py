import numpy as np
import pandas as pd

from lfsreg.features import add_nonlinear_terms, turning_point


def test_new_columns():
    X = pd.DataFrame({"experience": [3, 10], "female": [1, 0], "school_years": [8, 12]})

    out = add_nonlinear_terms(X)

    assert out["experience_sq"].tolist() == [9, 100]
    assert out["female_x_school"].tolist() == [8, 0]
    assert "experience_sq" not in X  # the original is not changed


def test_turning_point():
    assert np.isclose(turning_point(0.04, -0.0005), 40)