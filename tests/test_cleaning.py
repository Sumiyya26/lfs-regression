import numpy as np
import pandas as pd

from lfsreg.cleaning import NEEDED, build_wage_data


def test_filters_and_new_variables():
    raw = pd.DataFrame(np.nan, index=range(3), columns=NEEDED)
    raw["S4C6"] = [30, 40, 12]       # the third person is too young
    raw["S5C11"] = [3, 3, 3]
    raw["S4C9"] = [6, 1, 3]
    raw["S4C5"] = [2, 1, 1]
    raw["Region"] = [2, 1, 1]
    raw["S7C43"] = [30000, np.nan, 1000]
    raw["S7C33"] = [np.nan, 3000, np.nan]

    out = build_wage_data(raw)

    assert out["wage"].tolist() == [30000, 13000]
    assert out["experience"].tolist() == [14, 34]
    assert out["female"].tolist() == [1, 0]