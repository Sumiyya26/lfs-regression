import numpy as np

from lfsreg.anova import anova_table, block_table, industry_section, occupation_group


def make_data():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 60))
    return {"A": a, "B": b + 0.7 * a}, 1 + a + 0.5 * b + rng.normal(size=60)


def test_ssr_plus_sse_is_sst():
    blocks, y = make_data()
    X = np.column_stack([np.ones(60), blocks["A"], blocks["B"]])
    t = anova_table(X, y)

    assert np.isclose(t.loc["Regression (SSR)", "SS"] + t.loc["Residual (SSE)", "SS"],
                      t.loc["Total (SST)", "SS"])


def test_type_one_adds_up_but_depends_on_order():
    blocks, y = make_data()
    ab = block_table(blocks, y, ["A", "B"])
    ba = block_table(blocks, y, ["B", "A"])
    X = np.column_stack([np.ones(60), blocks["A"], blocks["B"]])
    ssr = anova_table(X, y).loc["Regression (SSR)", "SS"]

    assert np.isclose(ab["type_I_SS"].sum(), ssr)
    assert not np.isclose(ab.loc["A", "type_I_SS"], ba.loc["A", "type_I_SS"])
    assert np.isclose(ab.loc["A", "type_III_SS"], ba.loc["A", "type_III_SS"])


def test_groupings():
    assert occupation_group(2342.0) == "Occupation 2"
    assert occupation_group(512) == "Occupation 0"
    assert industry_section(4711.0) == "Trade"
    assert industry_section(111) == "Agriculture"