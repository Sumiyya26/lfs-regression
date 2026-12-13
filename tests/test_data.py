import pandas as pd

from lfsreg.data import convert_dta


def test_convert_keeps_rows_and_codes(tmp_path):
    source = pd.DataFrame({"sex": [1, 2, 1], "age": [20, 35, 50]})
    path = tmp_path / "toy.dta"
    source.to_stata(path, write_index=False, value_labels={"sex": {1: "Male", 2: "Female"}})

    result = convert_dta(path, tmp_path / "out")

    assert result["sex"].tolist() == [1, 2, 1]
    assert (tmp_path / "out" / "toy.csv.gz").exists()
    assert (tmp_path / "out" / "toy_dictionary.csv").exists()
