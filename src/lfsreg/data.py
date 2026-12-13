"""Loading and converting LFS Stata files."""
from pathlib import Path

import pandas as pd


def convert_dta(dta_path: Path, out_dir: Path) -> pd.DataFrame:
    """Convert one Stata file to compressed CSV plus its documentation.

    Parameters
    ----------
    dta_path : Path
        Stata (.dta) file to read.
    out_dir : Path
        Folder for the outputs.

    Returns
    -------
    pandas.DataFrame
        The data with numeric survey codes (not text labels).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with pd.io.stata.StataReader(dta_path) as reader:
        df = reader.read(convert_categoricals=False)
        var_labels = reader.variable_labels()
        value_labels = reader.value_labels()

    stem = dta_path.stem
    df.to_csv(out_dir / f"{stem}.csv.gz", index=False)

    dictionary = pd.DataFrame(
        {
            "variable": df.columns,
            "label": [var_labels.get(c, "") for c in df.columns],
            "dtype": [str(t) for t in df.dtypes],
            "n_missing": df.isna().sum().to_numpy(),
            "n_unique": df.nunique().to_numpy(),
            "examples": [
                "; ".join(map(str, df[c].dropna().unique()[:5])) for c in df.columns
            ],
        }
    )
    dictionary.to_csv(out_dir / f"{stem}_dictionary.csv", index=False)

    codes = pd.DataFrame(
        [
            (name, code, text)
            for name, mapping in value_labels.items()
            for code, text in mapping.items()
        ],
        columns=["label_set", "code", "meaning"],
    )
    codes.to_csv(out_dir / f"{stem}_value_labels.csv", index=False)
    return df
