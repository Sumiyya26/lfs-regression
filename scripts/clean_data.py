"""Create data/processed/wage_data.csv.gz."""
from pathlib import Path

import pandas as pd

from lfsreg.cleaning import NEEDED, build_wage_data

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> None:
    source = next(OUT.glob("*web.csv.gz"), None)
    if source is None:
        raise SystemExit("Run scripts/convert_data.py first.")

    wage_data = build_wage_data(pd.read_csv(source, usecols=NEEDED))
    wage_data.to_csv(OUT / "wage_data.csv.gz", index=False)

    print("\nSummary")
    print(wage_data[["wage", "school_years", "experience", "female", "urban"]]
          .describe().round(2).T.to_string())


if __name__ == "__main__":
    main()