"""Unzip the PBS download and convert every Stata file in it."""
import zipfile
from pathlib import Path

from lfsreg.data import convert_dta

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def main() -> None:
    for archive in RAW.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(RAW)

    files = sorted(p for p in RAW.rglob("*") if p.suffix.lower() == ".dta")
    if not files:
        raise SystemExit(f"No .dta files found. Put the PBS zip in {RAW}")

    for path in files:
        df = convert_dta(path, OUT)
        print(f"{path.name}: {df.shape[0]:,} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()
