# Regression Analysis of Pakistan's Labour Force Survey 2024-25

STAT-824 course project, NUST. All estimators are written from scratch with NumPy and pandas.

## Setup
1. Clone the repository.
2. Create and activate a virtual environment:
   - Windows: `py -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. `python -m pip install -r requirements.txt`
4. `python -m pip install -e .`

## Data
Microdata is not stored in this repository.
1. Download `LFS-2024-25-STATA.zip` from the Pakistan Bureau of Statistics.
2. Put it in `data/raw/`.
3. Run `python scripts/convert_data.py`.

## Layout
| Folder | Content |
|---|---|
| `src/lfsreg/` | Reusable, tested code |
| `scripts/` | Runnable steps of the pipeline |
| `notebooks/` | Exploration only |
| `tests/` | Unit tests |
| `reports/` | Figures, tables, written report |
| `docs/` | Questionnaire, coding scheme, decisions |
