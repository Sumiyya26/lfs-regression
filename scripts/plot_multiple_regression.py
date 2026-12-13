"""Turn the multiple regression CSV into figures for the presentation."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
LABELS = {
    "intercept": "Intercept",
    "school_years": "One more year of school",
    "experience": "One more year of experience",
    "female": "Female (vs male)",
    "urban": "Urban (vs rural)",
    "KP": "KP (vs Punjab)",
    "Sindh": "Sindh (vs Punjab)",
    "Balochistan": "Balochistan (vs Punjab)",
}


def plot_effects(table: pd.DataFrame) -> None:
    """Horizontal bars of the percent effect of each predictor."""
    effects = table["percent_effect"].drop("intercept")
    names = [LABELS[i] for i in effects.index]
    colors = ["seagreen" if v > 0 else "indianred" for v in effects]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.barh(names, effects, color=colors)
    ax.bar_label(bars, fmt="%+.1f%%", padding=4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.set_xlabel("Difference in monthly wage (%), other factors held constant")
    ax.set_title("What is linked with higher or lower wages?")
    fig.tight_layout()
    fig.savefig(FIGURES / "mlr_effects.png", dpi=200)
    plt.close(fig)


def plot_table(table: pd.DataFrame) -> None:
    """The results table drawn as an image."""
    cells = [
        [
            LABELS[name],
            f"{row.coefficient:.4f}",
            "-" if name == "intercept" else f"{row.percent_effect:+.2f}%",
        ]
        for name, row in table.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")
    drawn = ax.table(
        cellText=cells,
        colLabels=["Term", "Coefficient", "Percent effect"],
        colWidths=[0.5, 0.25, 0.25],
        cellLoc="center",
        loc="center",
    )
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(12)
    drawn.scale(1, 1.6)
    ax.set_title("Multiple regression results (outcome: log monthly wage)")
    fig.savefig(FIGURES / "mlr_table.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    table = pd.read_csv(ROOT / "reports" / "tables" / "multiple_regression.csv", index_col=0)
    plot_effects(table)
    plot_table(table)
    print("Saved mlr_effects.png and mlr_table.png in reports/figures")


if __name__ == "__main__":
    main()