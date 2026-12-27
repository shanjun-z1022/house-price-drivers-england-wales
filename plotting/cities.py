"""Line plots comparing median prices across selected cities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from plotting._layout import tidy_layout
from preprocessing.summaries import median_by_city_year

CITY_ORDER = ["London", "Manchester", "Birmingham", "Bristol", "York"]
LABELS = {
    "price": "Median sale price (£)",
    "priceper_w": "Median price per m² (£/m²)",
}


def plot_city_medians(
    df: pd.DataFrame,
    value_cols: tuple[str, ...] = ("price", "priceper_w"),
    save_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Line plot of the yearly median of each column in ``value_cols``, by city.

    One panel per column (default: sale price and price per m²). London is the
    set of London boroughs; the other cities are single local authorities.

    Returns
    -------
    pd.DataFrame
        The medians plotted, with the columns of the plot as a column level.
    """
    fig, axes = plt.subplots(
        1, len(value_cols), figsize=(6.5 * len(value_cols), 4.8), squeeze=False
    )
    tables = {}
    for ax, col in zip(axes.flat, value_cols):
        med = median_by_city_year(df, col)
        med = med[[c for c in CITY_ORDER if c in med.columns]]
        tables[col] = med
        for city in med.columns:
            ax.plot(med.index, med[city], marker="o", ms=3, lw=2, label=city)
        ax.set_xlabel("Year")
        ax.set_ylabel(LABELS.get(col, col))
        ax.set_title(LABELS.get(col, col))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(alpha=0.3)
        ax.legend(title="City", fontsize=8, title_fontsize=8)
    fig.suptitle("Median house prices by year", fontsize=14)
    tidy_layout(fig)
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    return pd.concat(tables, axis=1)


if __name__ == "__main__":
    # Run from the project root: python -m plotting.cities
    # Reads only the needed columns, so it needs far less memory than the notebook.
    import matplotlib

    matplotlib.use("Agg")  # save the figure, do not open a window
    from data.prepare import OUT_PATH
    from preprocessing.summaries import save_table

    cols = ["year", "LAD23NM", "is_london", "price", "priceper_w"]
    data = pd.read_parquet(OUT_PATH, columns=cols)
    table = plot_city_medians(data, save_path="figures/median_price_by_city.png")
    save_table(table, "tables/median_price_by_city.csv")
    print("Saved figures/median_price_by_city.png and tables/median_price_by_city.csv")
