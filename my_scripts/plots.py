#!/usr/bin/env python3
"""
Draw figures from the CSV files saved by evaluate.py.

    python my_scripts/plots.py

    plot_rmse_by_day       RMSE of every method on each current day (the paper's Figure 4)
    plot_women_scored      how many women are scored on each current day
    plot_error_by_regularity  per-woman absolute error by regularity group (the paper's Figure 5)

Every figure is saved as a PNG in results/figures.
"""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.lines import Line2D        # noqa: E402
from matplotlib.patches import Patch       # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BY_DAY_FILE = ROOT / "results" / "tables" / "eval_by_day.csv"
ERRORS_FILE = ROOT / "data" / "processed" / "errors_per_woman.csv"
FIG_DIR = ROOT / "results" / "figures"

# One consistent, formal style for all figures
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],        # shipped with matplotlib, so the same on every machine
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colour AND line style per method, so the curves stay distinguishable in black and white
STYLES = {
    "Mean of past cycles (baseline)": dict(color="#d95f02", ls="--", lw=2.0),
    "Median of past cycles":          dict(color="#1b9e77", ls="-.", lw=2.0),
    "Model, s >= 0":                  dict(color="#1f4e9c", ls="-",  lw=2.2),
    "Model, s = 0":                   dict(color="#7f7f7f", ls=":",  lw=2.4),
}
LEGEND_NAMES = {   # nicer symbols in the figures than in the console
    "Model, s >= 0": "Model, s ≥ 0 (next period may be unlogged)",
    "Model, s = 0": "Model, s = 0 (next period assumed logged)",
}
DAY_XLABEL = "Current day of the held-out cycle (days since the last logged period)"


# def _caption(fig, ax, text):
#     """Write a wrapped caption under the figure, just below the x-axis label (never overlapping it)."""
#     fig.canvas.draw()                                         # needed to know where the x label ended up
#     label_box = ax.xaxis.label.get_window_extent()
#     y = fig.transFigure.inverted().transform((0, label_box.y0))[1] - 0.03
#     fig.text(0.02, y, textwrap.fill(text, 115), ha="left", va="top", fontsize=9, style="italic")


def _save(fig, path_without_suffix: Path):
    path = path_without_suffix.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_rmse_by_day(days, curves, n_scored, out_path: Path, min_women=5):
    """curves: {method name: RMSE array over days}; days with < min_women women are not drawn."""
    show = n_scored >= min_women
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, values in curves.items():
        ax.plot(days[show], values[show], label=LEGEND_NAMES.get(name, name), **STYLES.get(name, {}))
    ax.set_title("Prediction error by current day of the held-out cycle")
    ax.set_xlabel(DAY_XLABEL)
    ax.set_ylabel("RMSE of the predicted cycle length (days)")
    ax.set_xlim(days[show].min(), days[show].max())
    ax.set_ylim(bottom=0)
    ax.legend(title="Method", loc="upper left", frameon=True, framealpha=0.95)
    # _caption(fig, ax, "RMSE of the predicted length of each woman's held-out last cycle, recomputed on every "
    #               "current day d. On day d only women whose held-out cycle is at least d days long are scored "
    #               "(the others have already logged their next period); the number of women per day is shown in "
    #               f"the next figure. Days with fewer than {min_women} women are not drawn. The mean and median "
    #               "predict the same value every day; the model updates its prediction as days pass.")
    return _save(fig, out_path)


def plot_women_scored(days, n_scored, out_path: Path, min_women=5):
    """Number of women whose held-out cycle is at least d days long, for each day d."""
    show = n_scored >= min_women
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(days[show], n_scored[show], width=0.85, color="#9e9e9e", label="Women scored on that day")
    ax.set_title("Number of women scored on each current day")
    ax.set_xlabel(DAY_XLABEL)
    ax.set_ylabel("Number of women")
    ax.set_xlim(days[show].min() - 1, days[show].max() + 1)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.grid(axis="x", visible=False)
    # _caption(fig, ax, "Number of women whose held-out cycle has not ended by day d (held-out cycle at least d days "
    #               "long), i.e. the women over which each point of the RMSE-by-day figure is computed. Women whose "
    #               "held-out cycle hides a forgotten log stay in the count longest. Few women remain after "
    #               "about day 35, so late RMSE values are noisy.")
    return _save(fig, out_path)


def plot_error_by_regularity(groups, out_path: Path, method="Model, s >= 0"):
    """groups: list of (label, array of per-woman absolute errors), from most to least regular."""
    labels = [f"{label}\n(n = {len(values)})" for label, values in groups]
    values = [v for _, v in groups]
    color = STYLES.get(method, {}).get("color", "#1f4e9c")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    parts = ax.violinplot(values, showextrema=False, widths=0.8)
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.30)
    for k, v in enumerate(values, start=1):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(k, q1, q3, color="#333333", lw=5)
        ax.scatter(k, med, s=36, color="white", edgecolor="#333333", zorder=3)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_title(f"Per-woman error by cycle regularity ({LEGEND_NAMES.get(method, method).split(' (')[0]})")
    ax.set_xlabel("Median cycle length difference of her past observed cycles (days); more irregular to the right")
    ax.set_ylabel("Absolute error of the day-0 prediction (days)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    handles = [Patch(facecolor=color, alpha=0.30, edgecolor=color, label="Distribution of errors"),
               Line2D([], [], color="#333333", lw=5, label="Interquartile range (25th-75th percentile)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#333333",
                      markersize=7, label="Median absolute error")]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.95)
    # _caption(fig, ax, "Absolute error |predicted - actual| of each woman's day-0 prediction of her held-out cycle, "
    #               "grouped by her regularity: the median absolute difference between consecutive past observed "
    #               "cycles (median CLD, as in Li et al. 2022, Figure 5); n is the number of women per group. The long "
    #               "upper tails are held-out cycles that hide a forgotten log.")
    return _save(fig, out_path)


def main():
    for path in (BY_DAY_FILE, ERRORS_FILE):
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run python my_scripts/evaluate.py to save the results.")

    by_day = pd.read_csv(BY_DAY_FILE)
    fields = {"median_CLD", "median_CLD_group", "abs_error_model_skip"}
    errors = pd.read_csv(ERRORS_FILE, usecols=lambda column: column in fields)
    if "median_CLD_group" not in errors:
        raise SystemExit("The saved errors predate regularity group labels. Run python my_scripts/evaluate.py once to update them.")

    days = by_day["day"].to_numpy()
    n_scored = by_day["women_scored"].to_numpy()
    curves = {method: by_day[method].to_numpy() for method in STYLES}
    groups = [
        (label, group["abs_error_model_skip"].to_numpy())
        for label, group in errors.sort_values("median_CLD").groupby("median_CLD_group", sort=False)
    ]
    paths = (
        plot_rmse_by_day(days, curves, n_scored, FIG_DIR / "rmse_by_day"),
        plot_women_scored(days, n_scored, FIG_DIR / "women_scored_by_day"),
        plot_error_by_regularity(groups, FIG_DIR / "error_by_regularity"),
    )
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
