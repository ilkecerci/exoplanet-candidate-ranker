"""Figure for the README: unconfirmed candidates by period and radius, coloured by planet_score."""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to a file, no window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

DB_PATH = Path("data/koi.db")
OUT_PATH = Path("docs/candidates.png")

# Single-hue sequential ramp (light -> dark blue); light end still visible on a white background
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "score", ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"])
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
X_RANGE, Y_RANGE = (0.2, 1500), (0.2, 500)  # a handful of extreme catalogue values fall outside


def main():
    with sqlite3.connect(DB_PATH) as con:
        cand = pd.read_sql("SELECT koi_period, koi_prad, planet_score FROM candidate_scores", con)
        confirmed = pd.read_sql("SELECT koi_period, koi_prad FROM training_set WHERE label = 1", con)

    inside = cand["koi_period"].between(*X_RANGE) & cand["koi_prad"].between(*Y_RANGE)
    n_outside = int((~inside).sum())
    cand = cand[inside].sort_values("planet_score")  # draw high scores last so they sit on top

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    ax.scatter(confirmed["koi_period"], confirmed["koi_prad"], s=10, color="#d4d4d4",
               linewidths=0, label="Confirmed planets (training data)", zorder=1)
    points = ax.scatter(cand["koi_period"], cand["koi_prad"], c=cand["planet_score"],
                        cmap=SCORE_CMAP, vmin=0, vmax=1, s=18, edgecolors="white",
                        linewidths=0.4, label="Unconfirmed candidates", zorder=2)

    ax.axhline(20, color=MUTED, linestyle="--", linewidth=1, zorder=0)
    ax.text(0.23, 23, "Above 20 Earth radii: too large to be a planet",
            color=MUTED, fontsize=9, va="bottom", zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*X_RANGE)
    ax.set_ylim(*Y_RANGE)
    ax.set_xlabel("Orbital period (days, log scale)", color=INK)
    ax.set_ylabel("Planet radius (Earth radii, log scale)", color=INK)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED)

    bar = fig.colorbar(points, ax=ax, pad=0.02, fraction=0.04)
    bar.set_label("planet_score (a ranking, not a probability)", color=INK)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED)

    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    ax.annotate("Small, long-period candidates mostly score low:\n"
                "their signals are weak and few planets like them are confirmed",
                xy=(320, 1.5), xytext=(11, 0.28), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    if n_outside:
        fig.text(0.06, -0.01, f"{n_outside} candidates with extreme catalogue values lie outside the plotted range.",
                 ha="left", va="top", fontsize=8, color=MUTED)
    fig.suptitle(f"{len(cand) + n_outside:,} unconfirmed Kepler candidates, ranked by similarity to confirmed planets",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    ax.set_title("Each dot is a candidate; darker means a higher score. "
                 "Grey dots are the confirmed planets the model learned from.",
                 loc="left", fontsize=9.5, color=MUTED, pad=10)

    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
