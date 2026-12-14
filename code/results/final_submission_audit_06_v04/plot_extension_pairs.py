"""Render the 5 bps and Rank IC extension comparisons from independent CSVs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {"E1": "Ridge", "E2": "LightGBM", "E3": "Random Forest"}


def intervals(axis, point, lower, upper, labels, title, unit, colors):
    y = np.arange(len(labels))[::-1]
    axis.axvline(0, color="#7290a2", linewidth=1.05, linestyle="--", zorder=0)
    for offset, value, low, high, color in zip(y, point, lower, upper, colors, strict=True):
        axis.hlines(offset, low, high, color=color, linewidth=2.2)
        axis.scatter(value, offset, s=45, color=color, zorder=3)
    axis.set_yticks(y, labels)
    axis.set_title(title, loc="left", weight="bold", pad=11)
    axis.set_xlabel(unit)
    axis.grid(axis="x", color="#e0e6eb", linewidth=0.65)
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#c4cfd7")
    axis.tick_params(axis="y", length=0, pad=7)
    axis.margins(y=0.24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path(__file__).resolve().parent)
    options = parser.parse_args()
    out = options.audit_dir.resolve()
    pairs = pd.read_csv(out / "engineered/engineered_and_buffer_pairs.csv")
    ic = pd.read_csv(out / "engineered/engineered_rank_ic.csv").sort_values("engineered_model")
    primary = pairs.loc[pairs.fee_bps.eq(5)].copy()
    equal = primary.loc[primary.comparison.eq("top50")].sort_values("model_id")
    buffer = primary.loc[primary.comparison.eq("buffer")].sort_values(["retain_n", "model_id"], ascending=[False, True])
    if (len(ic), len(equal), len(buffer)) != (3, 3, 6):
        raise ValueError("Unexpected extension comparison counts")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.0,
                         "axes.labelcolor": "#385266", "text.color": "#142b3b"})
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.5), gridspec_kw={"height_ratios": [1, 1, 1.55]})
    fig.subplots_adjust(left=0.29, right=0.95, top=0.88, bottom=0.11, hspace=0.69)
    fig.text(0.06, 0.963, "Engineered features and holding buffers", fontsize=18, weight="bold")
    fig.text(0.06, 0.929, "Out-of-sample paired effects and descriptive HAC(3) 95% intervals", fontsize=11)
    intervals(axes[0], ic.mean_difference, ic.ci95_lower, ic.ci95_upper,
              [f"{NAMES[row.engineered_model]} · {row.common_months} mo" for row in ic.itertuples()],
              "Engineered 8 minus Raw 13", "Mean monthly Spearman Rank IC difference", ["#007c91"] * len(ic))
    intervals(axes[1], equal.mean_net_difference_bps, equal.ci95_lower_bps, equal.ci95_upper_bps,
              [f"{NAMES[row.model_id]} · {row.common_months} mo" for row in equal.itertuples()],
              "Strict Top 50 · Engineered 8 minus Raw 13", "Mean monthly net return difference (bps)", ["#007c91"] * len(equal))
    intervals(axes[2], buffer.mean_net_difference_bps, buffer.ci95_lower_bps, buffer.ci95_upper_bps,
              [f"50/{row.retain_n:g}  {NAMES[row.model_id]} · {row.common_months} mo" for row in buffer.itertuples()],
              "Buffer minus strict 50/50 · same Engineered model", "Mean monthly net return difference (bps)",
              ["#17598c" if n == 80 else "#9b5a30" for n in buffer.retain_n])
    fig.text(0.06, 0.045,
             "Returns use 5 bps per side and matched, verified holding windows. The LightGBM return pairs stop at 22 months.",
             fontsize=8.1, color="#385266")
    fig.savefig(out / "Engineered_and_Buffer_Effects_06.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
