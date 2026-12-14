"""Render raw model validation figures from the saved aggregate tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


MODELS = ("M1", "M2", "M5")
MODEL_NAMES = {"M1": "Ridge", "M2": "LightGBM", "M5": "Random Forest"}
COLORS = {"M1": "#225A92", "M2": "#008272", "M5": "#A9472C"}
FEATURE_LABELS = {
    "mom_3m": "3-month momentum",
    "mom_6m": "6-month momentum",
    "mom_12_1": "12–1 month momentum",
    "ma20_60": "20/60-day MA ratio",
    "ma50_200": "50/200-day MA ratio",
    "vol_21d": "21-day volatility",
    "vol_63d": "63-day volatility",
    "vol_252d": "252-day volatility",
    "avg_dollar_volume_21d": "Average dollar volume (log)",
    "relative_volume": "Relative volume",
    "beta_252d": "Market beta",
    "idio_vol_252d": "Idiosyncratic volatility",
    "sector_relative_6m": "Sector-relative momentum",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": "#172D42",
    "axes.labelcolor": "#304659",
    "axes.titleweight": "semibold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.edgecolor": "#D1DAE2",
    "axes.facecolor": "white",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "figure.facecolor": "white",
    "figure.titlesize": 16,
    "figure.titleweight": "semibold",
    "xtick.color": "#455C6F",
    "ytick.color": "#455C6F",
    "grid.color": "#E5EBF0",
    "grid.linewidth": 0.75,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}
SELECTED_TRUE = {"true", "1", "1.0"}


def _figure(width, height):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _selected(frame):
    return frame.loc[frame["selected"].astype(str).str.strip().str.lower().isin(SELECTED_TRUE)]


def _labels(index):
    return [FEATURE_LABELS.get(value, value) for value in index]


def _grid(axis, direction="y"):
    axis.set_axisbelow(True)
    axis.grid(axis=direction)
    axis.tick_params(axis="both", length=0, pad=6)


def _date_lines(monthly, field, title, ylabel, cumulative=False):
    figure = _figure(11.2, 4.7)
    axis = figure.subplots()
    for model in MODELS:
        rows = monthly.loc[monthly.model_id.eq(model)].sort_values("signal_date")
        axis.plot(
            rows.signal_date, rows[field], color=COLORS[model], label=MODEL_NAMES[model],
            linewidth=2 if cumulative else 1.4, alpha=1 if cumulative else 0.92,
            marker=None if cumulative else "o", markersize=2.6,
        )
    axis.axhline(0, color="#8B9CAA", linewidth=0.8)
    axis.set(title=title, ylabel=ylabel, xlabel="Signal month")
    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.yaxis.set_major_locator(MaxNLocator(7))
    axis.margins(y=0.14)
    axis.set_xlim(monthly.signal_date.min().replace(day=1),
                  monthly.signal_date.max() + pd.Timedelta(days=12))
    _grid(axis)
    axis.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    return figure


def _candidate_axis(candidate, model):
    if model == "M1":
        return [f"{value:g}" for value in candidate["lambda"]], "Penalty λ"
    if model == "M2":
        columns = ["num_leaves", "min_child_samples", "n_estimators"]
        labels = [f"{leaves:g} / {samples:g} / {trees:g}"
                  for leaves, samples, trees in candidate[columns].itertuples(index=False, name=None)]
        return labels, "Leaves / min. samples / trees"
    columns = ["max_depth", "min_samples_leaf", "max_features"]
    labels = [f"{depth:g} / {samples:g} / {fraction:.2f}"
              for depth, samples, fraction in candidate[columns].itertuples(index=False, name=None)]
    return labels, "Depth / min. samples / feature fraction"


def _sensitivity(scores):
    figure = _figure(15.4, 5.5)
    axes = figure.subplots(ncols=3, sharey=True)
    figure.suptitle("Hyperparameter sensitivity")
    for axis, model in zip(axes, MODELS, strict=True):
        candidate = scores.loc[scores.model_id.eq(model)].sort_values("candidate")
        labels, xlabel = _candidate_axis(candidate, model)
        positions = np.arange(len(candidate))
        axis.plot(positions, candidate.mean_rank_ic, color=COLORS[model], linewidth=1.6,
                  marker="o", markersize=4.5)
        winner = candidate.index.isin(_selected(candidate).index)
        axis.scatter(positions[winner], candidate.loc[winner, "mean_rank_ic"],
                     zorder=3, s=84, color=COLORS[model], edgecolor="white", linewidth=1.4)
        axis.set(title=MODEL_NAMES[model], xlabel=xlabel)
        axis.set_xticks(positions, labels, fontsize=8, rotation=37 if model != "M1" else 0,
                        ha="right" if model != "M1" else "center")
        axis.yaxis.set_major_locator(MaxNLocator(7))
        axis.margins(x=0.08, y=0.13)
        _grid(axis)
    axes[0].set_ylabel("Mean monthly Rank IC")
    axes[0].scatter([], [], s=84, color=COLORS["M1"], edgecolor="white", linewidth=1.4,
                    label="Selected configuration")
    axes[0].legend(loc="best", fontsize=8)
    return figure


def _ridge(coefficients):
    chosen = _selected(coefficients).copy()
    chosen = chosen.sort_values("coefficient", key=lambda series: series.abs())
    penalty = chosen["lambda"].iloc[0]
    paths = coefficients.pivot(index="lambda", columns="feature", values="coefficient").sort_index()
    highlights = list(chosen.feature.tail(5).iloc[::-1])
    palette = (COLORS["M1"], COLORS["M2"], COLORS["M5"], "#7E5699", "#79640E")

    figure = _figure(14, 6.0)
    figure.suptitle("Ridge coefficients and regularization paths")
    bars, path = figure.subplots(ncols=2, width_ratios=(1.03, 1))
    values = chosen.coefficient
    bars.barh(_labels(chosen.feature), values,
              color=np.where(values.ge(0), COLORS["M1"], COLORS["M5"]), height=0.66)
    bars.axvline(0, color="#8B9CAA", linewidth=0.8)
    bars.set(title=f"Selected fit (λ = {penalty:g})", xlabel="Coefficient per 1 SD of the feature")
    _grid(bars, "x")

    for feature in paths.columns.difference(highlights):
        path.plot(paths.index, paths[feature], color="#C5D1DB", linewidth=1.05)
    for feature, color in zip(highlights, palette, strict=False):
        path.plot(paths.index, paths[feature], label=FEATURE_LABELS.get(feature, feature),
                  color=color, linewidth=1.9)
    path.axhline(0, color="#8B9CAA", linewidth=0.8)
    path.axvline(penalty, color="#8B9CAA", linewidth=0.9, linestyle="--", zorder=0)
    path.set(title="Sensitivity to the penalty", xlabel="Penalty λ (log scale)", ylabel="Coefficient")
    path.set_xscale("log")
    path.legend(loc="best", fontsize=8)
    _grid(path)
    return figure


def _tree_importance(importance):
    prepared = _selected(importance).copy()
    group_total = prepared.groupby(["model_id", "importance_type"])["importance"].transform("sum")
    # Relative shares use each importance definition's own total.
    prepared["importance_share"] = prepared.importance.div(group_total.where(group_total.gt(0))).fillna(0.0)

    figure = _figure(16.2, 6.1)
    figure.suptitle("Tree model feature importance")
    axes = figure.subplots(ncols=3)
    specs = (("M2", "gain", "LightGBM · Gain"), ("M2", "split", "LightGBM · Splits"),
             ("M5", "mdi", "Random Forest · MDI"))
    for axis, (model, kind, title) in zip(axes, specs, strict=True):
        rows = prepared.loc[prepared.model_id.eq(model) & prepared.importance_type.eq(kind)]
        rows = rows.sort_values(["importance_share", "feature"])
        axis.barh(_labels(rows.feature), rows.importance_share, color=COLORS[model], height=0.65)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.set(title=title, xlabel="Share of importance")
        axis.tick_params(axis="y", labelsize=8)
        axis.margins(x=0.13)
        _grid(axis, "x")
    return figure, prepared


def _correlations(pairs):
    matrix = pd.DataFrame(np.nan, index=MODELS, columns=MODELS)
    for model in MODELS:
        matrix.loc[model, model] = 1.0
    for row in pairs.itertuples(index=False):
        matrix.loc[row.model_a, row.model_b] = row.mean_prediction_spearman
        matrix.loc[row.model_b, row.model_a] = row.mean_prediction_spearman

    figure = _figure(6.8, 5.7)
    axis = figure.subplots()
    cmap = LinearSegmentedColormap.from_list("prediction_rank", ["#A9472C", "#F5F8FB", "#225A92"])
    image = axis.imshow(matrix, cmap=cmap, vmin=-1.0, vmax=1.0)
    names = [MODEL_NAMES[model] for model in MODELS]
    axis.set_xticks(range(len(MODELS)), names)
    axis.set_yticks(range(len(MODELS)), names)
    axis.tick_params(length=0, pad=7)
    axis.set_title("Model prediction rank correlations", pad=17)
    for (row, column), value in np.ndenumerate(matrix.to_numpy()):
        axis.text(column, row, f"{value:.3f}" if np.isfinite(value) else "N/A",
                  color="white" if abs(value) > 0.63 else "#172D42",
                  ha="center", va="center", fontsize=13, fontweight="semibold")
    figure.colorbar(image, ax=axis, label="Mean monthly Spearman correlation",
                    ticks=(-1, -0.5, 0, 0.5, 1), shrink=0.82, pad=0.09)
    return figure, matrix


def make_validation_plots(result_dir: str | Path) -> tuple[Path, ...]:
    """Save six English-language figures as 320 dpi PNGs and vector PDFs."""
    result_dir = Path(result_dir)
    tune_dir = result_dir / "tune" if (result_dir / "tune").is_dir() else result_dir
    diagnostics_dir = result_dir / "diagnostics" if (result_dir / "diagnostics").is_dir() else result_dir
    monthly = pd.read_csv(diagnostics_dir / "validation_selected_monthly.csv", parse_dates=["signal_date"])
    candidates = pd.read_csv(tune_dir / "validation_scores.csv")
    coefficients = pd.read_csv(tune_dir / "ridge_coefficients.csv")
    importance = pd.read_csv(tune_dir / "tree_feature_importance.csv")
    pairs = pd.read_csv(diagnostics_dir / "prediction_pair_summary.csv")
    out = result_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    paths = []
    with mpl.rc_context(STYLE):
        tree_figure, normalized_importance = _tree_importance(importance)
        correlation_figure, correlation_matrix = _correlations(pairs)
        figures = (
            ("01_monthly_rank_ic", _date_lines(monthly, "rank_ic", "Monthly Rank IC",
                                               "Spearman Rank IC")),
            ("02_cumulative_rank_ic", _date_lines(monthly, "cumulative_rank_ic",
                                                  "Cumulative Rank IC", "Sum of monthly Rank IC",
                                                  cumulative=True)),
            ("03_hyperparameter_sensitivity", _sensitivity(candidates)),
            ("04_ridge_coefficients", _ridge(coefficients)),
            ("05_tree_feature_importance", tree_figure),
            ("06_prediction_rank_correlation", correlation_figure),
        )
        for name, figure in figures:
            for suffix in ("png", "pdf"):
                path = out / f"{name}.{suffix}"
                figure.savefig(path, dpi=320)
                paths.append(path)
            figure.clear()

    # The other figures can be rebuilt directly from the input tables above.
    normalized_importance.to_csv(out / "tree_importance_chart_data.csv", index=False)
    correlation_matrix.rename_axis("model_id").to_csv(out / "prediction_rank_correlation_matrix.csv")
    return tuple(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    make_validation_plots(args.result_dir)

