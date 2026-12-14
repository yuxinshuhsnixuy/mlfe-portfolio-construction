"""Plot aggregate factor diagnostics without reading security-level data."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .features import FEATURES
from .validation_plots import STYLE, _figure, _grid


WINDOWS = ("train", "validation")
WINDOW_LABELS = ("Training", "Validation")
WINDOW_COLORS = ("#225A92", "#A9472C")
LABELS = {
    "mom_3m": "3m momentum",
    "mom_6m": "6m momentum",
    "mom_12_1": "12–1m momentum",
    "ma20_60": "MA 20/60",
    "ma50_200": "MA 50/200",
    "vol_21d": "21d volatility",
    "vol_63d": "63d volatility",
    "vol_252d": "252d volatility",
    "avg_dollar_volume_21d": "Log dollar volume",
    "relative_volume": "Relative volume",
    "beta_252d": "Market beta",
    "idio_vol_252d": "Idiosyncratic vol.",
    "sector_relative_6m": "Sector-relative mom.",
}
ROLLING_SIGNALS = (
    ("mom_6m", "#225A92"),
    ("vol_63d", "#A9472C"),
    ("avg_dollar_volume_21d", "#008272"),
    ("beta_252d", "#7E5699"),
)


def _paired_signals(summary, *, spread=False):
    figure = _figure(8.5, 5.5)
    axis = figure.subplots()
    positions = np.arange(len(FEATURES))
    for window, label, color, offset in zip(
        WINDOWS, WINDOW_LABELS, WINDOW_COLORS, (-0.12, 0.12), strict=True
    ):
        rows = summary.loc[summary.window.eq(window)].set_index("signal").reindex(FEATURES)
        if spread:
            axis.scatter(rows.mean_decile_spread * 10_000, positions + offset,
                         label=label, color=color, s=27, zorder=3)
        else:
            axis.errorbar(rows.mean_rank_ic, positions + offset,
                          xerr=1.96 * rows.rank_ic_hac_se, fmt="o", markersize=4.2,
                          color=color, linewidth=1.0, capsize=2.2, label=label, zorder=3)

    if spread:
        figure.suptitle("Single-factor decile spreads", x=0.04, ha="left")
        axis.set_title("Model-ready scores, equal-weighted gross monthly returns", loc="left", fontsize=10)
        axis.set_xlabel("Mean monthly D10 − D1 (bps)")
    else:
        figure.suptitle("Single-factor predictive signal", x=0.04, ha="left")
        axis.set_title("Model-ready scores with pointwise 95% HAC intervals", loc="left", fontsize=10)
        axis.set_xlabel("Mean monthly Rank IC")
    axis.axvline(0, color="#8B9CAA", linewidth=0.9)
    axis.set_yticks(positions, [LABELS[feature] for feature in FEATURES])
    axis.set_ylim(len(FEATURES) - 0.5, -1.3)
    axis.xaxis.set_major_locator(MaxNLocator(7))
    axis.margins(x=0.08)
    axis.legend(loc="upper right", ncol=2, fontsize=9)
    _grid(axis, "x")
    return figure


def _training_heatmap(correlations):
    training = correlations.loc[correlations.window.eq("train")]
    matrix = pd.DataFrame(np.nan, index=FEATURES, columns=FEATURES)
    for factor in FEATURES:
        matrix.loc[factor, factor] = 1.0
    for feature_a, feature_b, coefficient in training[
        ["feature_a", "feature_b", "mean_spearman"]
    ].itertuples(index=False, name=None):
        matrix.loc[feature_a, feature_b] = coefficient
        matrix.loc[feature_b, feature_a] = coefficient

    lower_triangle = matrix.to_numpy(copy=True)
    lower_triangle[np.triu_indices_from(lower_triangle, k=1)] = np.nan
    figure = _figure(9.2, 7.4)
    axis = figure.subplots()
    cmap = LinearSegmentedColormap.from_list("factor_rank", ["#A9472C", "#F5F8FB", "#225A92"])
    image = axis.imshow(lower_triangle, cmap=cmap, vmin=-1.0, vmax=1.0)
    labels = [LABELS[feature] for feature in FEATURES]
    axis.set_xticks(range(len(labels)), labels, rotation=52, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(length=0, pad=6, labelsize=9)
    for side in axis.spines.values():
        side.set_visible(False)
    axis.set_title("Factor overlap in training", loc="left", pad=14)
    for (row, column), value in np.ndenumerate(lower_triangle):
        if np.isfinite(value):
            foreground = "white" if abs(value) > 0.62 else "#172D42"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                      fontsize=7.1, color=foreground)
    colorbar = figure.colorbar(image, ax=axis, shrink=0.77, pad=0.03)
    colorbar.set_label("Mean monthly Spearman correlation")
    colorbar.outline.set_visible(False)
    return figure


def _rolling_ic(monthly):
    figure = _figure(10.2, 4.7)
    axis = figure.subplots()
    for signal, color in ROLLING_SIGNALS:
        rows = monthly.loc[monthly.signal.eq(signal)].sort_values("signal_date")
        for window, line_label in zip(WINDOWS, (LABELS[signal], None), strict=True):
            pane = rows.loc[rows.window.eq(window)].set_index("signal_date")["rank_ic"]
            pane.index = pane.index.to_period("M")
            months = pd.period_range(pane.index.min(), pane.index.max(), freq="M")
            rolling = pane.reindex(months).rolling(12, min_periods=12).mean()
            axis.plot(months.to_timestamp(how="end").normalize(), rolling,
                      color=color, label=line_label, linewidth=1.55)

    train_dates = monthly.loc[monthly.window.eq("train"), "signal_date"]
    validation_dates = monthly.loc[monthly.window.eq("validation"), "signal_date"]
    training_end = train_dates.max().to_period("M").end_time.normalize()
    validation_start = validation_dates.min().to_period("M").start_time
    axis.axvspan(training_end, validation_start, color="#E5EBF0", zorder=0)
    axis.axhline(0, color="#8B9CAA", linewidth=0.9)
    axis.set(title="Rolling single-factor Rank IC", ylabel="Trailing 12-month mean Rank IC",
             xlabel="Signal month · Rolling windows restart in validation")
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.yaxis.set_major_locator(MaxNLocator(6))
    axis.set_xlim(train_dates.min(), validation_dates.max() + pd.Timedelta(days=20))
    axis.margins(y=0.20)
    axis.legend(loc="upper center", ncol=4, fontsize=9)
    _grid(axis)
    return figure


def plot_factor_diagnostics(output_dir):
    """Write print and screen versions of the factor diagnostic charts."""
    output = Path(output_dir)
    summary = pd.read_csv(output / "factor_signal_summary.csv")
    correlations = pd.read_csv(output / "factor_correlations.csv")
    monthly = pd.read_csv(output / "factor_signal_monthly.csv", parse_dates=["signal_date"])
    summary = summary.loc[summary.representation.eq("model_ready")]
    monthly = monthly.loc[monthly.representation.eq("model_ready")]

    with mpl.rc_context(STYLE):
        figures = {
            "01_factor_rank_ic": _paired_signals(summary),
            "02_training_factor_overlap": _training_heatmap(correlations),
            "03_rolling_factor_rank_ic": _rolling_ic(monthly),
            "04_factor_decile_spreads": _paired_signals(summary, spread=True),
        }
        for name, figure in figures.items():
            figure.savefig(output / f"{name}.png", dpi=240)
            figure.savefig(output / f"{name}.pdf")
