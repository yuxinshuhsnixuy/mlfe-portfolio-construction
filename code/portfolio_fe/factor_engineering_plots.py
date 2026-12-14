"""Render comparison figures from aggregated, matched-window factor diagnostics."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .validation_plots import FEATURE_LABELS, STYLE, _figure, _grid


SETS = ("Raw", "Engineered")
WINDOWS = ("train", "validation")
WINDOW_LABELS = {"train": "Initial training", "validation": "Validation"}
GROUP_COLORS = {"Raw": "#225A92", "Engineered": "#008272"}
WINDOW_COLORS = {"train": "#225A92", "validation": "#A9472C"}
LABELS = {
    **FEATURE_LABELS,
    "rev_21d": "One-month reversal",
    "mom_3_1": "3–1 month momentum",
    "mom_6_1": "6–1 month momentum",
    "risk_adj_mom_6_1": "Risk-scaled 6–1 momentum",
    "residual_mom_6_1": "Market-residual 6–1 momentum",
    "log_market_cap": "Market capitalization (log)",
    "amihud_21d": "21-day Amihud illiquidity",
    "share_turnover_21d": "21-day share turnover",
    "abnormal_turnover": "Abnormal share turnover",
    "downside_vol_63d": "63-day downside volatility",
    "high52w_distance": "Distance to 52-week high",
    "vol_stress_21_252": "Short vs. long vol. (log ratio)",
    "sector_mom_6_1": "Industry-relative 6–1 momentum",
    "sector_mom_6_1_resid": "Residual industry-relative 6–1 momentum",
    "ma50_200_resid": "Momentum-adjusted 50/200 MA",
    "dollar_volume_size_resid": "Size-adjusted dollar volume",
}
SHORT_LABELS = {
    "mom_3m": "3m mom.", "mom_6m": "6m mom.", "mom_12_1": "12–1m mom.",
    "ma20_60": "MA 20/60", "ma50_200": "MA 50/200",
    "vol_21d": "21d vol.", "vol_63d": "63d vol.", "vol_252d": "252d vol.",
    "avg_dollar_volume_21d": "Log dollar volume", "relative_volume": "Relative volume",
    "beta_252d": "Beta", "idio_vol_252d": "Idiosyncratic vol.",
    "sector_relative_6m": "Sector-relative mom.", "rev_21d": "1m reversal",
    "mom_3_1": "3–1m mom.", "mom_6_1": "6–1m mom.", "risk_adj_mom_6_1": "Risk-scaled mom.",
    "residual_mom_6_1": "Market-residual mom.", "log_market_cap": "Log size",
    "amihud_21d": "Amihud illiquidity", "share_turnover_21d": "Share turnover",
    "abnormal_turnover": "Abnormal turnover", "downside_vol_63d": "Downside vol.",
    "high52w_distance": "52-week high distance", "vol_stress_21_252": "Vol. stress",
    "sector_mom_6_1": "Sector-relative 6–1m", "sector_mom_6_1_resid": "Residual sector mom.",
    "ma50_200_resid": "Residual MA 50/200", "dollar_volume_size_resid": "Size-adjusted dollar vol.",
}
SET_ALIASES = {"raw": "Raw", "raw_matched": "Raw", "raw_restandardized": "Raw", "engineered": "Engineered"}


def _pretty(name):
    name = name.removeprefix("eng_")
    return LABELS.get(name, name.replace("_", " ").capitalize())


def _short(name):
    return SHORT_LABELS.get(name.removeprefix("eng_"), _pretty(name))


def _read_matched(directory, name, columns):
    table = pd.read_csv(directory / name)
    if "feature_set" not in table and "set" in table:
        table = table.rename(columns={"set": "feature_set"})
    missing = sorted(set(columns).union({"feature_set", "window"}) - set(table.columns))
    if missing:
        raise ValueError(f"{name} lacks plot columns: {', '.join(missing)}")
    labels = table.feature_set.astype(str).str.lower().str.strip().str.replace(r"[ -]+", "_", regex=True)
    table = table.assign(feature_set=labels.map(SET_ALIASES))
    table = table.loc[table.feature_set.isin(SETS) & table.window.isin(WINDOWS)].copy()
    groups = set(table[["feature_set", "window"]].itertuples(index=False, name=None))
    if groups != {(group, window) for group in SETS for window in WINDOWS}:
        raise ValueError(f"{name} must contain both matched feature sets in both research windows.")
    return table


def _geometry_plot(table):
    if "pool_rows" in table and not table.groupby("window").pool_rows.nunique().eq(1).all():
        raise ValueError("The geometry chart requires equal comparison sample sizes within each window.")
    figure = _figure(10.0, 7.0)
    figure.suptitle("Redundancy and effective dimension on matched stock-months")
    metrics = (
        ("mean_abs_spearman", "Mean absolute factor correlation", "Mean |Spearman correlation|"),
        ("max_abs_spearman", "Highest absolute factor correlation", "Maximum |Spearman correlation|"),
        ("max_vif", "Largest variance inflation factor", "VIF (log scale)"),
        ("effective_rank_fraction", "Effective dimension per feature", "Effective rank / feature count"),
    )
    axes = figure.subplots(2, 2).ravel()
    positions = np.arange(len(WINDOWS))
    for axis, (field, title, ylabel) in zip(axes, metrics, strict=True):
        source = table.pivot(index="window", columns="feature_set", values=field).loc[list(WINDOWS), list(SETS)]
        is_vif = field == "max_vif"
        observed = source.to_numpy(dtype=float)
        finite = observed[np.isfinite(observed)]
        upper = max(2, 1.3 * finite.max()) if finite.size and is_vif else (2 if is_vif else 1.13)
        axis.set(title=title, ylabel=ylabel, ylim=(1 if is_vif else 0, upper))
        axis.set_xticks(positions, [WINDOW_LABELS[window] for window in WINDOWS])
        if is_vif:
            axis.set_yscale("log")
        if field == "effective_rank_fraction":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for position_offset, group in zip((-0.18, 0.18), SETS, strict=True):
            values = source[group].to_numpy(dtype=float)
            visible = np.where(np.isposinf(values), 0.78 * upper, values)
            floor = 1 if is_vif else 0
            bars = axis.bar(positions + position_offset, visible - floor, bottom=floor, width=0.29,
                            color=GROUP_COLORS[group], label=group, alpha=0.9)
            labels = ["∞" if np.isposinf(value) else "" if pd.isna(value) else (
                f"{value:.1%}" if field == "effective_rank_fraction" else
                f"{value:.1f}" if is_vif else f"{value:.3f}") for value in values]
            axis.bar_label(bars, labels=labels, padding=3, fontsize=9)
        _grid(axis)
    axes[0].legend(loc="upper center", ncol=2)
    return figure


def _correlation_matrix(rows):
    features = list(dict.fromkeys([*rows.feature_a, *rows.feature_b]))
    values = np.full((len(features), len(features)), np.nan)
    np.fill_diagonal(values, 1.0)
    matrix = pd.DataFrame(values, index=features, columns=features)
    for left, right, value in rows[["feature_a", "feature_b", "mean_spearman"]].itertuples(index=False, name=None):
        matrix.loc[left, right] = matrix.loc[right, left] = value
    return matrix


def _overlap_plot(table):
    figure = _figure(13.6, 11.8)
    figure.suptitle("Mean monthly cross-sectional Spearman correlation")
    axes = figure.subplots(2, 2)
    cmap = LinearSegmentedColormap.from_list("engineered_factor_corr", ("#A9472C", "#F4F7F9", "#225A92"))
    for row, window in enumerate(WINDOWS):
        for column, group in enumerate(SETS):
            axis = axes[row, column]
            rows = table.loc[table.window.eq(window) & table.feature_set.eq(group)]
            matrix = _correlation_matrix(rows)
            values = matrix.to_numpy(copy=True)
            values[np.triu_indices_from(values, k=1)] = np.nan
            image = axis.imshow(values, vmin=-1, vmax=1, cmap=cmap)
            labels = [_short(feature) for feature in matrix.index]
            axis.set_title(f"{WINDOW_LABELS[window]} · {group}", loc="left")
            axis.set_xticks(np.arange(len(labels)), labels, rotation=47, ha="right", rotation_mode="anchor")
            axis.set_yticks(np.arange(len(labels)), labels)
            axis.tick_params(length=0, labelsize=8, pad=4)
            for spine in axis.spines.values():
                spine.set_visible(False)
            for (y, x), value in np.ndenumerate(values):
                if np.isfinite(value):
                    label = f"{(0.0 if abs(value) < 0.005 else value):.2f}"
                    axis.text(x, y, label, ha="center", va="center", fontsize=7.5,
                              color="white" if abs(value) >= 0.63 else "#172D42",
                              fontweight="semibold" if abs(value) >= 0.8 else "normal")
    bar = figure.colorbar(image, ax=axes, shrink=0.7, fraction=0.03, pad=0.025)
    bar.set_label("Mean Spearman correlation")
    bar.outline.set_visible(False)
    return figure


def _paired_estimates(table, *, turnover=False):
    estimate = "mean_top_n_turnover" if turnover else "mean_ic"
    figure = _figure(13.3 if turnover else 14.5, 6.7)
    figure.suptitle("Single-factor Top 50 turnover proxy" if turnover
                    else "Single-factor Rank IC with pointwise 95% HAC intervals")
    axes = figure.subplots(1, 2, sharex=True)
    for axis, group in zip(axes, SETS, strict=True):
        rows = table.loc[table.feature_set.eq(group)]
        order = rows.feature.drop_duplicates().tolist()
        positions = np.arange(len(order))
        axis.set_title(f"{group} features", loc="left")
        for offset, window in zip((-0.14, 0.14), WINDOWS, strict=True):
            ordered = rows.loc[rows.window.eq(window)].set_index("feature").reindex(order)
            values = ordered[estimate].to_numpy()
            color = WINDOW_COLORS[window]
            if turnover:
                axis.barh(positions + offset, values, height=0.25, color=color,
                          alpha=0.85, label=WINDOW_LABELS[window])
            else:
                lower = ordered["ci_95_lower"].to_numpy()
                upper = ordered["ci_95_upper"].to_numpy()
                axis.errorbar(values, positions + offset, xerr=[values - lower, upper - values],
                              fmt="o", markersize=4, ecolor=color, color=color, elinewidth=1.2,
                              capsize=2.5, label=WINDOW_LABELS[window])
        axis.set_yticks(positions, [_pretty(feature) for feature in order])
        axis.set_ylim(len(order) - 0.5, -0.7)
        _grid(axis, "x")
        if turnover:
            axis.set(xlabel="Mean target-list replacements", xlim=(0, 1))
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        else:
            axis.axvline(0, color="#8B9CAA", linewidth=0.85, zorder=0)
            axis.set_xlabel("Mean monthly Rank IC")
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(1.05, -0.14))
    return figure


def plot_factor_engineering(output_dir):
    """Save four 300 DPI figures without reading security rows or return inputs."""
    directory = Path(output_dir)
    table_dir = directory / "tables"
    figure_dir = directory / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    geometry = _read_matched(table_dir, "matched_geometry_comparison.csv",
                             {"mean_abs_spearman", "max_abs_spearman", "max_vif", "effective_rank_fraction"})
    ic = _read_matched(table_dir, "matched_ic_summary.csv", {"feature", "measure", "mean_ic"})
    ic = ic.loc[ic.measure.eq("rank_ic")].copy()
    if not {"ci_95_lower", "ci_95_upper"}.issubset(ic):
        ic["ci_95_lower"] = ic.mean_ic - 1.96 * ic.hac_se
        ic["ci_95_upper"] = ic.mean_ic + 1.96 * ic.hac_se
    correlations = _read_matched(table_dir, "matched_correlations.csv", {"feature_a", "feature_b", "mean_spearman"})
    turnover = _read_matched(table_dir, "matched_turnover.csv", {"feature", "mean_top_n_turnover"})
    with mpl.rc_context(STYLE):
        figures = {
            "engineering_01_matched_geometry": _geometry_plot(geometry),
            "engineering_02_matched_overlap": _overlap_plot(correlations),
            "engineering_03_matched_rank_ic": _paired_estimates(ic),
            "engineering_04_matched_turnover": _paired_estimates(turnover, turnover=True),
        }
        for name, figure in figures.items():
            figure.savefig(figure_dir / f"{name}.png", dpi=300)
            figure.savefig(figure_dir / f"{name}.pdf")
