"""Publication figures for the comprehensive development-only factor study."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from .factor_engineering_plots import LABELS
from .validation_plots import STYLE, _figure, _grid


WINDOWS = (("train", "Initial training", "#225A92"), ("validation", "Validation", "#A9472C"))
COLORS = ("#225A92", "#008272", "#A9472C", "#6D639E", "#65798A")
FUNDAMENTALS = {"bm": "Book-to-market", "ep": "Earnings-to-price", "roe": "Return on equity",
                "gross_profitability": "Gross profitability", "revenue_growth": "Revenue growth"}
SUBSETS = {"full": "Full cross-section", "own_top_tenth": "Own top tenth", "common_top_tenth": "Common top tenth",
           "own_top_50": "Own Top 50", "common_top_50": "Common Top 50"}


def _name(feature):
    base = str(feature).removeprefix("eng_raw_").removeprefix("eng_").removeprefix("raw_")
    base = base.removesuffix("_z").removesuffix("_primary")
    return FUNDAMENTALS.get(base, LABELS.get(base, base.replace("_", " ").capitalize()))


def _short(feature):
    labels = {"Book-to-market": "B/M", "Earnings-to-price": "E/P", "Return on equity": "ROE",
              "Gross profitability": "Gross profit.", "Sector-relative momentum": "Sector-rel. mom.",
              "Residual industry-relative 6–1 momentum": "Residual sector mom.",
              "Average dollar volume (log)": "Log dollar volume", "Market capitalization (log)": "Log size"}
    label = _name(feature)
    return labels.get(label, label.replace("month momentum", "mo. mom.").replace("day volatility", "d vol."))


def _read(root, *relative_paths):
    for relative in relative_paths:
        path = root / relative
        if path.is_file():
            return pd.read_csv(path)
    names = ", ".join(relative_paths)
    raise FileNotFoundError(f"Could not locate a results table among {names}.")


def _save(figure, destination, name):
    figure.savefig(destination / f"{name}.png", dpi=300)
    figure.savefig(destination / f"{name}.pdf")


def _best_matched_pool(table, feature_column="feature"):
    counts = table.dropna(subset=[feature_column]).groupby(["pool", "window"])[feature_column].nunique().unstack()
    eligible = counts.dropna(subset=["train", "validation"])
    if eligible.empty:
        raise ValueError("A comparable initial-training and validation pool is required for these figures.")
    return eligible.min(axis=1).idxmax()


def _window_pairs(table, value):
    pairs = table.pivot(index="feature", columns="window", values=value)
    return pairs.reindex(columns=[window for window, *_ in WINDOWS]).dropna()


def _errorbar_panel(axis, part, features, estimate, low=None, high=None):
    y = np.arange(len(features))
    for offset, (window, title, color) in zip((-0.13, 0.13), WINDOWS, strict=True):
        rows = part.loc[part.window.eq(window)].set_index("feature").reindex(features)
        values = rows[estimate].to_numpy()
        uncertainty = [(values - rows[low]).clip(lower=0), (rows[high] - values).clip(lower=0)] if low else None
        axis.errorbar(values, y + offset, xerr=uncertainty, label=title, color=color, fmt="o", markersize=4.5,
                      linewidth=1.1, capsize=2.8)
    axis.set_yticks(y, [_name(feature) for feature in features])
    axis.set_ylim(len(features) - 0.5, -0.7)
    axis.axvline(0, color="#8B9CAA", lw=0.8)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    _grid(axis, "x")


def _ic_figure(ic, pool):
    features = list(dict.fromkeys(ic.feature))
    ncols = 2 if len(features) > 12 else 1
    groups = np.array_split(features, ncols)
    figure = _figure(14 if ncols == 2 else 8.5, max(5.0, 0.28 * max(map(len, groups)) + 2))
    figure.suptitle(f"Single-factor Rank IC and pointwise 95% HAC intervals\n{pool}")
    axes = np.atleast_1d(figure.subplots(1, ncols, sharex=True))
    for axis, names in zip(axes, groups, strict=True):
        _errorbar_panel(axis, ic, names, "mean_ic", "ci_95_lower", "ci_95_upper")
        axis.set_xlabel("Mean monthly Rank IC")
    handles, periods = axes[-1].get_legend_handles_labels()
    figure.legend(handles, periods, loc="outside lower center", ncol=2, fontsize=9)
    return figure


def _stability_figure(ic, pool):
    pairs = _window_pairs(ic, "mean_ic")
    figure = _figure(8.0, 5.7)
    figure.suptitle(f"Single-factor Rank IC stability · {pool}")
    axis = figure.subplots()
    low, high = pairs.min().min(), pairs.max().max()
    margin = max(0.006, 0.14 * (high - low))
    extent = [min(low, 0) - margin, max(high, 0) + margin]
    axis.plot(extent, extent, color="#8B9CAA", linestyle="--", linewidth=0.9, label="Equal mean IC")
    axis.axhline(0, color="#BCC8D1", linewidth=0.65)
    axis.axvline(0, color="#BCC8D1", linewidth=0.65)
    new = pairs.index.map(lambda feature: _name(feature) in FUNDAMENTALS.values())
    for subset, name, color in ((pairs.loc[~new], "Market features", COLORS[0]),
                                (pairs.loc[new], "Fundamental features", COLORS[1])):
        if len(subset):
            axis.scatter(subset.train, subset.validation, s=38, color=color, alpha=0.86, label=name)
    unusual = (pairs.validation - pairs.train).abs().nlargest(min(4, len(pairs))).index
    for index, feature in enumerate(unusual):
        row = pairs.loc[feature]
        axis.annotate(_short(feature), (row.train, row.validation), xytext=(7, 7 if index % 2 == 0 else -12),
                      textcoords="offset points", fontsize=8, clip_on=True)
    axis.set(xlim=extent, ylim=extent, xlabel="Initial training mean Rank IC", ylabel="Validation mean Rank IC")
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    _grid(axis)
    return figure


def _clustered_heatmap(pairs, clusters, pool, label):
    figure = _figure(9.3, 8.2)
    figure.suptitle(f"Clustered factor overlap · Initial training\n{pool} | {label}")
    axis = figure.subplots()
    names = clusters.sort_values("display_order").feature.tolist()
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b, rho in pairs[["feature_a", "feature_b", "mean_spearman"]].itertuples(index=False, name=None):
        matrix.loc[a, b] = matrix.loc[b, a] = rho
    values = matrix.to_numpy(copy=True)
    values[np.triu_indices_from(values, k=1)] = np.nan
    cmap = LinearSegmentedColormap.from_list("comprehensive_corr", (COLORS[2], "#F5F8FB", COLORS[0]))
    shown = axis.imshow(values, cmap=cmap, vmin=-1, vmax=1)
    pretty = [_short(item) for item in names]
    axis.set_xticks(np.arange(len(names)), pretty, rotation=50, ha="right", rotation_mode="anchor")
    axis.set_yticks(np.arange(len(names)), pretty)
    axis.tick_params(length=0, pad=4, labelsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value):
            axis.text(column, row, f"{0 if abs(value) < 0.005 else value:.2f}", ha="center", va="center",
                      fontsize=min(8, 110 / len(names)), color="white" if abs(value) > 0.62 else "#172D42")
    bar = figure.colorbar(shown, ax=axis, shrink=0.73, pad=0.02)
    bar.set_label("Mean monthly Spearman correlation")
    bar.outline.set_visible(False)
    return figure


def _cluster_tree(merges, clusters, pool, label):
    figure = _figure(11.5, 5.4)
    figure.suptitle(f"Average-linkage factor clusters · Initial training\n{pool} | {label}")
    axis = figure.subplots()
    matrix = merges.sort_values("merge_id")[["left_id", "right_id", "average_linkage_distance", "merged_size"]]
    leaves = clusters.dropna(subset=["leaf_id"]).sort_values("leaf_id")
    names = [_short(item) for item in leaves.feature]
    threshold = clusters.distance_threshold.iloc[0]
    dendrogram(matrix.to_numpy(), labels=names, ax=axis, color_threshold=threshold,
               above_threshold_color="#536E85", leaf_rotation=45, leaf_font_size=8.5)
    axis.axhline(threshold, linestyle="--", color="#8B9CAA", lw=1.0, label=f"Cluster cut at {threshold:.2f}")
    axis.set_ylabel("Average-linkage distance  ·  1 − |mean monthly Spearman|")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=9)
    _grid(axis)
    return figure


def _vif_figure(vif):
    figure = _figure(12.0, 9.0)
    figure.suptitle("Largest variance inflation factors by source-matched full set")
    axes = figure.subplots(2, 2, sharex=True).ravel()
    finite = vif.vif[np.isfinite(vif.vif)]
    upper = max(4, finite.max() * 1.32) if len(finite) else 4
    for axis, pool in zip(axes, ("A", "B", "C", "D"), strict=True):
        rows = vif.loc[vif.pool.eq(pool)]
        names = rows.groupby("feature").vif.max().nlargest(8).sort_values().index
        y = np.arange(len(names))
        for position, (window, title, color) in zip((-0.13, 0.13), WINDOWS, strict=True):
            values = rows.loc[rows.window.eq(window)].set_index("feature").vif.reindex(names)
            finite_values = values.replace(np.inf, 0.8 * upper)
            axis.scatter(finite_values, y + position, color=color, s=34, alpha=0.92, label=title, zorder=3)
            for j in np.flatnonzero(np.isposinf(values.to_numpy())):
                axis.annotate("∞", (finite_values.iloc[j], y[j] + position), xytext=(5, -2),
                              textcoords="offset points", fontsize=9, color=color)
        axis.set(xscale="log", xlim=(0.93, upper), xlabel="VIF (log scale)", title=_pool_name(pool))
        axis.set_yticks(y, [_short(item) for item in names])
        _grid(axis, "x")
    axes[-1].legend(loc="lower right", fontsize=9)
    return figure


def _dimension_figure(geometry, spectrum):
    figure = _figure(12.0, 4.9)
    figure.suptitle("Effective dimension and initial-training PCA · Snapshot-matched arms")
    left, right = figure.subplots(1, 2)
    names = ["C", "D"]
    y = np.arange(len(names))
    for displacement, (window, label, color) in zip((-0.15, 0.15), WINDOWS, strict=True):
        rows = geometry.loc[geometry.window.eq(window)].set_index("pool").reindex(names)
        left.barh(y + displacement, rows.effective_rank_fraction, height=0.26, color=color, label=label)
    left.set_yticks(y, [_pool_name(name, compact=True) for name in names])
    left.set(xlabel="Effective rank divided by feature count", xlim=(0, 1.02))
    left.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    left.invert_yaxis()
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower left", ncol=2, fontsize=8.5)
    _grid(left, "x")
    for index, label in enumerate(names):
        rows = spectrum.loc[spectrum.pool.eq(label)].sort_values("component")
        right.plot(rows.component, rows.cumulative_variance_share, label=_pool_name(label, compact=True),
                   marker="o", markersize=3,
                   lw=1.35, color=COLORS[index % len(COLORS)])
    for fraction in (0.80, 0.90, 0.95):
        right.axhline(fraction, color="#BAC6CE", ls=":", lw=0.85)
    right.set(xlabel="Number of fitted components", ylabel="Cumulative training variance", ylim=(0, 1.04))
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    right.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    right.legend(loc="lower right", fontsize=8.2)
    _grid(right)
    return figure


def _pool_name(pool, compact=False):
    descriptions = {"A": "Ordinary | Raw", "B": "Ordinary | Engineered", "C": "Snapshot | Raw",
                    "D": "Snapshot | Engineered"}
    label = descriptions.get(pool, str(pool))
    return f"{pool}  {label.split(' | ')[-1]}" if compact else f"Pool {pool} · {label}"


def _partial_figure(table, pool):
    work = table.loc[table.pool.eq(pool) & table.control_spec.eq("market_base")]
    figure = _figure(12.2, 4.7)
    figure.suptitle(f"Unadjusted and market-base-adjusted fundamental Rank IC\n{_pool_name(pool)}")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    names = work.feature.drop_duplicates().tolist()
    y = np.arange(len(names))
    for axis, (window, label, _) in zip(axes, WINDOWS, strict=True):
        rows = work.loc[work.window.eq(window)].set_index("feature").reindex(names)
        axis.axvline(0, lw=0.8, color="#8B9CAA")
        axis.hlines(y, rows.unadjusted_mean_ic, rows.mean_ic, color="#AABAC7", lw=1.2)
        axis.scatter(rows.unadjusted_mean_ic, y, color=COLORS[0], s=37, label="Unadjusted Rank IC", zorder=3)
        axis.scatter(rows.mean_ic, y, color=COLORS[1], s=37, label="Partial Rank IC", zorder=3)
        axis.set(title=label, xlabel="Mean monthly Rank IC")
        axis.set_yticks(y, [_name(item) for item in names])
        axis.xaxis.set_major_locator(MaxNLocator(5))
        _grid(axis, "x")
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8.8)
    return figure


def _fundamental_increments(table):
    # Retain only the nested additions. Standalone fundamentals use neither the
    # same base specification nor the meaning of an adjusted-R² increment.
    parts = table.loc[table.spec.str.contains("+", regex=False)].assign(
        item=lambda rows: rows.pool + " · " + np.where(rows.spec.str.endswith("snapshot_5"),
                                                      "Add 5 Snapshot", "Add B/M and E/P"),
    )
    labels = parts.sort_values(["pool", "spec"]).item.drop_duplicates().tolist()
    figure = _figure(12.0, 5.7)
    figure.suptitle("Fundamental increments in monthly cross-sectional adjusted R²")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    y = np.arange(len(labels))
    for axis, (response, title) in zip(axes, (("forward_return", "Forward return"), ("target_rank", "Return rank")),
                                      strict=True):
        for offset, (window, label, color) in zip((-0.15, 0.15), WINDOWS, strict=True):
            rows = parts.loc[parts.response.eq(response) & parts.window.eq(window)].set_index("item").reindex(labels)
            axis.barh(y + offset, rows.mean_adjusted_r2_delta, height=0.26, color=color, label=label)
        axis.axvline(0, color="#8B9CAA", lw=0.75)
        axis.set_yticks(y, labels)
        axis.set(title=title, xlabel="Adjusted R² change vs. matched base (percentage points)")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.1f}"))
        axis.xaxis.set_major_locator(MaxNLocator(5))
        _grid(axis, "x")
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8.5)
    return figure


def _turnover_strength(ic, turnover, pool):
    matched = ic.merge(turnover, on=["pool", "window", "feature"], validate="1:1")
    matched = matched.assign(abs_ic=matched.mean_ic.abs())
    figure = _figure(11.2, 5.3)
    figure.suptitle(f"Single-factor predictive strength and Top 50 target turnover\n{pool}")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, (window, label, color) in zip(axes, WINDOWS, strict=True):
        rows = matched.loc[matched.window.eq(window)].dropna(subset=["mean_top_n_turnover", "abs_ic"])
        axis.scatter(rows.mean_top_n_turnover, rows.abs_ic, color=color, s=39, alpha=0.85)
        selected = set(rows.abs_ic.nlargest(2).index) | set(rows.mean_top_n_turnover.nlargest(2).index)
        for index, (_, chosen) in enumerate(rows.loc[sorted(selected)].iterrows()):
            right = chosen.mean_top_n_turnover <= 0.77
            axis.annotate(_short(chosen.feature), (chosen.mean_top_n_turnover, chosen.abs_ic),
                          xytext=(5 if right else -5, 7 if index % 2 else -11), textcoords="offset points",
                          ha="left" if right else "right", fontsize=7.5, clip_on=True)
        axis.set(title=label, xlabel="Mean target-list replacement rate", xlim=(-0.015, 1.02))
        axis.margins(y=0.15)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        _grid(axis)
    axes[0].set_ylabel("Absolute mean monthly Rank IC")
    return figure


def _v6_comparison(summary, monthly):
    work = summary.loc[summary.subset.isin(SUBSETS)].copy()
    figure = _figure(13.4, 5.2)
    figure.suptitle("Archived ordinary-valuation models V6 and EV6 · Validation only")
    left, right = figure.subplots(1, 2)
    names = [name for name in SUBSETS if name in set(work.subset)]
    rows = work.set_index("subset").reindex(names)
    y = np.arange(len(names))
    for offset, field, color, title in ((-0.145, "mean_v6_rank_ic", COLORS[0], "V6 Raw + Valuation"),
                                       (0.145, "mean_ev6_rank_ic", COLORS[1], "EV6 Engineered + Valuation")):
        left.barh(y + offset, rows[field], height=0.26, color=color, label=title)
    left.axvline(0, lw=0.8, color="#8B9CAA")
    left.set_yticks(y, [SUBSETS[name] for name in names])
    left.invert_yaxis()
    left.set(title="Rank IC on archived ranking subsets", xlabel="Mean monthly Rank IC")
    left.xaxis.set_major_locator(MaxNLocator(5))
    left.legend(fontsize=8.3)
    _grid(left, "x")
    signal_dates = pd.to_datetime(monthly.signal_date)
    diffs = 10000 * monthly.ev6_minus_v6_net_return_5bps
    right.bar(signal_dates, diffs, width=22, color=np.where(diffs.ge(0), COLORS[1], COLORS[2]), alpha=0.9)
    right.axhline(0, lw=0.8, color="#8B9CAA")
    year_ticks = signal_dates.groupby(signal_dates.dt.year, sort=True).min()
    right.set_xticks(year_ticks, year_ticks.dt.strftime("%Y-%m"))
    right.set(title="Paired net return differences at 5 bps", xlabel="Signal date", ylabel="EV6 − V6 monthly return (bps)")
    right.tick_params(axis="x", labelrotation=30)
    _grid(right)
    return figure


def make_figures(output_dir):
    """Render ten 300-DPI figures and companion PDFs from aggregate CSVs only."""
    root = Path(output_dir)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    ic = _read(root, "single_factor/ic_summary.csv")
    ic = ic.loc[ic.measure.eq("rank_ic")]
    if "representation" in ic and ic.representation.eq("model_ready").any():
        ic = ic.loc[ic.representation.eq("model_ready")]
    selected_pool = "D" if ic.pool.eq("D").any() else _best_matched_pool(ic)
    ic = ic.loc[ic.pool.eq(selected_pool)]
    turnover = _read(root, "single_factor/turnover.csv")
    if "representation" in turnover and turnover.representation.eq("model_ready").any():
        turnover = turnover.loc[turnover.representation.eq("model_ready")]
    geometry = _read(root, "redundancy/geometry.csv")
    full_geometry = geometry.loc[geometry.feature_set.eq("Full") & geometry.pool.isin(["C", "D"])]
    clusters = _read(root, "redundancy/clusters.csv")
    clusters = clusters.loc[clusters.pool.eq(selected_pool) & clusters.window.eq("train") & clusters.feature_set.eq("Full")]
    merges = _read(root, "redundancy/cluster_merges.csv")
    merges = merges.loc[merges.pool.eq(selected_pool) & merges.window.eq("train") & merges.feature_set.eq("Full")]
    pairs = _read(root, "redundancy/pairwise_summary.csv")
    pairs = pairs.loc[pairs.pool.eq(selected_pool) & pairs.window.eq("train") & pairs.feature_set.eq("Full")]
    vif = _read(root, "redundancy/vif.csv")
    vif = vif.loc[vif.feature_set.eq("Full")]
    spectrum = _read(root, "redundancy/pca_spectrum.csv")
    spectrum = spectrum.loc[spectrum.feature_set.eq("Full") & spectrum.pool.isin(["C", "D"])]
    partial = _read(root, "incremental_information/partial_ic_summary.csv", "incremental_information/partial_summary.csv")
    fmb = _read(root, "incremental_information/fmb_fit_comparison.csv")
    archives = _read(root, "model_interpretation/v6_ev6_summary.csv")
    monthly = _read(root, "model_interpretation/v6_ev6_portfolio_monthly.csv")
    title = _pool_name(selected_pool)
    with mpl.rc_context(STYLE):
        figures = {
            "01_factor_ic_comparison": _ic_figure(ic, title),
            "02_train_validation_ic_stability": _stability_figure(ic, title),
            "03_clustered_correlation_heatmap": _clustered_heatmap(pairs, clusters, title, "Full set"),
            "04_factor_dendrogram": _cluster_tree(merges, clusters, title, "Full set"),
            "05_vif_comparison": _vif_figure(vif),
            "06_effective_dimension_pca": _dimension_figure(full_geometry, spectrum),
            "07_raw_vs_partial_rank_ic": _partial_figure(partial, selected_pool),
            "08_fundamental_increments": _fundamental_increments(fmb),
            "09_predictive_strength_turnover": _turnover_strength(ic, turnover, title),
            "10_v6_ev6_comparison": _v6_comparison(archives, monthly),
        }
        for name, figure in figures.items():
            _save(figure, output, name)
