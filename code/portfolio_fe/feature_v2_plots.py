"""Report figures for the validation-only Feature V2 experiments."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


GROUPS = ("A", "B", "C", "D")
LABELS = {
    "A": "Core V2",
    "B": "Core + Ordinary BM/EP",
    "C": "Core + Snapshot BM/EP",
    "D": "Core + Snapshot BM/GP",
}
COLORS = {"A": "#677D90", "B": "#335997", "C": "#018479", "D": "#B74852"}
MODELS = ("Ridge", "Random Forest", "LightGBM")
FEES = (0, 5, 10, 25)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelcolor": "#263B50",
    "axes.edgecolor": "#A2AFBF", "axes.spines.top": False, "axes.spines.right": False,
    "text.color": "#172C42", "xtick.color": "#3E5166", "ytick.color": "#3E5166",
    "axes.titleweight": "bold", "axes.titlecolor": "#172C42", "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF", "grid.color": "#DDE6ED", "svg.fonttype": "none",
    "pdf.fonttype": 42, "savefig.facecolor": "white",
}
VALIDATION_NOTE = "Exploratory validation fold, also used for model selection."
SOURCE_NOTE = "Ordinary amounts can be restated. Actual historical Snapshot availability remains unverified."
POOL_NOTE = "Each target group uses its own eligible stock pool. Matched comparisons are shown separately."


def _heading(fig, title, note):
    fig.text(0.07, 0.954, title, weight="bold", fontsize=20, ha="left", va="top")
    fig.text(0.07, 0.045, note, fontsize=9, color="#465C71", ha="left", va="bottom")


def _save(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.png", dpi=280)
    fig.savefig(folder / f"{stem}.pdf")
    plt.close(fig)


def _grid(ax):
    ax.grid(axis="y", linewidth=0.8)
    ax.set_axisbelow(True)


def _target_values(values, field):
    return values.set_index("model_id")[field].reindex([f"{group}{i}" for group in GROUPS for i in (1, 2, 3)])


def _grouped(ax, values, field, axis, *, percent=False, zero=False, annotate_scope=False):
    index = np.arange(len(MODELS))
    width = 0.18
    series = _target_values(values, field)
    for offset, group in enumerate(GROUPS):
        heights = series.loc[[f"{group}{i}" for i in (1, 2, 3)]].to_numpy(dtype=float)
        bars = ax.bar(index + (offset - 1.5) * width, heights, width, label=LABELS[group],
                      color=COLORS[group], zorder=3)
        if annotate_scope:
            available = values.set_index("model_id")
            for number, bar in enumerate(bars, 1):
                model_id = f"{group}{number}"
                if model_id in available.index and available.loc[model_id, "scope"] != "full_validation":
                    height = heights[number - 1]
                    if np.isfinite(height):
                        bar.set_hatch("//")
                        count = available.loc[model_id, "valid_months"]
                        ax.annotate(f"{int(count)}m", (bar.get_x() + width / 2, height),
                                    xytext=(0, 3 if height > 0 else -4), textcoords="offset points",
                                    ha="center", va="bottom" if height > 0 else "top", fontsize=8)
    ax.set_xticks(index, MODELS)
    ax.set_ylabel(axis)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if zero:
        ax.axhline(0, color="#768799", linewidth=0.8)
    _grid(ax)


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.067, 0.884),
               ncol=4, frameon=False, fontsize=9, columnspacing=1.6, handlelength=1.35)


def plot_ic(folder, levels):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11.2, 5.25))
        fig.subplots_adjust(left=0.1, right=0.965, bottom=0.21, top=0.76)
        _heading(fig, "Validation Rank IC across feature sets", POOL_NOTE + "\n" + VALIDATION_NOTE)
        _grouped(ax, levels.loc[levels.role.eq("target")], "mean_rank_ic", "Mean monthly Rank IC", zero=True)
        _legend(fig, ax)
        _save(fig, folder, "01_rank_ic_comparison")


def _primary_paths(performance, arms):
    targets = arms.index[arms.role.eq("target")]
    subset = performance.loc[performance.model_id.isin(targets) & performance.segment.eq(1)
                             & performance.scope.isin(("full_validation", "verified_prefix"))].copy()
    subset["available"] = subset.net_cagr.notna()
    subset["full"] = subset.scope.eq("full_validation")
    return (subset.sort_values(["available", "full"], ascending=False)
            .drop_duplicates(["model_id", "cost_bps"]).drop(columns=["available", "full"]))


def _performance_figure(folder, values, fields, title, stem):
    fig, axes = plt.subplots(1, len(fields), figsize=(11.2, 5.3), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.23, top=0.73, wspace=0.33)
    note = "Dashed hatching denotes a verified prefix, with month count shown. Blank bars are unavailable.\n" + POOL_NOTE
    _heading(fig, title, note)
    for ax, (field, label, percent) in zip(axes[0], fields, strict=True):
        _grouped(ax, values, field, label, percent=percent, annotate_scope=True)
    _legend(fig, axes[0, 0])
    _save(fig, folder, stem)


def _fees(folder, paths):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.21, top=0.76, wspace=0.19)
    _heading(fig, "Transaction cost sensitivity", POOL_NOTE + "\nOpen markers indicate a verified prefix.")
    for i, (ax, model) in enumerate(zip(axes, MODELS, strict=True), 1):
        for group in GROUPS:
            rows = paths.loc[paths.model_id.eq(f"{group}{i}")].set_index("cost_bps").reindex(FEES)
            ax.plot(FEES, rows.net_cagr, label=LABELS[group], color=COLORS[group], linewidth=2)
            full = rows.scope.eq("full_validation")
            common = {"s": 31, "edgecolors": COLORS[group], "zorder": 5}
            ax.scatter(rows.index[full], rows.loc[full, "net_cagr"], color=COLORS[group], **common)
            ax.scatter(rows.index[~full], rows.loc[~full, "net_cagr"], facecolors="white", **common)
        ax.set_title(model)
        ax.set_xticks(FEES)
        ax.set_xlabel("One-way fee (bps)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        _grid(ax)
    axes[0].set_ylabel("Net CAGR")
    _legend(fig, axes[0])
    _save(fig, folder, "05_transaction_cost_sensitivity")


def _matched_forest(folder, ic, net, *, vintage, title, stem):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.35), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.965, bottom=0.23, top=0.81, wspace=0.18)
    _heading(fig, title, "95% pointwise HAC(3) confidence intervals. Labels show common verified months.\n" + SOURCE_NOTE)
    endpoints = [(ic, "Rank IC difference", 1), (net, "5 bps net return difference (bps)", 10_000)]
    legend = None
    for ax, (results, label, scale) in zip(axes, endpoints, strict=True):
        if vintage:
            scopes = [("vintage", "Pipeline comparison", "#018479", -0.10),
                      ("vintage_same_quarters", "Same fiscal quarters", "#677D90", 0.10)]
            comparison = results.loc[results.left_id.str.match(r"(VINT|QTR)_SNAP\d+")
                                     & results.right_id.str.match(r"(VINT|QTR)_ORD\d+")]
        else:
            scopes = [("snapshot_triple", "BM/GP minus BM/EP", "#B74852", 0)]
            comparison = results.loc[results.left_id.str.match(r"TRI_GP\d+") & results.right_id.str.match(r"TRI_EP\d+")]
        for pool, description, color, offset in scopes:
            arm = comparison.loc[comparison.cohort.eq(pool)].set_index("left_id")
            for i in (1, 2, 3):
                matches = arm.loc[arm.index.str.endswith(str(i))]
                if matches.empty:
                    continue
                row = matches.iloc[0]
                y = 3 - i + offset
                mean, low, high = scale * np.asarray([row.mean_difference, row.ci_lower_95, row.ci_upper_95])
                if np.isfinite(low) and np.isfinite(high):
                    legend = ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=color,
                                         fmt="o", capsize=3, markersize=5, label=description if i == 1 else None)
                    ax.annotate(f"{int(row.n_months)}m", (mean, y), xytext=(2, 7), textcoords="offset points",
                                ha="left", color=color, fontsize=8)
                elif np.isfinite(mean):
                    ax.plot(mean, y, marker="o", color=color)
        if comparison.mean_difference.notna().sum() == 0:
            ax.text(0.5, 0.5, "No verified paired observations", transform=ax.transAxes,
                    ha="center", va="center", color="#677D90")
        ax.set_yticks(range(3), list(reversed(MODELS)))
        ax.set_ylim(-0.42, 2.42)
        ax.axvline(0, linestyle="--", linewidth=1, color="#8493A3")
        ax.set_xlabel(label)
        ax.grid(axis="x", linewidth=0.8)
        ax.set_axisbelow(True)
    if legend and vintage:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.887),
                   ncol=2, frameon=False, fontsize=9)
    _save(fig, folder, stem)


def _wealth_and_drawdown(folder, nav, arms):
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 8.6), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.965, bottom=0.14, top=0.84, hspace=0.29, wspace=0.22)
    _heading(fig, "Net wealth and drawdown at 5 bps", "Each line ends at its last certified date. Separate later blocks are excluded.\n" + POOL_NOTE)
    selected = nav.loc[nav.model_id.isin(arms.index[arms.role.eq("target")]) & nav.cost_bps.eq(5)
                       & nav.segment.eq(1)].copy()
    selected["date"] = pd.to_datetime(selected.date)
    for i, (wealth, draw) in enumerate(axes, 1):
        for cell in GROUPS:
            data = selected.loc[selected.model_id.eq(f"{cell}{i}")].sort_values("date")
            wealth.plot(data.date, data.nav, label=LABELS[cell], color=COLORS[cell], linewidth=1.5)
            loss = data.drawdown if "drawdown" in data else data.nav.div(data.nav.cummax().clip(lower=1)) - 1
            draw.plot(data.date, loss, color=COLORS[cell], linewidth=1.35)
        wealth.set_ylabel(MODELS[i - 1] + "\nGrowth of $1")
        draw.set_ylabel("Drawdown")
        draw.yaxis.set_major_formatter(PercentFormatter(1))
        draw.axhline(0, color="#8493A3", linewidth=0.8)
        _grid(wealth)
        _grid(draw)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _legend(fig, axes[0, 0])
    _save(fig, folder, "08_cumulative_wealth_and_drawdown")


def plot_portfolios(folder, arms, performance, nav, ic_summary, net_summary):
    with plt.rc_context(STYLE):
        levels = _primary_paths(performance, arms)
        five = levels.loc[levels.cost_bps.eq(5)]
        _performance_figure(folder, five, [("net_cagr", "Net CAGR", True)],
                            "Net CAGR at 5 bps", "02_net_cagr_comparison")
        _performance_figure(folder, five, [("sharpe", "Annualized Sharpe ratio", False),
                                            ("max_drawdown", "Maximum drawdown", True)],
                            "Risk-adjusted returns and drawdowns at 5 bps", "03_sharpe_and_drawdown")
        _performance_figure(folder, five, [("mean_monthly_turnover_half", "Mean monthly half-turnover", True)],
                            "Portfolio turnover at 5 bps", "04_turnover_comparison")
        _fees(folder, levels)
        _matched_forest(folder, ic_summary, net_summary, vintage=True,
                        title="Snapshot versus ordinary valuation on matched samples",
                        stem="06_ordinary_vs_snapshot")
        _matched_forest(folder, ic_summary, net_summary, vintage=False,
                        title="Gross profitability versus earnings yield", stem="07_ep_vs_gp")
        _wealth_and_drawdown(folder, nav, arms)
