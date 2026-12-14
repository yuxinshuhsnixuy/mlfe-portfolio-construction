"""Course-report figures for the engineered-feature and valuation factorial."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


COLORS = {"A": "#69788A", "B": "#176A98", "C": "#915026", "D": "#008577"}
CELL_LABELS = {
    "A": "Raw 13", "B": "Raw 13 + BM/EP",
    "C": "Engineered 8", "D": "Engineered 8 + BM/EP",
}
INK = "#172C40"
GRID = "#DDE5EB"
CAVEAT = "Validation fold. Compustat amounts may include later restatements."
STYLE = {
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#909DA9",
    "axes.facecolor": "#FFFFFF", "figure.facecolor": "#FFFFFF", "font.family": "DejaVu Sans",
    "font.size": 11, "axes.titlecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
}
INCREMENT_LABELS = {
    "B_minus_A": "Valuation | Raw (B−A)", "D_minus_C": "Valuation | Engineered (D−C)",
    "C_minus_A": "Engineering | No BM/EP (C−A)", "D_minus_B": "Engineering | With BM/EP (D−B)",
}


def _save(figure, output, stem):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(folder / f"{stem}.{suffix}", dpi=230, facecolor=figure.get_facecolor())
    plt.close(figure)


def _header(figure, title, subtitle, *, legend=False):
    figure.text(0.055, 0.955, title, fontsize=19, weight=600, va="top")
    figure.text(0.055, 0.878, subtitle, fontsize=10, color="#40586D", va="top")
    if legend:
        handles = [Line2D([0], [0], marker="s", markersize=9, color=color, linewidth=0,
                          label=f"{cell}  {CELL_LABELS[cell]}") for cell, color in COLORS.items()]
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.048, 0.832),
                      frameon=False, ncols=4, columnspacing=1.5, handletextpad=0.35, fontsize=10)


def _cell_bars(output, table, models, field, name, title, subtitle, ylabel, *, percent=False, precision=2):
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 4.95), sharey=True)
    figure.subplots_adjust(left=0.075, right=0.978, top=0.705, bottom=0.18, wspace=0.24)
    _header(figure, title, subtitle, legend=True)
    figure.text(0.055, 0.045, CAVEAT, fontsize=9, color="#40586D")
    numeric = table[field].to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    lower = min(0, finite.min()) if len(finite) else 0
    upper = max(0, finite.max()) if len(finite) else 1
    span = upper - lower if upper != lower else 1
    for axis, model in zip(axes, models):
        section = table.loc[table.model.eq(model)].set_index("cell").reindex(list(COLORS))
        values = section[field].to_numpy(dtype=float)
        for index, (cell, value) in enumerate(zip(COLORS, values)):
            color = COLORS[cell]
            if np.isfinite(value):
                axis.bar(index, value, width=0.68, color=color)
                text = f"{value:.{precision}%}" if percent else f"{value:.{precision}f}"
                bump = span * (0.03 if value >= 0 else -0.035)
                axis.text(index, value + bump, text, va="bottom" if value >= 0 else "top",
                          ha="center", fontsize=9)
            else:
                axis.text(index, lower + span * 0.04, "NA", ha="center", va="bottom", fontsize=9)
        counts = section.common_months.dropna().unique()
        count = f" · {int(counts[0])} months" if len(counts) == 1 else ""
        axis.set_title(model + count, fontsize=11, pad=11)
        axis.set_xticks(range(4), list(COLORS))
        axis.grid(axis="y", color=GRID)
        axis.axhline(0, linewidth=0.8, color="#90A0AE")
        axis.set_ylim(lower - span * 0.14 if lower < 0 else -span * 0.028, upper + span * 0.19)
        if percent:
            axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    axes[0].set_ylabel(ylabel)
    _save(figure, output, name)


def _dot_intervals(axis, panel, row_labels, positions, colors, scale):
    observed = []
    for position, color, statistics in zip(positions, colors, panel.itertuples(index=False)):
        low, high = statistics.ci_lower_95, statistics.ci_upper_95
        mean = statistics.mean_difference
        if np.isfinite(mean):
            axis.plot(mean * scale, position, marker="o", color=color, markersize=6)
            observed.append(mean * scale)
        if np.isfinite(low) and np.isfinite(high):
            axis.hlines(position, low * scale, high * scale, color=color, linewidth=1.7)
            axis.vlines([low * scale, high * scale], position - 0.09, position + 0.09, color=color, linewidth=1)
            observed.extend((low * scale, high * scale))
    origin = min([0, *observed])
    finish = max([0, *observed])
    span = finish - origin if finish > origin else 1
    axis.set_xlim(origin - 0.08 * span, finish + 0.08 * span)
    axis.axvline(0, color="#7D8CA1", linewidth=0.8, linestyle="--")
    axis.grid(axis="x", color=GRID)
    axis.set_yticks(positions, row_labels)
    axis.set_ylim(max(positions) + 0.55, min(positions) - 0.55)
    axis.tick_params(axis="y", labelsize=9, length=0)


def _increment_plot(output, ic, net, models):
    figure, axes = plt.subplots(3, 2, figsize=(12.6, 9.2))
    figure.subplots_adjust(left=0.27, right=0.977, top=0.818, bottom=0.12, hspace=0.52, wspace=0.24)
    _header(figure, "Paired feature increments on the same stock universe",
            "Each dot is a monthly mean difference. Whiskers are pointwise 95% HAC(3) confidence intervals.")
    colors = [COLORS[cell] for cell in ("B", "D", "A", "C")]
    for row, model in enumerate(models):
        for col, (endpoint, scale) in enumerate(((ic, 1.0), (net, 10_000))):
            stats = endpoint.loc[endpoint.model.eq(model)].set_index("contrast").reindex(list(INCREMENT_LABELS))
            axis = axes[row, col]
            _dot_intervals(axis, stats, list(INCREMENT_LABELS.values()), list(range(4)), colors, scale)
            if col:
                axis.tick_params(axis="y", labelleft=False)
            endpoint_name = "Rank IC" if col == 0 else "Net return at 5 bps"
            axis.set_title(f"{model} · {endpoint_name} · {int(stats.n_months.iloc[0])} months", fontsize=10, pad=6)
    for column in axes.T:
        left = min(axis.get_xlim()[0] for axis in column)
        right = max(axis.get_xlim()[1] for axis in column)
        for axis in column:
            axis.set_xlim(left, right)
    axes[-1, 0].set_xlabel("Monthly Rank IC difference")
    axes[-1, 1].set_xlabel("Monthly net return difference (bps)")
    figure.text(0.055, 0.036, CAVEAT, fontsize=9, color="#40586D")
    _save(figure, output, "05_paired_incremental_effects")


def _interaction_plot(output, ic, net, models):
    figure, axes = plt.subplots(1, 2, figsize=(10.9, 4.9))
    figure.subplots_adjust(left=0.205, right=0.966, top=0.725, bottom=0.21, wspace=0.27)
    _header(figure, "Does valuation interact with engineered features?",
            "Interaction = (Engineered + valuation − Engineered) − (Raw + valuation − Raw).")
    models = list(models)
    for col, (axis, (endpoint, scale, units, title)) in enumerate(zip(axes, (
        (ic, 1.0, "Monthly Rank IC interaction", "Rank IC"),
        (net, 10_000, "Monthly net return interaction (bps)", "Net return · 5 bps"),
    ))):
        stats = endpoint.loc[endpoint.contrast.eq("interaction")].set_index("model").reindex(models)
        names = models if col == 0 else [""] * len(models)
        labels = [f"{name} [{int(count)}m]".strip() for name, count in zip(names, stats.n_months)]
        _dot_intervals(axis, stats, labels, list(range(3)), [COLORS["D"]] * 3, scale)
        axis.set_title(title, fontsize=11, pad=9)
        axis.set_xlabel(units)
    figure.text(0.055, 0.09, "95% pointwise HAC(3) intervals. [m] denotes the four-arm common month count.",
                fontsize=9, color="#40586D")
    figure.text(0.055, 0.047, CAVEAT, fontsize=9, color="#40586D")
    _save(figure, output, "06_interaction_effects")


def _daily_curves(output, table, models):
    figure, axes = plt.subplots(3, 2, figsize=(12.3, 9.8), sharex=True, sharey="col")
    figure.subplots_adjust(left=0.085, right=0.977, top=0.78, bottom=0.1, hspace=0.40, wspace=0.23)
    _header(figure, "Cumulative net wealth and drawdown at 5 bps",
            "All four arms within a model use the same continuous verified holding window.", legend=True)
    figure.text(0.055, 0.038, CAVEAT, fontsize=9, color="#40586D")
    for row, model in enumerate(models):
        section = table.loc[table.model.eq(model)]
        counts = section.common_months.unique()
        months = f" · {int(counts[0])} months" if len(counts) == 1 else ""
        for col, field in enumerate(("nav", "drawdown")):
            axis = axes[row, col]
            for cell, color in COLORS.items():
                group = section.loc[section.cell.eq(cell)]
                axis.plot(group.date, group[field], color=color, linewidth=1.55)
            axis.grid(color=GRID)
            axis.set_title(f"{model}{months} · {'Wealth' if col == 0 else 'Drawdown'}", fontsize=10)
            axis.axhline(1 if field == "nav" else 0, color="#90A0AE", linewidth=0.7)
            if field == "drawdown":
                axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axes[row, 0].set_ylabel("Net wealth on $1")
        axes[row, 1].set_ylabel("Drawdown")
    for axis in axes[-1]:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    _save(figure, output, "07_net_wealth_and_drawdown")


def write_validation(output, tables, models):
    with plt.rc_context(STYLE):
        _cell_bars(output, tables["factorial_cell_levels"], models, "mean_cell_value_common",
                   "01_rank_ic_by_cell", "Validation Rank IC across the 2×2 design",
                   "Monthly Spearman IC on each model's common four-arm window.", "Mean monthly Rank IC",
                   precision=3)


def write_backtest(output, tables, ic_summary, models, contrasts):
    if set(INCREMENT_LABELS) != set(contrasts) - {"interaction"}:
        raise ValueError("The figures must cover all planned contrasts.")
    level = tables["factorial_common_window_performance"]
    window = "Strict Top 50 equal weight. Common continuous holding window within each model."
    with plt.rc_context(STYLE):
        _cell_bars(output, level, models, "net_cagr", "02_net_cagr_by_cell",
                   "Net CAGR across the 2×2 design · 5 bps", window, "Net CAGR", percent=True, precision=1)
        _cell_bars(output, level, models, "sharpe", "03_sharpe_by_cell",
                   "Net Sharpe ratio across the 2×2 design · 5 bps", window, "Annualized Sharpe ratio")
        _cell_bars(output, level, models, "mean_monthly_turnover_half", "04_turnover_by_cell",
                   "Monthly half-turnover across the 2×2 design · 5 bps", window,
                   "Mean monthly half-turnover", percent=True, precision=1)
        _increment_plot(output, ic_summary, tables["factorial_summary"], models)
        _interaction_plot(output, ic_summary, tables["factorial_summary"], models)
        _daily_curves(output, tables["factorial_common_window_nav"], models)
