"""Draw matched-window diagnostics for the ranking buffer experiment."""

from matplotlib import rc_context
from matplotlib.ticker import PercentFormatter
import numpy as np

from .buffer_validation_analysis import MODELS
from .validation_backtest_plots import _canvas, _style_axis
from .validation_plots import STYLE


RULES = ("50/50", "50/60", "50/80")
COLORS = {"50/50": "#667789", "50/60": "#2875AC", "50/80": "#007D71"}
MODEL_LABELS = {"E1": "E1 Ridge", "E2": "E2 LightGBM", "E3": "E3 Random Forest"}


def _turnover(table, paired, fee):
    figure, layout = _canvas(f"Executed half-turnover at {fee:g} bps",
                             "Matched holding months. Each bar separates opening the portfolio, changing names, and resizing held names.",
                             width=11.2, height=4.2)
    axis = figure.add_subplot(layout[0, 0])
    rows = table.loc[table.cost_bps.eq(fee)].copy()
    if not paired.empty:
        target_count = paired.verified_months.max()
        rows = rows.loc[rows.verified_months.eq(target_count)].drop_duplicates(["model_id", "rule"], keep="last")
    common = [(model, rule) for model in MODELS for rule in RULES]
    index = rows.set_index(["model_id", "rule"]).reindex(common)
    x = np.array([0, 1, 2, 3.7, 4.7, 5.7, 7.4, 8.4, 9.4])
    bottom = np.zeros(len(common))
    for field, name, color in (("initial_build", "Initial build", "#B6C4D2"),
                               ("membership_change", "Membership changes", "#2476A1"),
                               ("weight_rebalance", "Weight rebalancing", "#167569")):
        values = index[f"{field}_half_turnover"].to_numpy()
        axis.bar(x, values, bottom=bottom, label=name, width=0.7, color=color)
        bottom += values
    axis.set(xticks=x, xticklabels=[f"{model}\n{rule}" for model, rule in common], ylabel="Mean monthly half-turnover")
    axis.legend(ncol=3, loc="upper right")
    _style_axis(axis)
    return figure


def _wealth(curves, fee):
    figure, layout = _canvas(f"Net wealth under the three ranking rules at {fee:g} bps",
                             "All strategies start with the same cash and end at the last common verified holding close.",
                             width=12, height=4.2)
    grid = layout[0, 0].subgridspec(1, 3)
    limits = None if curves.empty else (curves.cumulative_return.min(), curves.cumulative_return.max() + 0.035)
    for slot, model in enumerate(MODELS):
        axis = figure.add_subplot(grid[0, slot])
        if not curves.empty:
            for rule in RULES:
                rows = curves.loc[curves.model_id.eq(model) & curves.rule.eq(rule)]
                axis.plot(rows.date, rows.cumulative_return, label=rule, color=COLORS[rule], linewidth=1.6)
            axis.set_ylim(limits)
            axis.legend(loc="upper left")
        axis.set(title=MODEL_LABELS[model], ylabel="Cumulative return" if slot == 0 else "")
        _style_axis(axis, datetime=True)
        axis.tick_params(axis="x", rotation=25)
    return figure


def _sensitivity(paired, fee):
    figure, layout = _canvas("Ranking-buffer net CAGR differences across fees",
                             "Each point compares with the same model's strict 50/50 rule on identical dates. At zero fees the difference isolates the holding-rule change.",
                             width=11.8, height=4.1)
    grid = layout[0, 0].subgridspec(1, 3)
    if "delta_net_cagr" in paired:
        y_min, y_max = paired.delta_net_cagr.min(), paired.delta_net_cagr.max()
        distance = max(abs(y_min), abs(y_max), 0.005) * 1.16
    else:
        distance = 0.01
    for slot, model in enumerate(MODELS):
        axis = figure.add_subplot(grid[0, slot])
        for rule in RULES[1:]:
            rows = paired.loc[paired.model_id.eq(model) & paired.rule.eq(rule)].sort_values("cost_bps")
            if "delta_net_cagr" in rows:
                axis.plot(rows.cost_bps, rows.delta_net_cagr, label=rule, marker="o", color=COLORS[rule], linewidth=1.6)
        axis.set(title=MODEL_LABELS[model], xlabel="One-way cost (bps)", xticks=paired.cost_bps.unique(),
                 ylabel="Net CAGR difference" if slot == 0 else "", ylim=(-distance, distance))
        axis.axvline(fee, color="#ADB9C2", linestyle=":", linewidth=1)
        _style_axis(axis)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        if axis.lines:
            axis.legend(loc="best")
    return figure


def _intervals(paired, fee):
    figure, layout = _canvas(f"Monthly paired return differences at {fee:g} bps",
                             "Buffer minus strict 50/50. Bars are 95% pointwise Newey–West intervals with three monthly lags.",
                             width=9.4, height=4.8)
    axis = figure.add_subplot(layout[0, 0])
    records = paired.loc[paired.cost_bps.eq(fee)].set_index(["model_id", "rule"])
    entries = [(model, rule) for model in MODELS for rule in RULES[1:]]
    labels = [f"{MODEL_LABELS[model]} · {rule}" for model, rule in entries]
    for position, pair in enumerate(entries):
        if "mean_monthly_net_return_delta" not in records:
            continue
        point = records.loc[pair]
        mean = point.mean_monthly_net_return_delta * 10000
        distances = np.array([[mean - point.hac_ci_lower_95 * 10000], [point.hac_ci_upper_95 * 10000 - mean]])
        marker = COLORS[pair[1]]
        axis.errorbar(mean, position, xerr=distances, fmt="o", color=marker, capsize=4, markersize=6, linewidth=1.5)
    axis.set(yticks=np.arange(len(entries)), yticklabels=labels, xlabel="Mean monthly net return difference (bps)")
    axis.invert_yaxis()
    axis.axvline(0, color="#8999A8", linewidth=1)
    axis.grid(axis="x")
    return figure


def write_figures(output, tables, fee):
    output.mkdir()
    paired = tables["buffer_paired_performance"]
    with rc_context(STYLE):
        figures = {
            "01_buffer_executed_turnover": _turnover(tables["buffer_execution_summary"], paired, fee),
            "02_buffer_net_wealth": _wealth(tables["buffer_matched_daily_curves"], fee),
            "03_buffer_cost_sensitivity": _sensitivity(paired, fee),
            "04_buffer_return_intervals": _intervals(paired, fee),
        }
        for name, figure in figures.items():
            figure.savefig(output / f"{name}.png", dpi=190)
            figure.savefig(output / f"{name}.pdf")
