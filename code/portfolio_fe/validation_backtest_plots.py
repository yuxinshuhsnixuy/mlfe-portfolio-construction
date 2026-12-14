"""Render validation-only portfolio tables as publication-ready figures."""

from itertools import cycle

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from .validation_plots import COLORS as RAW_COLORS, MODEL_NAMES, STYLE


COLORS = {**RAW_COLORS, "EW": "#74608B", "SP500_TR": "#495969"}
NAMES = {**MODEL_NAMES, "EW": "Eligible universe EW", "SP500_TR": "S&P 500 TR"}
LINESTYLES = {"EW": "--", "SP500_TR": ":"}


def _canvas(title, note, *, width=10.8, height=5.1):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    layout = figure.add_gridspec(2, 1, height_ratios=(10, 0.7))
    figure.suptitle(title, x=0.013, ha="left", fontsize=16)
    foot = figure.add_subplot(layout[1])
    foot.set_axis_off()
    foot.text(0.0, 0.55, note, transform=foot.transAxes, color="#485A69", fontsize=9,
              va="center", wrap=True)
    return figure, layout[0].subgridspec(1, 1)


def _style_axis(axis, *, datetime=False, percent=True):
    axis.set_axisbelow(True)
    axis.grid(alpha=0.9, axis="y")
    axis.tick_params(length=0, pad=5)
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if datetime:
        axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.axhline(0, color="#8B9CAA", linewidth=0.8, zorder=1)


def _plot_series(axis, values, key, x, y, label=None, linestyle=None):
    valid = values[y].notna()
    if not valid.any():
        return False
    xs, ys = values[x], values[y]
    axis.plot(xs, ys, color=COLORS[key], label=label or NAMES[key], linewidth=1.8,
              linestyle=linestyle or LINESTYLES.get(key, "-"),
              marker="o" if valid.sum() == 1 else None, markersize=4)
    if not valid.all():
        terminal = values.loc[valid].iloc[-1]
        axis.scatter(terminal[x], terminal[y], color=COLORS[key], s=22, zorder=4)
    return True


def _timeseries(frame, title, subtitle, ylabel, x, y, *, date_label, percent=True):
    figure, grid = _canvas(title, subtitle)
    axis = figure.add_subplot(grid[0, 0])
    any_data = False
    for key, rows in frame.groupby("model_id", sort=False):
        any_data |= _plot_series(axis, rows.sort_values(x), key, x, y)
    axis.set(xlabel=date_label, ylabel=ylabel, xlim=(frame[x].min(), frame[x].max()))
    _style_axis(axis, datetime=True, percent=percent)
    if any_data:
        axis.legend(loc="best", ncols=2, fontsize=9, borderaxespad=0.6)
    else:
        axis.text(0.5, 0.5, "No verified observations", transform=axis.transAxes, ha="center")
    return figure


def _cost_sensitivity(frame, fee):
    figure, grid = _canvas("Transaction cost sensitivity",
                           "Validation. Each curve uses the same window across its fee levels. Month counts in the legend disclose different windows.")
    axis = figure.add_subplot(grid[0, 0])
    for key, part in frame.groupby("model_id", sort=False):
        part = part.sort_values("cost_bps")
        count = part.window_months.iloc[0]
        axis.plot(part.cost_bps, part.net_cumulative_return, marker="o", markersize=5,
                  color=COLORS[key], linewidth=1.8, label=f"{NAMES[key]} ({count} mo.)")
    axis.axvline(fee, linestyle=":", color="#8799A8", linewidth=1)
    axis.set(xlabel="One-way fee (bps of traded notional)", ylabel="Cumulative net return",
             xticks=sorted(frame.cost_bps.unique()))
    _style_axis(axis)
    if not frame.empty:
        axis.legend(loc="best", ncols=2, fontsize=9)
    else:
        axis.text(0.5, 0.5, "No verified full holding months", ha="center", transform=axis.transAxes)
    return figure


def _annual(frame, fee):
    figure, grid = _canvas(f"Annual performance at {fee:g} bps",
                           "Validation signal years. The final year covers January to November. Open circles identify unavailable annual portfolios.")
    axis = figure.add_subplot(grid[0, 0])
    years = sorted(frame.signal_year.unique())
    locations = np.arange(len(years))
    models = list(frame.model_id.unique())
    width = 0.78 / len(models)
    for slot, model in enumerate(models):
        part = frame.loc[frame.model_id.eq(model)].set_index("signal_year").reindex(years)
        pos = locations + width * (slot - (len(models) - 1) / 2)
        available = part.holding_period_return.notna().to_numpy()
        axis.bar(pos[available], part.loc[available, "holding_period_return"], width=width * 0.9,
                 color=COLORS[model], label=NAMES[model])
        axis.scatter(pos[~available], np.zeros((~available).sum()), facecolor="white", s=20,
                     edgecolor=COLORS[model], zorder=4, linewidth=1.0)
    axis.set(xlabel="Signal year", ylabel="Return across scheduled holdings", xticks=locations,
             xticklabels=[str(year) for year in years])
    _style_axis(axis)
    axis.legend(loc="best", ncols=3, fontsize=9)
    return figure


def _overlap(frame, fee):
    figure, grid = _canvas("Top 50 portfolio overlap",
                           f"Validation. Target lists follow saved scores. Measured positions at {fee:g} bps require verified NAV on the rebalance date.",
                           width=12.5, height=5)
    axes_grid = grid[0, 0].subgridspec(1, 2)
    columns = (("target_common_count", "Shared target names"), ("actual_common_count", "Shared funded positions"))
    for i, (column, title) in enumerate(columns):
        axis = figure.add_subplot(axes_grid[0, i])
        found = False
        for ((a, b), rows), color in zip(frame.groupby(["model_a", "model_b"], sort=False), cycle(RAW_COLORS.values())):
            rows = rows.sort_values("signal_date")
            if rows[column].notna().any():
                axis.plot(rows.signal_date, rows[column], label=f"{NAMES[a]} / {NAMES[b]}",
                          color=color, linewidth=1.5)
                found = True
        axis.set(title=title, xlabel="Signal month", ylabel="Number of stocks",
                 xlim=(frame.signal_date.min(), frame.signal_date.max()))
        _style_axis(axis, datetime=True, percent=False)
        if found:
            axis.legend(loc="best", fontsize=8)
        else:
            axis.text(0.5, 0.5, "No verified overlap", ha="center", transform=axis.transAxes)
    return figure


def _rank_ic(frame, fee):
    figure, grid = _canvas(f"Rank IC and monthly active return at {fee:g} bps",
                           "Validation. Only verified matching holding intervals are plotted. Legend counts are model-specific.",
                           width=12, height=5.1)
    axes_grid = grid[0, 0].subgridspec(1, 2)
    for i, benchmark in enumerate(("EW", "SP500_TR")):
        axis = figure.add_subplot(axes_grid[0, i])
        found = False
        valid = frame.loc[frame.benchmark.eq(benchmark)].dropna(subset=["rank_ic", "active_return"])
        for model, rows in valid.groupby("model_id", sort=False):
            axis.scatter(rows.rank_ic, rows.active_return, edgecolor="white", linewidth=0.4, s=30,
                         facecolor=COLORS[model], alpha=0.84, label=f"{NAMES[model]} (n={len(rows)})")
            found = True
        axis.set(title=NAMES[benchmark], xlabel="Monthly Rank IC", ylabel="Monthly active return")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        axis.axvline(0, color="#8B9CAA", linewidth=0.8)
        _style_axis(axis, percent=False)
        if found:
            axis.legend(loc="best", fontsize=8)
        else:
            axis.text(0.5, 0.5, "No verified matching holding intervals", ha="center", transform=axis.transAxes)
    return figure


def write_validation_figures(root, tables, fee):
    out = root / "figures"
    out.mkdir(exist_ok=True)
    daily = tables["validation_chart_daily"]
    gross = daily.loc[daily.cost_bps.eq(0)]
    net = daily.loc[daily.cost_bps.eq(fee) | daily.model_id.eq("SP500_TR")]
    active = net.loc[~net.model_id.isin(["EW", "SP500_TR"])]
    ending_note = "Validation close-to-close. A dot marks the last verified close when a portfolio is truncated."
    date_label = {"date_label": "Trading date"}
    with mpl.rc_context(STYLE):
        figures = (
            ("01_gross_cumulative_return", _timeseries(gross, "Gross cumulative return", ending_note,
                                                       "Growth of initial NAV", "date", "cumulative_return", **date_label)),
            ("02_net_cumulative_return", _timeseries(net, f"Net cumulative return at {fee:g} bps", ending_note,
                                                     "Growth of initial NAV", "date", "cumulative_return", **date_label)),
            ("03_drawdown", _timeseries(net, f"Drawdown at {fee:g} bps", ending_note,
                                         "Drawdown from prior NAV peak", "date", "drawdown", **date_label)),
            ("04_cumulative_active_vs_ew", _timeseries(active, f"Cumulative active return vs EW at {fee:g} bps",
                                                       "Validation. Strategy NAV divided by EW NAV minus one. Curves end at the last common completed holding interval.",
                                                       "Relative growth", "date", "cumulative_active_vs_ew", **date_label)),
            ("05_monthly_turnover", _timeseries(tables["validation_chart_turnover_monthly"],
                                                f"Monthly portfolio turnover at {fee:g} bps",
                                                "Validation. Half-turnover is traded notional divided by twice pre-trade NAV. Only verified rebalances are shown.",
                                                "Half-turnover", "signal_date", "turnover_half", date_label="Signal month")),
            ("06_transaction_cost_sensitivity", _cost_sensitivity(tables["cost_sensitivity_verified"], fee)),
            ("07_annual_performance", _annual(tables["annual_performance"], fee)),
            ("08_portfolio_overlap", _overlap(tables["portfolio_overlap_monthly"], fee)),
            ("09_rank_ic_active_return", _rank_ic(tables["rank_ic_active_monthly"], fee)),
        )
        for name, figure in figures:
            for extension in ("png", "pdf"):
                figure.savefig(out / f"{name}.{extension}", dpi=320)
            figure.clear()
