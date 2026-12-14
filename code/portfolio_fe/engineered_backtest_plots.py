"""Draw matched-window performance, turnover and allocation figures in English."""

from matplotlib import rc_context
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .engineered_backtest_analysis import PAIRS
from .validation_backtest_plots import _canvas, _style_axis
from .validation_plots import STYLE


PAIR_LABELS = tuple(f"{engineered} vs {raw}" for engineered, raw in PAIRS)
ENGINEERED_COLOR = "#087F8C"
RAW_COLOR = "#63748C"
SECTORS = (
    "Cash/receivables", "Unknown sector", "Consumer nondurables", "Consumer durables", "Manufacturing",
    "Energy", "Chemicals", "Business equipment", "Telecom", "Utilities", "Wholesale/retail",
    "Healthcare", "Finance", "Other",
)


def _blank(axis):
    axis.text(0.5, 0.5, "No complete matched holding months", ha="center", transform=axis.transAxes, fontsize=9)


def _net_paths(daily, fee):
    figure, grid = _canvas(f"Matched cumulative return and drawdown at {fee:g} bps",
                           "Each pair stops at the last jointly verified holding-period close.", width=13.1, height=7.0)
    cells = grid[0, 0].subgridspec(2, 3)
    shared_axes = [None, None]
    for index, (engineered, raw) in enumerate(PAIRS):
        pair = PAIR_LABELS[index]
        part = daily.loc[daily.pair.eq(pair) & daily.cost_bps.eq(fee)]
        for r, field in enumerate(("cumulative_return", "drawdown")):
            axis = figure.add_subplot(cells[r, index], sharey=shared_axes[r])
            if shared_axes[r] is None:
                shared_axes[r] = axis
            for model, color in ((engineered, ENGINEERED_COLOR), (raw, RAW_COLOR)):
                rows = part.loc[part.model_id.eq(model)]
                if not rows.empty:
                    axis.plot(rows.date, rows[field], label=model, color=color, linewidth=1.65)
            _style_axis(axis, datetime=True)
            axis.tick_params(axis="x", rotation=30)
            if r == 0:
                axis.set_title(pair, loc="left")
                if not part.empty:
                    axis.legend(fontsize=8)
            if index == 0:
                axis.set_ylabel("Cumulative return" if r == 0 else "Drawdown")
            if part.empty:
                _blank(axis)
    return figure


def _fees(metrics):
    figure, grid = _canvas("Cost sensitivity on matched holding windows",
                           "CAGR is evaluated on the same dates for Engineered and Raw at all four fee levels.",
                           width=12.1, height=4.6)
    cells = grid[0, 0].subgridspec(1, 3)
    for index, pair in enumerate(PAIR_LABELS):
        axis = figure.add_subplot(cells[0, index])
        rows = metrics.loc[metrics.pair.eq(pair)].sort_values("cost_bps")
        for role, color in (("engineered", ENGINEERED_COLOR), ("raw", RAW_COLOR)):
            axis.plot(rows.cost_bps, rows[f"{role}_net_cagr"], marker="o", label=role.title(), color=color)
        axis.set(xlabel="One-way fee (bps)", xticks=rows.cost_bps.unique(), ylabel="CAGR" if index == 0 else "")
        axis.set_title(f"{pair} · {rows.common_verified_months.iloc[0]} months", loc="left")
        _style_axis(axis)
        if rows.engineered_net_cagr.notna().any():
            axis.legend(fontsize=8)
        else:
            _blank(axis)
    return figure


def _turnover(monthly, fee):
    figure, grid = _canvas(f"Monthly traded half-turnover at {fee:g} bps",
                           "Actual traded notional divided by twice pre-trade NAV, on common verified months.",
                           width=12.8, height=4.8)
    cells = grid[0, 0].subgridspec(1, 3)
    for index, pair in enumerate(PAIR_LABELS):
        axis = figure.add_subplot(cells[0, index])
        rows = monthly.loc[monthly.pair.eq(pair) & monthly.cost_bps.eq(fee)]
        axis.plot(rows.signal_date, rows.engineered_half_turnover, color=ENGINEERED_COLOR, label="Engineered")
        axis.plot(rows.signal_date, rows.raw_half_turnover, color=RAW_COLOR, label="Raw")
        axis.set_title(pair, loc="left")
        _style_axis(axis, datetime=True)
        axis.tick_params(axis="x", rotation=30)
        if rows.empty:
            _blank(axis)
        else:
            axis.legend(fontsize=8)
    return figure


def _overlap(overlap):
    figure, grid = _canvas("Portfolio overlap by model family",
                           "Target overlap uses all validation signals. Actual overlap uses jointly verified holding months.",
                           width=12.8, height=4.8)
    cells = grid[0, 0].subgridspec(1, 3)
    for index, pair in enumerate(PAIR_LABELS):
        axis = figure.add_subplot(cells[0, index])
        rows = overlap.loc[overlap.pair.eq(pair)]
        axis.plot(rows.signal_date, rows.planned_overlap_count, color=RAW_COLOR, linewidth=1.5, label="Targets")
        axis.plot(rows.signal_date, rows.actual_overlap_count, color=ENGINEERED_COLOR, linewidth=1.7,
                  linestyle="--", label="Actual")
        axis.set(ylim=(0, 51), ylabel="Common securities" if index == 0 else "")
        axis.set_title(pair, loc="left")
        _style_axis(axis, datetime=True, percent=False)
        axis.tick_params(axis="x", rotation=30)
        axis.legend(fontsize=8)
    return figure


def _sector_allocation(sectors):
    figure, grid = _canvas("Change in the average sector allocation",
                           "Engineered minus Raw at the rebalancing close, in percentage points of NAV.",
                           width=10.4, height=6.8)
    axis = figure.add_subplot(grid[0, 0])
    if sectors.empty:
        _blank(axis)
        return figure
    actual = sectors.loc[sectors.position_kind.eq("actual")]
    average = actual.groupby(["pair", "model_id", "ff12"]).nav_weight.mean().unstack("model_id")
    shifts = []
    for index, (engineered, raw) in enumerate(PAIRS):
        pair = PAIR_LABELS[index]
        window = average.loc[average.index.get_level_values("pair") == pair].droplevel("pair")
        window = window.reindex(columns=[engineered, raw])
        shifts.append((window[engineered] - window[raw]).reindex(range(-1, 13)) * 100)
    values = np.array(shifts).T
    maximum = max(np.nanmax(np.abs(values)), 0.1)
    heatmap = axis.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(0, -maximum, maximum), aspect="auto")
    axis.set(xticks=range(len(PAIRS)), xticklabels=PAIR_LABELS, yticks=range(len(SECTORS)), yticklabels=SECTORS)
    for row, col in zip(*np.where(np.isfinite(values))):
        val = values[row, col]
        axis.text(col, row, f"{val:+.1f}", color="white" if abs(val) > maximum * 0.62 else "#293846",
                  ha="center", va="center", fontsize=9)
    figure.colorbar(heatmap, ax=axis, label="Percentage points", shrink=0.9)
    return figure


def _beta_size(exposures):
    figure, grid = _canvas("Beta and size exposure at the rebalance close",
                           "Weights are normalized among known security exposures. Report tables include NAV coverage.",
                           width=12.8, height=6.7)
    cells = grid[0, 0].subgridspec(2, 3)
    if exposures.empty:
        _blank(figure.add_subplot(cells[0, 0]))
        return figure
    actual = exposures.loc[exposures.position_kind.eq("actual")]
    for index, (engineered, raw) in enumerate(PAIRS):
        pair = PAIR_LABELS[index]
        part = actual.loc[actual.pair.eq(pair)]
        for r, field in enumerate(("holdings_weighted_raw_beta", "holdings_geometric_market_cap_usd")):
            axis = figure.add_subplot(cells[r, index])
            if r == 0:
                axis.set_title(pair, loc="left")
            for model, color in ((engineered, ENGINEERED_COLOR), (raw, RAW_COLOR)):
                rows = part.loc[part.model_id.eq(model)]
                axis.plot(rows.signal_date, rows[field] if r == 0 else rows[field] / 1e9,
                          label=model, color=color, linewidth=1.6)
            limits = axis.get_ylim()
            _style_axis(axis, datetime=True, percent=False)
            if not part.empty:
                axis.set_ylim(limits)
            axis.tick_params(axis="x", rotation=30)
            if index == 0:
                axis.set_ylabel("Raw market beta" if r == 0 else "Geometric cap (USD bn)")
            if not part.empty and r == 0:
                axis.legend(fontsize=8)
            if part.empty:
                _blank(axis)
    return figure


def write_engineered_figures(out, tables, fee):
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    with rc_context(STYLE):
        figures = {
            "01_raw_engineered_net_and_drawdown": _net_paths(tables["raw_engineered_daily"], fee),
            "02_raw_engineered_fee_sensitivity": _fees(tables["raw_engineered_performance"]),
            "03_raw_engineered_turnover": _turnover(tables["raw_engineered_monthly"], fee),
            "04_raw_engineered_overlap": _overlap(tables["raw_engineered_overlap_monthly"]),
            "05_raw_engineered_sector_shift": _sector_allocation(tables["raw_engineered_sector_weights_monthly"]),
            "06_raw_engineered_beta_size": _beta_size(tables["raw_engineered_exposure_monthly"]),
        }
        for name, figure in figures.items():
            for suffix in ("png", "pdf"):
                figure.savefig(directory / f"{name}.{suffix}", dpi=320)
            figure.clear()
