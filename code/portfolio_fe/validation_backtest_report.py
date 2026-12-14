"""Summarize audited validation replays without incorporating provisional values."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_IDS, StudyConfig
from .metrics import HOLDING_KEYS, hac_mean, performance_metrics, slice_performance_window
from .pipeline import read_json


SP500 = "SP500_TR"
BENCHMARKS = ("EW", SP500)
DATE_COLUMNS = ("date", "signal_date", "entry_date", "exit_date")


@dataclass
class PortfolioPath:
    daily: pd.DataFrame
    monthly: pd.DataFrame


def _read(path):
    frame = pd.read_csv(path)
    for column in set(DATE_COLUMNS) & set(frame.columns):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
    return frame


def _folder(root, model, fee, fallback):
    return root / "runs" / model / "fixed" / "equal" / f"{fee:g}bps" / f"delret_{fallback:g}"


def _load_path(folder):
    daily = _read(folder / "daily.csv").sort_values("date").reset_index(drop=True)
    monthly = _read(folder / "monthly.csv").sort_values("signal_date").reset_index(drop=True)
    # A provisional mark after an unresolved event cannot restore historical NAV.
    valid = daily.nav_valid.eq(True) & np.isfinite(daily.nav) & np.isfinite(daily.net_return)
    daily["nav_valid"] = valid.cummin()
    daily[["nav", "net_return"]] = daily[["nav", "net_return"]].where(daily.nav_valid, axis=0)
    pre_valid = daily.get("pre_trade_trusted", daily.nav_valid).eq(True) & daily.pre_trade_nav.notna()
    # A verified pre-trade close can end the previous month even when the new order's mark is unresolved.
    pre_valid &= daily.nav_valid.shift(fill_value=True)
    daily["pre_trade_nav"] = daily.pre_trade_nav.where(pre_valid)
    close_flags = pd.Series(pre_valid.to_numpy(), index=daily.date)
    monthly["nav_valid"] = (
        monthly.nav_valid.eq(True) & monthly.entry_date.map(close_flags).eq(True)
        & monthly.exit_date.map(close_flags).eq(True) & np.isfinite(monthly.net_return)
    ).cummin()
    monthly["net_return"] = monthly.net_return.where(monthly.nav_valid)
    monthly["entry_nav"] = monthly.entry_nav.where(monthly.entry_date.map(close_flags).eq(True))
    monthly["exit_nav"] = monthly.exit_nav.where(monthly.nav_valid)
    return PortfolioPath(daily, monthly)


def _market_path(template):
    daily = template.daily.copy()
    monthly = template.monthly.copy()
    daily["net_return"] = daily.sp500_total_ret
    daily["nav"] = (1 + daily.net_return).cumprod()
    daily["nav_valid"] = True
    daily["pre_trade_nav"] = daily.nav
    daily[["turnover_half", "turnover_two_sided", "traded_notional", "cost"]] = 0.0
    monthly["net_return"] = monthly.sp500_return
    monthly["nav_valid"] = True
    marks = daily.set_index("date").nav
    monthly["entry_nav"] = monthly.entry_date.map(marks)
    monthly["exit_nav"] = monthly.exit_date.map(marks)
    monthly[["turnover_half", "turnover_two_sided", "traded_notional", "cost"]] = 0.0
    return PortfolioPath(daily, monthly)


def _check_alignment(reference, paths, config, exact_schedule):
    months = reference.monthly.signal_date.dt.to_period("M")
    allowed = pd.period_range(config.validation_start, config.validation_end, freq="M")
    if not months.isin(allowed).all() or (exact_schedule and not pd.PeriodIndex(months).equals(allowed)):
        raise ValueError("Replay periods must match the validation schedule.")
    for path in paths.values():
        if not path.monthly[HOLDING_KEYS].equals(reference.monthly[HOLDING_KEYS]):
            raise ValueError("Portfolio holding windows differ from the reference replay.")
        if not path.daily.date.equals(reference.daily.date):
            raise ValueError("Portfolio daily close calendars differ from the reference replay.")
        if not path.daily[["rf_ret", "sp500_total_ret"]].equals(reference.daily[["rf_ret", "sp500_total_ret"]]):
            raise ValueError("Portfolio benchmark or risk-free inputs differ from the reference replay.")
        if path.monthly.signal_date.duplicated().any() or path.daily.date.duplicated().any():
            raise ValueError("Portfolio paths require unique signal and trading dates.")


def _verified_months(path):
    return int(path.monthly.nav_valid.cummin().sum())


def _verified_prefix(path, count):
    daily, monthly = slice_performance_window(path.daily, path.monthly, last_signal=path.monthly.signal_date.iloc[count - 1])
    # This close belongs to the selected holding interval before any next-period trades.
    daily.loc[daily.index[-1], "nav_valid"] = monthly.nav_valid.iloc[-1]
    return PortfolioPath(daily, monthly)


def _held_returns(series):
    held = series.iloc[1:].copy()
    held.iloc[0] = (1 + series.iloc[0]) * (1 + held.iloc[0]) - 1
    return held


def _levels(path, gross, config, full_complete):
    base = performance_metrics(path.daily, path.monthly, gross_daily=gross.daily if gross else None,
                               annual_days=config.annual_days)
    diagnostics = dict(monthly_win_rate=np.nan, annualized_turnover=np.nan,
                       total_transaction_costs_initial_nav=np.nan, sortino_ratio=np.nan,
                       calmar_ratio=np.nan)
    if full_complete:
        excess = _held_returns(path.daily.net_return) - path.daily.rf_ret.iloc[1:]
        downside = sqrt(excess.clip(upper=0).pow(2).mean())
        diagnostics.update(
            monthly_win_rate=float(path.monthly.net_return.gt(0).mean()),
            annualized_turnover=12 * path.monthly.turnover_half.mean(),
            total_transaction_costs_initial_nav=path.monthly.cost.sum(),
            sortino_ratio=excess.mean() / downside * sqrt(config.annual_days) if downside > 0 else np.nan,
            calmar_ratio=base["net_cagr"] / abs(base["max_drawdown"]) if base["max_drawdown"] < 0 else np.nan,
        )
    else:
        for field in ("gross_cagr", "gross_cumulative_return", "gross_minus_net_cagr",
                      "gross_minus_net_cumulative_return", "mean_monthly_turnover_half", "transaction_cost",
                      "net_cagr", "net_cumulative_return", "annualized_volatility", "max_drawdown",
                      "sharpe", "ir_sp500"):
            base[field] = np.nan
    return {**base, **diagnostics}


def performance_tables(paths, config):
    rows = []
    for (model, fee), path in paths.items():
        gross = paths[(model, 0)]
        verified = _verified_months(path)
        complete = verified == len(path.monthly) and path.daily.nav_valid.all()
        shared = dict(model_id=model, cost_bps=fee, expected_validation_months=len(path.monthly))
        rows.append({**shared, "scope": "full_validation", "window_complete": complete,
                     "first_unverified_date": path.daily.loc[~path.daily.nav_valid, "date"].min(),
                     **_levels(path, gross, config, complete)})
        if not complete and verified:
            prefix = _verified_prefix(path, verified)
            prefix_gross = _verified_prefix(gross, verified) if _verified_months(gross) >= verified else None
            rows.append({**shared, "scope": "verified_prefix", "window_complete": True,
                         "first_unverified_date": path.daily.loc[~path.daily.nav_valid, "date"].min(),
                         **_levels(prefix, prefix_gross, config, True)})
    return pd.DataFrame(rows)


def _relative(path, benchmark, config):
    active = _held_returns(path.daily.net_return) - _held_returns(benchmark.daily.net_return)
    relative_monthly = path.monthly.net_return - benchmark.monthly.net_return
    signal = path.monthly.signal_date
    hac = hac_mean(relative_monthly, signal, lags=config.hac_lags)
    days = (path.daily.date.iloc[-1] - path.daily.date.iloc[0]).days
    growth = float(np.prod(1 + path.daily.net_return))
    reference = float(np.prod(1 + benchmark.daily.net_return))
    annualized_mean, tracking_error = config.annual_days * active.mean(), sqrt(config.annual_days) * active.std(ddof=1)
    scale = 365.25 / days
    return {
        "annualized_excess_return": (growth / reference) ** scale - 1,
        "cagr_difference": growth ** scale - reference ** scale,
        "annualized_arithmetic_active_return": annualized_mean,
        "tracking_error": tracking_error,
        "information_ratio": annualized_mean / tracking_error if tracking_error > 0 else np.nan,
        "monthly_active_win_rate": float(relative_monthly.gt(0).mean()),
        "mean_monthly_active_return": hac["mean"], "monthly_active_hac_se": hac["hac_se"],
        "monthly_active_hac_t": hac["t_stat"],
    }


def comparison_table(paths, config):
    rows = []
    fields = ("annualized_excess_return", "cagr_difference", "annualized_arithmetic_active_return",
              "tracking_error", "information_ratio", "monthly_active_win_rate", "mean_monthly_active_return",
              "monthly_active_hac_se", "monthly_active_hac_t")
    for (model, fee), path in paths.items():
        for name in BENCHMARKS:
            if model == name or model == SP500:
                continue
            benchmark = paths[(name, 0 if name == SP500 else fee)]
            count = min(_verified_months(path), _verified_months(benchmark))
            expected = len(path.monthly)
            complete = count == expected and path.daily.nav_valid.all() and benchmark.daily.nav_valid.all()
            shared = dict(model_id=model, benchmark=name, cost_bps=fee, expected_months=expected,
                          verified_overlap_months=count, hac_lags=config.hac_lags)
            rows.append({**shared, "scope": "full_validation", "window_complete": complete,
                         "window_first": path.daily.date.iloc[0], "window_last": path.daily.date.iloc[-1],
                         **(_relative(path, benchmark, config) if complete else dict.fromkeys(fields, np.nan))})
            if count and not complete:
                left, right = _verified_prefix(path, count), _verified_prefix(benchmark, count)
                rows.append({**shared, "scope": "common_verified_prefix", "window_complete": True,
                             "window_first": left.daily.date.iloc[0], "window_last": left.daily.date.iloc[-1],
                             **_relative(left, right, config)})
    return pd.DataFrame(rows)


def _annual_table(paths, fee):
    rows = []
    for (model, cost), path in paths.items():
        if cost != (0 if model == SP500 else fee):
            continue
        for year, group in path.monthly.groupby(path.monthly.signal_date.dt.year):
            finite = group.net_return.notna()
            complete = finite.all()
            rows.append(dict(model_id=model, cost_bps=cost, signal_year=year, scheduled_months=len(group),
                             verified_months=int(finite.sum()), window_complete=complete,
                             entry_date=group.entry_date.min(), exit_date=group.exit_date.max(),
                             holding_period_return=np.prod(1 + group.net_return) - 1 if complete else np.nan))
    return pd.DataFrame(rows)


def _cost_table(paths, config):
    rows = []
    for model in dict.fromkeys(key[0] for key in paths if key[0] != SP500):
        scenarios = {fee: path for (strategy, fee), path in paths.items() if strategy == model}
        verified = min(map(_verified_months, scenarios.values()))
        if not verified:
            continue
        complete = verified == len(scenarios[0].monthly) and all(p.daily.nav_valid.all() for p in scenarios.values())
        if not complete:
            scenarios = {fee: _verified_prefix(path, verified) for fee, path in scenarios.items()}
        gross = scenarios[0]
        for fee, path in scenarios.items():
            rows.append(dict(model_id=model, cost_bps=fee, window_months=verified,
                             scope="full_validation" if complete else "matched_fee_prefix",
                             **_levels(path, gross, config, True)))
    return pd.DataFrame(rows, columns=None if rows else ["model_id", "cost_bps", "window_months", "scope", "net_cumulative_return"])


def _overlap(root, paths, config, model_ids):
    fee, fallback = config.main_cost_bps, config.fallback_delret
    target_maps, actual_maps = {}, {}
    for model in model_ids:
        folder = _folder(root, model, fee, fallback)
        targets, holdings = _read(folder / "targets.csv"), _read(folder / "holdings.csv")
        target_maps[model] = targets.loc[targets.target_weight.gt(0)].groupby("signal_date").permno.agg(set)
        daily = paths[(model, fee)].daily
        marked = holdings.date.isin(daily.loc[daily.nav_valid, "date"])
        actual = holdings.loc[marked & holdings.post_trade_weight.gt(1e-12)]
        actual_maps[model] = actual.groupby("signal_date").permno.agg(set)
    rows = []
    for left, right in combinations(model_ids, 2):
        dates = paths[(left, fee)].monthly.signal_date
        for signal in dates:
            target_left, target_right = target_maps[left].get(signal, set()), target_maps[right].get(signal, set())
            actual_left, actual_right = actual_maps[left].get(signal), actual_maps[right].get(signal)
            rows.append(dict(signal_date=signal, model_a=left, model_b=right, cost_bps=fee,
                             target_common_count=len(target_left & target_right),
                             target_left_count=len(target_left), target_right_count=len(target_right),
                             actual_common_count=len(actual_left & actual_right) if actual_left is not None and actual_right is not None else np.nan,
                             actual_left_count=len(actual_left) if actual_left is not None else np.nan,
                             actual_right_count=len(actual_right) if actual_right is not None else np.nan))
    return pd.DataFrame(rows)


def _rank_ic_active(rank_ic, paths, config, model_ids):
    fee = config.main_cost_bps
    rows = []
    for model in model_ids:
        months = paths[(model, fee)].monthly
        model_ic = rank_ic.loc[rank_ic.model_id.eq(model), ["signal_date", "rank_ic"]]
        if not model_ic.signal_date.isin(months.signal_date).all() or model_ic.signal_date.duplicated().any():
            raise ValueError("Rank IC must be unique per model validation signal.")
        matched = months[HOLDING_KEYS + ["net_return"]].merge(model_ic, on="signal_date", how="left", validate="1:1")
        matched["model_id"] = model
        for benchmark in BENCHMARKS:
            baseline = paths[(benchmark, 0 if benchmark == SP500 else fee)].monthly
            rows.append(matched.assign(benchmark=benchmark, cost_bps=fee,
                                       active_return=matched.net_return - baseline.net_return))
    return pd.concat(rows, ignore_index=True)


def _daily_chart_tables(paths, config):
    rows, turnover = [], []
    for (model, fee), path in paths.items():
        if fee not in (0, config.main_cost_bps):
            continue
        day = path.daily[["date", "nav", "nav_valid"]].copy()
        day["drawdown"] = day.nav.div(day.nav.cummax().clip(lower=1)).sub(1)
        day["cumulative_return"] = day.nav - 1
        if model not in BENCHMARKS and fee == config.main_cost_bps:
            benchmark = paths[("EW", fee)]
            matched = min(_verified_months(path), _verified_months(benchmark))
            day["cumulative_active_vs_ew"] = np.nan
            if matched:
                strategy_marks = _verified_prefix(path, matched).daily.set_index("date").nav
                benchmark_marks = _verified_prefix(benchmark, matched).daily.set_index("date").nav
                day["cumulative_active_vs_ew"] = day.date.map(strategy_marks.div(benchmark_marks).sub(1))
        rows.append(day.assign(model_id=model, cost_bps=fee))
        if fee == config.main_cost_bps and model != SP500:
            monthly = path.monthly[["signal_date", "entry_date", "turnover_half", "entry_nav"]].copy()
            monthly["turnover_half"] = monthly.turnover_half.where(monthly.entry_nav.notna())
            turnover.append(monthly.drop(columns="entry_nav").assign(model_id=model, cost_bps=fee))
    return pd.concat(rows, ignore_index=True), pd.concat(turnover, ignore_index=True)


def write_validation_report(replay_dir, rank_ic_path, *, config=None, plots=True):
    """Write extended metrics, matched-window diagnostics and figures for validation only."""
    root = Path(replay_dir)
    manifest = read_json(root / "manifest.json")
    if manifest.get("split") != "validation":
        raise ValueError("This report is restricted to validation replays.")
    config = config or StudyConfig()
    model_ids = tuple(model for model in RAW_IDS if model in manifest["model_ids"])
    fees = tuple(sorted(manifest["fee_bps"]))
    if model_ids != RAW_IDS or 0 not in fees or config.main_cost_bps not in fees:
        raise ValueError("Raw validation reporting requires M1, M2, M5, gross and main-fee replays.")
    paths = {(model, fee): _load_path(_folder(root, model, fee, config.fallback_delret))
             for model in (*model_ids, "EW") for fee in fees}
    reference = paths[(model_ids[0], 0)]
    paths[(SP500, 0)] = _market_path(reference)
    _check_alignment(reference, paths, config, exact_schedule=True)
    daily, turnover = _daily_chart_tables(paths, config)
    tables = {
        "performance_extended": performance_tables(paths, config),
        "benchmark_comparisons": comparison_table(paths, config),
        "annual_performance": _annual_table(paths, config.main_cost_bps),
        "cost_sensitivity_verified": _cost_table(paths, config),
        "portfolio_overlap_monthly": _overlap(root, paths, config, model_ids),
        "rank_ic_active_monthly": _rank_ic_active(_read(rank_ic_path), paths, config, model_ids),
        "validation_chart_daily": daily,
        "validation_chart_turnover_monthly": turnover,
    }
    for name, frame in tables.items():
        frame.to_csv(root / f"{name}.csv", index=False)
    if plots:
        from .validation_backtest_plots import write_validation_figures

        write_validation_figures(root, tables, config.main_cost_bps)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--rank-ic", required=True, type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    write_validation_report(args.replay_dir, args.rank_ic, plots=not args.tables_only)


if __name__ == "__main__":
    main()
