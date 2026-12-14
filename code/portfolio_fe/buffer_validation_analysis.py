"""Summarize verified fixed-prediction ranking-buffer replays."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import load_config
from .data import file_sha256
from .metrics import HOLDING_KEYS, hac_mean
from .pipeline import output_directory, read_json, write_json
from .validation_backtest_report import (
    _check_alignment, _folder, _levels, _load_path, _market_path, _read,
    _verified_months, _verified_prefix, comparison_table, performance_tables,
)


MODELS = ("E1", "E2", "E3")
RULES = {"50_50": 50, "50_60": 60, "50_80": 80}
BASE_RULE = "50_50"
BENCHMARK_IDS = ("EW", "SP500_TR")
TRADE_KINDS = ("buy", "sell")
TERMINAL_KINDS = ("delisting", "estimated_delisting")
TURNOVER_TYPES = ("initial_build", "membership_change", "weight_rebalance")
POSITION_EPSILON = 1e-12
Z_95 = NormalDist().inv_cdf(0.975)
PERFORMANCE_FIELDS = (
    "net_cumulative_return", "net_cagr", "annualized_volatility", "sharpe",
    "sortino_ratio", "max_drawdown", "calmar_ratio", "monthly_win_rate",
    "mean_monthly_turnover_half", "annualized_turnover", "total_transaction_costs_initial_nav",
)


def _run_folder(replay, model, rule, fee):
    return replay / "runs" / f"{model}_{RULES[rule]}" / f"{fee:g}bps"


def _report_key(model, rule):
    return f"{model}:{rule}"


def _decode_paths(table):
    keys = table.model_id.str.split(":", n=1, expand=True).reindex(columns=[0, 1])
    return table.assign(model_id=keys[0], rule=keys[1].str.replace("_", "/")).copy()


def _window(path, count):
    months = len(path.monthly)
    return {
        "scheduled_months": months, "verified_months": count,
        "scope": "full_validation" if count == months else "common_verified_prefix",
        "first_entry_date": path.monthly.entry_date.iloc[0] if count else pd.NaT,
        "last_exit_date": path.monthly.exit_date.iloc[count - 1] if count else pd.NaT,
    }


def _checked_paths(replay, archived, config):
    manifest = read_json(replay / "manifest.json")
    reference_path = archived / "manifest.json"
    reference = read_json(reference_path)
    if (reference["split"] != "validation" or reference.get("rank_weight")
            or not reference.get("require_verified_settlements")
            or set(reference["model_ids"]) != set(MODELS) or set(reference["fee_bps"]) != set(config.cost_bps)):
        raise ValueError("Expected the strict E1–E3 validation archive and frozen fees.")
    if (manifest["split"] != "validation" or manifest["refits"] != 0 or manifest["primary_limit"] != 80
            or manifest.get("buffer_variants", RULES) != RULES
            or manifest["source_archive"] != file_sha256(reference_path)):
        raise ValueError("The buffer replay must reuse the sealed validation archive without refitting.")
    input_hashes = set(manifest["inputs"].values())
    if not {reference["predictions_sha256"], reference["prepared_manifest_sha256"]} <= input_hashes:
        raise ValueError("Buffer and archived E replays disagree on predictions or preparation.")
    recorded = {name.replace("\\", "/"): value for name, value in manifest["outputs"].items()}
    paths, folders = {}, {}
    for model in MODELS:
        for rule in RULES:
            for fee in config.cost_bps:
                key = _report_key(model, rule), fee
                folder = _run_folder(replay, model, rule, fee)
                folders[key] = folder
                for name in ("daily.csv", "monthly.csv", "holdings.csv", "trades_and_events.csv", "targets.csv"):
                    path = folder / name
                    suffix = str(path.relative_to(replay))
                    if file_sha256(path) != recorded[suffix.replace("\\", "/")]:
                        raise ValueError(f"Replay artifact has changed: {path}.")
                paths[key] = _load_path(folder)
    for fee in config.cost_bps:
        source = _folder(archived, "EW", fee, config.fallback_delret)
        regenerated = _folder(replay, "EW", fee, config.fallback_delret)
        if regenerated.is_dir():
            for name in ("daily.csv", "monthly.csv"):
                pd.testing.assert_frame_equal(_read(regenerated / name), _read(source / name), check_exact=True)
            source = regenerated
        paths["EW", fee] = _load_path(source)
    primary = paths[_report_key(MODELS[0], BASE_RULE), 0]
    paths["SP500_TR", 0] = _market_path(primary)
    _check_alignment(primary, paths, config, exact_schedule=True)
    return paths, folders


def _reconciled_baseline(folders, archive, config):
    rows = []
    for model in MODELS:
        for fee in config.cost_bps:
            regenerated = folders[_report_key(model, BASE_RULE), fee]
            reference = _folder(archive, model, fee, config.fallback_delret)
            for name in ("daily.csv", "monthly.csv", "holdings.csv", "trades_and_events.csv", "targets.csv"):
                actual, expected = _read(regenerated / name), _read(reference / name)
                if name == "holdings.csv":
                    expected = expected.drop(columns="signal_market_cap_usd", errors="ignore")
                    actual = actual.drop(columns="signal_market_cap_usd", errors="ignore")
                if name in ("holdings.csv", "targets.csv"):
                    actual, expected = (frame.sort_values(["signal_date", "permno"], ignore_index=True)
                                        for frame in (actual, expected))
                pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                              rtol=1e-11, atol=1e-12)
                rows.append({"model_id": model, "cost_bps": fee, "artifact": name,
                             "rows_checked": len(actual), "reproduced": True})
    return pd.DataFrame(rows)


def _verified_ledger(ledger, monthly):
    if monthly.empty:
        return ledger.iloc[:0].copy()
    cut = ledger.loc[ledger.signal_date.isin(monthly.signal_date)
                     & ledger.date.between(monthly.entry_date.iloc[0], monthly.exit_date.iloc[-1])].copy()
    if not cut.weight_verified.eq(True).all() or cut.kind.isin(("unresolved_return", "unresolved_delisting")).any():
        raise ValueError("A purportedly verified holding window contains an unresolved event.")
    return cut


def executed_turnover(ledger, monthly):
    """Attribute traded notional and fees using actual stock values around each execution."""
    if monthly.empty:
        return pd.DataFrame()
    rows = _verified_ledger(ledger, monthly)
    trades = rows.loc[rows.kind.isin(TRADE_KINDS)].copy()
    actual_dates = trades.signal_date.map(monthly.set_index("signal_date").entry_date)
    if not trades.date.eq(actual_dates).all():
        raise ValueError("An execution occurs away from its scheduled rebalance close.")
    first = trades.date.eq(monthly.entry_date.iloc[0])
    crossing = trades.value_before.le(POSITION_EPSILON) | trades.value_after.le(POSITION_EPSILON)
    trades["segment"] = np.select([first, crossing], TURNOVER_TYPES[:2], default=TURNOVER_TYPES[-1])
    attributed = pd.DataFrame(monthly[HOLDING_KEYS]).set_index("signal_date")
    for kind in TURNOVER_TYPES:
        groups = trades.loc[trades.segment.eq(kind)].groupby("signal_date")
        for field, source in (("notional", "amount"), ("cost", "cost")):
            attributed[f"{kind}_{field}"] = groups[source].sum().reindex(attributed.index, fill_value=0)
        attributed[f"{kind}_trade_count"] = groups.amount.apply(
            lambda values: values.gt(POSITION_EPSILON).sum()).reindex(attributed.index, fill_value=0)
        attributed[f"{kind}_turnover_half"] = attributed[f"{kind}_notional"] / (2 * monthly.set_index("signal_date").entry_nav)
    for field, original in (("notional", "traded_notional"), ("cost", "cost"), ("turnover_half", "turnover_half")):
        attributed[f"total_{field}"] = attributed[[f"{kind}_{field}" for kind in TURNOVER_TYPES]].sum(axis=1)
        np.testing.assert_allclose(attributed[f"total_{field}"], monthly[original], rtol=1e-11, atol=1e-12)
    return attributed.reset_index()


def holding_spells(ledger, monthly, holdings):
    """Follow actual open/close transitions and stock deliveries within a verified prefix."""
    if monthly.empty:
        return pd.DataFrame(columns=["permno", "first_close", "last_close", "days", "exit_type", "right_censored"])
    rows = _verified_ledger(ledger, monthly)
    last = monthly.exit_date.iloc[-1]
    positions, spells = {}, []

    def finish(permno, date, exit_type):
        start = positions.pop(permno)
        spells.append({"permno": permno, "first_close": start, "last_close": date,
                       "days": (date - start).days, "exit_type": exit_type,
                       "right_censored": exit_type == "window_end"})

    trusted_batch = holdings.loc[holdings.signal_date.isin(monthly.signal_date) & holdings.weight_verified.eq(True)]
    held_at_entry = trusted_batch.loc[trusted_batch.holding_value.gt(POSITION_EPSILON)]
    expected = {date: set(group.permno) for date, group in held_at_entry.groupby("date")}
    events = {date: group for date, group in rows.groupby("date", sort=True)}
    # A marked terminal predecessor leaves before any same-close stock delivery or rebalance.
    for date in pd.DatetimeIndex(list(events) + list(monthly.entry_date)).unique().sort_values():
        daily = events.get(date, rows.iloc[:0])
        terminal = daily.loc[daily.kind.isin(TERMINAL_KINDS)]
        for event in terminal.itertuples(index=False):
            if event.permno in positions:
                finish(event.permno, date, "corporate_action")
        for event in terminal.itertuples(index=False):
            if pd.notna(event.successor) and event.successor_value > POSITION_EPSILON:
                positions.setdefault(int(event.successor), date)
        for fill in daily.loc[daily.kind.isin(TRADE_KINDS)].itertuples(index=False):
            if fill.value_after > POSITION_EPSILON:
                if fill.permno not in positions and fill.kind != "buy":
                    raise ValueError("Holding spell has a sale without an earlier actual opening.")
                positions.setdefault(fill.permno, date)
            elif fill.permno in positions:
                finish(fill.permno, date, "sale")
        if date in expected and set(positions) != expected[date]:
            raise ValueError(f"Holding spells do not reconcile to the actual portfolio on {date:%Y-%m-%d}.")
    for permno in sorted(positions):
        finish(permno, last, "window_end")
    return pd.DataFrame(spells, columns=["permno", "first_close", "last_close", "days", "exit_type", "right_censored"])


def _spell_summary(spells):
    return {
        "observed_spells": len(spells), "completed_spells": int((~spells.right_censored.astype(bool)).sum()),
        "right_censored_spells": int(spells.right_censored.sum()),
        "mean_observed_calendar_days": spells.days.mean(), "median_observed_calendar_days": spells.days.median(),
        "mean_completed_calendar_days": spells.loc[~spells.right_censored.astype(bool), "days"].mean(),
    }


def _monthly_delta(candidate, baseline, lags):
    if not candidate[HOLDING_KEYS].equals(baseline[HOLDING_KEYS]):
        raise ValueError("Monthly strategy return differences require identical holding intervals.")
    change = candidate.net_return - baseline.net_return
    stats = hac_mean(change, candidate.signal_date, lags=lags)
    mean, se = stats["mean"], stats["hac_se"]
    return {
        "mean_monthly_net_return_delta": mean, "hac_se": se, "hac_t": stats["t_stat"],
        "hac_ci_lower_95": mean - Z_95 * se, "hac_ci_upper_95": mean + Z_95 * se,
        "hac_lags": lags, "hac_observations": stats["observations"],
    }


def _trade_summary(trades):
    outputs = {}
    for kind in TURNOVER_TYPES:
        outputs[f"{kind}_half_turnover"] = trades[f"{kind}_turnover_half"].mean() if len(trades) else np.nan
        for field in ("cost", "trade_count", "notional"):
            outputs[f"{kind}_{field}"] = trades[f"{kind}_{field}"].sum() if len(trades) else np.nan
    return outputs


def _detail_tables(paths, folders, config, matched_count):
    trades, spells, path_summary, comparable_details = [], [], [], {}
    for model in MODELS:
        for rule in RULES:
            for fee in config.cost_bps:
                key = _report_key(model, rule), fee
                path = paths[key]
                ledger = _read(folders[key] / "trades_and_events.csv")
                holdings = _read(folders[key] / "holdings.csv")
                prefix = _verified_months(path)
                for label, count in (("available", prefix), ("matched", matched_count)):
                    if label == "matched" and count == prefix:
                        comparable_details[key] = detail
                        continue
                    monthly = path.monthly.iloc[:count]
                    trade, exposure = executed_turnover(ledger, monthly), holding_spells(ledger, monthly, holdings)
                    detail = {**_trade_summary(trade), **_spell_summary(exposure)}
                    shared = {"model_id": model, "rule": rule.replace("_", "/"), "cost_bps": fee,
                              "trade_window": label, **_window(path, count)}
                    path_summary.append({**shared, **detail})
                    trades.append(trade.assign(**shared))
                    spells.append(exposure.assign(**shared))
                    if label == "matched":
                        comparable_details[key] = detail
    return {
        "buffer_trade_decomposition_monthly": pd.concat(trades, ignore_index=True),
        "buffer_execution_summary": pd.DataFrame(path_summary),
        "buffer_holding_spells": pd.concat(spells, ignore_index=True),
    }, comparable_details


def _paired_tables(paths, details, config, count):
    rows, monthly_rows, chart_rows = [], [], []
    for model in MODELS:
        for rule in RULES:
            for fee in config.cost_bps:
                if rule == BASE_RULE:
                    continue
                left = _report_key(model, rule)
                right = _report_key(model, BASE_RULE)
                fields = {"model_id": model, "rule": rule.replace("_", "/"), "cost_bps": fee,
                          **_window(paths[left, fee], count)}
                if not count:
                    rows.append(fields)
                    continue
                candidate, baseline, candidate_gross, baseline_gross = (
                    _verified_prefix(paths[key], count) for key in ((left, fee), (right, fee), (left, 0), (right, 0))
                )
                left_levels = _levels(candidate, candidate_gross, config, True)
                right_levels = _levels(baseline, baseline_gross, config, True)
                stats = _monthly_delta(candidate.monthly, baseline.monthly, config.hac_lags)
                for attribute in PERFORMANCE_FIELDS:
                    fields[f"buffer_{attribute}"] = left_levels[attribute]
                    fields[f"baseline_{attribute}"] = right_levels[attribute]
                    fields[f"delta_{attribute}"] = left_levels[attribute] - right_levels[attribute]
                for segment in (*TURNOVER_TYPES, "mean_observed_calendar_days"):
                    attributes = [f"{segment}_{field}" for field in ("half_turnover", "cost", "trade_count")] \
                        if segment in TURNOVER_TYPES else [segment]
                    for attribute in attributes:
                        fields[f"buffer_{attribute}"] = details[left, fee][attribute]
                        fields[f"baseline_{attribute}"] = details[right, fee][attribute]
                rhs_turnover = right_levels["mean_monthly_turnover_half"]
                gross_delta = left_levels["gross_cagr"] - right_levels["gross_cagr"]
                fee_tailwind = right_levels["gross_minus_net_cagr"] - left_levels["gross_minus_net_cagr"]
                rows.append({**fields, **stats,
                             "relative_half_turnover_reduction": 1 - left_levels["mean_monthly_turnover_half"] / rhs_turnover
                             if rhs_turnover > 0 else np.nan,
                             "fees_saved_initial_nav": -fields["delta_total_transaction_costs_initial_nav"],
                             "zero_fee_cagr_delta": gross_delta, "zero_fee_opportunity_cost_cagr": -gross_delta,
                             "cagr_cost_drag_reduction": fee_tailwind})
                left_month, right_month = candidate.monthly, baseline.monthly
                monthly_rows.append(left_month[HOLDING_KEYS].assign(
                    model_id=model, rule=rule.replace("_", "/"), cost_bps=fee,
                    buffer_net_return=left_month.net_return, baseline_net_return=right_month.net_return,
                    net_return_delta=left_month.net_return - right_month.net_return,
                    buffer_half_turnover=left_month.turnover_half, baseline_half_turnover=right_month.turnover_half,
                    buffer_cost=left_month.cost, baseline_cost=right_month.cost,
                ))
    if count:
        for (key, fee), path in paths.items():
            if key in BENCHMARK_IDS or fee != config.main_cost_bps:
                continue
            model_id, rule = key.split(":")
            path = _verified_prefix(path, count)
            chart_rows.append(path.daily[["date", "nav"]].assign(model_id=model_id, rule=rule.replace("_", "/"),
                cost_bps=fee, cumulative_return=path.daily.nav - 1,
                drawdown=path.daily.nav.div(path.daily.nav.cummax().clip(lower=1)) - 1))
    return {
        "buffer_paired_performance": pd.DataFrame(rows),
        "buffer_paired_monthly": pd.concat(monthly_rows, ignore_index=True) if monthly_rows else pd.DataFrame(),
        "buffer_matched_daily_curves": pd.concat(chart_rows, ignore_index=True) if chart_rows else pd.DataFrame(),
    }


def analyze_buffer(replay, archive, out, config, *, plots=True):
    paths, folders = _checked_paths(replay, archive, config)
    comparison_count = min(_verified_months(path) for (key, _), path in paths.items() if key not in BENCHMARK_IDS)
    tables = {"buffer_performance_extended": _decode_paths(performance_tables(paths, config)),
              "buffer_benchmark_comparisons": _decode_paths(comparison_table(paths, config)),
              "buffer_50_50_reproduction": _reconciled_baseline(folders, archive, config)}
    trade_tables, details = _detail_tables(paths, folders, config, comparison_count)
    tables.update(trade_tables)
    tables.update(_paired_tables(paths, details, config, comparison_count))
    with output_directory(out) as staging:
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False)
        if plots:
            from .buffer_validation_plots import write_figures

            write_figures(staging / "figures", tables, config.main_cost_bps)
        write_json(staging / "manifest.json", {
            "split": "validation", "predictions_retrained": 0, "portfolio_rules": RULES,
            "cost_bps": config.cost_bps, "main_cost_bps": config.main_cost_bps,
            "common_verified_months_all_strategy_paths": comparison_count,
            "return_delta_inference": "HAC(3) Bartlett with 95% normal-approximation intervals on common months",
            "input_manifests_sha256": {path.as_posix(): file_sha256(path) for path in
                                       (replay / "manifest.json", archive / "manifest.json")},
            "artifact_sha256": {path.relative_to(staging).as_posix(): file_sha256(path) for path in
                                sorted(staging.rglob("*")) if path.is_file()},
        })
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("results/buffer_validation_backtest_v04"))
    parser.add_argument("--archive", type=Path, default=Path("results/engineered_validation_backtest_v04"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    output = args.out if args.out is not None else args.replay / "analysis"
    analyze_buffer(args.replay, args.archive, output, load_config(args.config), plots=not args.no_plots)


if __name__ == "__main__":
    main()
