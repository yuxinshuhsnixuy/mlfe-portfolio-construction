"""Summarize audited validation strategies, benchmark windows and portfolio exposures."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .metrics import HOLDING_KEYS
from .pipeline import output_directory, read_json, write_json
from .validation_backtest_report import (
    SP500, _annual_table, _check_alignment, _cost_table, _folder, _levels, _load_path,
    _market_path, _read, _relative, _verified_months, _verified_prefix,
)


VALIDATION = Path("results/feature_v2_validation_v04")
REPLAY = Path("results/feature_v2_backtest_v04")
MARKET_SIZE = "signal_market_cap_usd"
R1_PANEL = Path("results/real_data_prepared_v04_r1/panel_full.csv")
RELATIVE_FIELDS = (
    "annualized_excess_return", "cagr_difference", "annualized_arithmetic_active_return",
    "tracking_error", "information_ratio", "monthly_active_win_rate",
    "mean_monthly_active_return", "monthly_active_hac_se", "monthly_active_hac_t",
)
RISK_FIELDS = (
    "gross_cagr", "net_cagr", "annualized_volatility", "sharpe", "sortino_ratio",
    "max_drawdown", "calmar_ratio", "monthly_win_rate", "mean_monthly_turnover_half",
    "annualized_turnover", "total_transaction_costs_initial_nav", "net_cumulative_return",
)
TARGET_IDS = tuple(f"{group}{number}" for group in "ABCD" for number in range(1, 4))
EXPOSURE_COLUMNS = ["signal_date", "permno", "ff12", MARKET_SIZE]
SECTOR_BUCKETS = [*(str(number) for number in range(1, 13)), "Unknown", "Non-equity residual"]
FILES_PER_PATH = ("daily.csv", "monthly.csv")


def _expected_months(config):
    return pd.period_range(config.validation_start, config.validation_end, freq="M")


def _complete(path, config):
    periods = pd.PeriodIndex(path.monthly.signal_date.dt.to_period("M"))
    return (periods.equals(_expected_months(config)) and path.monthly.nav_valid.all()
            and path.daily.nav_valid.all())


def _verified(path, count=None):
    available = _verified_months(path)
    count = available if count is None else count
    if not 0 <= count <= available:
        raise ValueError("Requested metrics extend beyond verified holding months.")
    return _verified_prefix(path, count) if count else None


def _assert_contiguous(path):
    periods = pd.PeriodIndex(path.monthly.signal_date.dt.to_period("M"))
    expected = pd.period_range(periods[0], periods[-1], freq="M")
    if (not periods.equals(expected)
            or not np.array_equal(path.monthly.entry_date.to_numpy()[1:], path.monthly.exit_date.to_numpy()[:-1])):
        raise ValueError("One replay segment must have consecutive and adjoining holding windows.")


def _portfolio_metrics(path, gross, config, space, segment):
    complete = _complete(path, config)
    shared = dict(**space, expected_validation_months=len(_expected_months(config)),
                  scheduled_months=len(path.monthly),
                  first_unverified_date=path.daily.loc[~path.daily.nav_valid, "date"].min())
    rows = []
    if segment == 1:
        rows.append(dict(**shared, scope="full_validation", window_complete=complete,
                         **_levels(path, gross, config, complete)))
    prefix = _verified(path)
    if prefix is not None and (not complete or segment != 1):
        count = len(prefix.monthly)
        gross_prefix = _verified(gross, count) if _verified_months(gross) >= count else None
        rows.append(dict(**shared, scope="verified_prefix" if segment == 1 else "verified_segment",
                         window_complete=True, **_levels(prefix, gross_prefix, config, True)))
    return rows


def _benchmark_metrics(path, benchmark, name, config, space, segment):
    count = min(_verified_months(path), _verified_months(benchmark))
    complete = _complete(path, config) and _complete(benchmark, config)
    shared = dict(**space, benchmark=name, expected_months=len(_expected_months(config)),
                  verified_overlap_months=count, hac_lags=config.hac_lags)
    rows = []
    if segment == 1:
        rows.append(dict(**shared, scope="full_validation", window_complete=complete,
                         window_first=path.daily.date.iloc[0], window_last=path.daily.date.iloc[-1],
                         **(_relative(path, benchmark, config) if complete else dict.fromkeys(RELATIVE_FIELDS, np.nan))))
    if count and (not complete or segment != 1):
        left, right = _verified(path, count), _verified(benchmark, count)
        rows.append(dict(**shared, scope="common_verified_prefix" if segment == 1 else "common_verified_segment",
                         window_complete=True, window_first=left.daily.date.iloc[0],
                         window_last=left.daily.date.iloc[-1], **_relative(left, right, config)))
    return rows


def drawdowns(daily):
    """Find the trough, its originating high-water mark and subsequent recovery."""
    nav = daily.nav.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(daily.date)
    if not len(nav) or not np.isfinite(nav).all():
        raise ValueError("Drawdown dates require a finite continuous wealth series.")
    values = np.r_[1.0, nav]
    peaks = np.maximum.accumulate(values)
    decline = values / peaks - 1
    trough = int(np.argmin(decline))
    if trough == 0:
        return dict(max_drawdown=float(decline[trough]), peak_date=pd.NaT, trough_date=pd.NaT,
                    recovery_date=pd.NaT, days_peak_to_trough=0, days_peak_to_recovery_or_end=0,
                    began_from_initial_capital=False, recovered=True)
    peak = int(np.flatnonzero(values[:trough + 1] == peaks[trough])[-1])
    recovered = np.flatnonzero(values[trough + 1:] >= values[peak])
    recovery = trough + 1 + int(recovered[0]) if len(recovered) else None
    peak_day = dates[max(peak - 1, 0)]
    trough_day = dates[trough - 1]
    last_day = dates[recovery - 1] if recovery is not None else dates[-1]
    return dict(max_drawdown=float(decline[trough]), peak_date=peak_day, trough_date=trough_day,
                recovery_date=last_day if recovery is not None else pd.NaT,
                days_peak_to_trough=(trough_day - peak_day).days,
                days_peak_to_recovery_or_end=(last_day - peak_day).days,
                began_from_initial_capital=peak == 0, recovered=recovery is not None)


def return_concentration(monthly):
    """Measure concentration using order-independent additive monthly log growth."""
    net = monthly.net_return.to_numpy(dtype=float)
    if not len(net) or not np.isfinite(net).all() or (net <= -1).any():
        raise ValueError("Contribution analysis requires finite monthly returns above -100%.")
    growth = np.log1p(net)
    absolute = np.abs(growth)
    total = absolute.sum()
    shares = absolute / total if total else np.zeros_like(absolute)
    high = np.argsort(-growth, kind="stable")
    low = np.argsort(growth, kind="stable")
    large = np.argsort(-absolute, kind="stable")
    stats = dict(
        months=len(net), total_log_return=growth.sum(), total_absolute_log_return=total,
        top_3_absolute_share=shares[large[:3]].sum(), top_5_absolute_share=shares[large[:5]].sum(),
        absolute_contribution_hhi=np.square(shares).sum(),
        best_3_months_log_contribution=growth[high[:3]].sum(),
        worst_3_months_log_contribution=growth[low[:3]].sum(),
    )
    records = []
    for selection, order in (("best", high), ("worst", low), ("largest_absolute", large)):
        for rank, index in enumerate(order[:5], 1):
            records.append({
                **monthly.iloc[index][HOLDING_KEYS + ["net_return"]].to_dict(),
                "selection": selection, "rank": rank, "log_return_contribution": growth[index],
                "fraction_of_absolute_log_return": shares[index] if total else np.nan,
            })
    return stats, records


def _exposure_inputs(source, config):
    # This read requests only contemporaneous classifications and signal-date capitalizations.
    crosswalk = pd.read_csv(source, usecols=EXPOSURE_COLUMNS, parse_dates=["signal_date"])
    crosswalk = crosswalk.loc[crosswalk.signal_date.dt.to_period("M").isin(_expected_months(config))]
    if crosswalk.duplicated(["signal_date", "permno"]).any():
        raise ValueError("Industry crosswalk has repeated signal-security keys.")
    return crosswalk.rename(columns={MARKET_SIZE: "crosswalk_cap_usd"})


def exposures(holdings, dates, crosswalk):
    """Summarize post-trade exposure on verified entry dates, preserving unknown holdings."""
    keys = ["signal_date", "permno"]
    marks = holdings.merge(dates[["signal_date", "entry_date"]], on="signal_date", how="inner", validate="m:1")
    marks = marks.loc[marks.date.eq(marks.entry_date) & marks.weight_verified.eq(True)
                      & marks.post_trade_weight.gt(1e-12)].copy()
    if marks.duplicated(keys).any():
        raise ValueError("Duplicate marked position per signal date and security.")
    marks = marks.merge(crosswalk, on=keys, how="left", validate="1:1")
    marks[MARKET_SIZE] = marks[MARKET_SIZE].where(marks[MARKET_SIZE].gt(0), marks.crosswalk_cap_usd)
    industry, market_cap = [], []
    marked_by_signal = dict(tuple(marks.groupby("signal_date", sort=True)))
    for signal in dates.signal_date:
        day = marked_by_signal.get(signal, marks.iloc[:0])
        weights = day.post_trade_weight.astype(float)
        known_sector = day.ff12.between(1, 12, inclusive="both")
        labels = day.ff12.where(known_sector).astype("Int64").astype("string").fillna("Unknown")
        by_sector = weights.groupby(labels).sum().reindex(SECTOR_BUCKETS, fill_value=0.0)
        residual = 1 - weights.sum()
        if residual < -1e-9:
            raise ValueError("Verified post-trade equity weights exceed total portfolio capital.")
        by_sector.loc["Non-equity residual"] = max(residual, 0.0)
        industry.extend(dict(signal_date=signal, ff12=label, weight=weight)
                        for label, weight in by_sector.items())
        valid = day[MARKET_SIZE].gt(0) & np.isfinite(day[MARKET_SIZE])
        market_value, size_weights = day.loc[valid, MARKET_SIZE], weights.loc[valid]
        market_cap.append(dict(
            signal_date=signal, holdings=int(len(day)), equity_weight=weights.sum(),
            known_market_cap_weight=size_weights.sum(),
            known_industry_weight=weights.loc[known_sector].sum(),
            weighted_market_cap_usd=np.average(market_value, weights=size_weights) if valid.any() else np.nan,
            weighted_log_market_cap=np.average(np.log(market_value), weights=size_weights) if valid.any() else np.nan,
            median_market_cap_usd=market_value.median(),
        ))
    return pd.DataFrame(industry), pd.DataFrame(market_cap), marks


def portfolio_overlap(left, right, left_targets, right_targets, common_dates):
    """Compare actual post-trade equity positions and target names at the same rebalance."""
    keys = ["signal_date", "permno"]
    both = (left[keys + ["post_trade_weight"]]
            .merge(right[keys + ["post_trade_weight"]], on=keys, how="outer", suffixes=("_left", "_right"),
                   validate="1:1"))
    weight_names = ["post_trade_weight_left", "post_trade_weight_right"]
    both[weight_names] = both[weight_names].fillna(0)
    left_target = left_targets.loc[left_targets.target_weight.gt(0)].groupby("signal_date").permno.agg(set)
    right_target = right_targets.loc[right_targets.target_weight.gt(0)].groupby("signal_date").permno.agg(set)
    rows = []
    by_date = dict(tuple(both.groupby("signal_date")))
    for date in common_dates:
        positions = by_date.get(date)
        left_set, right_set = left_target.get(date, set()), right_target.get(date, set())
        n_left, n_right = len(left_set), len(right_set)
        target_count = len(left_set & right_set)
        row = dict(signal_date=date, target_left_count=n_left, target_right_count=n_right,
                   target_common_count=target_count,
                   target_jaccard=target_count / len(left_set | right_set) if n_left or n_right else np.nan,
                   actual_count_left=0, actual_count_right=0, actual_count_common=0,
                   actual_jaccard=np.nan, actual_weight_overlap=0.0)
        if positions is not None:
            present = positions[weight_names].gt(0)
            counts = present.sum()
            shared = int(present.all(axis=1).sum())
            union = int(present.any(axis=1).sum())
            row.update(actual_count_left=int(counts.iloc[0]), actual_count_right=int(counts.iloc[1]),
                       actual_count_common=shared, actual_jaccard=shared / union if union else np.nan,
                       actual_weight_overlap=float(positions[weight_names].min(axis=1).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def _relative_paths(root, cohort, segment):
    path = root / "replays" / cohort
    return path if segment == 1 else path / "segments" / f"block_{segment:02d}"


def _collect_block(root, cohort, segment, audit, crosswalk, config):
    folder = _relative_paths(root, cohort, segment)
    manifest_path = folder / "manifest.json"
    manifest = read_json(manifest_path)
    fees = sorted(manifest["fee_bps"])
    ids = [*manifest["model_ids"], f"EW_{cohort}"]
    required = {(model, fee) for model in ids for fee in fees}
    actual = set(zip(audit.model_id, audit.cost_bps))
    if (manifest.get("split") != "validation" or not manifest.get("require_verified_settlements")
            or manifest.get("rank_weight") or fees != list(config.cost_bps)
            or actual != required or len(audit) != len(required) or not audit.status.eq("pass").all()):
        raise ValueError(f"The audit does not certify the expected validation fee grid for {cohort}/{segment}.")
    origins = {key: _folder(folder, *key, config.fallback_delret) for key in sorted(required)}
    paths = {key: _load_path(path_folder) for key, path_folder in origins.items()}
    input_paths = [manifest_path, *(origin / name for origin in origins.values() for name in FILES_PER_PATH)]
    reference = next(iter(paths.values()))
    _assert_contiguous(reference)
    _check_alignment(reference, paths, config, exact_schedule=False)
    for key, path in paths.items():
        observed = audit.loc[audit.model_id.eq(key[0]) & audit.cost_bps.eq(key[1]), "verified_months"].item()
        if _verified_months(path) != observed:
            raise ValueError(f"Reported and independently masked month counts differ for {cohort}/{segment}/{key}.")
    paths[(SP500, 0)] = _market_path(reference)
    space = dict(cohort=cohort, segment=segment)
    rows, frames = defaultdict(list), defaultdict(list)
    checked_holdings, targets, verified_dates = {}, {}, {}
    for (model, fee), path in paths.items():
        ids = dict(**space, model_id=model, cost_bps=fee)
        gross = paths[(model, 0)]
        rows["performance_extended"].extend(_portfolio_metrics(path, gross, config, ids, segment))
        months = path.monthly.copy()
        for column in ("turnover_half", "turnover_two_sided", "traded_notional", "cost"):
            months[column] = months[column].where(months.nav_valid)
        frames["monthly_returns"].append(months.assign(**ids))
        if model not in (SP500, f"EW_{cohort}"):
            for name in (f"EW_{cohort}", SP500):
                base = paths[(name, 0 if name == SP500 else fee)]
                rows["benchmark_comparisons"].extend(_benchmark_metrics(path, base, name, config, ids, segment))
        prefix = _verified(path)
        if prefix is None:
            continue
        marks = prefix.daily[["date", "nav", "net_return", "nav_valid"]].copy()
        marks["drawdown"] = marks.nav.div(marks.nav.cummax().clip(lower=1)).sub(1)
        frames["strategy_nav_paths"].append(marks.assign(**ids, verified_months=len(prefix.monthly)))
        rows["max_drawdown_periods"].append(dict(**ids, **drawdowns(prefix.daily)))
        concentration, details = return_concentration(prefix.monthly)
        rows["return_concentration"].append(dict(**ids, **concentration))
        rows["extreme_month_contributions"].extend(dict(**ids, **detail) for detail in details)
        if fee != config.main_cost_bps or model == SP500:
            continue
        path_folder = origins[(model, fee)]
        holdings_file = path_folder / "holdings.csv"
        held = _read(holdings_file)
        input_paths.append(holdings_file)
        industry, size, positions = exposures(held, prefix.monthly, crosswalk)
        frames["industry_exposure_monthly"].append(industry.assign(**ids))
        frames["market_cap_exposure_monthly"].append(size.assign(**ids))
        if model != f"EW_{cohort}":
            checked_holdings[model] = positions
            targets_file = path_folder / "targets.csv"
            targets[model] = _read(targets_file)
            input_paths.append(targets_file)
            verified_dates[model] = prefix.monthly.signal_date
    annual = _annual_table(paths, config.main_cost_bps)
    annual["full_scope_signal_months"] = annual.signal_year.map(pd.Series(_expected_months(config).year).value_counts())
    annual["full_scope_year_complete"] = annual.verified_months.eq(annual.full_scope_signal_months)
    frames["annual_performance"].append(annual.assign(**space))
    cost = _cost_table(paths, config)
    if reference.monthly.shape[0] != len(_expected_months(config)):
        cost["scope"] = cost.scope.replace("full_validation", "matched_fee_segment")
    frames["cost_sensitivity_verified"].append(cost.assign(**space))
    return paths, rows, frames, (checked_holdings, targets, verified_dates), input_paths


def _pair_metrics(pair, paths, config, segment):
    rows = []
    for fee in config.cost_bps:
        left, right = [paths[(model, fee)] for model in (pair["left_id"], pair["right_id"])]
        count = min(_verified_months(left), _verified_months(right))
        checked = dict(**pair, cost_bps=fee, segment=segment, common_verified_months=count)
        if not count:
            rows.append(checked)
            continue
        levels = {}
        for side in ("left", "right"):
            model = pair[f"{side}_id"]
            net = _verified(paths[(model, fee)], count)
            gross = paths[(model, 0)]
            gross = _verified(gross, count) if _verified_months(gross) >= count else None
            levels[side] = _levels(net, gross, config, True)
        rows.append(dict(
            **checked, window_first=left.monthly.entry_date.iloc[0],
            window_last=left.monthly.exit_date.iloc[count - 1],
            **{f"{side}_{field}": levels[side][field] for side in levels for field in RISK_FIELDS},
            **{f"delta_{field}": levels["left"][field] - levels["right"][field] for field in RISK_FIELDS},
        ))
    return rows


def _append_overlaps(frames, pairs, holdings, targets, verified_dates, cohort, segment, fee):
    for left, right in sorted(pairs):
        if left not in holdings or right not in holdings:
            continue
        dates = pd.DatetimeIndex(verified_dates[left]).intersection(verified_dates[right])
        if len(dates):
            comparison = portfolio_overlap(holdings[left], holdings[right], targets[left], targets[right], dates)
            frames["portfolio_overlap_monthly"].append(comparison.assign(
                cohort=cohort, segment=segment, model_a=left, model_b=right, cost_bps=fee))


def analyze(replay, validation, destination, panel=R1_PANEL):
    """Create shareable portfolio aggregates exclusively from settlement-audited replay paths."""
    config = StudyConfig()
    audit_path = replay / "replay_invariants.csv"
    pair_path = validation / "Pair_Matrix.csv"
    rollup_path = replay / "replay_manifest.json"
    initial_audit_digest = file_sha256(audit_path)
    inputs = [audit_path, pair_path, panel]
    if rollup_path.is_file():
        rollup = read_json(rollup_path)
        if (rollup["split"] != "validation"
                or rollup["output_sha256"][audit_path.name] != initial_audit_digest):
            raise ValueError("The replay rollup does not certify the supplied path audit.")
        inputs.append(rollup_path)
    audit = pd.read_csv(audit_path, float_precision="round_trip")
    audit = audit.loc[audit.fallback_delret.eq(config.fallback_delret)]
    pairs = pd.read_csv(pair_path)
    crosswalk = _exposure_inputs(panel, config)
    if audit.empty:
        raise ValueError("No audited validation paths were found.")
    records, frames = defaultdict(list), defaultdict(list)
    targets, holdings, verified_dates = {}, {}, {}
    for (cohort, segment), group in audit.groupby(["cohort", "segment"], sort=True):
        paths, rows, block_tables, checks, read_paths = _collect_block(
            replay, cohort, int(segment), group, crosswalk, config)
        inputs.extend(read_paths)
        selected = pairs.loc[pairs.cohort.eq(cohort)].to_dict("records")
        overlap_pairs = set()
        for pair in selected:
            if all((pair[side], 0) in paths for side in ("left_id", "right_id")):
                rows["matched_pair_performance"].extend(_pair_metrics(pair, paths, config, int(segment)))
                overlap_pairs.add(tuple(sorted((pair["left_id"], pair["right_id"]))))
        for key, values in rows.items():
            records[key].extend(values)
        for key, values in block_tables.items():
            frames[key].extend(values)
        positions, desired, usable = checks
        _append_overlaps(frames, overlap_pairs, positions, desired, usable, cohort, int(segment), config.main_cost_bps)
        if segment == 1:
            for model in set(positions) & set(TARGET_IDS):
                holdings[model], targets[model], verified_dates[model] = positions[model], desired[model], usable[model]
    target_pairs = {pair for pair in combinations(TARGET_IDS, 2) if pair[0][-1] == pair[1][-1]}
    _append_overlaps(frames, target_pairs, holdings, targets, verified_dates,
                     "target_pool_intersection", 1, config.main_cost_bps)
    tables = {key: pd.DataFrame(values) for key, values in records.items()}
    tables.update({key: pd.concat(values, ignore_index=True) for key, values in frames.items()})
    overlap = tables.get("portfolio_overlap_monthly")
    if overlap is not None:
        groups = ["cohort", "segment", "cost_bps", "model_a", "model_b"]
        tables["portfolio_overlap_summary"] = overlap.groupby(groups, as_index=False).agg(
            months=("signal_date", "size"), average_target_names_overlap=("target_common_count", "mean"),
            average_target_jaccard=("target_jaccard", "mean"), average_actual_names_overlap=("actual_count_common", "mean"),
            average_actual_jaccard=("actual_jaccard", "mean"),
            average_actual_weight_overlap=("actual_weight_overlap", "mean"),
        )
    if file_sha256(audit_path) != initial_audit_digest:
        raise ValueError("The replay audit changed while the summary was being built.")
    with output_directory(destination) as output:
        for name, frame in tables.items():
            frame.to_csv(output / f"{name}.csv", index=False)
        write_json(output / "manifest.json", {
            "stage": "feature_v2_economics", "split": "validation", "fees_bps": list(config.cost_bps),
            "main_fee_bps": config.main_cost_bps,
            "scope": "No block is stitched across a missing signal month or an unverified wealth mark.",
            "industry": "Signal-date FF12. Unknown and non-equity residual reported separately.",
            "return_concentration": "Additive monthly log growth. Positive, negative and absolute extremes.",
            "historical_snapshot_strict_point_in_time": False,
            "inputs_sha256": {path.as_posix(): file_sha256(path) for path in inputs},
            "outputs_sha256": {path.name: file_sha256(path) for path in sorted(output.iterdir())},
        })
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--panel", type=Path, default=R1_PANEL)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    tables = analyze(args.replay, args.validation, args.out or args.replay / "analysis", args.panel)
    results = tables["performance_extended"]
    display = results.loc[results.model_id.isin(TARGET_IDS) & results.cost_bps.eq(5)
                          & results.window_complete, ["model_id", "scope", "valid_months", "net_cagr", "sharpe"]]
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()
