"""Audit saved validation paths against the frozen inputs and settlement ledgers."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from results.raw_validation_backtest_v04_r1.verify_replay_invariants import (
    DATE_GRID,
    KEYS,
    TOLERANCE,
    benchmark_reference,
    check_digest,
    csv,
    expected_targets,
    read_json,
    relative_path,
    require,
    verify_path,
)

from .data import load_market
from .returns import MarketEngine
from .settlement import add_successor_history, read_settlements


RESULTS = Path("results")
R1 = RESULTS / "real_data_prepared_v04_r1"
APPROVED = RESULTS / "raw_validation_backtest_v04_r1" / "manifest.json"
ENGINEERED = RESULTS / "engineered_validation_backtest_v04"
VALUATION = RESULTS / "valuation_validation_v04"
BUFFER_TUNE = RESULTS / "engineered_validation_v04" / "tune"
FEES = [0, 5, 10, 25]
VALUATION_MODELS = {"V1", "V2", "V3", "V4", "V5", "V6"}
BUFFER_MODELS = {"E1", "E2", "E3"}
BUFFER_LIMITS = (50, 60, 80)
PROXY_FILE = "valuation_monthly_compustat_sec_proxy.csv.gz"


def _verify_source(root, phase, prepared, tuned, mode):
    valuation = mode == "valuation"
    panel_file = "panel_valuation.csv" if valuation else "panel_full.csv"
    expected_models = VALUATION_MODELS if valuation else BUFFER_MODELS
    release_path = (phase if valuation else root / ENGINEERED) / "manifest.json"
    release = read_json(release_path)
    require(release["split"] == "validation", "Only validation paths can be audited here")
    require(release["require_verified_settlements"] and not release.get("rank_weight", False),
            "Expected strict settlement evidence and equal weights")
    require(release["fee_bps"] == FEES, "The four approved fees must be present")
    require(set(release["model_ids"]) == expected_models, "Unexpected model coverage")
    require(release["stage"] == "replay", "Expected a standard replay release")
    if not valuation:
        buffer = read_json(phase / "manifest.json")
        require(buffer["split"] == "validation" and buffer["refits"] == 0 and buffer["primary_limit"] == 80,
                "The buffer release must reuse forecasts in the original validation window")
        require(buffer["buffer_variants"] == {f"50_{limit}": limit for limit in BUFFER_LIMITS}
                and set(buffer["model_ids"]) == expected_models and buffer["fee_bps"] == FEES,
                "Buffer strategies or fees differ from the approved design")
        for key in ("prepared_manifest_sha256", "prediction_manifest_sha256", "predictions_sha256",
                    "supplemental_evidence"):
            require(buffer[key] == release[key], f"Buffer manifest and archived replay differ in {key}")
        check_digest(release_path, buffer["source_archive"])
        for name, checksum in buffer["inputs"].items():
            check_digest(root / relative_path(name), checksum)
        for name, checksum in buffer["outputs"].items():
            check_digest(phase / relative_path(name), checksum)

    prepare = read_json(prepared / "manifest.json")
    tune = read_json(tuned / "manifest.json")
    r1 = read_json(root / R1 / "manifest.json")
    prepared_hash = check_digest(prepared / "manifest.json", release["prepared_manifest_sha256"])
    check_digest(tuned / "manifest.json", release["prediction_manifest_sha256"])
    prediction_hash = check_digest(tuned / "predictions.csv", release["predictions_sha256"])
    require(prediction_hash == tune["predictions_sha256"] and prepared_hash == tune["prepared_manifest_sha256"],
            "Replay source forecasts are not the frozen tuning release")
    require(prepare["config"] == r1["config"], "Replay configuration differs from r1")
    for name in ("schedule.csv", panel_file):
        check_digest(prepared / name, prepare["artifact_sha256"][name])
    if valuation:
        require(prepare["source"] == tune["source"] == "compustat_sec_bm_ep_proxy",
                "The approved Compustat + SEC proxy is required")
        check_digest(root / relative_path(prepare["valuation_input"]), prepare["upstream_sha256"][PROXY_FILE])

    handoff = root / relative_path(prepare["input_dir"])
    require(prepare["input_sha256"] == r1["input_sha256"], "Market files differ from Stage 5")
    for name, expected in prepare["input_sha256"].items():
        check_digest(handoff / f"{name}.csv.gz", expected)
    evidence = release["supplemental_evidence"]
    earlier = read_json(root / APPROVED)["supplemental_evidence"]
    require(set(evidence) == set(earlier), "The frozen settlement overlays are required")
    for name, file in evidence.items():
        require(file["sha256"] == earlier[name]["sha256"], "Settlement evidence differs from Stage 5")
        check_digest(root / relative_path(file["path"]), file["sha256"])

    config = prepare["config"]
    lower, upper = config["validation_start"], config["validation_end"]
    schedule = csv(prepared / "schedule.csv")
    schedule = schedule.loc[schedule.signal_date.str[:7].between(lower, upper), DATE_GRID].reset_index(drop=True)
    require(len(schedule) == 47 and len(schedule) == len(pd.period_range(lower, upper, freq="M"))
            and np.array_equal(schedule.entry_date[1:], schedule.exit_date[:-1]),
            "Validation schedule contains a gap")
    prediction = csv(tuned / "predictions.csv")
    require(prediction.split.eq("validation").all() and prediction.training_scheme.eq("fixed").all()
            and set(prediction.model_id) == expected_models
            and not prediction.duplicated(["model_id", *KEYS]).any()
            and np.isfinite(prediction.prediction).all(), "Expected the frozen fixed validation forecasts")
    panel = csv(prepared / panel_file, usecols=KEYS + ["eligible", "split"])
    eligible = panel.loc[panel.split.eq("validation") & panel.eligible, KEYS].sort_values(KEYS, ignore_index=True)
    for model, rows in prediction.groupby("model_id", sort=False):
        require(rows[KEYS].sort_values(KEYS, ignore_index=True).equals(eligible),
                f"{model}: prediction keys differ from the eligible validation pool")

    fingerprint = {
        "predictions_sha256": prediction_hash, "benchmark_daily_sha256": prepare["input_sha256"]["benchmark_daily"],
        "settlements_sha256": evidence["settlements"]["sha256"],
        "successor_history_sha256": evidence["successor_history"]["sha256"],
    }
    terms = csv(root / relative_path(evidence["settlements"]["path"])).rename(columns={"deldlydt": "date"})
    events = csv(handoff / "delisting_events.csv.gz", usecols=["permno", "deldlydt", "daily_event_ret"])
    events = events.rename(columns={"deldlydt": "date"})
    days, months, passive = benchmark_reference(release_path.parent, csv(handoff / "benchmark_daily.csv.gz"), schedule)
    return release, config, schedule, prediction, eligible, terms, events, days, months, passive, fingerprint


def _verify_valuation(root, phase, prepared, tuned):
    release, config, schedule, prediction, eligible, terms, events, days, months, passive, hashes = _verify_source(
        root, phase, prepared, tuned, "valuation",
    )
    performance = csv(phase / "performance.csv")
    rows = []
    for model in (*release["model_ids"], "EW_VALUE"):
        expected = expected_targets("EW" if model == "EW_VALUE" else model, prediction, eligible, config["top_n"])
        for fee in release["fee_bps"]:
            folder = phase / "runs" / model / "fixed" / "equal" / f"{fee:g}bps"
            scenarios = sorted(folder.glob("delret_*"))
            require(bool(scenarios), f"No saved path for {model} at {fee} bps")
            for path in scenarios:
                fallback = float(path.name.removeprefix("delret_"))
                result = performance.loc[performance.model_id.eq(model) & performance.cost_bps.eq(fee)
                                         & performance.fallback_delret.eq(fallback)]
                checked = verify_path(path, model, fee, fallback, schedule, days, months, events, terms, expected,
                                      result, passive, hashes)
                if checked["verified_months"] < len(schedule):
                    require(result.gross_cagr.isna().all() or model != "EW_VALUE",
                            "The incomplete valuation EW entered full-window gross performance")
                rows.append(checked)
    audit = pd.DataFrame(rows)
    require(len(audit.loc[audit.fallback_delret.eq(config["fallback_delret"])]) == 28,
            "Expected the six valuation strategy paths and EW_VALUE at each fee")
    return audit


def _mark_stocks(positions, engine, date, fallback):
    """Independently update only the marked stock holdings using frozen market outcomes."""
    securities, deliveries = {}, {}
    for permno, capital in positions.items():
        outcome = engine.realized(permno, date, estimate=fallback)
        if outcome.return_ is None:
            securities[permno] = capital
            continue
        capital *= 1 + outcome.return_
        if outcome.terminal:
            if outcome.successor is not None and not outcome.cash:
                value = capital * (1 - outcome.cash_fraction)
                deliveries[outcome.successor] = deliveries.get(outcome.successor, 0.0) + value
            elif not outcome.cash and outcome.return_ != -1.0:
                # Unresolved dispositions stay in the provisional book without creating cash.
                securities[permno] = capital
        elif capital > 0:
            securities[permno] = capital
    for permno, capital in deliveries.items():
        securities[permno] = securities.get(permno, 0.0) + capital
    return securities


def _positive_capital(frame, column):
    return {int(permno): value for permno, value in zip(frame.permno, frame[column]) if value > 0}


def _signal_positions(folder, engine, schedule, fallback):
    holdings = csv(folder / "holdings.csv", usecols=[*KEYS, "holding_value", "pre_trade_value"])
    daily = csv(folder / "daily.csv", usecols=["date", "stock_value", "nav_valid"]).set_index("date")
    fills = {signal: group for signal, group in holdings.groupby("signal_date", sort=False)}
    signals = {day: {} for day in schedule.signal_date}
    schedule_by_entry = dict(zip(schedule.entry_date, schedule.signal_date))
    positions, max_error = {}, 0.0
    for day in daily.index:
        positions = _mark_stocks(positions, engine, pd.Timestamp(day), fallback)
        if day in schedule_by_entry:
            fill = fills[schedule_by_entry[day]]
            before_trade = _positive_capital(fill, "pre_trade_value")
            require(set(before_trade) == {key for key, value in positions.items() if value > 0},
                    f"Reconstructed pre-trade securities differ on {day}")
            for key, value in before_trade.items():
                max_error = max(max_error, abs(positions[key] - value))
            positions = _positive_capital(fill, "holding_value")
        if day in signals:
            signals[day] = {key: value for key, value in positions.items() if value > 0}
        max_error = max(max_error, abs(sum(positions.values()) - daily.at[day, "stock_value"]))
    verification = daily.nav_valid.reindex(schedule.signal_date, fill_value=True).to_dict()
    snapshot = csv(folder / "signal_holdings.csv")
    saved_snapshots = {day: group for day, group in snapshot.groupby("signal_date", sort=False)}
    require(set(saved_snapshots) == {day for day, values in signals.items() if values}
            and not snapshot.duplicated(KEYS).any(), "Signal snapshots omit realized holdings")
    for day, actual in saved_snapshots.items():
        expected = signals[day]
        require(set(actual.permno) == set(expected) and actual.holding_value.gt(0).all()
                and actual.weight_verified.eq(verification[day]).all(),
                f"Archived signal snapshot has the wrong positions or trust flags on {day}")
        max_error = max(max_error, float((actual.holding_value - actual.permno.map(expected)).abs().max()))
    require(max_error <= TOLERANCE, f"Daily stock book cannot be restored independently (residual {max_error:.6g})")
    return signals, verification, max_error


def _verify_buffer_decisions(folder, scores, signals, verification, top_n, limit):
    decisions = csv(folder / "decisions.csv.gz")
    require(not decisions.duplicated(KEYS).any() and set(decisions.signal_date) == set(signals),
            "Invalid date or duplicate selection decisions")
    score_by_day = {day: group for day, group in scores.groupby("signal_date", sort=False)}
    selected_rows, retained_outside = [], 0
    for day, observed in decisions.groupby("signal_date", sort=False):
        ranks = score_by_day[day].sort_values(["prediction", "permno"], ascending=[False, True])
        ranks = dict(zip(ranks.permno, range(1, len(ranks) + 1)))
        value_held = signals[day]
        held = set(value_held)
        observed = observed.set_index("permno")
        require(set(observed.index) == set(ranks) | held and set(observed.index[observed.held]) == held,
                f"Signal decisions do not reflect the actual positive stock positions on {day}")
        require(observed["rank"].astype(float).equals(pd.Series(ranks).reindex(observed.index).astype(float)),
                f"Decision ranks differ from frozen prediction and PERMNO order on {day}")
        require(observed.weight_verified.eq(verification[day]).all(), f"Decision trust flags differ on {day}")
        expected_value = np.array([value_held.get(key, 0) for key in observed.index])
        require(np.max(np.abs(observed.holding_value - expected_value)) <= TOLERANCE,
                f"Decision holding values differ from the independently marked stock book on {day}")
        incumbents = [key for key, rank in ranks.items() if rank <= limit and key in held][:top_n]
        candidates = [key for key, rank in ranks.items() if rank <= top_n and key not in held]
        selected = set(incumbents + candidates[:top_n - len(incumbents)])
        require(set(observed.index[observed.selected]) == selected,
                f"Buffered holdings and top-{top_n} entrants do not reconcile on {day}")
        require(observed.target_weight.eq(observed.selected.astype(float) / top_n).all(),
                f"Target weights do not match the equal-weight selection on {day}")
        retained_outside += sum(ranks[key] > top_n for key in selected)
        selected_rows.extend((day, key, 1 / top_n) for key in selected)
    expected = pd.DataFrame(selected_rows, columns=[*KEYS, "target_weight"]).sort_values(KEYS, ignore_index=True)
    return expected, retained_outside


def _compare_archived_path(new, old):
    for name in ("targets", "holdings", "trades_and_events", "monthly", "daily"):
        observed = csv(new / f"{name}.csv")
        expected = csv(old / f"{name}.csv")
        if name == "targets":
            observed = observed.sort_values(KEYS, ignore_index=True)
            expected = expected.sort_values(KEYS, ignore_index=True)
        pd.testing.assert_frame_equal(observed, expected, check_dtype=False, rtol=1e-13, atol=1e-13)


def _buffer_performance_for_audit(performance, folder, model, fee):
    row = performance.loc[performance.model_id.eq(model) & performance.cost_bps.eq(fee)
                          & performance.scope.eq("full_validation")].copy()
    require(len(row) == 1, f"Missing or duplicate full-window row for {model} at {fee} bps")
    if not bool(row.window_complete.item()):
        fields = ["net_cagr", "sharpe", "transaction_cost", "mean_monthly_turnover_half"]
        require(row[fields].isna().all().all(), f"A provisional result entered the full-window table for {model}")
        # The legacy ledger audit expects totals through the last trusted rebalance.
        months = csv(folder / "monthly.csv")
        verified = months.loc[months.entry_nav.notna()]
        row["transaction_cost"] = verified.cost.sum()
        row["mean_monthly_turnover_half"] = verified.turnover_half.mean()
    return row


def _paired_buffer_qa(phase):
    pairs = csv(phase / "paired.csv")
    monthly = csv(phase / "monthly_paired.csv")
    keys = ["model", "limit", "cost_bps"]
    require(len(pairs) == 48 and not pairs.duplicated(keys + ["metric"]).any()
            and not monthly.duplicated(keys + ["signal_date"]).any(), "Unexpected buffer HAC comparisons")
    for model in BUFFER_MODELS:
        for fee in FEES:
            base = csv(phase / "runs" / f"{model}_50" / f"{fee:g}bps" / "monthly.csv")
            for limit in (60, 80):
                buffer = csv(phase / "runs" / f"{model}_{limit}" / f"{fee:g}bps" / "monthly.csv")
                observed = monthly.loc[monthly.model.eq(model) & monthly.limit.eq(limit) & monthly.cost_bps.eq(fee)]
                require(base[DATE_GRID].equals(buffer[DATE_GRID]), "Paired paths disagree on holding dates")
                count = int((base.nav_valid & buffer.nav_valid).cummin().sum())
                require(len(observed) == count and np.array_equal(observed.signal_date, base.signal_date.iloc[:count]),
                        "Paired returns exceed the common verified holding window")
                col = pairs.model.eq(model) & pairs.limit.eq(limit) & pairs.cost_bps.eq(fee)
                deltas = {"net_delta": buffer.net_return - base.net_return,
                          "half_turnover_saved": base.turnover_half - buffer.turnover_half}
                for name, series in deltas.items():
                    values = series.to_numpy()[:count]
                    require(np.allclose(observed[name], values, rtol=0, atol=TOLERANCE),
                            f"Paired {name} does not reconcile to the two published ledgers")
                    stats = pairs.loc[col & pairs.metric.eq(name)].iloc[0]
                    require(stats.observations == count and stats.hac_lags == 3,
                            "Paired HAC report uses an unexpected sample or lag")
                    if count < 2:
                        continue
                    mean = float(values.mean())
                    centered = values - mean
                    variance = sum((1 - lag / 4) * np.dot(centered[lag:], centered[:count - lag])
                                   * (1 if lag == 0 else 2) for lag in range(min(3, count - 1) + 1))
                    se = sqrt(max(variance, 0)) / count
                    expected = [mean, se, mean / se if se else np.nan, mean - 1.96 * se, mean + 1.96 * se]
                    require(np.allclose(stats[["mean", "hac_se", "t_stat", "lower", "upper"]].astype(float),
                                        expected, rtol=0, atol=TOLERANCE, equal_nan=True),
                            f"Paired HAC(3) calculation differs for {model}/{limit}/{fee}/{name}")


def _verify_buffer(root, phase, prepared, tuned):
    release, config, schedule, scores, eligible, terms, events, days, months, passive, hashes = _verify_source(
        root, phase, prepared, tuned, "buffer",
    )
    source = read_json(prepared / "manifest.json")
    market = load_market(root / relative_path(source["input_dir"]))
    files = release["supplemental_evidence"]
    reviewed = read_settlements(root / relative_path(files["settlements"]["path"]), market.events)
    market = add_successor_history(market, root / relative_path(files["successor_history"]["path"]))
    engine = MarketEngine(market, settlement_instructions=reviewed, require_verified_settlements=True)
    performance = csv(phase / "performance.csv")
    benchmarks = csv(phase / "benchmarks.csv")
    fallback = config["fallback_delret"]
    archive = root / ENGINEERED / "runs"
    rows = []
    for model in (*release["model_ids"], "EW"):
        for limit in (BUFFER_LIMITS if model != "EW" else (None,)):
            name = f"{model}_{limit}" if limit is not None else model
            for fee in FEES:
                original = archive / model / "fixed" / "equal" / f"{fee:g}bps" / f"delret_{fallback:g}"
                folder = phase / "runs" / name / f"{fee:g}bps" if limit is not None else original
                stock_error, retained = np.nan, None
                if limit is None:
                    targets = expected_targets("EW", scores, eligible, config["top_n"])
                else:
                    signals, verification, stock_error = _signal_positions(folder, engine, schedule, fallback)
                    targets, retained = _verify_buffer_decisions(
                        folder, scores.loc[scores.model_id.eq(model)], signals, verification, config["top_n"], limit,
                    )
                    if limit == 50:
                        _compare_archived_path(folder, original)
                summary = _buffer_performance_for_audit(performance, folder, name, fee)
                result = verify_path(folder, name, fee, fallback, schedule, days, months, events, terms, targets,
                                     summary, passive, hashes)
                rows.append({**result, "buffer_limit": limit, "strict_archive_match": limit == 50,
                             "marked_stock_value_max_error": stock_error, "retained_rank_above_50": retained})
    audit = pd.DataFrame(rows)
    expected_count = (len(BUFFER_MODELS) * len(BUFFER_LIMITS) + 1) * len(FEES)
    require(len(audit) == expected_count and audit.strict_archive_match.sum() == 12,
            "Expected 36 buffered or strict strategy paths plus four archived EW checks")
    verified_ew = audit.loc[audit.model_id.eq("EW"), ["cost_bps", "verified_months"]]
    paired_ew = benchmarks.loc[benchmarks.benchmark.eq("EW") & benchmarks.scope.eq("full_validation")]
    paired_ew = paired_ew.merge(verified_ew, on="cost_bps", validate="many_to_one")
    require(paired_ew.verified_overlap_months.le(paired_ew.verified_months).all(),
            "EW comparison extends beyond the benchmark's verified prefix")
    incomplete = paired_ew.verified_overlap_months.lt(len(schedule))
    require(paired_ew.loc[incomplete, ["annualized_excess_return", "information_ratio"]].isna().all().all(),
            "EW comparisons used incomplete full-validation periods")
    _paired_buffer_qa(phase)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("valuation", "buffer"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--phase", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--tuned", type=Path)
    args = parser.parse_args(argv)
    valuation = args.mode == "valuation"
    phase = args.root / (args.phase or RESULTS / f"{args.mode}_validation_backtest_v04")
    prepared = args.root / (args.prepared or (VALUATION / "prepared" if valuation else R1))
    tuned = args.root / (args.tuned or (VALUATION / "tune" if valuation else BUFFER_TUNE))
    verify = _verify_valuation if valuation else _verify_buffer
    audit = verify(args.root, phase, prepared, tuned)
    audit["first_unverified_permno"] = audit.first_unverified_permno.astype("Int64")
    audit.to_csv(phase / "replay_invariants.csv", index=False)
    print(f"Passed {len(audit)} saved validation replay checks.")


if __name__ == "__main__":
    main()
