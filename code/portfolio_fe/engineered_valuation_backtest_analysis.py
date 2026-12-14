"""Audit and summarize Stage 10 validation replays without fitting models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from results.raw_validation_backtest_v04_r1.verify_replay_invariants import (
    DATE_GRID, KEYS, TOLERANCE, TRADE_KINDS, benchmark_reference, check_digest,
    csv, expected_targets, relative_path, require, verify_path,
)
from results.settlement_review_v04.audit_final_validation_exposure import (
    BOOKING_KINDS, identify_blockers, join_cases,
)

from .data import file_sha256
from .engineered_settlement_audit import load_validation_evidence
from .pipeline import output_directory, read_json, write_json
from .validation_backtest_report import (
    SP500, _annual_table, _check_alignment, _cost_table, _folder, _levels, _load_path,
    _verified_months, _verified_prefix, performance_tables,
)
from .valuation_backtest_analysis import EW_VALUE, SOURCE_LIMIT, load_verified_paths, valuation_benchmarks


CELLS = {
    "Ridge": dict(A="V1", B="V4", C="EV1", D="EV4"),
    "Random Forest": dict(A="V2", B="V5", C="EV2", D="EV5"),
    "LightGBM": dict(A="V3", B="V6", C="EV3", D="EV6"),
}
EV_IDS = tuple(f"EV{i}" for i in range(1, 7))
RESULTS = Path("results")
EV_VALIDATION = RESULTS / "engineered_valuation_validation_v04"
EV_REPLAY = RESULTS / "engineered_valuation_backtest_v04"
V_VALIDATION = RESULTS / "valuation_validation_v04"
V_REPLAY = RESULTS / "valuation_validation_backtest_v04"
PASSIVE_FILES = tuple(f"{benchmark}_{frequency}.csv" for benchmark in ("RF", SP500)
                      for frequency in ("daily", "monthly"))
PATH_FILES = ("daily.csv", "monthly.csv", "targets.csv", "holdings.csv", "trades_and_events.csv")
SHARED_PANEL_COLUMNS = [*KEYS, "eligible", "split", "entry_date", "exit_date", "target_rank", "forward_return",
                        "label_known_date", "rank_known_date", "bm_z", "ep_z"]


def _verify_inputs(root, replay, validation, archive, valuation, config):
    phase, archived_phase = (read_json(path / "manifest.json") for path in (replay, archive))
    prepared, tuned = (validation / name for name in ("prepared", "tune"))
    preparation, variables = (read_json(path / "manifest.json") for path in (prepared, valuation / "prepared"))
    tuning = read_json(tuned / "manifest.json")
    require(phase["stage"] == "replay" and phase["split"] == "validation"
            and phase["require_verified_settlements"] and not phase["rank_weight"]
            and set(phase["model_ids"]) == set(EV_IDS) and phase["fee_bps"] == archived_phase["fee_bps"]
            and config.top_n == 50 and config.main_cost_bps == 5 and config.hac_lags == 3,
            "Unexpected Stage 10 replay design")
    require(preparation["config"] == variables["config"]
            and preparation["input_sha256"] == variables["input_sha256"],
            "EV configuration or market data differs from the V comparison archive")
    prepared_digest = check_digest(prepared / "manifest.json", phase["prepared_manifest_sha256"])
    prediction_digest = check_digest(tuned / "predictions.csv", phase["predictions_sha256"])
    check_digest(tuned / "manifest.json", phase["prediction_manifest_sha256"])
    require(prepared_digest == tuning["prepared_manifest_sha256"]
            and prediction_digest == tuning["predictions_sha256"], "Replay forecasts differ from tuning provenance")
    evidence = phase["supplemental_evidence"]
    require(set(evidence) == {"settlements", "successor_history"}
            and {key: value["sha256"] for key, value in evidence.items()}
            == {key: value["sha256"] for key, value in archived_phase["supplemental_evidence"].items()},
            "EV replay must use the existing Stage 5 evidence freeze")
    for item in evidence.values():
        check_digest(root / relative_path(item["path"]), item["sha256"])

    for path, manifest in ((prepared, preparation), (valuation / "prepared", variables)):
        for filename in ("panel_valuation.csv", "schedule.csv"):
            check_digest(path / filename, manifest["artifact_sha256"][filename])
    schedule = csv(prepared / "schedule.csv")
    archived_schedule = csv(valuation / "prepared/schedule.csv")
    require(schedule[DATE_GRID].equals(archived_schedule[DATE_GRID]), "EV and V preparation schedules differ")
    validated = schedule.loc[schedule.signal_date.str[:7].between(config.validation_start, config.validation_end),
                             DATE_GRID].reset_index(drop=True)
    require(len(validated) == 47 and np.array_equal(validated.entry_date[1:], validated.exit_date[:-1]),
            "Expected 47 continuous validation holding windows")
    panels = []
    for folder in (prepared, valuation / "prepared"):
        frame = csv(folder / "panel_valuation.csv", usecols=SHARED_PANEL_COLUMNS)
        chosen = frame.loc[frame.split.eq("validation") & frame.eligible, SHARED_PANEL_COLUMNS]
        panels.append(chosen.sort_values(KEYS, ignore_index=True))
    require(panels[0].equals(panels[1]), "EV and V execution dates, eligibility, labels, or BM/EP are different")
    eligible = panels[0][KEYS]
    require(len(eligible) == 22307 and not eligible.duplicated().any(), "Unexpected common validation eligibility")
    prediction = csv(tuned / "predictions.csv")
    require(prediction.split.eq("validation").all() and prediction.training_scheme.eq("fixed").all()
            and set(prediction.model_id) == set(EV_IDS) and np.isfinite(prediction.prediction).all(),
            "Unexpected forecast split, training scheme, model, or score")
    for model, group in prediction.groupby("model_id"):
        require(group[KEYS].sort_values(KEYS, ignore_index=True).equals(eligible),
                f"{model} prediction keys differ from the common eligible sample")

    handoff = root / relative_path(preparation["input_dir"])
    for table in ("benchmark_daily", "delisting_events"):
        check_digest(handoff / f"{table}.csv.gz", preparation["input_sha256"][table])
    days, months, passive = benchmark_reference(replay, csv(handoff / "benchmark_daily.csv.gz"), validated)
    events = csv(handoff / "delisting_events.csv.gz", usecols=["permno", "deldlydt", "daily_event_ret"])
    events = events.rename(columns={"deldlydt": "date"})
    terms = csv(root / relative_path(evidence["settlements"]["path"])).rename(columns={"deldlydt": "date"})
    fingerprints = {
        "predictions_sha256": prediction_digest,
        "benchmark_daily_sha256": preparation["input_sha256"]["benchmark_daily"],
        "settlements_sha256": evidence["settlements"]["sha256"],
        "successor_history_sha256": evidence["successor_history"]["sha256"],
    }
    return validated, prediction, eligible, events, terms, days, months, passive, fingerprints


def _sha_match(new, archived, names, scope, fee):
    return [dict(scope=scope, cost_bps=fee, filename=name,
                 sha256=check_digest(new / name, file_sha256(archived / name))) for name in names]


def _check_unfilled_orders(path, ledger, schedule):
    unfilled = ledger.loc[ledger.kind.isin(["unfilled_buy", "unfilled_sell"])].copy()
    holdings = csv(path / "holdings.csv", usecols=[*KEYS, "tradable", "holding_value", "pre_trade_value"],
                   parse_dates=["signal_date"])
    filled = unfilled.merge(holdings, on=KEYS, how="left", validate="many_to_one")
    executable = filled.tradable.eq(True)
    unavailable = filled.reason.eq("no_executable_close")
    value_change = filled.holding_value - filled.pre_trade_value
    require(filled.date.isin(pd.to_datetime(schedule.entry_date)).all() and filled.tradable.notna().all()
            and filled.amount.gt(0).all() and filled.cost.eq(0).all() and filled.cash_flow.eq(0).all()
            and filled.reason.isin(["no_executable_close", "unresolved_position_value", "cash_constrained"]).all(),
            "Unfilled order is inconsistent with the entry snapshots")
    require(filled.loc[unavailable, "tradable"].eq(False).all()
            and filled.loc[filled.reason.eq("cash_constrained"), "tradable"].eq(True).all()
            and value_change.loc[~executable].abs().le(TOLERANCE).all(),
            "An unfilled nonexecutable order altered positions")
    buy, sell, verified = filled.kind.eq("unfilled_buy"), filled.kind.eq("unfilled_sell"), filled.weight_verified
    return dict(unfilled_buy_orders=int(buy.sum()), unfilled_sell_orders=int(sell.sum()),
                verified_unfilled_buy_orders=int((buy & verified).sum()),
                verified_unfilled_sell_orders=int((sell & verified).sum()),
                unavailable_execution_orders=int(unavailable.sum()))


def _audit_replays(root, replay, validation, archive, valuation, config):
    source = _verify_inputs(root, replay, validation, archive, valuation, config)
    schedule, prediction, eligible, events, terms, days, months, passive, fingerprints = source
    performance = csv(replay / "performance.csv")
    comparisons = _sha_match(replay, archive, PASSIVE_FILES, "passive_reference", 0)
    cases, _ = load_validation_evidence(root)
    checks, ledger_rows, first_blockers, known_exposures = [], [], [], []
    for model in (*EV_IDS, EW_VALUE):
        expected = expected_targets("EW" if model == EW_VALUE else model, prediction, eligible, config.top_n)
        for fee in config.cost_bps:
            primary = _folder(replay, model, fee, config.fallback_delret)
            if model == EW_VALUE:
                prior = _folder(archive, model, fee, config.fallback_delret)
                comparisons.extend(_sha_match(primary, prior, PATH_FILES, EW_VALUE, fee))
            scenarios = sorted(primary.parent.glob("delret_*"))
            require(primary in scenarios, f"Missing the primary path for {model} at {fee} bps")
            for path in scenarios:
                fallback = float(path.name.removeprefix("delret_"))
                require(fallback in (config.fallback_delret, *config.fallback_sensitivity), "Unapproved fallback")
                summary = performance.loc[performance.model_id.eq(model) & performance.cost_bps.eq(fee)
                                          & performance.fallback_delret.eq(fallback)]
                checked = verify_path(path, model, fee, fallback, schedule, days, months, events, terms, expected,
                                      summary, passive, fingerprints)
                if model == EW_VALUE:
                    require(checked["verified_months"] == 16, "EW_VALUE verified prefix changed")
                ledger = csv(path / "trades_and_events.csv", dtype={"successor": "Int64"},
                             parse_dates=["signal_date", "date", "cash_available_date"])
                checked.update(_check_unfilled_orders(path, ledger, schedule))
                checks.append(checked)
                daily = csv(path / "daily.csv", parse_dates=["date"], usecols=["date", "nav_valid"])
                bookings = ledger.loc[ledger.kind.isin(BOOKING_KINDS)]
                blockers = identify_blockers(model, ledger, bookings, daily)
                extra = dict(cost_bps=fee, fallback_delret=fallback)
                nontrades = ledger.loc[~ledger.kind.isin(TRADE_KINDS)]
                ledger_rows.append(nontrades.assign(model_id=model, **extra))
                first_blockers.append(blockers.rename(columns={"portfolio": "model_id"}).assign(**extra))
                if fee == config.main_cost_bps and fallback == config.fallback_delret:
                    positions = csv(path / "holdings.csv", parse_dates=["date", "signal_date"])
                    targets = csv(path / "targets.csv", parse_dates=["signal_date"])
                    matched = join_cases(model, cases, positions, targets, ledger, bookings, blockers)
                    known_exposures.append(matched.rename(columns={"portfolio": "model_id"}).assign(**extra))
    status = pd.DataFrame(checks)
    status["first_unverified_permno"] = status.first_unverified_permno.astype("Int64")
    require(status.fallback_delret.eq(config.fallback_delret).sum() == 28, "Expected 28 primary replay audits")
    return {
        "replay_invariants": status,
        "settlement_events": pd.concat(ledger_rows, ignore_index=True),
        "settlement_blockers": pd.concat(first_blockers, ignore_index=True),
        "settlement_known_case_exposure": pd.concat(known_exposures, ignore_index=True),
        "benchmark_hash_reconciliation": pd.DataFrame(comparisons),
    }


def matched_performance(paths, config):
    """Measure all four cells on a single intact holding prefix at each fee."""
    metrics, nav = [], []
    for family, cells in CELLS.items():
        for fee in config.cost_bps:
            count = min(_verified_months(paths[(model, fee)]) for model in cells.values())
            for cell, model in cells.items():
                path = paths[(model, fee)]
                shared = dict(model_family=family, cell=cell, model_id=model, cost_bps=fee,
                              common_verified_months=count)
                scope = "full_validation" if count == len(path.monthly) else "common_verified_prefix"
                if not count:
                    metrics.append(dict(**shared, scope=scope, window_first=pd.NaT, window_last=pd.NaT))
                    continue
                prefix = _verified_prefix(path, count)
                gross = paths[(model, 0)]
                gross = _verified_prefix(gross, count) if _verified_months(gross) >= count else None
                metrics.append(dict(**shared, scope=scope, window_first=prefix.daily.date.iloc[0],
                                    window_last=prefix.daily.date.iloc[-1], **_levels(prefix, gross, config, True)))
                marks = prefix.daily[["date", "nav"]].copy()
                marks["drawdown"] = marks.nav.div(marks.nav.cummax().clip(lower=1)).sub(1)
                nav.append(marks.assign(**shared))
    return pd.DataFrame(metrics), pd.concat(nav, ignore_index=True) if nav else pd.DataFrame()


def analyze(root, replay, validation, archive, valuation, destination):
    paths, config = load_verified_paths(archive, valuation)
    tables = _audit_replays(root, replay, validation, archive, valuation, config)
    for model in EV_IDS:
        for fee in config.cost_bps:
            paths[(model, fee)] = _load_path(_folder(replay, model, fee, config.fallback_delret))
    _check_alignment(paths[("V1", 0)], paths, config, exact_schedule=True)
    matched, nav = matched_performance(paths, config)
    tables.update(
        performance_extended=performance_tables(paths, config),
        benchmark_comparisons=valuation_benchmarks(paths, config),
        annual_performance=_annual_table(paths, config.main_cost_bps),
        cost_sensitivity_verified=_cost_table(paths, config),
        matched_window_performance=matched,
        strategy_nav_paths=nav,
    )
    with output_directory(destination) as output:
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False)
        write_json(output / "manifest.json", {
            "stage": "engineered_valuation_backtest_analysis", "split": "validation",
            "source_limitation": SOURCE_LIMIT, "strict_point_in_time": False,
            "fee_bps": list(config.cost_bps), "main_cost_bps": config.main_cost_bps, "hac_lags": config.hac_lags,
            "ew_value_verified_months": 16, "archived_v_model_refits": 0, "archived_v_portfolio_replays": 0,
            "replay_manifest_sha256": file_sha256(replay / "manifest.json"),
            "archived_replay_manifest_sha256": file_sha256(archive / "manifest.json"),
            "output_sha256": {path.name: file_sha256(path) for path in sorted(output.iterdir())},
        })
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--replay", type=Path, default=EV_REPLAY)
    parser.add_argument("--validation", type=Path, default=EV_VALIDATION)
    parser.add_argument("--valuation-replay", type=Path, default=V_REPLAY)
    parser.add_argument("--valuation-validation", type=Path, default=V_VALIDATION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    replay = args.root / args.replay
    destination = args.root / args.output if args.output is not None else replay / "analysis"
    checked = analyze(args.root, replay, args.root / args.validation, args.root / args.valuation_replay,
                      args.root / args.valuation_validation, destination)
    fields = ["model_id", "cost_bps", "verified_months", "terminal_events", "unresolved_marks", "status"]
    print(checked["replay_invariants"][fields].to_string(index=False))


if __name__ == "__main__":
    main()
