"""Audit settlement of valuation validation holdings without publishing a fee replay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from results.settlement_review_v04.audit_final_validation_exposure import (
    BOOKING_KINDS, EVENT_KEY, VALUE_TOLERANCE, identify_blockers, join_cases, require,
)
from .backtest import build_targets, run_backtest
from .config import StudyConfig
from .data import file_sha256, identify_tables, load_market
from .engineered_settlement_audit import load_validation_evidence
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .returns import MarketEngine
from .settlement import add_successor_history, read_settlements


ROOT = Path("results/valuation_validation_v04")
R1 = Path("results/real_data_prepared_v04_r1")
MARKET = Path("handoff_xinshu/data")
REVIEW = Path("results/settlement_review_v04")
REFERENCE_REPLAY = Path("results/raw_validation_backtest_v04_r1/manifest.json")
KEYS = ["signal_date", "permno"]
WINDOW = ["signal_date", "entry_date", "exit_date"]
MODELS = ("V1", "V2", "V3", "V4", "V5", "V6")
EW = "EW_VALUE"
TERMS = REVIEW / "reviewed_settlement_terms.csv"
SUCCESSOR = REVIEW / "successor_market_supplement_r1.csv"
PANEL_FILE = "panel_valuation.csv"
SCHEDULE_FILE = "schedule.csv"


def _scope(prepared, contract, config):
    manifest = read_json(prepared / "manifest.json")
    require(manifest.get("stage") == "prepare" and manifest.get("validation_only") is True
            and manifest.get("source") == "compustat_sec_bm_ep_proxy"
            and manifest["upstream_sha256"]["r1_manifest"] == file_sha256(contract / "manifest.json"),
            "Expected the authorized validation-only Compustat and SEC proxy on canonical r1")
    verify_artifacts(prepared, {name: manifest["artifact_sha256"][name] for name in (PANEL_FILE, SCHEDULE_FILE)})
    panel = read_frame(prepared / PANEL_FILE)
    dates = panel.signal_date.dt.to_period("M")
    val = panel.loc[dates.between(config.validation_start, config.validation_end)].copy()
    require(val.split.eq("validation").all() and val.eligible.isin([True, False]).all()
            and not val.duplicated(KEYS).any(), "Invalid valuation validation panel keys or eligibility")
    val = val.loc[val.eligible].sort_values(KEYS, ignore_index=True)
    require(len(val) == 22_307, "Expected 22,307 common valuation validation keys")
    source_schedule = read_frame(contract / SCHEDULE_FILE)[WINDOW]
    schedule = read_frame(prepared / SCHEDULE_FILE)[WINDOW]
    window = pd.period_range(config.validation_start, config.validation_end, freq="M")
    schedule = schedule.loc[schedule.signal_date.dt.to_period("M").isin(window)].reset_index(drop=True)
    source_schedule = source_schedule.loc[source_schedule.signal_date.dt.to_period("M").isin(window)].reset_index(drop=True)
    pd.testing.assert_frame_equal(schedule, source_schedule)
    require(pd.PeriodIndex(schedule.signal_date.dt.to_period("M")).equals(window)
            and len(schedule) == 47, "Validation requires the complete original 47-month execution window")
    pd.testing.assert_frame_equal(val[WINDOW].drop_duplicates().reset_index(drop=True), schedule)
    return val, schedule


def _engine(project, market_dir, contract):
    paths = identify_tables(market_dir)
    input_hashes = {name: file_sha256(path) for name, path in paths.items()}
    require(input_hashes == read_json(contract / "manifest.json")["input_sha256"],
            "Settlement precheck requires the same market-only input as r1")
    market = load_market(market_dir)
    reference = read_json(project / REFERENCE_REPLAY)["supplemental_evidence"]
    settlement_paths = {"settlements": project / TERMS, "successor_history": project / SUCCESSOR}
    evidence = {name: file_sha256(path) for name, path in settlement_paths.items()}
    require(evidence == {name: reference[name]["sha256"] for name in settlement_paths},
            "Settlement overlay differs from the approved Stage 5 evidence")
    terms = read_settlements(settlement_paths["settlements"], market.events)
    market = add_successor_history(market, settlement_paths["successor_history"])
    engine = MarketEngine(market, settlement_instructions=terms, require_verified_settlements=True)
    return engine, {"market_sha256": input_hashes, "settlement_evidence_sha256": evidence}


def _verify_prediction_scope(predictions, valuation, config):
    require(set(predictions.model_id) == set(MODELS) and predictions.split.eq("validation").all()
            and predictions.training_scheme.eq("fixed").all()
            and predictions.fit_date.eq(pd.Timestamp(config.initial_fit_date)).all()
            and not predictions.duplicated(["model_id", *KEYS]).any()
            and np.isfinite(predictions.prediction.astype(float)).all(),
            "Expected only the six fixed, finite validation forecasts with unique keys")
    keys = valuation[KEYS].reset_index(drop=True)
    for model_id, group in predictions.groupby("model_id", sort=False):
        pd.testing.assert_frame_equal(group[KEYS].sort_values(KEYS, ignore_index=True), keys,
                                      obj=f"{model_id} prediction keys vs common valuation pool")


def holding_outcomes(valuation, engine):
    """Use the exact-horizon, stock-level Stage 5 settlement convention for deciles."""
    outcome = [engine.label(int(row.permno), row.entry_date, row.exit_date)[1]
               for row in valuation.itertuples(index=False)]
    outcomes = valuation[KEYS].assign(holding_return=outcome)
    observed = outcomes.holding_return.notna()
    require(np.isfinite(outcomes.loc[observed, "holding_return"]).all()
            and outcomes.loc[observed, "holding_return"].ge(-1).all(),
            "Invalid individual security holding return")
    # Preserve unknowns in the export. Existing decile evaluation separately applies RF
    # to a verified failed entry, and withholds the month for unknown held outcomes.
    return outcomes


def _audit_orders(portfolio, targets, schedule, engine, config):
    # The in-memory zero-fee scan is solely to reproduce executed positions, carry,
    # and the first unverified mark. No value or return path is retained or evaluated.
    position_scan = run_backtest(targets, schedule, engine, cost_bps=0,
                                 fallback_delret=config.fallback_delret)
    daily_validity = position_scan.daily[["date", "nav_valid"]]
    ledger = position_scan.ledger
    bookings = ledger.loc[ledger.kind.isin(BOOKING_KINDS)].copy()
    blockers = identify_blockers(portfolio, ledger, bookings, daily_validity)
    first = daily_validity.loc[~daily_validity.nav_valid, "date"].min()
    trusted = pd.Series(True, index=schedule.index) if pd.isna(first) else schedule.exit_date.lt(first)
    coverage = schedule.assign(portfolio=portfolio, complete_settlement=trusted)

    holdings = position_scan.holdings
    active = holdings.holding_value.gt(VALUE_TOLERANCE)
    touched = ledger.kind.isin(["buy", "sell"]) & ledger.amount.gt(VALUE_TOLERANCE)
    carried = active & holdings.target_weight.le(VALUE_TOLERANCE)
    verified_holdings = holdings.weight_verified.eq(True)
    verified_trades = ledger.weight_verified.eq(True)
    events = bookings.copy()
    events.insert(0, "portfolio", portfolio)
    events.insert(1, "evidence_verified_payoff", events.kind.eq("delisting") & events.weight_verified.eq(True))
    cols = ["portfolio", "signal_date", "date", "permno", "kind", "reason", "successor",
            "cash_available_date", "weight_verified", "weight_before", "evidence_verified_payoff"]
    summary = {
        "portfolio": portfolio, "signal_months": len(schedule), "target_security_months": len(targets),
        "held_entries_verified": int((active & verified_holdings).sum()),
        "held_entries_provisional": int((active & ~verified_holdings).sum()),
        "untargeted_positions_carried": int(carried.sum()),
        "verified_trade_events": int((touched & verified_trades).sum()),
        "provisional_trade_events": int((touched & ~verified_trades).sum()),
        "unfilled_buy_count": int(ledger.kind.eq("unfilled_buy").sum()),
        "unfilled_sell_count": int(ledger.kind.eq("unfilled_sell").sum()),
        "terminal_bookings": len(bookings), "terminal_bookings_with_verified_payoff": int(events.evidence_verified_payoff.sum()),
        "terminal_settlements_supported": int(bookings.kind.eq("delisting").sum()),
        "terminal_settlements_estimated": int(bookings.kind.eq("estimated_delisting").sum()),
        "terminal_settlements_unresolved": int(bookings.kind.eq("unresolved_delisting").sum()),
        "unresolved_security_count": blockers.permno.nunique(),
        "first_unverified_mark": first, "first_unverified_security": ",".join(
            blockers.loc[blockers.first_nav_blocker, "permno"].astype(str)),
        "last_verified_mark": daily_validity.loc[daily_validity.nav_valid, "date"].max(),
        "continuous_verified_holding_months": int(trusted.sum()),
        "last_verified_exit": schedule.loc[trusted, "exit_date"].max(),
    }
    return summary, coverage, blockers, events[cols], (holdings, ledger, bookings)


def exposure_tables(valuation, schedule, forecasts, engine, config, cases, distribution):
    valuation_keys = valuation[KEYS].assign(valuation_pool_eligible=True)
    cases = cases.merge(valuation_keys, on=KEYS, how="left", validate="many_to_one")
    cases["valuation_pool_eligible"] = cases.valuation_pool_eligible.eq(True)
    summaries, months, blockers, events, reviewed = [], [], [], [], []
    for portfolio in (*MODELS, EW):
        forecasts_or_keys = valuation_keys if portfolio == EW else forecasts.loc[forecasts.model_id.eq(portfolio)]
        targets = build_targets(forecasts_or_keys, top_n=None if portfolio == EW else config.top_n)
        summary, coverage, gaps, terminal, state = _audit_orders(portfolio, targets, schedule, engine, config)
        holdings, ledger, bookings = state
        checked = join_cases(portfolio, cases, holdings, targets, ledger, bookings, gaps)
        summary.update({f"reviewed_{name}": int(checked[name].sum()) for name in (
            "valuation_pool_eligible", "selected", "entry_holding_confirmed", "entry_holding_provisional",
            "booking_holding_confirmed", "booking_holding_provisional",
        )})
        summaries.append(summary)
        months.append(coverage)
        blockers.append(gaps)
        terminal = terminal.merge(distribution, on=["permno", "date"], how="left", validate="many_to_one")
        events.append(terminal)
        reviewed.append(checked.drop(columns=["original_holding_return", "corrected_holding_return",
                                               "holding_value", "pre_trade_value", "entry_buy_amount", "pre_booking_value"]))
    return {
        "portfolio_settlement_summary.csv": pd.DataFrame(summaries),
        "monthly_settlement_coverage.csv": pd.concat(months, ignore_index=True),
        "settlement_blockers.csv": pd.concat(blockers, ignore_index=True),
        "terminal_events.csv": pd.concat(events, ignore_index=True),
        "reviewed_cases_exposure.csv": pd.concat(reviewed, ignore_index=True),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("holding-returns", "exposure"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--prepared", type=Path, default=ROOT / "prepared")
    parser.add_argument("--r1", type=Path, default=R1)
    parser.add_argument("--market", type=Path, default=MARKET)
    parser.add_argument("--tuned", type=Path, default=ROOT / "tune")
    parser.add_argument("--out", type=Path, default=ROOT / "settlement_precheck")
    args = parser.parse_args(argv)
    prepared, r1, market_dir, tuned, out = (args.project / path for path in (
        args.prepared, args.r1, args.market, args.tuned, args.out,
    ))
    r1_manifest = read_json(r1 / "manifest.json")
    verify_artifacts(r1, {SCHEDULE_FILE: r1_manifest["artifact_sha256"][SCHEDULE_FILE]})
    config = StudyConfig.from_dict(r1_manifest["config"])
    valuation, schedule = _scope(prepared, r1, config)
    if args.stage == "exposure":
        tune_manifest = read_json(tuned / "manifest.json")
        verify_artifacts(tuned, {"predictions.csv": tune_manifest["predictions_sha256"]})
        require(tune_manifest["stage"] == "tune" and tune_manifest["prepared_manifest_sha256"] ==
                file_sha256(prepared / "manifest.json"), "Expected the tuned archive from this valuation prepared panel")
        forecasts = read_frame(tuned / "predictions.csv")
        _verify_prediction_scope(forecasts, valuation, config)
        cases, distribution = load_validation_evidence(args.project)

    engine, sources = _engine(args.project, market_dir, r1)
    provenance = {"stage": args.stage, "split": "validation", "signal_months": len(schedule),
                  "eligible_security_months": len(valuation), "portfolio_performance_exported": False,
                  "valuation_source": "compustat_sec_bm_ep_proxy",
                  "source_limit": "SEC disclosure dates gate availability. Compustat amounts can include later restatements.",
                  "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
                  "prepared_valuation_panel_sha256": file_sha256(prepared / PANEL_FILE),
                  "r1_manifest_sha256": file_sha256(r1 / "manifest.json"),
                  "validation_schedule_sha256": file_sha256(prepared / SCHEDULE_FILE), **sources}

    if args.stage == "holding-returns":
        settlement = holding_outcomes(valuation, engine)
        with output_directory(out) as working:
            settlement.to_csv(working / "holding_returns.csv", index=False)
            provenance.update({"verified_security_months": int(settlement.holding_return.notna().sum()),
                               "holding_returns_sha256": file_sha256(working / "holding_returns.csv")})
            write_json(working / "holding_returns_manifest.json", provenance)
        print(f"Verified {provenance['verified_security_months']:,}/{len(valuation):,} stock-level holding outcomes.")
        return

    tables = exposure_tables(valuation, schedule, forecasts, engine, config, cases, distribution)
    with output_directory(out / "exposure") as working:
        for name, table in tables.items():
            table.to_csv(working / name, index=False)
        provenance.update({"predictions_sha256": file_sha256(tuned / "predictions.csv"),
                           "fee_bps_execution_probe_only": 0,
                           "stock_level_case_ledger_sha256": file_sha256(args.project / REVIEW / "settlement_audit_ledger.csv"),
                           "artifact_sha256": {name: file_sha256(working / name) for name in tables}})
        write_json(working / "manifest.json", provenance)
    print(tables["portfolio_settlement_summary.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
