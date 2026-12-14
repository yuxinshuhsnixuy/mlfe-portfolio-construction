"""Audit strict validation replays against the existing settlement evidence."""

import argparse
import json
from pathlib import Path

import pandas as pd

from results.raw_validation_backtest_v04_r1.verify_replay_invariants import check_digest, verify
from results.settlement_review_v04.audit_final_validation_exposure import (
    BOOKING_KINDS,
    EVENT_KEY,
    identify_blockers,
    join_cases,
    read_replay,
    require,
)

REVIEW = Path("results/settlement_review_v04")
DISTRIBUTIONS = Path("results/real_data_successor_audit/event_distribution_coverage.csv")
DATE_COLUMNS = ["signal_date", "entry_date", "exit_date", "deldlydt"]
CASE_FIELDS = [
    *DATE_COLUMNS, "permno", "split", "consideration_type", "successor_permno",
    "reviewed_successor_permno", "original_holding_return", "corrected_holding_return",
    "resolution_status",
]
EXPOSURE_COUNTS = [
    "selected", "entry_holding_confirmed", "entry_holding_provisional",
    "entry_buy_confirmed", "entry_buy_provisional", "booking_holding_confirmed",
    "booking_holding_provisional",
]
REQUIRED_FEES = {0, 5, 10, 25}


def load_validation_evidence(root):
    review_manifest = json.loads((root / REVIEW / "settlement_ledger_manifest.json").read_text(encoding="utf-8"))
    ledger = root / REVIEW / "settlement_audit_ledger.csv"
    check_digest(ledger, review_manifest["output_sha256"][ledger.name])
    check_digest(root / DISTRIBUTIONS, review_manifest["input_sha256"][DISTRIBUTIONS.as_posix()])
    cases = pd.read_csv(
        ledger, parse_dates=DATE_COLUMNS,
        usecols=CASE_FIELDS, dtype={"successor_permno": "Int64", "reviewed_successor_permno": "Int64"},
    )
    cases = cases.loc[cases.split.eq("validation")].drop(columns="split")
    require(len(cases) == 24 and not cases.duplicated(EVENT_KEY).any(), "Expected 24 unique validation cases")
    distribution = pd.read_csv(
        root / DISTRIBUTIONS, parse_dates=["deldlydt"],
        usecols=["permno", "deldlydt", "delpaymenttype", "components_cash_value", "components_successor_value"],
    ).rename(columns={"deldlydt": "date"})
    return cases, distribution


def summarize_exposures(model_id, matched, bookings, blockers):
    first_blockers = blockers.loc[blockers.first_nav_blocker]
    return {
        "portfolio": model_id,
        **{field: int(matched[field].sum()) for field in EXPOSURE_COUNTS},
        "resolved_terminal_bookings": int(bookings.kind.eq("delisting").sum()),
        "estimated_terminal_bookings": int(bookings.kind.eq("estimated_delisting").sum()),
        "unresolved_terminal_bookings": int(bookings.kind.eq("unresolved_delisting").sum()),
        "distinct_unresolved_marks": len(blockers),
        "distinct_unresolved_securities": blockers.permno.nunique(),
        "first_nav_blocker_date": first_blockers.date.min(),
        "first_nav_blocker_permno": ", ".join(first_blockers.permno.astype(str)),
        "first_nav_blocker_original_permno": ", ".join(first_blockers.original_permno.dropna().astype(str)),
        "first_nav_blocker_pre_mark_weight": ", ".join(first_blockers.weight_before.map(lambda value: f"{value:.12g}")),
    }


def audit_exposure(replay, model_ids, cases, distribution):
    exposures, booked_events, all_blockers, summaries = [], [], [], []
    booking_cases = cases[[*EVENT_KEY, "resolution_status"]].rename(columns={"deldlydt": "date"})
    for model_id in (*model_ids, "EW"):
        positions, events, targets, daily = read_replay(replay, model_id)
        bookings = events.loc[events.kind.isin(BOOKING_KINDS)].copy()
        blockers = identify_blockers(model_id, events, bookings, daily)
        matched = join_cases(model_id, cases, positions, targets, events, bookings, blockers)
        bookings.insert(0, "portfolio", model_id)
        bookings = bookings.merge(distribution, on=["permno", "date"], how="left", validate="many_to_one")
        bookings = bookings.merge(
            booking_cases, on=["signal_date", "permno", "date"], how="left", validate="one_to_one",
        )
        bookings["among_24_validation_cases"] = bookings.resolution_status.notna()
        if daily.nav_valid.all():
            require(matched.blocking_date.isna().all(), f"Complete path has a known blocking case for {model_id}")
        exposures.append(matched)
        booked_events.append(bookings)
        all_blockers.append(blockers)
        summaries.append(summarize_exposures(model_id, matched, bookings, blockers))
    return {
        "validation_24_exposure.csv": pd.concat(exposures, ignore_index=True),
        "validation_booked_events.csv": pd.concat(booked_events, ignore_index=True),
        "validation_blockers.csv": pd.concat(all_blockers, ignore_index=True),
        "validation_exposure_summary.csv": pd.DataFrame(summaries),
    }


def audit_saved_validation_replay(root, replay, prepared, tuning, output):
    manifest = json.loads((replay / "manifest.json").read_text(encoding="utf-8"))
    require(
        manifest["split"] == "validation" and manifest["require_verified_settlements"]
        and not manifest["rank_weight"] and set(manifest["fee_bps"]) == REQUIRED_FEES,
        "Expected strict, equal-weight validation replay at 0, 5, 10 and 25 bps",
    )
    checks = verify(root, replay, prepared, tuning)
    base_checks = checks[checks.fallback_delret.eq(-0.3)].copy()
    require(len(base_checks) == 4 * (len(manifest["model_ids"]) + 1), "Missing or duplicate base replay path")
    checks["first_unverified_permno"] = checks["first_unverified_permno"].astype("Int64")
    cases, distribution = load_validation_evidence(root)
    tables = audit_exposure(replay, manifest["model_ids"], cases, distribution)
    tables["replay_invariants.csv"] = checks

    gate = base_checks.loc[base_checks.cost_bps.eq(5), [
        "model_id", "verified_months", "verified_daily_marks", "verified_rebalances", "first_unverified_date",
    ]].rename(columns={"model_id": "portfolio"})
    summary = tables["validation_exposure_summary.csv"].merge(gate, on="portfolio", validate="one_to_one")
    tables["validation_exposure_summary.csv"] = summary
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)
    return summary, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--replay", type=Path, default=Path("results/engineered_validation_backtest_v04"))
    parser.add_argument("--prepared", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    parser.add_argument("--tuning", type=Path, default=Path("results/engineered_validation_v04/tune"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    replay, prepared, tuning = (args.root / path for path in (args.replay, args.prepared, args.tuning))
    output = args.root / args.output if args.output is not None else replay / "settlement_audit"
    summary, checks = audit_saved_validation_replay(args.root, replay, prepared, tuning, output)
    print(summary.to_string(index=False))
    print(f"Passed {len(checks)} saved validation replay checks.")


if __name__ == "__main__":
    main()
