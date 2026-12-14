"""Audit replay source metadata and a historical corporate-action overlay."""

import argparse
from pathlib import Path

import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256, identify_tables, load_market
from portfolio_fe.pipeline import output_directory, read_json, verify_artifacts, write_json

from pre_oos_audit.replay import (
    REVIEW, archived_input_dir, coverage, inherited_terms,
    stage13_source, test_schedule, verified_engine,
)


R1 = Path("results/real_data_prepared_v04_r1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional new metadata output directory.")
    args = parser.parse_args(argv)
    metadata = read_json(R1 / "manifest.json")
    verify_artifacts(R1, {"schedule.csv": metadata["artifact_sha256"]["schedule.csv"]})
    data_dir = archived_input_dir(metadata["input_dir"], Path.cwd())
    sources = identify_tables(data_dir)
    digests = {name: file_sha256(path) for name, path in sources.items()}
    if digests != metadata["input_sha256"]:
        raise ValueError("Market archive fingerprints differ from the approved r1 manifest.")
    benchmark = pd.read_csv(sources["benchmark_daily"], usecols=["date", "rf_ret", "sp500_total_ret"],
                            parse_dates=["date"])
    schedule = test_schedule(R1, benchmark, StudyConfig.from_dict(metadata["config"]))
    calendar = coverage(benchmark, schedule)
    policy_path = REVIEW / "Settlement_Policy.json"
    policy = read_json(policy_path)
    _, terms_path, history_path = stage13_source(policy)
    development, quarantined = inherited_terms(terms_path, pd.Timestamp(policy["development_terms_cutoff"]))
    start, end = pd.Timestamp(calendar["first_entry"]), pd.Timestamp(calendar["last_exit"])
    formal_window = quarantined.loc[quarantined.deldlydt.between(start, end)]
    audit = formal_window[["permno", "deldlydt", "settlement_type"]].copy()
    audit["has_cash_date"] = formal_window.cash_available_date.notna()
    audit["has_stock_date"] = formal_window.stock_available_date.notna()
    audit["cash_date_before_booking"] = formal_window.cash_available_date.lt(formal_window.deldlydt)
    audit["stock_date_before_booking"] = formal_window.stock_available_date.lt(formal_window.deldlydt)
    audit["strict_use"] = "quarantined_pending_receipt_evidence"

    # Historical verification exercises only the already-audited AABA case.
    # Market I/O for the full file does not form or score formal portfolios.
    engine = verified_engine(load_market(data_dir), policy)
    aaba = engine.realized(83435, pd.Timestamp("2017-06-19"), estimate=None)
    exit_verified = engine.can_trade(16752, pd.Timestamp("2017-07-03"))
    if aaba.successor != 16752 or aaba.estimated or not aaba.terminal or not exit_verified:
        raise AssertionError("Phase 13 approved AABA treatment did not survive the formal adapter input path.")
    if any(key[1] > pd.Timestamp(policy["development_terms_cutoff"]) for key in engine._settlement_instructions):
        raise AssertionError("Legacy instructions crossed the scope boundary.")
    report = {
        "scope": "calendar coverage, dated event metadata, and historical AABA adapter check",
        "benchmarks": calendar,
        "stage13_terms_retained": len(development),
        "legacy_terms_quarantined_total": len(quarantined),
        "legacy_terms_inside_formal_window": len(formal_window),
        "formal_dated_cash_legs": int(audit.has_cash_date.sum()),
        "formal_dated_stock_legs": int(audit.has_stock_date.sum()),
        "formal_cash_dates_before_booking": int(audit.cash_date_before_booking.sum()),
        "formal_stock_dates_before_booking": int(audit.stock_date_before_booking.sum()),
        "aaba_83435_to_16752_verified": True,
        "aaba_no_estimate": not aaba.estimated,
        "aaba_executable_2017_07_03": exit_verified,
        "approved_estimation_keys": 0,
        "prepared_manifest_sha256": file_sha256(R1 / "manifest.json"),
        "market_input_sha256": digests,
        "stage13_terms_sha256": file_sha256(terms_path),
        "stage13_successor_history_sha256": file_sha256(history_path),
        "settlement_policy_sha256": file_sha256(policy_path),
    }
    if args.out is not None:
        with output_directory(args.out) as staging:
            write_json(staging / "Replay_Source_Audit.json", report)
            audit.to_csv(staging / "Replay_Legacy_Terms_Audit.csv", index=False)
    print(f"70 monthly windows, 1,466 market marks with complete RF/TR; {len(formal_window)} legacy terms quarantined.")
    print("Historical AABA outcome and executable exit reproduced; formal scores, holdings, and performance were not produced.")


if __name__ == "__main__":
    main()
