"""Independently recreate historical valuation from physically truncated evidence."""

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import pandas as pd

from .data import file_sha256
from .fundamental_factors import KEY, Settings
from .fundamental_sources import company_market_cap, get_calendar, link_security_months, source_paths, validate_extract
from .snapshot_pit_build import (
    BASE_FILE, DEFAULT_OUTPUT, DEFAULT_SNAPSHOT, PREFIX_CHECKS, ROOT, TIMING,
    edition_rows, load_snapshot_candidates, valuation_rows,
)
from .snapshot_pit_sec import build_sec_timeline
from .snapshot_pit_vintages import VINTAGE_KEY, snapshot_clock_dates


LOG = logging.getLogger(__name__)
BASE_DATES = ["signal_date", "fiscal_period_end", "public_date", "available_date", *TIMING]
FT_AUDIT = "snapshot_vintage_state_audit.csv"
SEC_AUDIT = "snapshot_sec_timeline_audit.csv"


def input_folder(primary_dir, in_progress):
    """Wait for the baseline and both source audits, or detect their published location."""
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        for directory in (primary_dir, in_progress):
            if directory is not None and all(
                (directory / name).is_file() for name in (BASE_FILE, FT_AUDIT, SEC_AUDIT)
            ):
                return directory
        time.sleep(2)
    raise TimeoutError("No complete corrected base valuation was available for comparison.")


def transition_cutoffs(audit, date_column, stocks):
    """Use a real issuer that spans the dispute's month-end scoring boundary."""
    dates = audit.loc[audit[date_column].between("2006-01-01", "2019-11-29")]
    starts = dates[["gvkey", date_column]].drop_duplicates().sort_values(date_column)
    for company, transition in starts.itertuples(index=False, name=None):
        signals = stocks.loc[stocks.gvkey.eq(company), "signal_date"].drop_duplicates().sort_values()
        where = signals.searchsorted(transition, side="left")
        if 0 < where < len(signals):
            return {str(day.date()) for day in signals.iloc[where - 1:where + 1]}
    return set()


def physical_prefix(candidates, clocks, cutoff):
    """Remove entire vendor rows whose own independent evidence clock starts later."""
    eligible = (candidates.pointdate.le(cutoff) & clocks.snapshot_available_date.le(cutoff)
                & clocks.vendor_timing_complete
                & (clocks.vendor_available_date.isna() | clocks.vendor_available_date.le(cutoff)))
    return candidates.loc[eligible]


def compare(args, stage):
    paths = source_paths(args.root)
    rules = Settings.read(args.root / "configs/fundamental_v04.toml")
    sessions = get_calendar(paths["calendar"])
    universe = pd.read_csv(paths["universe"], usecols=KEY, parse_dates=["signal_date"])
    stocks = company_market_cap(link_security_months(universe, paths["ccm"]), paths["cap"], rules)
    extract = validate_extract(args.snapshot)
    candidates, _ = load_snapshot_candidates(args.snapshot, stocks, rules, extract)
    clocks = snapshot_clock_dates(candidates, sessions)
    accepted_source = input_folder(args.out, args.in_progress)
    baseline = pd.read_csv(accepted_source / BASE_FILE, parse_dates=BASE_DATES,
                           dtype={"gvkey": "string"}, float_precision="round_trip")
    baseline["quarter_selection_sha256"] = baseline.quarter_selection_sha256.fillna("")
    base_sha256 = file_sha256(accepted_source / BASE_FILE)
    ft = pd.read_csv(accepted_source / FT_AUDIT, dtype={"gvkey": "string"},
                     parse_dates=["datadate", "pointdate", "version_evidence_date"])
    sec = pd.read_csv(accepted_source / SEC_AUDIT, dtype={"gvkey": "string", "cik": "string"},
                      parse_dates=["sec_conflict_start", "available_date"])
    sec_conflicts = sec.loc[sec.sec_conflict_start.notna()].copy()
    sec_conflicts.to_csv(stage / "sec_historical_conflicts.csv", index=False, date_format="%Y-%m-%d")
    ft.to_csv(stage / "snapshot_version_conflicts.csv", index=False, date_format="%Y-%m-%d")
    # Require real staged raw evidence visible before an FT-02 competing-vintage transition.
    prior = candidates[VINTAGE_KEY].assign(earliest_clock=clocks[
        ["snapshot_available_date", "vendor_available_date"]
    ].max(axis=1).where(clocks.snapshot_available_date.notna() & clocks.vendor_timing_complete))
    earliest = prior.groupby(VINTAGE_KEY, as_index=False).earliest_clock.min()
    vintage = ft.loc[ft.conflict_reason.eq("competing_snapshot_candidates")].merge(
        earliest, on=VINTAGE_KEY, how="left", validate="many_to_one"
    )
    vintage = vintage.loc[vintage.earliest_clock.lt(vintage.version_evidence_date)]
    ft_dates = transition_cutoffs(vintage, "version_evidence_date", stocks)
    sec_dates = transition_cutoffs(sec_conflicts, "sec_conflict_start", stocks)
    cutoffs = sorted(set(args.prefix_cutoff or PREFIX_CHECKS) | ft_dates | sec_dates)
    rechecks = []
    for date in cutoffs:
        cutoff = pd.Timestamp(date)
        LOG.info("Recreating historical stock-months through %s from physically visible evidence", date)
        prior_stocks = stocks.loc[stocks.signal_date.le(cutoff)]
        archived = physical_prefix(candidates, clocks, cutoff)
        filtration, _ = build_sec_timeline(paths["filings"], sessions, rules, through=cutoff)
        events, _ = edition_rows(archived, filtration, sessions, "base")
        reproduced = valuation_rows(prior_stocks, events, rules, trace_hash=True)
        expected = baseline.loc[baseline.signal_date.le(cutoff)].reset_index(drop=True)
        pd.testing.assert_frame_equal(reproduced, expected, check_dtype=False, check_exact=True)
        rechecks.append({
            "cutoff": date, "stock_months": len(reproduced),
            "published_provenance_hashes": int(reproduced.quarter_selection_sha256.ne("").sum()),
            "physically_visible_vendor_rows": len(archived), "visible_sec_intervals": len(filtration),
            "sec_conflict_boundary": date in sec_dates, "vintage_conflict_boundary": date in ft_dates,
            "keys_values_statuses_dates_and_provenance_match": True,
        })
    pd.DataFrame(rechecks).to_csv(stage / "snapshot_physical_prefix_invariance.csv", index=False)
    return {
        "corrected_baseline_sha256": base_sha256,
        "sec_competing_record_rows": len(sec_conflicts),
        "snapshot_conflict_events": len(ft),
        "candidate_amount_branches_with_later_visibility": len(vintage),
        "sec_transition_cutoffs": sorted(sec_dates), "snapshot_transition_cutoffs": sorted(ft_dates),
        "prefix_checks": rechecks, "compared_selection_digests_cover_entire_published_trace": True,
        "no_outcome_or_prediction_input": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--in-progress", type=Path)
    parser.add_argument("--prefix-cutoff", action="append")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sources = [Path(__file__).with_name(name) for name in (
        "snapshot_pit_build.py", "snapshot_pit_prefix.py", "snapshot_pit_sec.py",
        "snapshot_pit_vintages.py",
    )]
    source_sha256 = {path.name: file_sha256(path) for path in sources}
    with tempfile.TemporaryDirectory(prefix="physical_prefix_", dir=args.out) as temp:
        stage = Path(temp)
        manifest = compare(args, stage)
        if source_sha256 != {path.name: file_sha256(path) for path in sources}:
            raise ValueError("Frozen verification source changed during physical prefix testing.")
        manifest["frozen_code_sha256"] = source_sha256
        manifest["outputs_sha256"] = {p.name: file_sha256(p) for p in stage.iterdir()}
        (stage / "snapshot_physical_prefix_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for path in sorted(stage.iterdir(), key=lambda path: path.name.endswith("_manifest.json")):
            path.replace(args.out / path.name)


if __name__ == "__main__":
    main()
