"""Rebuild a separate, conservative BM/EP history using dated evidence."""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_sha256
from .fundamental_build import output_csv, serialized, valuation_status
from .fundamental_factors import AMOUNTS, KEY, VALUATION, Settings, continuous
from .fundamental_sources import (
    SEC_COLUMNS, company_market_cap, get_calendar, link_security_months, source_paths,
    typed_financials, validate_extract,
)
from .snapshot_pit_sec import build_sec_timeline
from .snapshot_pit_vintages import (
    iterate_snapshot_as_of, prepare_vintage_events, snapshot_clock_dates, vintage_conflict_audit,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/snapshot_pit_remediation_v04"
DEFAULT_SNAPSHOT = ROOT / "results/fundamental_features_v04/snapshot_extract/candidates.csv.gz"
LOG = logging.getLogger(__name__)
SOURCE = "third_party_snapshot_corrected_exploratory"
SEC_KEY = ["gvkey", "datadate", "cik", "kind"]
FINANCE = [*SEC_KEY, "pointdate", "fyearq", "fqtr", "fyr", "curcdq",
           *AMOUNTS, "fdateq", "pdateq", "rdq", "updq", "coifnd_id"]
TIMING = ["pointdate", "snapshot_available_date", "vendor_available_date",
          "version_evidence_date", "sec_state_start"]
TRACE = [*KEY, "gvkey", "datadate", "quarter_offset", "used_by", "source_version",
         "fyr", "fyearq", "fqtr", "curcdq", "cik", *SEC_COLUMNS, *TIMING,
         "fdateq", "pdateq", "rdq", "updq", "coifnd_id", "ceqq", "niq",
         "market_equity_usd_m"]
MONTHLY = [*VALUATION, "bm_status", "ep_status", "source_version", "ccm_status",
           "cap_status", "market_equity_usd_m", "fiscal_age_days", *TIMING,
           "quarter_selection_sha256"]
SCENARIOS = {"base": 0, "lag_5": 5, "lag_10": 10, "lag_month": 0}
BASE_FILE = "valuation_monthly_snapshot_corrected.csv.gz"
TRACE_FILE = "snapshot_quarter_provenance_corrected.csv.gz"
PREFIX_CHECKS = ("2006-05-31", "2009-07-31", "2009-08-31", "2015-11-30", "2019-11-29")


def load_snapshot_candidates(path, stocks, rules, manifest):
    """Use one projected read of the verified archive extract."""
    counts = Counter()
    company_ids = stocks.gvkey.dropna().unique()
    max_lookback = rules.age_days + 3 * rules.gap_max
    first_quarter = (stocks.signal_date.min() - pd.Timedelta(days=max_lookback)).strftime("%Y-%m-%d")
    fields = set(FINANCE) - {"kind"}
    frames = []
    chunks = pd.read_csv(path, dtype="string", chunksize=175_000,
                         usecols=lambda c: c.lower() in fields)
    for number, raw in enumerate(chunks, 1):
        raw.columns = raw.columns.str.lower()
        if missing := fields - set(raw):
            raise ValueError(f"Verified extract lacks valuation columns: {sorted(missing)}")
        counts["rows_read"] += len(raw)
        in_scope = raw.gvkey.isin(company_ids) & raw.datadate.ge(first_quarter)
        counts["out_of_linked_company_or_left_calendar"] += int((~in_scope).sum())
        frame = typed_financials(raw.loc[in_scope].copy(), rules, counts)
        age = (frame.pointdate - frame.datadate).dt.days
        counts["future_quarter_or_missing_snapshot"] += int((age.lt(0) | age.isna()).sum())
        counts["too_old_for_any_ep_component"] += int(age.gt(max_lookback).sum())
        within = age.between(0, max_lookback)
        counts["no_source_cik"] += int((within & (frame.cik.isna() | frame.cik.eq("0000000000"))).sum())
        accepted = within & frame.cik.notna() & frame.cik.ne("0000000000")
        frames.append(frame.loc[accepted, FINANCE])
        if number % 10 == 0:
            LOG.info("Read %s verified snapshot rows", f"{counts['rows_read']:,}")
    if counts["rows_read"] != manifest["rows_saved"]:
        raise ValueError("Snapshot extraction manifest row count disagrees with the build.")
    candidates = pd.concat(frames, ignore_index=True)
    counts["candidate_rows_before_sec_matching"] = len(candidates)
    return candidates, counts


def edition_rows(candidates, timeline, sessions, scenario):
    """Restrict each amount record to each unique-original SEC interval."""
    counts = Counter()
    dated = candidates.merge(timeline, on=SEC_KEY, how="inner")
    dated["conflict"] = dated.sec_status.eq("conflict")
    counts["vendor_candidates_joined_to_unique_sec_interval"] = int((~dated.conflict).sum())
    counts["vendor_candidates_joined_to_sec_conflict_interval"] = int(dated.conflict.sum())
    clock_source = dated[["pointdate", "fdateq", "pdateq", "rdq"]]
    clocks = snapshot_clock_dates(clock_source, sessions, extra_lag_sessions=SCENARIOS[scenario],
                                  extra_months=int(scenario == "lag_month"))
    dated = pd.concat([dated, clocks], axis=1)
    dated["version_evidence_date"] = dated[
        ["snapshot_available_date", "vendor_available_date", "available_date", "sec_state_start"]
    ].max(axis=1)
    dated["evidence_end_date"] = dated.sec_state_end
    usable = (dated.snapshot_available_date.notna() & dated.vendor_timing_complete
              & (dated.conflict | dated.available_date.notna()) & dated.sec_state_start.notna()
              & (dated.evidence_end_date.isna()
                 | dated.version_evidence_date.lt(dated.evidence_end_date)))
    counts["empty_or_unknown_combined_intervals"] = int((~usable).sum())
    possible = [*FINANCE, *SEC_COLUMNS, *TIMING[1:], "evidence_end_date", "conflict"]
    dated = dated.loc[usable, possible]
    return prepare_vintage_events(dated, counts), counts


def stock_ratios(stock, quarters, rules):
    scores = {"bm": np.nan, "ep": np.nan}
    if stock.ccm_status != "available":
        status = stock.ccm_status
    elif not quarters:
        status = "no_quarter_eligible_with_dated_evidence"
    elif not 0 <= (stock.signal_date - quarters[0].datadate).days <= rules.age_days:
        status = "stale_or_invalid_anchor"
    elif quarters[0].conflict:
        status = "conflicting_snapshot_vintage"
    else:
        status = stock.cap_status
    statuses = dict.fromkeys(scores, status)
    if status != "available":
        return scores, statuses
    today = quarters[0]
    if np.isfinite(today.ceqq):
        scores["bm"] = today.ceqq / stock.market_equity_usd_m
    else:
        statuses["bm"] = "missing_common_equity"
    if continuous(quarters, 4, rules):
        earnings = [quarter.niq for quarter in quarters[:4]]
        if np.isfinite(earnings).all():
            scores["ep"] = sum(earnings) / stock.market_equity_usd_m
        else:
            statuses["ep"] = "missing_quarterly_income"
    else:
        statuses["ep"] = "four_quarters_not_continuous_or_conflicted"
    if any(np.isinf(ratio) for ratio in scores.values()):
        raise ValueError("Unexpected infinite valuation ratio.")
    return scores, statuses


def quarter_evidence(stock, quarters, scores, writer):
    """Serialize only currently selected evidence, excluding future interval ends."""
    length = 4 if np.isfinite(scores["ep"]) else int(np.isfinite(scores["bm"]))
    signature = hashlib.sha256() if length else None
    for offset, quarter in enumerate(quarters[:length]):
        if not (quarter.datadate <= quarter.public_date < quarter.available_date
                <= quarter.version_evidence_date <= stock.signal_date
                and quarter.datadate <= quarter.pointdate < quarter.snapshot_available_date
                <= quarter.version_evidence_date
                and quarter.sec_state_start <= quarter.version_evidence_date
                and (pd.isna(quarter.vendor_available_date)
                     or quarter.vendor_available_date <= quarter.version_evidence_date)):
            raise ValueError("Value selected outside authenticated evidence clocks.")
        roles = []
        if offset == 0 and np.isfinite(scores["bm"]):
            roles.append("bm")
        if np.isfinite(scores["ep"]):
            roles.append("ep")
        evidence = [stock.permno, stock.signal_date, quarter.gvkey, quarter.datadate,
                    offset, "|".join(roles), SOURCE, int(quarter.fyr), int(quarter.fyearq),
                    int(quarter.fqtr), quarter.curcdq, quarter.cik]
        evidence.extend(getattr(quarter, name) for name in SEC_COLUMNS + TIMING)
        evidence.extend([quarter.fdateq, quarter.pdateq, quarter.rdq, quarter.updq,
                         quarter.coifnd_id, quarter.ceqq, quarter.niq,
                         stock.market_equity_usd_m])
        encoded = [serialized(value) for value in evidence]
        signature.update(json.dumps(encoded, separators=(",", ":"), allow_nan=False).encode())
        if writer is not None:
            writer.writerow(encoded)
    return signature.hexdigest() if signature else ""


def valuation_rows(stocks, events, rules, *, writer=None, trace_hash=False):
    """Evaluate the fixed universe without opening labels, returns or predictions."""
    companies = dict(tuple(events.groupby("gvkey", sort=False)))
    series = stocks.assign(universe_position=np.arange(len(stocks)))
    rows = []
    if writer is not None:
        writer.writerow(TRACE)
    for company, group in series.groupby("gvkey", dropna=False, sort=False):
        versions = companies.get(company)
        iterator = ((stock, ()) for stock in group.itertuples(index=False)) if versions is None else (
            iterate_snapshot_as_of(group, versions)
        )
        for stock, quarters in iterator:
            scores, statuses = stock_ratios(stock, quarters, rules)
            selected = any(np.isfinite(value) for value in scores.values())
            anchor = quarters[0] if selected else None
            row = {
                "row": stock.universe_position, "permno": stock.permno, "signal_date": stock.signal_date,
                "gvkey": stock.gvkey, **scores, "valuation_status": valuation_status(statuses),
                "bm_status": statuses["bm"], "ep_status": statuses["ep"], "source_version": SOURCE,
                "ccm_status": stock.ccm_status, "cap_status": stock.cap_status,
                "market_equity_usd_m": stock.market_equity_usd_m,
            }
            if anchor is not None:
                row.update(fiscal_period_end=anchor.datadate, public_date=anchor.public_date,
                           available_date=anchor.available_date,
                           fiscal_age_days=(stock.signal_date - anchor.datadate).days)
                row.update({name: getattr(anchor, name) for name in TIMING})
            if trace_hash:
                row["quarter_selection_sha256"] = quarter_evidence(stock, quarters, scores, writer)
            rows.append(row)
    table = pd.DataFrame(rows).sort_values("row").reset_index(drop=True).reindex(columns=MONTHLY)
    if not table[KEY].equals(stocks[KEY].reset_index(drop=True)) or table.duplicated(KEY).any():
        raise ValueError("Monthly universe keys or order changed.")
    return table


def coverage(table, study, scenario):
    months = table.signal_date.dt.strftime("%Y-%m")
    frame = table[KEY + ["bm_status", "ep_status"]].copy()
    frame["scenario"] = scenario
    frame["window"] = np.select(
        [months.between(study["train_start"], study["initial_train_end"]),
         months.between(study["validation_start"], study["validation_end"]),
         months.between(study["test_start"], study["test_end"])],
        ["initial_train", "validation", "heldout_data_qa_only"], default="outside_study",
    )
    frame["bm_available"] = table.bm.notna()
    frame["ep_available"] = table.ep.notna()
    frame["both_available"] = frame.bm_available & frame.ep_available
    return frame.groupby(["scenario", "window", "signal_date", "bm_status", "ep_status"],
                         as_index=False, dropna=False).agg(
        stocks=("permno", "size"), bm_available=("bm_available", "sum"),
        ep_available=("ep_available", "sum"), both_available=("both_available", "sum"),
    )


def check_prefix(candidates, stocks, timeline_options, sessions, rules, baseline, cutoffs):
    """Recreate signals from actual vendor and SEC archives truncated at each date."""
    records = []
    for date in cutoffs:
        cutoff = pd.Timestamp(date)
        LOG.info("Running actual source-prefix comparison through %s", date)
        filings, _ = build_sec_timeline(timeline_options, sessions, rules, through=cutoff)
        current = stocks.loc[stocks.signal_date.le(cutoff)]
        earlier = candidates.loc[candidates.pointdate.le(cutoff)]
        dated, _ = edition_rows(earlier, filings, sessions, "base")
        recalculated = valuation_rows(current, dated, rules, trace_hash=True)
        expected = baseline.loc[baseline.signal_date.le(cutoff)].reset_index(drop=True)
        pd.testing.assert_frame_equal(recalculated, expected, check_dtype=False, check_exact=True)
        records.append({
            "cutoff": date, "stock_months": len(recalculated),
            "trace_hashes_compared": int(recalculated.quarter_selection_sha256.ne("").sum()),
            "vendor_candidates": len(earlier), "sec_timeline_rows": len(filings),
            "matching_keys_ratios_status_dates_and_evidence": True,
        })
    return pd.DataFrame(records)


def write_build(args, stage):
    paths = source_paths(args.root)
    paths = {key: value for key, value in paths.items() if key != "current"}
    paths["snapshot_extract"] = args.snapshot
    paths["extract_manifest"] = args.snapshot.parent / "manifest.json"
    paths["fundamental_config"] = args.root / "configs/fundamental_v04.toml"
    paths["study_config"] = args.root / "configs/study.toml"
    extract = validate_extract(args.snapshot)
    rules = Settings.read(paths["fundamental_config"])
    with paths["study_config"].open("rb") as reader:
        study = tomllib.load(reader)["study"]
    if rules.age_days != study["valuation_max_age"]:
        raise ValueError("Valuation age conflicts with the frozen study.")
    universe = pd.read_csv(paths["universe"], usecols=KEY, parse_dates=["signal_date"])
    if len(universe) != 132_557 or universe.duplicated(KEY).any() or universe[KEY].isna().any().any():
        raise ValueError("Unexpected historical universe size or key uniqueness.")
    sessions = get_calendar(paths["calendar"])
    stocks = company_market_cap(link_security_months(universe, paths["ccm"]), paths["cap"], rules)
    LOG.info("Loading verified snapshot history, investor-independent calendar and issuer evidence")
    candidates, observed = load_snapshot_candidates(args.snapshot, stocks, rules, extract)
    filings, sec_audit = build_sec_timeline(paths["filings"], sessions, rules)
    if isinstance(sec_audit, pd.DataFrame):
        sec_audit.to_csv(stage / "snapshot_sec_timeline_audit.csv", index=False)
        sec_stats = {"audit_rows": len(sec_audit)}
    else:
        sec_stats = sec_audit
    month_audit = []
    coverage_manifest = {}
    for scenario in SCENARIOS:
        LOG.info("Building %s valuation input", scenario)
        events, counts = edition_rows(candidates, filings, sessions, scenario)
        if scenario == "base":
            with gzip.open(stage / TRACE_FILE, "wt", encoding="utf-8", newline="", compresslevel=2) as stream:
                baseline = valuation_rows(stocks, events, rules, writer=csv.writer(stream), trace_hash=True)
            output_csv(baseline, stage / BASE_FILE)
            vintage_conflict_audit(events).to_csv(stage / "snapshot_vintage_state_audit.csv", index=False)
            table = baseline
        else:
            table = valuation_rows(stocks, events, rules)
            output_csv(table.drop(columns="quarter_selection_sha256"),
                       stage / f"valuation_monthly_snapshot_{scenario}.csv.gz")
        month_audit.append(coverage(table, study, scenario))
        coverage_manifest[scenario] = {
            **dict(counts), "events": len(events), "rows": len(table),
            "bm_rows": int(table.bm.notna().sum()), "ep_rows": int(table.ep.notna().sum()),
            "paired_rows": int(table[["bm", "ep"]].notna().all(axis=1).sum()),
        }
        del events
    pd.concat(month_audit, ignore_index=True).to_csv(stage / "snapshot_eligibility_audit.csv", index=False)
    cutoffs = args.prefix_cutoff or list(PREFIX_CHECKS)
    competitions = filings.loc[filings.sec_status.eq("conflict"), "sec_state_start"].dropna()
    development = competitions.loc[competitions.between(study["train_start"] + "-01", "2019-11-29")]
    eligible_dates = stocks.signal_date.sort_values().unique().to_numpy()
    if not development.empty:
        insertion = np.searchsorted(eligible_dates, np.datetime64(development.min()), side="left")
        if 0 < insertion < len(eligible_dates):
            cutoffs = sorted(set(cutoffs + [str(pd.Timestamp(date).date())
                                           for date in eligible_dates[insertion - 1:insertion + 1]]))
    prefix = check_prefix(candidates, stocks, paths["filings"], sessions, rules, baseline, cutoffs)
    prefix.to_csv(stage / "snapshot_prefix_invariance.csv", index=False)
    manifest = {
        "source_classification": SOURCE, "predictions_or_outcomes_accessed": False,
        "full_universe_keys_in_input_order": True, "extract_audit": dict(observed),
        "sec_timeline": sec_stats, "scenarios": coverage_manifest,
        "snapshot_lags": {"base": "next session after pointdate calendar month-end",
                          "lag_5": "+5 sessions after base",
                          "lag_10": "+10 sessions after base",
                          "lag_month": "next session after the next calendar month-end"},
        "prefix_checks": prefix.to_dict("records"),
        "inputs_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ["snapshot_pit_build.py", "snapshot_pit_sec.py", "snapshot_pit_vintages.py"]},
        "outputs_sha256": {path.name: file_sha256(path) for path in stage.iterdir()},
    }
    (stage / "snapshot_pit_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prefix-cutoff", action="append")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build_", dir=args.out) as work:
        stage = Path(work)
        write_build(args, stage)
        for path in sorted(stage.iterdir(), key=lambda path: path.name.endswith("_manifest.json")):
            path.replace(args.out / path.name)


if __name__ == "__main__":
    main()
