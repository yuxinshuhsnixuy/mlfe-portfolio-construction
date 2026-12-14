"""Independently verify Phase 14D valuation outputs without opening a return panel."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import file_sha256
from .fundamental_factors import Settings
from .fundamental_handoff import _keys_in_file_order, validate_valuation
from .fundamental_sources import source_paths
from .pipeline import read_json, write_json


STAGE = Path("results/snapshot_pit_remediation_v04")
ORIGINAL = Path("results/fundamental_features_v04")
KEY = ["signal_date", "permno"]
TRACE_DATES = [
    "signal_date", "datadate", "sec_period_end", "filing_date", "acceptance_date", "public_date",
    "available_date", "pointdate", "snapshot_available_date", "vendor_available_date", "version_evidence_date",
    "sec_state_start", "rdq", "pdateq", "fdateq",
]
VENDOR_KEY = ["gvkey", "datadate", "pointdate", "cik", "curcdq"]
VENDOR_DATES = ["rdq", "pdateq", "fdateq"]
VENDOR_NUMBERS = ["ceqq", "niq", "fyr", "fyearq", "fqtr"]
SEC_IDENTITY = ["gvkey", "cik", "accession", "filing_form", "sec_period_end", "filing_date", "acceptance_date"]


def _require_all(mask, message):
    if not mask.fillna(False).all():
        raise ValueError(f"{message} ({int((~mask.fillna(False)).sum()):,} rows).")


def _session_after(dates, calendar):
    points = dates.to_numpy(dtype="datetime64[ns]")
    sessions = calendar.to_numpy(dtype="datetime64[ns]")
    offsets = sessions.searchsorted(points, side="right")
    next_dates = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = (offsets < len(sessions)) & ~np.isnat(points)
    next_dates[valid] = sessions[offsets[valid]]
    return pd.Series(next_dates, index=dates.index)


def _issuers(series, width):
    value = series.astype("string").str.strip()
    return value.where(value.str.fullmatch(rf"\d{{1,{width}}}", na=False)).str.zfill(width)


def _verify_time(trace, calendar, settings):
    source = trace[["filing_date", "acceptance_date"]].max(axis=1)
    month_end = trace.pointdate + pd.offsets.MonthEnd(0)
    vendor = _session_after(month_end, calendar)
    disclosure = _session_after(source, calendar)
    other_date = trace[VENDOR_DATES].max(axis=1)
    additional = _session_after(other_date, calendar)
    evidence = pd.concat([vendor, disclosure, additional], axis=1).max(axis=1)
    actual_period = trace.sec_period_end
    dating = (
        trace[["filing_date", "acceptance_date"]].notna().all(axis=1)
        & trace.public_date.eq(source) & trace.available_date.eq(disclosure)
        & source.ge(trace.datadate) & source.ge(actual_period)
        & trace.pointdate.ge(trace.datadate) & trace.snapshot_available_date.eq(vendor)
        & trace.sec_state_start.eq(disclosure)
        & (trace.vendor_available_date.eq(additional) | (trace.vendor_available_date.isna() & additional.isna()))
        & (additional.notna() | other_date.isna())
        & trace.version_evidence_date.eq(evidence) & evidence.le(trace.signal_date)
    )
    _require_all(dating, "Invalid source, calendar or visible date")
    distances = (trace.datadate - actual_period).dt.days.abs()
    nearby = trace.datadate.dt.is_month_end & distances.between(1, settings.sec_tolerance_days)
    match = (distances.eq(0) & trace.sec_match_type.eq("exact")) | (
        nearby & trace.sec_match_type.eq("calendarized_month_end"))
    _require_all(match, "Fiscal period is neither exact nor validly calendarized")
    kinds = np.where(trace.fqtr.eq(4), trace.filing_form.isin(settings.annual_forms),
                     trace.filing_form.isin(settings.quarterly_forms))
    _require_all(pd.Series(kinds, index=trace.index), "Weak SEC document treated as an original financial filing")


def _verify_raw_filings(trace, path):
    columns = {"rdate": "sec_period_end", "fdate": "filing_date", "secadate": "acceptance_date",
               "form": "filing_form"}
    sec = pd.read_csv(path, usecols=[*columns, "gvkey", "cik", "regcik", "accession"], dtype="string")
    sec = sec.rename(columns=columns)
    sec["gvkey"] = _issuers(sec.gvkey, 6)
    sec["cik"] = _issuers(sec.cik, 10)
    sec["regcik"] = _issuers(sec.regcik, 10)
    for field in ("sec_period_end", "filing_date", "acceptance_date"):
        sec[field] = pd.to_datetime(sec[field], format="%Y-%m-%d", errors="coerce")
    by_registrant = sec.drop(columns="cik").rename(columns={"regcik": "cik"})
    allowed = pd.concat([sec[SEC_IDENTITY], by_registrant[SEC_IDENTITY]], ignore_index=True)
    distinct = trace[SEC_IDENTITY].drop_duplicates()
    matched = distinct.merge(allowed.dropna().drop_duplicates(), on=SEC_IDENTITY, how="left", indicator=True,
                             validate="one_to_one")
    _require_all(matched._merge.eq("both"), "Trace filing or its date/issuer does not exist in the SEC metadata")
    return len(distinct)


def _verify_raw_vintages(trace, path):
    cols = [*VENDOR_KEY, *VENDOR_DATES, *VENDOR_NUMBERS]
    selection = trace[cols].drop_duplicates().reset_index(drop=True)
    pending = selection.index
    for date in ["datadate", "pointdate", *VENDOR_DATES]:
        selection[date] = selection[date].dt.strftime("%Y-%m-%d").astype("string")
    selection = selection.reset_index(names="source_check_id")
    for frame in pd.read_csv(path, usecols=lambda name: name.lower() in cols,
                             dtype="string", chunksize=200_000):
        frame.columns = frame.columns.str.lower()
        frame["gvkey"] = _issuers(frame.gvkey, 6)
        frame["cik"] = _issuers(frame.cik, 10)
        frame["curcdq"] = frame.curcdq.str.strip().str.upper()
        joined = selection.loc[pending].merge(frame, on=VENDOR_KEY, suffixes=("", "_raw"), how="inner")
        matches = np.ones(len(joined), dtype=bool)
        for field in VENDOR_DATES:
            actual = joined[field + "_raw"].str.strip()
            equal = joined[field].eq(actual).fillna(False) | (joined[field].isna() & actual.isna())
            matches &= equal.to_numpy(dtype=bool)
        for field in VENDOR_NUMBERS:
            actual = pd.to_numeric(joined[field + "_raw"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            matches &= np.isclose(joined[field].to_numpy(dtype=float), actual, equal_nan=True, rtol=1e-13, atol=1e-12)
        pending = pending.difference(joined.loc[matches, "source_check_id"])
        if pending.empty:
            break
    if len(pending):
        raise ValueError(f"{len(pending):,} selected vendor values or associated dates are missing from the staged extract.")
    return len(selection)


def _verify_amounts(trace, valuation, cap_history, settings):
    exposures = valuation.set_index(KEY).sort_index()
    anchor = trace.loc[trace.quarter_offset.eq(0)].set_index(KEY).sort_index()
    active = exposures[["bm", "ep"]].notna().any(axis=1)
    selected = exposures.loc[active]
    if not anchor.index.equals(selected.index):
        raise ValueError("Stock-months with a ratio and those with anchor evidence differ.")
    for source, reported in (("datadate", "fiscal_period_end"), ("public_date", "public_date"),
                             ("available_date", "available_date"), ("gvkey", "gvkey")):
        pd.testing.assert_series_equal(anchor[source], selected[reported], check_names=False, check_dtype=False)
    age = (selected.index.get_level_values("signal_date") - anchor.datadate).dt.days
    _require_all(age.between(0, settings.age_days), "Anchor exceeds the frozen 185-calendar-day limit")
    cap = cap_history.set_index(KEY).market_equity_usd_m
    traced = trace.merge(cap.rename("original_cap"), on=KEY, how="left", validate="many_to_one")
    same_cap = np.isclose(traced.market_equity_usd_m, traced.original_cap, rtol=1e-13, atol=0)
    _require_all(traced.market_equity_usd_m.gt(0) & same_cap,
                 "The staged ratio denominator differs from the frozen 04 company capitalisation")
    if trace.duplicated(KEY + ["quarter_offset"]).any() or trace.duplicated(KEY + ["datadate"]).any():
        raise ValueError("A quarter or offset is reused inside a stock-month.")

    totals = {}
    for concept, expected in (("bm", 1), ("ep", 4)):
        used = trace.loc[trace.used_by.str.contains(rf"(?:^|\|){concept}(?:\||$)", case=False, na=False)]
        used = used.sort_values([*KEY, "quarter_offset"])
        groups = used.groupby(KEY, sort=True)
        offsets = groups.quarter_offset.agg(["size", "min", "max"])
        _require_all(offsets["size"].eq(expected) & offsets["min"].eq(0) & offsets["max"].eq(expected - 1),
                     f"Missing or invalid {concept} lineage")
        first = used.loc[used.quarter_offset.eq(0)].set_index(KEY)
        if concept == "bm":
            computed = first.ceqq / first.market_equity_usd_m
        else:
            period = (used.fyearq * 4 + used.fqtr).groupby([used[k] for k in KEY], sort=True).diff()
            gaps = -groups.datadate.diff().dt.days
            _require_all(period.dropna().eq(-1) & gaps.dropna().between(settings.gap_min, settings.gap_max),
                         "The EP TTM period contains a missed or mismatched fiscal quarter")
            _require_all(groups.fyr.nunique().eq(1) & groups.gvkey.nunique().eq(1)
                         & groups.curcdq.nunique().eq(1), "A TTM sequence crosses fiscal calendars, issuers or currencies")
            computed = groups.niq.sum(min_count=4) / first.market_equity_usd_m
        pd.testing.assert_series_equal(computed, exposures[concept].dropna(), check_names=False, check_dtype=False,
                                       check_exact=False, rtol=1e-12, atol=1e-13)
        totals[concept] = len(computed)
    return totals


def run(root, stage):
    study_path = root / "configs/study.toml"
    rules_path = root / "configs/fundamental_v04.toml"
    schedule = load_config(study_path)
    settings = Settings.read(rules_path)
    paths = source_paths(root)
    calendar = pd.DatetimeIndex(pd.read_csv(paths["calendar"], usecols=["date"], parse_dates=["date"]).date)
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Unexpected market session calendar.")
    ordered_keys = _keys_in_file_order(paths["universe"])
    if len(ordered_keys) != 132_557:
        raise ValueError("Unexpected handoff universe count.")
    values_path = stage / "valuation_monthly_snapshot_corrected.csv.gz"
    lineage_path = stage / "snapshot_quarter_provenance_corrected.csv.gz"
    eligibility_path = stage / "snapshot_eligibility_audit.csv"
    valuation = validate_valuation(values_path, ordered_keys, calendar, schedule)
    trace = pd.read_csv(lineage_path, parse_dates=TRACE_DATES, dtype={"gvkey": "string", "cik": "string"},
                        low_memory=False)
    _require_all(trace.cik.str.fullmatch(r"[0-9]{10}", na=False) & trace.curcdq.eq(settings.currency),
                 "Asset amount or issuer outside qualified source coordinates")
    _verify_time(trace, calendar, settings)
    cap_path = root / ORIGINAL / "fundamental_features_monthly.csv.gz"
    history = pd.read_csv(cap_path, usecols=[*KEY, "market_equity_usd_m"], parse_dates=["signal_date"])
    counts = _verify_amounts(trace, valuation, history, settings)
    filing_keys = _verify_raw_filings(trace, paths["filings"])
    extract_dir = root / ORIGINAL / "snapshot_extract"
    extract_path = extract_dir / "candidates.csv.gz"
    extract = read_json(extract_dir / "manifest.json")
    if not (extract["full_scan"] and extract["crc_verified"] and file_sha256(extract_path) == extract["gzip_sha256"]):
        raise ValueError("Frozen extracted candidate failed SHA-256 or original CRC evidence.")
    raw_vintage_rows = _verify_raw_vintages(trace, extract_path)
    paired = valuation[["bm", "ep"]].notna().all(axis=1)
    parts = ["key_rows", "bm_rows", "ep_rows", "bm_ep_rows"]
    features = valuation.assign(key_rows=1, bm_rows=valuation.bm.notna(), ep_rows=valuation.ep.notna(), bm_ep_rows=paired)
    monthly = features.groupby("signal_date", as_index=False)[parts].sum()
    summary = pd.read_csv(eligibility_path, parse_dates=["signal_date"])
    audited = summary.loc[summary.scenario.eq("base")].groupby("signal_date", as_index=False)[
        ["stocks", "bm_available", "ep_available", "both_available"]].sum().set_axis(monthly.columns, axis=1)
    pd.testing.assert_frame_equal(monthly, audited, check_dtype=False)
    coverage_path = stage / "mechanical_monthly_coverage.csv"
    monthly.to_csv(coverage_path, index=False, date_format="%Y-%m-%d")
    write_json(stage / "Independent_Valuation_Acceptance.json", {
        "rows_in_original_key_order": len(ordered_keys), "populated_bm_ep": int(paired.sum()),
        "recomputed_ratio_rows": counts, "accepted_component_rows": len(trace),
        "distinct_sec_issuer_filing_evidence_verified": filing_keys,
        "distinct_published_vendor_rows_verified": raw_vintage_rows,
        "post_signal_component_rows": 0, "formal_test_outcomes_read": 0,
        "publication_lag": "first trading session after named snapshot month end; scenario assumed",
        "input_sha256": {str(path.relative_to(root)): file_sha256(path) for path in
                         [*paths.values(), cap_path, rules_path, study_path, extract_path]},
        "outputs_checked_sha256": {path.name: file_sha256(path) for path in
                                   [values_path, lineage_path, eligibility_path, coverage_path]},
    })
    print(f"Independent acceptance passed {len(ordered_keys):,} ordered keys, {len(trace):,} component rows "
          f"and {raw_vintage_rows:,} distinct selected vendor records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, (args.output or root / STAGE).resolve())


if __name__ == "__main__":
    main()
