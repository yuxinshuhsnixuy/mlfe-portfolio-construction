"""Load SEC filings, dated CCM links, and competing quarterly statements."""

import json
import logging
from collections import Counter

import numpy as np
import pandas as pd

from .data import file_sha256
from .fundamental_factors import AMOUNTS, KEY, next_session


SOURCE_FILES = {
    "ccm": "ccm_unique_links.csv",
    "cap": "crsp_company_share_classes_monthly_2004_2025.csv.gz",
    "filings": "wrds_sec_filings_2004_2025.csv.gz",
    "current": "compustat_fundamentals_quarterly_2004_2025.csv.gz",
}
COMPONENTS = ["gvkey", "datadate", "fyearq", "fqtr", "fyr", "curcdq", "cik", *AMOUNTS]
VENDOR_COLUMNS = ["pointdate", "pdateq", "fdateq", "rdq", "updq", "coifnd_id"]
SEC_COLUMNS = ["public_date", "available_date", "accession", "filing_form",
               "filing_date", "acceptance_date", "sec_period_end", "sec_match_type"]
VERSION_COLUMNS = [*COMPONENTS, *VENDOR_COLUMNS, *SEC_COLUMNS, "snapshot_available_date",
                   "version_evidence_date", "conflict"]
LINK_TYPES = {"LC", "LU", "LS"}
LOG = logging.getLogger(__name__)


def source_paths(root):
    paths = {key: next(root.glob(f"Team_2-T1_*/WRDS*/*/{file}"))
             for key, file in SOURCE_FILES.items()}
    paths["universe"] = root / "handoff_xinshu/data/universe_monthly.csv.gz"
    paths["calendar"] = root / "handoff_xinshu/data/benchmark_daily.csv.gz"
    return paths


def get_calendar(path):
    dates = pd.DatetimeIndex(pd.read_csv(path, usecols=["date"], parse_dates=["date"]).date)
    if len(dates) == 0 or not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans:
        raise ValueError("Trading calendar must be nonempty, sorted, and unique.")
    return dates


def link_security_months(universe, path):
    ccm = pd.read_csv(path, dtype={"GVKEY": "string", "LIID": "string"})
    ccm = ccm.rename(columns={"GVKEY": "gvkey", "LPERMNO": "permno", "LPERMCO": "ccm_permco"})
    ccm["gvkey"] = ccm.gvkey.str.strip().str.zfill(6)
    ccm = ccm.loc[ccm.gvkey.str.fullmatch(r"\d{6}", na=False) & ccm.LINKTYPE.isin(LINK_TYPES)]
    pairs = universe[KEY].merge(ccm.drop_duplicates(), on="permno", how="inner")
    # Use legal open bounds without coercing a missing link date to perpetual validity.
    first = pairs.LINKDT.replace("B", "0001-01-01")
    last = pairs.LINKENDDT.replace("E", "9999-12-31")
    day = pairs.signal_date.dt.strftime("%Y-%m-%d")
    pairs = pairs.loc[first.le(day) & last.ge(day)].copy()
    pairs["ccm_link_evidence"] = (
        pairs.LINKDT + ":" + pairs.LINKENDDT + ":" + pairs.LINKTYPE + ":" + pairs.LINKPRIM
        + ":" + pairs.LIID.fillna("")
    )
    detail = pairs.groupby(KEY).agg(
        active_link_count=("gvkey", "nunique"),
        active_company_count=("ccm_permco", "nunique"),
        ccm_link_evidence=("ccm_link_evidence", lambda s: "|".join(sorted(set(s)))),
    )
    ids = pairs[KEY + ["gvkey", "ccm_permco"]].drop_duplicates()
    ids = ids.loc[~ids.duplicated(KEY, keep=False)].merge(
        detail.reset_index(), on=KEY, validate="one_to_one"
    )
    result = universe.merge(ids, on=KEY, how="left", validate="one_to_one", sort=False)
    result["ccm_status"] = np.select(
        [result.gvkey.notna() & result.ccm_permco.notna(),
         pd.MultiIndex.from_frame(result[KEY]).isin(detail.index)],
        ["available", "ambiguous_or_incomplete_ccm_link"],
        default="no_active_ccm_link",
    )
    return result


def company_market_cap(universe, path, rules):
    fields = ["PERMCO", "PERMNO", "MthCalDt", "SecurityType", "SecuritySubType",
              "ShareType", "ShareClass", "MthCap", "MthPrc", "ShrOut"]
    cap = pd.read_csv(path, usecols=fields, keep_default_na=False, low_memory=False)
    cap = cap.rename(columns={"PERMNO": "permno", "PERMCO": "permco", "MthCalDt": "signal_date"})
    cap["signal_date"] = pd.to_datetime(cap.signal_date, format="%Y-%m-%d")
    numeric = ["MthCap", "MthPrc", "ShrOut"]
    cap[numeric] = cap[numeric].apply(pd.to_numeric, errors="coerce")
    cap = cap.drop_duplicates()
    ordinary = cap.SecurityType.eq("EQTY") & cap.SecuritySubType.eq("COM")
    ordinary &= cap.ShareType.isin(["NS", "SB", "UG"])
    # Detect wrong price/share units and unreliable or conflicting company rows.
    reconstructed = cap.MthPrc.abs() * cap.ShrOut
    matches_units = np.isclose(reconstructed, cap.MthCap, rtol=1e-5, atol=0.02)
    permno_no_conflict = ~cap.duplicated(KEY, keep=False)
    named_share_conflict = cap.ShareClass.ne("") & cap.duplicated(
        ["permco", "signal_date", "ShareClass"], keep=False
    )
    cap["qualified"] = ordinary & cap.MthCap.gt(0) & np.isfinite(cap.MthCap)
    cap["qualified"] &= matches_units & permno_no_conflict & ~named_share_conflict
    cap["class_cap_usd_thousands"] = cap.MthCap.where(cap.qualified)
    issuer_keys = ["permco", "signal_date"]
    company = cap.groupby(issuer_keys, as_index=False).agg(
        issuer_cap_ok=("qualified", "all"),
        company_class_count=("permno", "nunique"),
        market_equity_usd_thousands=("class_cap_usd_thousands", "sum"),
        company_class_permnos=("permno", lambda s: "|".join(map(str, sorted(set(s))))),
    )
    company["market_equity_usd_m"] = (
        company.market_equity_usd_thousands.where(company.issuer_cap_ok).div(rules.cap_divisor)
    )
    security = cap.loc[permno_no_conflict, KEY + ["permco"]]
    joined = universe.merge(security, on=KEY, how="left", validate="one_to_one", sort=False)
    joined = joined.merge(company.drop(columns="market_equity_usd_thousands"), on=issuer_keys,
                          how="left", validate="many_to_one", sort=False)
    link_cap_disagree = joined.ccm_permco.notna() & joined.permco.notna()
    link_cap_disagree &= joined.ccm_permco.ne(joined.permco)
    joined["cap_status"] = np.select(
        [joined.permco.isna(), link_cap_disagree, joined.market_equity_usd_m.isna()],
        ["security_cap_missing_or_conflicting", "ccm_crsp_company_mismatch", "company_cap_uncertain"],
        default="available",
    )
    joined["market_equity_usd_m"] = joined.market_equity_usd_m.where(joined.cap_status.eq("available"))
    return joined


def normalize_cik(series):
    value = series.astype("string").str.strip()
    return value.where(value.str.fullmatch(r"\d{1,10}", na=False)).str.zfill(10)


def get_filings(path, sessions, rules):
    sec = pd.read_csv(path, dtype="string", keep_default_na=False,
                      usecols=["gvkey", "cik", "regcik", "accession", "form",
                               "rdate", "fdate", "secadate"])
    sec = sec.rename(columns={"rdate": "sec_period_end", "fdate": "filing_date",
                              "secadate": "acceptance_date", "form": "filing_form"})
    sec = sec.loc[sec.filing_form.isin(rules.quarterly_forms + rules.annual_forms)].copy()
    sec["kind"] = np.where(sec.filing_form.isin(rules.quarterly_forms), "q", "a")
    keys = ["gvkey", "datadate", "cik", "kind"]
    alt = sec.rename(columns={"cik": "regcik", "regcik": "cik"})
    sec = pd.concat([sec.drop(columns="regcik"), alt.drop(columns="regcik")], ignore_index=True)
    sec["cik"] = normalize_cik(sec.cik)
    for name in ["sec_period_end", "filing_date", "acceptance_date"]:
        sec[name] = pd.to_datetime(sec[name], format="%Y-%m-%d", errors="coerce")
    sec = sec.dropna(subset=["gvkey", "sec_period_end", "cik", "kind"]).drop_duplicates()
    dated = sec.filing_date.notna() & sec.acceptance_date.notna() & sec.accession.ne("")
    sec["public_date"] = sec[["filing_date", "acceptance_date"]].max(axis=1).where(dated)
    # Compustat DATADATE may be calendarized (e.g., Apple's 52/53-week year).
    # Limit an inexact match to a true month end within seven days of the report
    # period, preserving the true SEC period and disallowing ambiguous matches.
    matches = [sec.assign(datadate=sec.sec_period_end, sec_match_type="exact")]
    for offset in (0, -1):
        end = sec.sec_period_end + pd.offsets.MonthEnd(offset)
        distance = (end - sec.sec_period_end).dt.days.abs()
        near = distance.between(1, rules.sec_tolerance_days)
        matches.append(sec.loc[near].assign(datadate=end.loc[near], sec_match_type="calendarized_month_end"))
    sec = pd.concat(matches, ignore_index=True).drop_duplicates()
    # Refuse competing originals and conflicting rows for the same accession.
    sec = sec.loc[~sec.duplicated(keys, keep=False)]
    sec = sec.loc[sec.public_date.ge(sec.datadate) & sec.public_date.ge(sec.sec_period_end)].copy()
    sec["available_date"] = next_session(sec.public_date, sessions)
    return sec[keys + SEC_COLUMNS]


def typed_financials(raw, rules, counts):
    raw["gvkey"] = raw.gvkey.str.strip().str.zfill(6)
    raw["cik"] = normalize_cik(raw.cik)
    raw["curcdq"] = raw.curcdq.str.strip().str.upper()
    for name in ["datadate", "pointdate", "fdateq", "pdateq", "rdq"]:
        if name not in raw:
            raw[name] = pd.NaT
            continue
        stripped = raw[name].str.strip()
        parsed = pd.to_datetime(stripped, format="%Y-%m-%d", errors="coerce")
        invalid = stripped.notna() & parsed.isna()
        counts[f"invalid_{name}"] += int(invalid.sum())
        raw[name] = parsed
        # An invalid nonempty timing field could represent unavailable information.
        if name in {"fdateq", "pdateq", "rdq"}:
            raw["_reject_time"] = raw.get("_reject_time", False) | invalid
    for name in [*AMOUNTS, "fyearq", "fqtr", "fyr"]:
        if name not in raw:
            raw[name] = np.nan
            continue
        parsed = pd.to_numeric(raw[name], errors="coerce").astype("float64")
        counts[f"invalid_{name}"] += int((raw[name].notna() & ~np.isfinite(parsed)).sum())
        raw[name] = parsed.where(np.isfinite(parsed))
    for name in ("updq", "coifnd_id"):
        if name not in raw:
            raw[name] = ""
    raw["kind"] = np.where(raw.fqtr.eq(4), "a", "q")
    quarter_ok = (raw.fyearq.between(1900, 2200) & raw.fyearq.mod(1).eq(0)
                  & raw.fqtr.isin([1, 2, 3, 4]) & raw.fyr.isin(range(1, 13)))
    counts["non_usd_rows"] += int(raw.curcdq.ne(rules.currency).fillna(True).sum())
    counts["invalid_fiscal_metadata_rows"] += int((~quarter_ok).sum())
    valid = quarter_ok & raw.curcdq.eq(rules.currency) & raw.datadate.notna()
    if "_reject_time" in raw:
        valid &= ~raw._reject_time
    result = raw.loc[valid].copy()
    for name in ("fyearq", "fqtr", "fyr"):
        result[name] = result[name].astype("int16")
    return result


def quarter_conflicts(frame, index, counts):
    # Distinct security identifiers are intentionally absent from these company records.
    # Equal time/amount/date/quarter signatures collapse; any conflicting economics or
    # timing for the surviving quarter key is quarantined instead of picking the first.
    frame = frame.drop_duplicates()
    counts["economic_or_timing_conflict_rows"] += int(frame.duplicated(index, keep=False).sum())
    frame["conflict"] = frame.duplicated(index, keep=False)
    # The earliest eligible branch introduces a conflict marker, not amounts.
    order = index + (["version_evidence_date"] if "version_evidence_date" in frame else [])
    return frame.sort_values(order).drop_duplicates(index)


def current_statements(path, filings, rules):
    raw = pd.read_csv(path, dtype="string", usecols=lambda c: c in
                      set(COMPONENTS + VENDOR_COLUMNS + ["indfmt", "datafmt", "consol"]))
    counts = Counter({"input_rows": len(raw)})
    raw = raw.loc[raw.indfmt.eq("INDL") & raw.datafmt.eq("STD") & raw.consol.eq("C")]
    current = typed_financials(raw, rules, counts)
    # Metadata and amounts are used for same-quarter comparisons. Ordinary Compustat
    # publication timing here is defined exclusively by the independently matched SEC filing.
    current = quarter_conflicts(current[COMPONENTS + VENDOR_COLUMNS],
                                ["gvkey", "datadate"], counts)
    current = current.assign(kind=np.where(current.fqtr.eq(4), "a", "q"))
    proxy = current.merge(filings, on=["gvkey", "datadate", "cik", "kind"], how="inner",
                          validate="many_to_one")
    proxy = proxy.loc[proxy.available_date.notna()].copy()
    proxy["snapshot_available_date"] = pd.NaT
    proxy["version_evidence_date"] = proxy.available_date
    counts["eligible_proxy_quarters"] = len(proxy)
    return current, proxy[VERSION_COLUMNS], counts


def snapshot_statements(path, universe, filings, sessions, rules):
    counts = Counter()
    columns = [*COMPONENTS, *VENDOR_COLUMNS]
    max_component_age = rules.age_days + 7 * rules.gap_max
    first_needed = (universe.signal_date.min() - pd.Timedelta(
        days=max_component_age)).strftime("%Y-%m-%d")
    universe_ids = set(universe.gvkey.dropna())
    seen_gvkeys = set()
    staged = []
    chunks = pd.read_csv(path, dtype="string", chunksize=150_000,
                         usecols=lambda c: c.lower() in columns)
    for part, chunk in enumerate(chunks, 1):
        chunk.columns = chunk.columns.str.lower()
        required = set(columns)
        if missing := required - set(chunk):
            raise ValueError(f"Extract missing required columns: {sorted(missing)}")
        counts["input_rows"] += len(chunk)
        seen_gvkeys.update(chunk.gvkey.dropna().unique())
        # Restrict RAM for this build only. Extract files retain all archival periods.
        in_scope = chunk.gvkey.isin(universe_ids) & chunk.datadate.ge(first_needed)
        chunk = typed_financials(chunk.loc[in_scope].copy(), rules, counts)
        moment_ok = chunk.pointdate.notna() & chunk.datadate.le(chunk.pointdate)
        counts["period_after_snapshot_or_missing_snapshot"] += int((~moment_ok).sum())
        # Eight quarters are the longest permitted lookback, for the initial-only
        # TTM growth coverage comparison. A version already older than this before
        # its effective date cannot appear in any continuous, timely sequence.
        too_old = (chunk.pointdate - chunk.datadate).dt.days.gt(max_component_age)
        counts["period_older_than_any_build_component"] += int(too_old.sum())
        before_sec = chunk.loc[moment_ok & ~too_old]
        joint = before_sec.merge(filings, on=["gvkey", "datadate", "cik", "kind"], how="inner",
                                 validate="many_to_one")
        counts["no_unique_original_sec_match"] += len(before_sec) - len(joint)
        end_month = joint.pointdate + pd.offsets.MonthEnd(0)
        joint["snapshot_available_date"] = next_session(end_month, sessions)
        extra_observed = joint[["fdateq", "pdateq", "rdq"]].max(axis=1)
        extra_available = next_session(extra_observed, sessions)
        unknown_extra = extra_observed.notna() & extra_available.isna()
        buildable = (joint.available_date.notna() & joint.snapshot_available_date.notna()
                     & ~unknown_extra)
        counts["timing_past_calendar_or_missing"] += int((~buildable).sum())
        joint["version_evidence_date"] = pd.concat(
            [joint.available_date, joint.snapshot_available_date, extra_available], axis=1
        ).max(axis=1)
        counts["version_metadata_after_vendor_date"] += int(extra_observed.gt(joint.pointdate).sum())
        joint["conflict"] = False
        staged.append(joint.loc[buildable, VERSION_COLUMNS])
        if part % 10 == 0:
            LOG.info("Checked %s extracted rows for quarter and version eligibility", counts["input_rows"])
    if not staged:
        raise ValueError("Snapshot extract contains no records.")
    frame = pd.concat(staged, ignore_index=True)
    count_before = len(frame)
    frame = quarter_conflicts(frame, ["gvkey", "datadate", "pointdate"], counts)
    counts["duplicates_or_conflicts_collapsed"] = count_before - len(frame)
    counts["eligible_version_keys"] = len(frame)
    counts["input_gvkeys_seen"] = len(seen_gvkeys)
    return frame, seen_gvkeys, counts


def validate_extract(path):
    with (path.parent / "manifest.json").open(encoding="utf-8-sig") as fh:
        manifest = json.load(fh)
    if not (manifest["full_scan"] and manifest["crc_verified"]
            and manifest["source_bytes"] == manifest["bytes_read"]
            and manifest["rows_invalid"] == 0):
        raise ValueError("Full extraction manifest and verified ZIP CRC are required.")
    if manifest["gzip_bytes"] != path.stat().st_size or manifest["gzip_sha256"] != file_sha256(path):
        raise ValueError("Snapshot extract differs from the verified extraction manifest.")
    return manifest
