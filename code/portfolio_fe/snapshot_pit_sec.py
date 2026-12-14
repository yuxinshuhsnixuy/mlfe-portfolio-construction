"""Dated SEC original-filing evidence for the isolated Snapshot pilot.

The timing clock is the later of the filing and acceptance dates, followed by
the next exchange session. WRDS metadata does not record when its own candidate
row or a correction to that row first entered the feed. Two different clocks
for one accession are an observed metadata conflict. Their dated onset in this
timeline is conditional on the clocks in the supplied archive.
"""

import numpy as np
import pandas as pd

from .fundamental_factors import next_session
from .fundamental_sources import SEC_COLUMNS, normalize_cik


RAW_SEC_FIELDS = ["gvkey", "cik", "regcik", "accession", "form", "rdate", "fdate", "secadate"]
SEC_KEYS = ["gvkey", "datadate", "cik", "kind"]
SEC_STATE_COLUMNS = ["sec_state_start", "sec_state_end", "sec_status", "sec_conflict_reason"]
TIMELINE_COLUMNS = SEC_KEYS + SEC_STATE_COLUMNS + SEC_COLUMNS
_DATES = ["sec_period_end", "filing_date", "acceptance_date"]
_MATCH_FIELDS = SEC_KEYS + SEC_COLUMNS


def _read_filings(source):
    if not isinstance(source, pd.DataFrame):
        return pd.read_csv(source, usecols=RAW_SEC_FIELDS, dtype="string", keep_default_na=False)
    missing = set(RAW_SEC_FIELDS) - set(source)
    if missing:
        raise ValueError(f"Missing SEC source fields: {sorted(missing)}")
    return source[RAW_SEC_FIELDS].reset_index(drop=True)


def _candidates(source, sessions, rules):
    sec = _read_filings(source)
    sec = sec.rename(columns={"rdate": "sec_period_end", "fdate": "filing_date",
                              "secadate": "acceptance_date", "form": "filing_form"})
    sec["filing_form"] = sec.filing_form.astype("string").str.strip().str.upper()
    base_form = sec.filing_form.str.removesuffix("/A")
    originals = rules.quarterly_forms + rules.annual_forms
    sec = sec.loc[base_form.isin(originals)].copy()
    sec["amendment"] = sec.filing_form.str.endswith("/A")
    sec["kind"] = np.where(base_form.loc[sec.index].isin(rules.quarterly_forms), "q", "a")
    gvkey = sec.gvkey.astype("string").str.strip()
    sec["gvkey"] = gvkey.where(gvkey.str.fullmatch(r"[0-9]{1,6}")).str.zfill(6)
    sec["cik"] = normalize_cik(sec.cik)
    sec["regcik"] = normalize_cik(sec.regcik)
    sec["accession"] = sec.accession.astype("string").fillna("").str.strip()
    for name in _DATES:
        sec[name] = pd.to_datetime(sec[name], format="%Y-%m-%d", errors="coerce")

    registrant = sec.loc[sec.regcik.notna() & (sec.cik.isna() | sec.regcik.ne(sec.cik))]
    sec = pd.concat([sec.drop(columns="regcik"),
                     registrant.drop(columns="cik").rename(columns={"regcik": "cik"})],
                    ignore_index=True).drop_duplicates()
    sec = sec.dropna(subset=["gvkey", "cik", "sec_period_end"])
    exact = sec.assign(datadate=sec.sec_period_end, sec_match_type="exact")
    matches = [exact]
    for offset in (0, -1):
        end = sec.sec_period_end + pd.offsets.MonthEnd(offset)
        near = (sec.sec_period_end - end).dt.days.abs().between(1, rules.sec_tolerance_days)
        matches.append(sec.loc[near].assign(datadate=end.loc[near],
                                            sec_match_type="calendarized_month_end"))
    candidates = pd.concat(matches, ignore_index=True).drop_duplicates()

    clocks_complete = candidates[["filing_date", "acceptance_date"]].notna().all(axis=1)
    candidates["public_date"] = candidates[["filing_date", "acceptance_date"]].max(axis=1).where(clocks_complete)
    candidates["available_date"] = next_session(candidates.public_date, sessions)
    before_period = (candidates.public_date.lt(candidates.datadate)
                     | candidates.public_date.lt(candidates.sec_period_end))
    candidates["sec_candidate_disposition"] = np.select(
        [candidates.amendment, ~clocks_complete, candidates.accession.eq(""), before_period,
         candidates.available_date.isna()],
        ["amendment_excluded", "missing_or_invalid_filing_clock", "missing_accession",
         "public_clock_before_period", "next_session_not_observed"],
        default="dated_original",
    )
    return candidates


def _states_and_conflicts(dated):
    ambiguous = dated.duplicated(SEC_KEYS, keep=False)
    unique = dated.loc[~ambiguous, _MATCH_FIELDS].assign(
        sec_state_start=lambda x: x.available_date, sec_state_end=pd.NaT,
        sec_status="unique_original", sec_conflict_reason="",
    )
    timeline, conflicts = [unique[TIMELINE_COLUMNS]], []
    contenders = dated.loc[ambiguous].sort_values([*SEC_KEYS, "available_date", "accession"])
    for _, group in contenders.groupby(SEC_KEYS, sort=False):
        first, conflict_date = group.available_date.iloc[:2]
        visible = group.loc[group.available_date.le(conflict_date)]
        reasons = []
        if visible.accession.nunique() > 1:
            reasons.append("competing_original_accessions")
        if visible.accession.duplicated().any():
            reasons.append("same_accession_inconsistent_metadata")
        reason = "|".join(reasons)
        if first < conflict_date:
            first_record = group.iloc[:1][_MATCH_FIELDS].assign(
                sec_state_start=first, sec_state_end=conflict_date,
                sec_status="unique_original", sec_conflict_reason="",
            )
            timeline.append(first_record[TIMELINE_COLUMNS])
        blocker = group.iloc[:1][SEC_KEYS].assign(
            sec_state_start=conflict_date, sec_state_end=pd.NaT, sec_status="conflict",
            sec_conflict_reason=reason,
        )
        for name in SEC_COLUMNS:
            empty = pd.NaT if name in _DATES + ["public_date", "available_date"] else ""
            blocker[name] = pd.Series(empty, index=blocker.index, dtype=group[name].dtype)
        timeline.append(blocker[TIMELINE_COLUMNS])
        conflicts.append(group.assign(sec_first_dated_original=first,
                                      sec_conflict_start=conflict_date,
                                      sec_conflict_reason=reason))

    timeline = pd.concat(timeline, ignore_index=True).sort_values([*SEC_KEYS, "sec_state_start"],
                                                                ignore_index=True)
    concurrent = timeline.duplicated([*SEC_KEYS, "sec_state_start"])
    if concurrent.any():
        raise AssertionError("Multiple SEC states begin at the same date for one key")
    return timeline, conflicts


def build_sec_timeline(source, sessions, rules, *, through=None):
    """Return original evidence intervals and a separate conflict/exclusion audit.

    Interval starts are inclusive and ends exclusive. An open interval has NaT
    as its end. A later competing original ends a previously unique interval on
    the second candidate's first eligible trading session. A tie only generates
    a conflict state. Amendments stay out of the original-filing candidate set.

    Missing or invalid clocks do not introduce a fabricated effective date.
    Such rows are recorded as evidence limitations in the audit. The optional
    through date caps the usable archive prefix. Audit rows without a dated
    availability remain explicitly undated and cannot inform earlier features.
    """
    sessions = pd.DatetimeIndex(sessions)
    if (len(sessions) == 0 or not sessions.is_monotonic_increasing or not sessions.is_unique
            or sessions.hasnans or sessions.tz is not None or not sessions.equals(sessions.normalize())):
        raise ValueError("SEC timing requires sorted, unique, timezone-naive trading dates")
    if through is not None:
        through = pd.Timestamp(through)
        if pd.isna(through) or through.tz is not None or through != through.normalize():
            raise ValueError("SEC timing cutoff must be a timezone-naive date")

    candidates = _candidates(source, sessions, rules)
    if through is not None:
        known_date = candidates.available_date.fillna(candidates.public_date)
        candidates = candidates.loc[known_date.isna() | known_date.le(through)]
    dated = candidates.sec_candidate_disposition.eq("dated_original")
    timeline, conflicts = _states_and_conflicts(candidates.loc[dated])
    excluded = candidates.loc[~dated].assign(
        sec_first_dated_original=pd.NaT, sec_conflict_start=pd.NaT, sec_conflict_reason="",
    )
    audit = pd.concat([excluded, *conflicts], ignore_index=True)
    audit = audit[_MATCH_FIELDS + ["sec_candidate_disposition", "sec_first_dated_original",
                                  "sec_conflict_start", "sec_conflict_reason"]]
    return timeline, audit.sort_values([*SEC_KEYS, "available_date", "accession"], ignore_index=True)
