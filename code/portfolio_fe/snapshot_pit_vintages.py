"""Advance Snapshot vintage evidence without revising an earlier signal's state."""

from bisect import insort
from collections import defaultdict
from operator import index as integer_index

import numpy as np
import pandas as pd

from .fundamental_factors import next_session


VINTAGE_KEY = ["gvkey", "datadate", "pointdate"]
START = "version_evidence_date"
END = "evidence_end_date"
STATE_FIELDS = ["conflict", "conflict_reason", "visible_candidate_count"]
VENDOR_CLOCKS = ["rdq", "fdateq", "pdateq"]


def snapshot_clock_dates(frame, sessions, *, extra_lag_sessions=0, extra_months=0):
    """Compute the market-session gates for vendor timing, without assuming SEC visibility.

    The baseline Snapshot clock is the first session strictly after pointdate's
    calendar month. Lag sensitivities can shift that clock forward only. The
    optional vendor metadata delays use their own observation dates.
    """
    extra_lag_sessions = integer_index(extra_lag_sessions)
    extra_months = integer_index(extra_months)
    if extra_lag_sessions < 0 or extra_months < 0:
        raise ValueError("Snapshot lag sensitivities may only delay availability.")
    if sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique or sessions.hasnans:
        raise ValueError("Snapshot availability requires a sorted, unique market-session calendar.")
    month_end = frame.pointdate + pd.offsets.MonthEnd(0)
    if extra_months:
        month_end += pd.offsets.MonthEnd(extra_months)
    positions = sessions.searchsorted(month_end, side="right") + extra_lag_sessions
    snapshot_available = np.full(len(frame), np.datetime64("NaT"), dtype="datetime64[ns]")
    within_calendar = month_end.notna().to_numpy() & (positions < len(sessions))
    snapshot_available[within_calendar] = sessions.to_numpy()[positions[within_calendar]]
    vendor_day = frame[VENDOR_CLOCKS].max(axis=1)
    vendor_available = next_session(vendor_day, sessions)
    return pd.DataFrame({
        "snapshot_available_date": snapshot_available,
        "vendor_available_date": vendor_available,
        "vendor_timing_complete": vendor_day.isna() | vendor_available.notna(),
    }, index=frame.index)


def _one_vintage_timeline(group, columns, signatures):
    opens, closes = defaultdict(list), defaultdict(list)
    group = group.reset_index(drop=True)
    for row, (start, end) in enumerate(group[[START, END]].itertuples(index=False, name=None)):
        opens[start].append(row)
        if pd.notna(end):
            closes[end].append(row)

    active = set()
    previous = None
    for day in sorted(opens.keys() | closes.keys()):
        active.difference_update(closes.get(day, ()))
        active.update(opens.get(day, ()))
        observed = group.loc[sorted(active)]
        candidates = observed.loc[~observed.conflict].drop_duplicates(signatures)
        if observed.conflict.any():
            reason = "external_evidence_conflict"
        elif len(candidates) > 1:
            reason = "competing_snapshot_candidates"
        elif candidates.empty:
            reason = "evidence_ended"
        else:
            reason = ""

        chosen = candidates.index[0] if not reason else None
        state = (reason, len(candidates))
        if previous is not None and previous[:2] == state:
            if reason or len(group.loc[[previous[2], chosen], signatures].drop_duplicates()) == 1:
                continue
        if chosen is None:
            # Quarantine rows deliberately contain no values or candidate's evidence.
            result = group.loc[0, VINTAGE_KEY].to_dict()
        else:
            result = group.loc[chosen, columns].to_dict()
        result.update({START: day, "conflict": bool(reason), "conflict_reason": reason,
                       "visible_candidate_count": len(candidates)})
        previous = (*state, chosen)
        yield result


def prepare_vintage_events(frame, counts=None):
    """Resolve branch visibility into dated events for each issuer/quarter/pointdate.

    `version_evidence_date` starts a candidate at that session. The optional
    `evidence_end_date` withdraws it at the given session. A known competing SEC
    state can enter explicitly as a dated `conflict=True` row. Prefix candidates
    stay intact until new evidence arrives, and simultaneous changes are atomic.
    """
    required = set([*VINTAGE_KEY, START, "conflict"])
    if missing := required.difference(frame):
        raise ValueError(f"Vintage evidence fields missing: {sorted(missing)}")
    if frame[[*VINTAGE_KEY, START]].isna().any().any():
        raise ValueError("Vintage evidence requires complete keys and an effective date.")
    if not pd.api.types.is_bool_dtype(frame.conflict) or frame.conflict.isna().any():
        raise ValueError("Vintage evidence requires a nonmissing boolean conflict flag.")
    if (frame.datadate.gt(frame.pointdate) | frame.pointdate.ge(frame[START])).any():
        raise ValueError("A vintage cannot be available before its fiscal or Snapshot date.")

    for gate in ("available_date", "snapshot_available_date", "vendor_available_date"):
        if gate in frame and (frame[gate].notna() & frame[gate].gt(frame[START])).any():
            raise ValueError(f"Vintage evidence is active before its {gate} clock.")
        if gate in frame and gate != "vendor_available_date" and (frame[gate].isna() & ~frame.conflict).any():
            raise ValueError(f"An amount-bearing vintage is missing its {gate} clock.")
    if "vendor_timing_complete" in frame and (~frame.vendor_timing_complete & ~frame.conflict).any():
        raise ValueError("An observed vendor timing gate falls outside the market-session calendar.")
    ends = frame[END] if END in frame else None
    has_end = ends.notna() if ends is not None else False
    if ends is not None and (has_end & ends.le(frame[START])).any():
        raise ValueError("Vintage evidence interval must end strictly after its start.")

    affected = frame.duplicated(VINTAGE_KEY, keep=False) | has_end | frame.conflict
    public_columns = [name for name in frame if name not in [END, *STATE_FIELDS]]
    # A later observation of an otherwise identical record is a repeated
    # candidate. Distinct amount, filing or vendor metadata remains conflicting.
    signatures = [name for name in public_columns if name != START]
    stable = frame.loc[~affected, public_columns]
    stable["conflict"] = False
    stable["conflict_reason"] = ""
    stable["visible_candidate_count"] = 1
    if affected.any():
        timed = frame.loc[affected, [*public_columns, "conflict"]]
        timed[END] = ends.loc[affected] if ends is not None else pd.NaT
        transitions = [event for _, group in timed.groupby(VINTAGE_KEY, sort=False, observed=True)
                       for event in _one_vintage_timeline(group, public_columns, signatures)]
        transition_frame = pd.DataFrame.from_records(transitions, columns=stable.columns)
        for name in public_columns:
            if pd.api.types.is_datetime64_any_dtype(frame[name]):
                transition_frame[name] = transition_frame[name].astype(frame[name].dtype)
            elif pd.api.types.is_extension_array_dtype(frame[name]):
                transition_frame[name] = transition_frame[name].astype(frame[name].dtype)
        result = pd.concat([stable, transition_frame], ignore_index=True)
    else:
        stable.index = pd.RangeIndex(len(stable))
        result = stable

    if counts is not None:
        counts.update({
            "vintage_candidate_rows": len(frame),
            "vintage_branch_or_interval_rows": int(affected.sum()),
            "vintage_state_events": len(result),
            "vintage_snapshot_conflict_events": int(result.conflict_reason.eq("competing_snapshot_candidates").sum()),
            "vintage_external_conflict_events": int(result.conflict_reason.eq("external_evidence_conflict").sum()),
            "vintage_expiration_events": int(result.conflict_reason.eq("evidence_ended").sum()),
        })
    return result


def vintage_conflict_audit(events):
    """Return dated blocks and counts, without copying financial amounts."""
    event_fields = [*VINTAGE_KEY, START, "conflict_reason", "visible_candidate_count"]
    return events.loc[events.conflict, event_fields].sort_values([START, *VINTAGE_KEY], ignore_index=True)


def iterate_snapshot_as_of(rows, events):
    """Yield the eight latest fiscal quarters for each signal of one issuer.

    A current quarantine stays in place for its quarter. Usable older pointdates
    do not backfill that state. A newer, independently admissible vintage can
    supersede it only once its own evidence becomes effective.
    """
    ordered = events.sort_values([START, "pointdate", "datadate"]).itertuples(index=False)
    upcoming = next(ordered, None)
    visible, periods = {}, []
    for stock in rows.sort_values("signal_date", kind="stable").itertuples(index=False):
        while upcoming is not None and upcoming.version_evidence_date <= stock.signal_date:
            period = upcoming.datadate
            old = visible.get(period)
            if old is None:
                insort(periods, period)
            if old is None or upcoming.pointdate >= old.pointdate:
                visible[period] = upcoming
            upcoming = next(ordered, None)
        yield stock, [visible[date] for date in reversed(periods[-8:])]
