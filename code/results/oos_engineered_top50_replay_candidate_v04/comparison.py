"""Read sealed Raw paths and compare only common, continuously verified months."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.data import file_sha256
from portfolio_fe.metrics import HOLDING_KEYS
from portfolio_fe.oos_evaluation import _holding_grid, _net_status, hac_t
from portfolio_fe.replay_checkpoints import (
    LEDGER_FILES, _calendar, _csv_bytes, _fingerprint, _keys, load_path_checkpoint,
)


FEES = (0, 5, 10, 25)
PAIRS = (("E1", "M1"), ("E2", "M2"), ("E3", "M5"))
_MEASURES = ("net_return", "cost", "turnover_half", "entry_nav", "exit_nav", "nav_valid")
_VALUES = ("net_return", "gross_return", "cost", "cash_cost", "half_turnover")
# These ClaimBook actions invalidate the current NAV mark. Other events,
# such as rejected duplicate payments, can appear without breaking the path.
_SETTLEMENT_BREAK_ACTIONS = frozenset({
    "unresolved_new_right", "late_revised_terms_unresolved", "conflicting_rights_payment_amount",
    "unresolved_successor_mark", "unresolved_right_mark",
})


@dataclass(frozen=True)
class MonthlyLedger:
    monthly: pd.DataFrame
    first_unverified_date: str | pd.Timestamp | None = None
    first_unverified_reason: str | None = None


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _read_bound_bytes(root, relative, digest):
    file = root / relative
    _require(file.is_file() and file.resolve() == file, f"Missing or linked ledger input: {file}")
    data = file.read_bytes()
    _require(sha256(data).hexdigest() == digest, f"Ledger input differs from its seal: {file}")
    return data


def verify_raw_ledgers(raw_root, manifest_sha256, *, pool_keys, schedule):
    """Verify precisely the 12 selected Raw base paths without parsing their CSVs."""
    raw_root = Path(raw_root).absolute()
    _require(raw_root.resolve() == raw_root, "Raw replay root must not be a link")
    complete = json.loads(_read_bound_bytes(raw_root, "complete/manifest.json", manifest_sha256))
    request = complete["request"]
    artifacts = complete["artifact_sha256"]
    _require(complete.get("schema") == "formal-replay-complete-v2"
             and request.get("batch_id") == "core_03"
             and request.get("training_scheme") == "fixed"
             and request.get("model_scope") == "core_only"
             and request.get("weighting_scheme") == "equal"
             and request.get("settlement_mode") == "research_v2"
             and request.get("fee_bps") == list(FEES), "Raw replay scope differs from the comparison")
    frozen_job = json.loads(_read_bound_bytes(raw_root, "job.json", artifacts["job.json"]))
    _require(frozen_job == request, "Raw replay job differs from its completion seal")
    keys = _keys(pool_keys).sort_values(["signal_date", "permno"])
    pool_digest = sha256(_csv_bytes(keys)).hexdigest()
    calendar_digest = sha256(_csv_bytes(_calendar(schedule))).hexdigest()
    common_binding = {
        "request_sha256": _fingerprint(request), "training_scheme": "fixed", "weighting_scheme": "equal",
        "pool": "full", "pool_keys_sha256": pool_digest, "calendar_sha256": calendar_digest,
        "predictions_sha256": request["predictions_sha256"], "market_sha256": request["market_sha256"],
        "settlement_sha256": request["settlement_sha256"], "policy_sha256": request["settlement_policy_sha256"],
        "scenario": "base",
    }
    ledgers = {}
    for _, model in PAIRS:
        for fee in FEES:
            relative = f"runs/{model}/{fee}bps/base"
            _require(relative in request["planned_base_paths"], f"Raw path is outside the sealed plan: {relative}")
            digest = complete["path_manifest_sha256"][relative]
            manifest_file = f"{relative}/manifest.json"
            _require(artifacts.get(manifest_file) == digest, f"Raw path receipts disagree: {relative}")
            manifest = json.loads(_read_bound_bytes(raw_root, manifest_file, digest))
            expected = {**common_binding, "model_id": model, "fee_bps": fee}
            _require(all(manifest["binding"].get(name) == value for name, value in expected.items()),
                     f"Raw path policy, version, stock pool, calendar or identity mismatch: {relative}")
            folder = raw_root / relative
            for file in LEDGER_FILES:
                _require((folder / file).resolve() == folder / file, f"Linked Raw ledger artifact: {relative}/{file}")
            _require(manifest == load_path_checkpoint(folder, manifest["binding"])
                     and manifest["audit"].get("fee_bps") == fee and manifest["audit"].get("scenario") == "base"
                     and all(artifacts.get(f"{relative}/{file}") == manifest["artifact_sha256"][file]
                             for file in LEDGER_FILES)
                     and file_sha256(folder / "manifest.json") == digest,
                     f"Raw path changed or differs from its completion seal: {relative}")
            ledgers[model, fee] = manifest
    return ledgers


def load_ledger(path, manifest):
    """Read bound performance rows and same-day trade and settlement break diagnostics."""
    path = Path(path).absolute()
    hashes = manifest["artifact_sha256"]
    monthly = pd.read_csv(BytesIO(_read_bound_bytes(path, "monthly.csv", hashes["monthly.csv"])),
                          parse_dates=HOLDING_KEYS, float_precision="round_trip")
    date = manifest["audit"]["first_unverified_date"]
    reason = None
    if date is not None:
        day = pd.Timestamp(date)
        events = pd.read_csv(BytesIO(_read_bound_bytes(path, "trades_and_events.csv", hashes["trades_and_events.csv"])),
                             usecols=["date", "kind", "reason"], parse_dates=["date"])
        settlement = pd.read_csv(BytesIO(_read_bound_bytes(path, "settlement.csv", hashes["settlement.csv"])),
                                 usecols=["date", "action"], parse_dates=["date"])
        trade_breaks = events.date.eq(day) & events.kind.isin({"unresolved_delisting", "unresolved_return"})
        settlement_breaks = settlement.date.eq(day) & settlement.action.isin(_SETTLEMENT_BREAK_ACTIONS)
        reasons = set(events.loc[trade_breaks, "reason"].dropna())
        reasons.update(settlement.loc[settlement_breaks, "action"])
        reason = "|".join(sorted(reasons)) if reasons else "unverified_nav_without_unresolved_event_reason"
    return MonthlyLedger(monthly, date, reason)


def _align_arm(ledger, calendar):
    data = ledger.monthly.loc[:, HOLDING_KEYS + list(_MEASURES)].copy()
    data[HOLDING_KEYS] = data[HOLDING_KEYS].apply(pd.to_datetime, errors="raise")
    _require(not data.signal_date.isna().any() and data.signal_date.is_unique,
             "Missing or duplicate monthly ledger signal date")
    _require(data.signal_date.isin(calendar.signal_date).all(), "Monthly ledger signal date outside execution calendar")
    data["cash_cost"] = data.cost.astype(float)
    data["cost"] = data.cash_cost.div(data.entry_nav.where(data.entry_nav.gt(0)))
    data = data.rename(columns={"turnover_half": "half_turnover"})
    data["status"] = _net_status(data, "net_return")
    accounting = data[["cost", "half_turnover"]]
    invalid_accounting = (~np.isfinite(accounting) | accounting.lt(0)).any(axis=1)
    data.loc[data.status.eq("ok") & invalid_accounting, "status"] = "invalid_monthly_accounting"
    aligned = calendar.merge(data, on="signal_date", how="left", validate="one_to_one", suffixes=("", "_ledger"))
    wrong_window = aligned.status.notna() & (
        aligned.entry_date.ne(aligned.entry_date_ledger) | aligned.exit_date.ne(aligned.exit_date_ledger)
    )
    aligned["status"] = aligned.status.fillna("missing_month").mask(wrong_window, "holding_window_mismatch")
    if ledger.first_unverified_date is not None:
        bad = aligned.exit_date.ge(pd.Timestamp(ledger.first_unverified_date))
        aligned.loc[bad & aligned.status.eq("ok"), "status"] = "unverified_nav"
    return aligned


def _break_reason(label, status, ledger, exit_date):
    detail = f"{label}:{status}"
    date = ledger.first_unverified_date
    if status == "unverified_nav" and date is not None and pd.Timestamp(date) <= exit_date:
        detail += f"@{pd.Timestamp(date):%Y-%m-%d}"
        if ledger.first_unverified_reason:
            detail += f":{ledger.first_unverified_reason}"
    return detail


def compare_ledgers(engineered, raw, schedule):
    """Report matched net paths and 0 bps companions on each contiguous fee window."""
    calendar = _holding_grid(schedule)
    periods = calendar.signal_date.dt.to_period("M")
    _require(pd.PeriodIndex(periods).equals(pd.period_range(periods.iloc[0], periods.iloc[-1], freq="M")),
             "Nonconsecutive signal months in execution calendar")
    pairs = []
    rows = []
    for ledger_set, model_ids in ((engineered, (left for left, _ in PAIRS)), (raw, (right for _, right in PAIRS))):
        required = {(model, fee) for model in model_ids for fee in FEES}
        _require(set(ledger_set) == required, "Replay ledger grid must contain exactly the three models and four fee tiers")
    e_arms = {key: _align_arm(ledger, calendar) for key, ledger in engineered.items()}
    r_arms = {key: _align_arm(ledger, calendar) for key, ledger in raw.items()}
    for candidate, comparator in PAIRS:
        for fee in FEES:
            e = e_arms[candidate, fee]
            r = r_arms[comparator, fee]
            e_gross = e_arms[candidate, 0]
            r_gross = r_arms[comparator, 0]
            common = (e.status.eq("ok") & r.status.eq("ok")).cummin()
            gross_comparable = common & (e_gross.status.eq("ok") & r_gross.status.eq("ok")).cummin()
            context = {"engineered_model": candidate, "raw_model": comparator, "fee_bps": fee,
                       "primary_cost_comparison": fee == 5}
            detail = calendar.assign(**context, common_month=common, gross_comparable=gross_comparable,
                                     engineered_status=e.status, raw_status=r.status,
                                     engineered_gross_status=e_gross.status, raw_gross_status=r_gross.status)
            difference_suffix = {
                "net_return": "net", "gross_return": "gross", "cost": "cost",
                "cash_cost": "cash_cost", "half_turnover": "half_turnover",
            }
            for value in _VALUES:
                e_value = e_gross.net_return.where(gross_comparable) if value == "gross_return" else e[value].where(common)
                r_value = r_gross.net_return.where(gross_comparable) if value == "gross_return" else r[value].where(common)
                detail[f"engineered_{value}"] = e_value
                detail[f"raw_{value}"] = r_value
                detail[f"{difference_suffix[value]}_difference"] = e_value - r_value
            pairs.append(detail)

            prefix = detail.loc[common]
            first_break = detail.loc[~common].head(1)
            reason = None
            if not first_break.empty:
                point = first_break.iloc[0]
                reasons = ((label, point[f"{label}_status"], ledger) for label, ledger in (
                    ("engineered", engineered[candidate, fee]), ("raw", raw[comparator, fee]),
                ))
                reason = "; ".join(_break_reason(label, status, ledger, point.exit_date)
                                   for label, status, ledger in reasons if status != "ok")
            inference = hac_t(prefix.net_difference, prefix.signal_date, lags=3)
            row = {
                **context,
                "scheduled_months": len(calendar), "common_months": len(prefix),
                "common_first_entry": prefix.entry_date.min(), "common_last_exit": prefix.exit_date.max(),
                "first_break_signal_date": first_break.signal_date.min(),
                "first_break_entry_date": first_break.entry_date.min(),
                "first_break_exit_date": first_break.exit_date.min(), "first_break_reason": reason,
                "gross_comparable_months": int(gross_comparable.sum()),
                "hac_lags": inference["hac_lags"], "hac_se": inference["hac_se"],
                "ci95_lower": inference["ci95_lower"], "ci95_upper": inference["ci95_upper"],
                "inference_status": inference["inference_status"],
            }
            for value in _VALUES:
                # Do not substitute a shorter 0 bps window for the requested fee window.
                usable = value != "gross_return" or row["gross_comparable_months"] == len(prefix)
                for arm in ("engineered", "raw"):
                    row[f"mean_{arm}_{value}"] = prefix[f"{arm}_{value}"].mean() if usable else np.nan
                difference = f"{difference_suffix[value]}_difference"
                row[f"mean_{difference}"] = prefix[difference].mean() if usable else np.nan
            rows.append(row)
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(rows)

