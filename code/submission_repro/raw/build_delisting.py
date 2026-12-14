"""Reconcile CRSP CIZ delistings against recorded returns; no simulated trades or imputations."""
import json
from decimal import Decimal

import pandas as pd


from .paths import AUDIT, OUTPUT as ROOT, PANEL, RAW

MARKET = RAW / "02_股票行情"
CHECKS = ROOT / "checks"
EVENT_KEY = ["permno", "delistingdt"]
EVENT_FIELDS = [
    *EVENT_KEY, "deldlydt", "delret", "delretmisstype", "delactiontype",
    "delpaymenttype", "delpermno", "delreasontype",
]
DAILY_FIELDS = {
    "PERMNO": "permno", "DlyCalDt": "date", "DlyRet": "ret", "DlyPrc": "price",
    "DlyClose": "close", "DlyVol": "volume", "DlyPrcFlg": "price_flag",
    "DlyDelFlg": "delist_flag", "DlyRetMissFlg": "ret_missing_flag",
    "TradingStatusFlg": "trading_status",
}
MONTHLY_FILE = MARKET / "crsp_stock_monthly_2004_2025.csv.gz"
MONTHLY_FIELDS = {
    "PERMNO": "permno", "MthCalDt": "date", "MthRet": "month_ret",
    "MthDelFlg": "month_delist_flag", "MthRetFlg": "month_ret_flag",
}
CALENDAR_TOLERANCE = 0.00005  # 0.5 bp, matching the existing audit.
SOURCE_UNIT = Decimal("0.000001")  # One last displayed decimal in DlyRet and DelRet.


def read_text(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def check_unique(frame, key, evidence_name):
    bad = frame[frame.duplicated(key, keep=False)]
    if not bad.empty or frame[key].isna().any().any() or frame[key].eq("").any().any():
        where = CHECKS / f"delisting_{evidence_name}_key_issues.csv"
        invalid = frame[key].isna().any(axis=1) | frame[key].eq("").any(axis=1)
        frame.loc[invalid | frame.duplicated(key, keep=False)].to_csv(where, index=False)
        raise ValueError(f"Invalid or ambiguous key; see {where.name}")


def typed(frame):
    frame["permno"] = pd.to_numeric(frame["permno"], errors="raise").astype("int64")
    return frame


def keyset(frame, keys):
    return set(frame[keys].itertuples(index=False, name=None))


def select_daily(relevant_months):
    gathered = []
    securities = set(relevant_months.permno)
    for chunk in read_text(MARKET / "crsp_stock_daily_2004_2025.csv.gz",
                           usecols=list(DAILY_FIELDS), chunksize=200_000):
        chunk = typed(chunk.rename(columns=DAILY_FIELDS))
        subset = chunk.loc[chunk.permno.isin(securities)].copy()
        subset["month"] = subset.date.str[:7]
        gathered.append(subset.merge(relevant_months, on=["permno", "month"], validate="m:1"))
    daily = pd.concat(gathered, ignore_index=True).drop_duplicates()
    check_unique(daily, ["permno", "date"], "daily_evidence")
    return daily.sort_values(["permno", "date"])


def select_monthly():
    frame = typed(read_text(MONTHLY_FILE, usecols=list(MONTHLY_FIELDS)).rename(columns=MONTHLY_FIELDS))
    frame["month"] = frame.date.str[:7]
    frame = frame.drop_duplicates()
    check_unique(frame, ["permno", "month"], "monthly_evidence")
    return frame


def reconcile_events(events, daily):
    at_booking = daily.drop(columns="month").rename(columns={"date": "deldlydt"})
    evidence = events.merge(at_booking, on=["permno", "deldlydt"], how="left", validate="m:1")
    evidence["daily_event_ret"] = evidence.ret.where(evidence.delist_flag.eq("Y"), "")
    statuses, notes, differences = [], [], []
    for row in evidence.itertuples():
        diff = None
        if pd.isna(row.delist_flag):
            status, note = "no_daily_record", "收益入账日未找到对应证券日记录。"
        elif row.delist_flag != "Y":
            status, note = "no_dedicated_row", "收益入账日没有 DlyDelFlg=Y 的专用记录。"
        elif not row.delret or not row.daily_event_ret:
            status = "missing_return"
            note = f"事件收益或日收益为空，保留原缺失码 {row.delretmisstype}；需核对实际对价。"
        else:
            diff = abs(Decimal(row.delret) - Decimal(row.daily_event_ret))
            if diff > SOURCE_UNIT:
                status, note = "amount_conflict", "两源差额超过末位精度，需复核。"
            elif diff:
                status, note = "reflected_rounding", "专用日已体现；两源差一个末位单位（0.000001）。"
            else:
                status, note = "reflected_exact", "退市收益与入账日专用行一致。"
        if row.delist_flag == "Y" and row.price_flag in {"DA", "DP"}:
            note += f" 价格标志 {row.price_flag}，专用行仅支持核算价值，不能据此认定能够成交。"
        differences.append(str(diff) if diff is not None else "")
        statuses.append(status)
        notes.append(note)
    evidence["reconciliation_status"] = statuses
    evidence["review_note"] = notes
    evidence["abs_return_difference"] = differences
    return evidence.sort_values(EVENT_KEY).reset_index(drop=True)


def daily_coverage(daily):
    frame = daily.assign(
        valid=daily.ret.ne(""),
        halted=daily.trading_status.isin(["H", "S"]),
        growth=1 + pd.to_numeric(daily.ret.replace("", None), errors="raise"),
    )
    return frame.groupby(["permno", "month"], as_index=False).agg(
        daily_rows=("date", "size"), valid_returns=("valid", "sum"),
        halt_rows=("halted", "sum"), growth=("growth", "prod"),
    )


def build_cross_month(events, coverage, monthly, archived):
    cross = events.loc[events.delistingdt.str[:7].ne(events.deldlydt.str[:7]),
                       [*EVENT_KEY, "deldlydt", "daily_event_ret", "reconciliation_status"]].copy()
    cross["month"] = cross.delistingdt.str[:7]
    cross = cross.merge(coverage, on=["permno", "month"], how="left", validate="m:1")
    cross = cross.merge(monthly.drop(columns="date"), on=["permno", "month"], how="left",
                        validate="m:1")
    recorded = pd.to_numeric(cross.month_ret.replace("", None), errors="raise")
    payout = pd.to_numeric(cross.daily_event_ret.replace("", None), errors="raise")
    full = cross.daily_rows.eq(cross.valid_returns) & cross.daily_rows.notna()
    cross["calendar_return"] = (cross.growth - 1).where(full)
    cross["calendar_only_error"] = (cross.calendar_return - recorded).abs()
    cross["with_payout_error"] = (cross.growth * (1 + payout) - 1 - recorded).abs().where(full)
    cross["above_half_bp"] = cross.calendar_only_error.gt(CALENDAR_TOLERANCE)
    if keyset(archived, EVENT_KEY) != keyset(cross, EVENT_KEY):
        raise ValueError("Cross-month event keys do not match the previous audit")
    old_cols = ["deldlydt", "calendar_only_error", "with_payout_error", "signal_date"]
    old = archived[EVENT_KEY + old_cols].rename(columns={name: f"audit_{name}" for name in old_cols})
    comparison = cross.merge(old, on=EVENT_KEY, validate="1:1")
    if not comparison.deldlydt.eq(comparison.audit_deldlydt).all():
        raise ValueError("Booking dates differ from archived cross-month events")
    for name in ["calendar_only_error", "with_payout_error"]:
        original = pd.to_numeric(comparison[f"audit_{name}"].replace("", None), errors="raise")
        current = comparison[name]
        if (original.isna() != current.isna()).any() or (current - original).abs().gt(1e-12).any():
            raise ValueError(f"Cross-month {name} fails independent reproduction")
    return comparison.sort_values(EVENT_KEY)


def build_missing(archive, base_missing, dates, daily, coverage, monthly, events, cross):
    key = ["permno", "signal_date"]
    cols = key + ["target_month", "label_status"]
    if keyset(archive, cols) != keyset(base_missing, cols):
        raise ValueError("Archived missing labels differ from the base panel")
    check_unique(archive, key, "archived_labels")
    data = archive.rename(columns=str.lower).copy()
    data["entry_date"] = data.signal_date.map(dates)
    data["in_team_signal_period"] = data.signal_date.str[:7].between("2006-01", "2025-10")
    entry_fields = ["date", "trading_status", "delist_flag", "ret_missing_flag", "price_flag",
                    "close", "price", "volume", "ret"]
    entry = daily[["permno", *entry_fields]].rename(columns={name: f"entry_{name}" for name in entry_fields})
    data = data.merge(entry, on=["permno", "entry_date"], how="left", validate="m:1", indicator=True)
    data["entry_daily_row_present"] = data.pop("_merge").eq("both")
    target = coverage.drop(columns="growth").rename(columns={
        "month": "target_month", "daily_rows": "rechecked_rows", "valid_returns": "rechecked_returns",
        "halt_rows": "rechecked_halt_rows",
    })
    data = data.merge(target, on=["permno", "target_month"], how="left", validate="m:1")
    for new, old in [("rechecked_rows", "next_daily_rows"), ("rechecked_returns", "valid_returns"),
                     ("rechecked_halt_rows", "next_halt_rows")]:
        raw_counts = data[new].fillna(0).astype("int64")
        archive_counts = pd.to_numeric(data[old].replace("", None), errors="raise").fillna(0)
        if not raw_counts.eq(archive_counts).all():
            raise ValueError(f"Daily coverage differs from archived missing labels: {new}")
        data[new] = raw_counts
    m = monthly[["permno", "month", "month_ret", "month_ret_flag"]].rename(columns={"month": "target_month"})
    data = data.merge(m, on=["permno", "target_month"], how="left", validate="m:1", indicator=True)
    matched = data.pop("_merge").eq("both")
    if not matched.eq(data.label_status.eq("missing_return")).all() or data.month_ret.fillna("").ne("").any():
        raise ValueError("Next month archive return or existence differs from source")
    evidence = events[EVENT_KEY + ["deldlydt", "reconciliation_status"]]
    source = evidence.rename(columns={"deldlydt": "source_deldlydt"})
    data = data.merge(source, on=EVENT_KEY, how="left", validate="m:1")
    found = data.delistingdt.ne("")
    if not data.source_deldlydt.loc[found].eq(data.deldlydt.loc[found]).all():
        raise ValueError("Missing-label event metadata differs from source")
    # Only link an overlap for the *same signal month*, never a later event on the same security.
    overlap_keys = ["permno", "signal_date"]
    both = cross.loc[cross.audit_signal_date.ne(""), ["permno", "audit_signal_date", "above_half_bp"]]
    both = both.rename(columns={"audit_signal_date": "signal_date", "above_half_bp": "cross_month_above_half_bp"})
    data = data.merge(both, on=overlap_keys, how="left", validate="1:1")
    data["same_signal_cross_month_event"] = data.cross_month_above_half_bp.notna()
    data["cross_month_above_half_bp"] = data.cross_month_above_half_bp.eq(True)
    return data.sort_values(key)


def main():
    CHECKS.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    raw = typed(read_text(MARKET / "crsp_delistings_2004_2025.csv.gz"))
    check_unique(raw, EVENT_KEY, "events")
    archived_missing = typed(read_text(AUDIT / "market_missing_labels_in_sample.csv").rename(columns={"PERMNO": "permno"}))
    archived_cross = typed(read_text(AUDIT / "market_cross_month_delisting.csv").rename(columns={"PERMNO": "permno"}))
    panel = typed(read_text(PANEL,
                            usecols=["permno", "signal_date", "target_month", "label_status"]))
    base_missing = panel.loc[panel.label_status.isin(["no_next_month_quote", "missing_return"])]
    check_unique(base_missing, ["permno", "signal_date"], "base_missing")
    trading_days = read_text(RAW / "05_市场与无风险收益/sp500tr_daily_2004-2025.csv", usecols=["date"]).date
    if not trading_days.is_unique or not trading_days.is_monotonic_increasing:
        raise ValueError("Market calendar has repeated or unsorted dates")
    following_dates = dict(zip(trading_days.iloc[:-1], trading_days.iloc[1:]))
    periods = pd.concat([
        raw[["permno"]].assign(month=raw.delistingdt.str[:7]),
        raw[["permno"]].assign(month=raw.deldlydt.str[:7]),
        archived_missing[["permno"]].assign(month=archived_missing.target_month),
        archived_missing[["permno"]].assign(month=archived_missing.signal_date.map(following_dates).str[:7]),
    ], ignore_index=True).drop_duplicates()
    daily = select_daily(periods)
    monthly = select_monthly()
    event_data = reconcile_events(raw, daily)
    coverage = daily_coverage(daily)
    cross = build_cross_month(event_data, coverage, monthly, archived_cross)
    missing = build_missing(archived_missing, base_missing, following_dates, daily, coverage, monthly, event_data, cross)
    missing_keys = keyset(missing, ["permno", "signal_date"])
    cross["same_signal_missing_archive_return"] = [
        key in missing_keys for key in zip(cross.permno, cross.audit_signal_date)
    ]
    result = event_data[EVENT_FIELDS + ["daily_event_ret", "reconciliation_status", "review_note"]]
    check_unique(result, EVENT_KEY, "final")
    result.to_csv(ROOT / "data/delisting_events.csv.gz", index=False, lineterminator="\n",
                  compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    event_data.to_csv(CHECKS / "delisting_event_evidence.csv", index=False)
    needs_review = ~event_data.reconciliation_status.isin(["reflected_exact", "reflected_rounding"])
    event_data.loc[needs_review].to_csv(CHECKS / "delisting_unresolved.csv", index=False)
    cross.to_csv(CHECKS / "delisting_cross_month.csv", index=False)
    missing.to_csv(CHECKS / "delisting_missing_labels.csv", index=False)
    summary = {
        "rows": len(result), "permnos": result.permno.nunique(), "duplicate_keys": 0,
        "delisting_date_range": [result.delistingdt.min(), result.delistingdt.max()],
        "booking_date_range": [result.deldlydt.min(), result.deldlydt.max()],
        "blank_counts": {c: int((s.isna() | s.eq("")).sum()) for c, s in result.items()},
        "reconciliation_status": result.reconciliation_status.value_counts().to_dict(),
        "literal_delretmisstype": result.delretmisstype.value_counts().to_dict(),
        "dedicated_rows_matched": int(event_data.delist_flag.eq("Y").sum()),
        "event_day_price_flag": event_data.price_flag.value_counts().to_dict(),
        "unresolved_events": int(needs_review.sum()),
        "cross_month_events": len(cross), "calendar_absolute_tolerance": CALENDAR_TOLERANCE,
        "cross_month_material": int(cross.above_half_bp.sum()),
        "material_reconciled_with_payout": int((cross.above_half_bp & cross.with_payout_error.le(CALENDAR_TOLERANCE)).sum()),
        "missing_in_sample": len(missing), "missing_label_status": missing.label_status.value_counts().to_dict(),
        "missing_in_team_period": int(missing.in_team_signal_period.sum()),
        "same_signal_missing_and_cross": int(missing.same_signal_cross_month_event.sum()),
        "same_signal_missing_and_material_cross": int(missing.cross_month_above_half_bp.sum()),
    }
    (CHECKS / "delisting_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("Delisting records and archived exceptions independently reconciled:", summary["reconciliation_status"])


if __name__ == "__main__":
    main()
