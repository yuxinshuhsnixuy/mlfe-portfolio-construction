"""Read the published tables back and independently reconcile calendar, entry and event keys."""
from collections import Counter
from datetime import date
import json

import pandas as pd

from .paths import AUDIT, OUTPUT as ROOT, PANEL, RAW

DATA = ROOT / "data"
CHECKS = ROOT / "checks"
KEY = ["permno", "signal_date"]
TABLES = {
    "universe_monthly": ("signal_date", ["permno", "signal_date", "month", "siccd", "ff12", "industry_status", "signal_status"]),
    "daily_market": ("date", ["permno", "date", "price_usd", "close_usd", "price_flag", "ret_total", "ret_ex_div",
                     "ret_missing_flag", "volume_shares", "shares_out_thousands", "cum_price_factor",
                     "cum_share_factor", "trading_status", "delist_flag"]),
    "delisting_events": ("delistingdt", ["permno", "delistingdt", "deldlydt", "delret", "delretmisstype",
                        "delactiontype", "delpaymenttype", "delpermno", "daily_event_ret", "reconciliation_status", "review_note"]),
    "benchmark_daily": ("date", ["date", "sp500_total_ret", "mkt_excess_ret", "rf_ret", "mkt_total_ret"]),
}


def read(path, **kwargs):
    # NA is a literal CRSP code. Keep empty cells distinguishable from all codes.
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def table(name):
    return DATA / (name + ".csv.gz")


def profile(name, next_dates):
    day_col, required = TABLES[name]
    blank = Counter()
    dates = set()
    ids = set()
    chunks_for_join = []
    days_permo = []
    last_key = None
    rows = 0
    for frame in read(table(name), chunksize=175_000):
        if not set(required).issubset(frame.columns) or not all(c.islower() for c in frame):
            raise ValueError(f"Unexpected schema in {name}: {frame.columns.tolist()}")
        if frame[day_col].eq("").any():
            raise ValueError(f"Missing key date in {name}")
        dates.update(frame[day_col].unique())
        blank.update(frame.eq("").sum().to_dict())
        if "permno" in frame:
            codes = frame.permno.astype("int64")
            if (codes <= 0).any() or not codes.astype(str).equals(frame.permno):
                raise ValueError(f"Invalid PERMNO in {name}")
            ids.update(codes.unique())
            key = pd.MultiIndex.from_arrays([codes, frame[day_col]])
        else:
            key = pd.Index(frame[day_col])
        if not key.is_monotonic_increasing or not key.is_unique or (last_key is not None and key[0] <= last_key):
            raise ValueError(f"Unsorted or duplicate published key in {name}")
        last_key = key[-1]
        rows += len(frame)
        if name == "daily_market":
            chunks_for_join.append(frame.loc[frame.date.isin(next_dates),
                ["permno", "date", "close_usd", "price_usd", "price_flag", "volume_shares",
                 "trading_status", "delist_flag", "ret_total", "ret_missing_flag"]].copy())
            days_permo.append(frame.loc[frame.delist_flag.eq("Y"), ["permno", "date", "ret_total"]].copy())
    if not rows or any(date.fromisoformat(d).isoformat() != d for d in dates):
        raise ValueError(f"Empty table or invalid date format in {name}")
    stats = {"table": name, "rows": rows, "start": min(dates), "end": max(dates), "distinct_dates": len(dates),
             "distinct_permno": len(ids) if ids else None, "duplicate_keys": 0}
    missing = [{"table": name, "column": c, "missing": int(count), "rows": rows} for c, count in blank.items()]
    return stats, missing, chunks_for_join, days_permo, dates


def entry_evidence(daily, signals, audit_missing):
    entry = daily.rename(columns={"date": "entry_date"})
    joined = signals.merge(entry, on=["permno", "entry_date"], how="left", validate="one_to_one", indicator=True)
    if len(joined) != len(signals):
        raise ValueError("Entry join changed the number of signal rows.")
    joined["entry_status"] = "other_review"
    observed = joined["_merge"].eq("both")
    trade = joined.trading_status.eq("A") & joined.delist_flag.eq("N") & joined.price_flag.eq("TR")
    close = pd.to_numeric(joined.close_usd, errors="coerce").gt(0)
    volume = pd.to_numeric(joined.volume_shares, errors="coerce").gt(0)
    joined.loc[observed & trade & close & volume, "entry_status"] = "active_trade_positive_close_volume"
    joined.loc[observed & joined.price_flag.eq("NT"), "entry_status"] = "not_tracked"
    joined.loc[observed & joined.delist_flag.eq("Y"), "entry_status"] = "delisting_return_row"
    joined.loc[~observed, "entry_status"] = "no_daily_row"
    joined = joined.drop(columns="_merge")
    order = ["signal_date", "permno"]
    missing_label = joined.loc[joined.ret_next_month.eq("")].sort_values(order)
    audit_study = audit_missing.loc[audit_missing.signal_date.between("2006-01-01", "2025-10-31")]
    if set(missing_label[KEY].itertuples(index=False, name=None)) != set(audit_study[KEY].itertuples(index=False, name=None)):
        raise ValueError("Entry-date missing-label cases disagree with the prior audit.")
    missing_label.to_csv(CHECKS / "entry_missing_labels_study.csv", index=False)
    unusual = joined.loc[joined.entry_status.ne("active_trade_positive_close_volume")].sort_values(order)
    unusual.to_csv(CHECKS / "entry_status_exceptions_study.csv", index=False)
    counts = joined.groupby(["label_status", "entry_status"], as_index=False).size()
    counts.to_csv(CHECKS / "entry_status_counts_study.csv", index=False)
    return joined, missing_label


def check_raw_multiplicity(signals):
    file = RAW / "02_股票行情/crsp_stock_daily_2004_2025.csv.gz"
    observed_dates = set(signals.entry_date)
    pieces = []
    for chunk in read(file, usecols=["PERMNO", "DlyCalDt"], chunksize=350_000):
        pieces.append(chunk.loc[chunk.DlyCalDt.isin(observed_dates)])
    raw = pd.concat(pieces, ignore_index=True).rename(columns={"PERMNO": "permno", "DlyCalDt": "entry_date"})
    counts = raw.groupby(["permno", "entry_date"]).size().rename("raw_daily_rows").reset_index()
    m = signals[KEY + ["entry_date"]].merge(counts, on=["permno", "entry_date"], how="left", validate="one_to_one")
    dups = m.loc[m.raw_daily_rows.gt(1)].copy()
    dups["raw_daily_rows"] = dups.raw_daily_rows.astype(int)
    dups["extra_join_rows"] = dups.raw_daily_rows - 1
    dups.sort_values(["signal_date", "permno"]).to_csv(CHECKS / "entry_raw_duplicate_keys_study.csv", index=False)
    return int(dups.extra_join_rows.sum())


def match_terminal_records(daily_terminal, events):
    daily_terminal = daily_terminal.rename(columns={"date": "deldlydt", "ret_total": "del_day_return"})
    joined = events.merge(daily_terminal, on=["permno", "deldlydt"], how="outer", validate="one_to_one", indicator=True)
    # Both versions store provider precision. The event-day return must agree with the DAILY table.
    expected = pd.to_numeric(joined.daily_event_ret, errors="coerce")
    actual = pd.to_numeric(joined.del_day_return, errors="coerce")
    exceptions = joined.loc[joined["_merge"].ne("both") | expected.isna().ne(actual.isna()) |
                            (expected - actual).abs().gt(1e-12)]
    exceptions.to_csv(CHECKS / "event_to_published_daily_exceptions.csv", index=False)
    if len(exceptions):
        raise ValueError("Event table fails reconciliation to published daily data.")


def main():
    panel = read(PANEL, usecols=[*KEY, "month", "target_month", "ret_next_month", "label_status"])
    universe = read(table("universe_monthly"))
    registry = universe[KEY].merge(panel[KEY], how="outer", indicator=True, validate="one_to_one")
    if not registry["_merge"].eq("both").all():
        raise ValueError("Published universe keys differ from audited panel.")
    valid_sic = universe.siccd.eq("") | universe.siccd.str.fullmatch(r"\d{4}")
    if not valid_sic.all() or not universe.ff12.isin(["", *map(str, range(1, 13))]).all():
        raise ValueError("Invalid SIC or FF12 format in published universe.")
    dates = read(table("benchmark_daily"))["date"].tolist()
    following = dict(zip(dates, dates[1:]))
    signals = panel.loc[panel.month.between("2006-01", "2025-10")].copy()
    signals["entry_date"] = signals.signal_date.map(following)
    if signals.entry_date.isna().any() or (signals.entry_date <= signals.signal_date).any():
        raise ValueError("Study signal has no later market session.")
    tables, fields = [], []
    for name in TABLES:
        stats, missing, entry_chunks, terminal_chunks, calendar = profile(name, set(signals.entry_date))
        tables.append(stats)
        fields.extend(missing)
        if name == "daily_market":
            if calendar != set(dates):
                raise ValueError("Daily-market dates differ from the benchmark calendar.")
            daily = pd.concat(entry_chunks, ignore_index=True)
            terminal = pd.concat(terminal_chunks, ignore_index=True)
    pd.DataFrame(tables).to_csv(CHECKS / "table_sizes.csv", index=False)
    pd.DataFrame(fields).to_csv(CHECKS / "field_missingness.csv", index=False)
    audit_missing = read(AUDIT / "market_missing_labels_in_sample.csv").rename(columns={"PERMNO": "permno"})
    joined, missing_label = entry_evidence(daily, signals, audit_missing)
    extra = check_raw_multiplicity(signals)
    events = read(table("delisting_events"))
    match_terminal_records(terminal, events)
    counts = {
        "months": int(universe.month.nunique()), "universe_rows": len(universe), "universe_ids": int(universe.permno.nunique()),
        "benchmark_days": len(dates), "study_months": int(signals.month.nunique()), "study_signals": len(signals),
        "raw_join_rows": len(signals) + extra, "raw_join_extra": extra, "published_join_rows": len(joined),
        "missing_study": len(missing_label), "no_next_return_full_in_range": len(audit_missing),
        "ff12_available": int(universe.ff12.ne("").sum()), "event_count": len(events),
        "event_return_missing": int(events.delret.eq("").sum()),
        "missing_label_entry_status": {str(k): int(v) for k, v in missing_label.entry_status.value_counts().items()},
        "all_entry_status": {str(k): int(v) for k, v in joined.entry_status.value_counts().items()},
    }
    (CHECKS / "acceptance.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    baseline = {"months": 264, "universe_rows": 132557, "universe_ids": 975, "benchmark_days": 5535,
                "study_months": 238, "study_signals": 119551, "raw_join_extra": 18, "missing_study": 45,
                "no_next_return_full_in_range": 54}
    failed = {k: (v, counts[k]) for k, v in baseline.items() if counts[k] != v}
    if failed:
        raise ValueError(f"Investigate changes from the documented reference counts: {failed}")
    print(f"Verified four published tables and {len(joined):,} next-session joins.")


if __name__ == "__main__":
    main()
