"""Build and audit the historical month-end universe from membership, SIC and same-day trading records."""
import json
from pathlib import Path

import pandas as pd

from .paths import OUTPUT as ROOT, PANEL as BASE, PANEL_RELATIVE, RAW, RAW_NAME

ROSTER = RAW / "01_历史成分/sp500_constituents_daily_2004_2025.csv.gz"
NAMES = RAW / "01_历史成分/crsp_security_name_history.csv.gz"
RANGES = RAW / "05_市场与无风险收益/ff12_sic_ranges.csv"
DAILY = RAW / "02_股票行情/crsp_stock_daily_2004_2025.csv.gz"
CHECKS = ROOT / "checks"
DATA = ROOT / "data"
KEY = ["permno", "signal_date"]
SIGNAL_FLAGS = {"A": "active", "H": "halted", "S": "suspended"}
SIC_STATUS = {
    "matched_range": "SIC falls in an explicit inclusive FF12 range.",
    "matched_other": "Known SIC falls under FF12's remaining_known_sic rule (industry 12).",
    "no_active_history": "No CRSP name-history interval covers the signal date.",
    "missing_or_invalid_sic": "Covering history exists, but its SIC is blank or outside 0100–9999.",
    "conflicting_history": "Covering records disagree on SIC, including valid and invalid values together.",
}
SIGNAL_STATUS = {
    "active": "Same-day TradingStatusFlg=A and DlyDelFlg=N. This is not evidence of an execution.",
    "halted": "Same-day TradingStatusFlg=H and DlyDelFlg=N.",
    "suspended": "Same-day TradingStatusFlg=S and DlyDelFlg=N.",
    "delisting_return_row": "Same-day DlyDelFlg=Y. This is a designated delisting return row.",
    "source_<code>": "Another nonempty TradingStatusFlg with DlyDelFlg=N; verbatim code follows the prefix.",
    "missing_daily_row": "No matching same-day daily record.",
    "missing_or_unknown_flags": "Missing trading status for a normal row or unrecognized/blank DlyDelFlg.",
    "conflicting_daily_flags": "Same-day rows disagree on trading status or delisting flag.",
}


def read_columns(path, cols, **kwargs):
    dtypes = {c: ("int64" if c in ("permno", "PERMNO") else "string") for c in cols}
    return pd.read_csv(path, usecols=cols, dtype=dtypes, keep_default_na=False, **kwargs)


def roster_keys():
    # A global month-end is also a local month-end in every chunk containing that date.
    candidates = []
    calendar = set()
    for part in read_columns(ROSTER, ["permno", "dlycaldt"], chunksize=200_000):
        dates = part.dlycaldt.drop_duplicates()
        calendar.update(dates)
        last = dates.groupby(dates.str[:7]).max()
        candidates.append(part.loc[part.dlycaldt.isin(last)])
    dates = pd.Series(sorted(calendar), dtype="string")
    last = dates.groupby(dates.str[:7]).max()
    rows = pd.concat(candidates, ignore_index=True)
    return rows.loc[rows.dlycaldt.isin(last)].rename(columns={"dlycaldt": "signal_date"}), len(dates)


def checked_pool():
    base = read_columns(BASE, [*KEY, "month"])
    roster, calendar_days = roster_keys()
    # Validate real ISO dates before using chronological string comparisons further below.
    for dates in (roster.signal_date, base.signal_date):
        pd.to_datetime(dates.drop_duplicates(), format="%Y-%m-%d", errors="raise")
    if not base.month.eq(base.signal_date.str[:7]).all():
        raise ValueError("Month disagrees with base signal date.")
    for label, frame in [("base", base), ("roster", roster)]:
        repeated = frame.loc[frame.duplicated(KEY, keep=False)].sort_values(KEY)
        repeated.to_csv(CHECKS / f"universe_duplicate_{label}_keys.csv", index=False)
        if not repeated.empty:
            raise ValueError(f"Repeated {label} key: see checks/universe_duplicate_{label}_keys.csv")
    match = base[KEY].merge(roster[KEY], on=KEY, how="outer", indicator=True, validate="one_to_one")
    different = match.loc[match["_merge"].ne("both")].sort_values(KEY)
    different.rename(columns={"_merge": "key_source"}).to_csv(CHECKS / "universe_roster_key_differences.csv", index=False)
    if not different.empty:
        raise ValueError("Base keys differ from the historical market month-end roster.")
    return base, calendar_days


def industry_mapping():
    ranges = read_columns(RANGES, ["industry_id", "rule", "sic_from", "sic_to"])
    fallback = ranges.loc[ranges.rule.eq("remaining_known_sic"), "industry_id"]
    if list(fallback) != ["12"] or not ranges.rule.isin(["remaining_known_sic", "inclusive_range"]).all():
        raise ValueError("Unrecognized FF12 rules.")
    mapping = {}
    for r in ranges.loc[ranges.rule.eq("inclusive_range")].itertuples():
        for code in range(int(r.sic_from), int(r.sic_to) + 1):
            sic = f"{code:04}"
            if sic in mapping:
                raise ValueError(f"Overlapping FF12 rule for {sic}")
            mapping[sic] = int(r.industry_id)
    return mapping


def attach_industry(pool):
    name_cols = ["permno", "secinfostartdt", "secinfoenddt", "siccd"]
    history = read_columns(NAMES, name_cols).rename(columns={"siccd": "raw_sic"})
    for dates in (history.secinfostartdt, history.secinfoenddt):
        pd.to_datetime(dates[dates.ne("")].drop_duplicates(), format="%Y-%m-%d", errors="raise")
    if history.secinfostartdt.eq("").any() or (
        history.secinfoenddt.ne("") & history.secinfoenddt.lt(history.secinfostartdt)
    ).any():
        raise ValueError("Invalid start/end on history intervals.")

    joined = pool[KEY].merge(history, on="permno", how="inner")
    covers = joined.signal_date.ge(joined.secinfostartdt) & (
        joined.secinfoenddt.eq("") | joined.signal_date.le(joined.secinfoenddt)
    )
    active = joined.loc[covers].copy()
    code = active.raw_sic.str.zfill(4)
    valid = active.raw_sic.str.fullmatch(r"\d{1,4}") & code.between("0100", "9999")
    active["siccd"] = code.where(valid)
    per_key = active.groupby(KEY).agg(
        intervals=("raw_sic", "size"), valid_sic_rows=("siccd", "count"),
        distinct_sic=("siccd", "nunique"), siccd=("siccd", "min"),
    ).reset_index()
    output = pool.merge(per_key, on=KEY, how="left", validate="one_to_one")
    industry = pd.Series("no_active_history", index=output.index, dtype="string")
    industry.loc[output.valid_sic_rows.eq(0)] = "missing_or_invalid_sic"
    conflict = output.distinct_sic.gt(1) | (output.valid_sic_rows.gt(0) & output.valid_sic_rows.lt(output.intervals))
    industry.loc[conflict] = "conflicting_history"
    unique = output.distinct_sic.eq(1) & ~conflict
    output["siccd"] = output.siccd.where(unique)
    ff12 = output.siccd.map(industry_mapping()).astype("Int64")
    industry.loc[unique & ff12.notna()] = "matched_range"
    industry.loc[unique & ff12.isna()] = "matched_other"
    output["ff12"] = ff12.mask(industry.eq("matched_other"), 12)
    output["industry_status"] = industry
    issue_keys = output.loc[~unique, KEY + ["industry_status"]]
    evidence = issue_keys.merge(active[KEY + ["secinfostartdt", "secinfoenddt", "raw_sic"]], on=KEY, how="left")
    evidence.sort_values(KEY + ["secinfostartdt"]).to_csv(CHECKS / "universe_industry_exceptions.csv", index=False)
    return output.drop(columns=["intervals", "valid_sic_rows", "distinct_sic"])


def attach_signal_status(pool):
    cols = ["PERMNO", "DlyCalDt", "TradingStatusFlg", "DlyDelFlg"]
    dates = set(pool.signal_date)
    frames = []
    for part in read_columns(DAILY, cols, chunksize=200_000):
        frames.append(part.loc[part.DlyCalDt.isin(dates)])
    quotes = pd.concat(frames, ignore_index=True).rename(columns={"PERMNO": "permno", "DlyCalDt": "signal_date"})
    quotes = pool[KEY].merge(quotes, on=KEY, how="inner").drop_duplicates()
    conflicts = quotes.duplicated(KEY, keep=False)
    conflict_keys = quotes.loc[conflicts, KEY].drop_duplicates()
    conflict_keys["signal_status"] = "conflicting_daily_flags"
    agreed = quotes.loc[~conflicts].copy()
    ordinary = agreed.DlyDelFlg.eq("N") & agreed.TradingStatusFlg.ne("")
    translated = agreed.TradingStatusFlg.map(SIGNAL_FLAGS).fillna("source_" + agreed.TradingStatusFlg)
    agreed["signal_status"] = translated.where(ordinary, "missing_or_unknown_flags")
    agreed.loc[agreed.DlyDelFlg.eq("Y"), "signal_status"] = "delisting_return_row"
    status = pd.concat([agreed[KEY + ["signal_status"]], conflict_keys], ignore_index=True)
    output = pool.merge(status, on=KEY, how="left", validate="one_to_one")
    output["signal_status"] = output.signal_status.fillna("missing_daily_row")
    issues = output.loc[output.signal_status.ne("active"), KEY + ["signal_status"]]
    evidence = issues.merge(quotes, on=KEY, how="left").rename(
        columns={"TradingStatusFlg": "trading_status", "DlyDelFlg": "delist_flag"}
    )
    evidence.sort_values(KEY).to_csv(CHECKS / "universe_signal_exceptions.csv", index=False)
    return output


def main():
    CHECKS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    pool, calendar_days = checked_pool()
    universe = attach_signal_status(attach_industry(pool))
    universe = universe[[*KEY, "month", "siccd", "ff12", "industry_status", "signal_status"]].sort_values(KEY)
    if universe.duplicated(KEY).any() or len(universe) != len(pool):
        raise ValueError("Universe keys changed during annotation.")
    if universe.ff12.notna().ne(universe.siccd.notna()).any():
        raise ValueError("Inconsistent industry lookup.")
    universe.to_csv(DATA / "universe_monthly.csv.gz", index=False, lineterminator="\n",
                    compression={"method": "gzip", "mtime": 0})
    monthly = universe.groupby("month").agg(
        members=("permno", "size"), sic_available=("siccd", "count"), ff12_available=("ff12", "count")
    )
    monthly.to_csv(CHECKS / "universe_monthly_coverage.csv")
    stats = {
        "date_start": universe.signal_date.min(), "date_end": universe.signal_date.max(), "rows": len(universe),
        "months": len(monthly), "securities": int(universe.permno.nunique()), "market_days": calendar_days,
        "duplicate_keys": int(universe.duplicated(KEY).sum()), "roster_key_difference_count": 0,
        "nulls": universe.isna().sum().to_dict(), "ff12_coverage": float(universe.ff12.notna().mean()),
        "min_members": int(monthly.members.min()), "max_members": int(monthly.members.max()),
        "industry_status_counts": universe.industry_status.value_counts().to_dict(),
        "signal_status_counts": universe.signal_status.value_counts().to_dict(),
        "industry_status_definitions": SIC_STATUS, "signal_status_definitions": SIGNAL_STATUS,
        "read_inputs": [str(PANEL_RELATIVE), *(str(Path(RAW_NAME) / p.relative_to(RAW))
                                             for p in (ROSTER, NAMES, RANGES, DAILY))],
    }
    (CHECKS / "universe_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Universe: {len(universe):,} security-months across {len(monthly)} months.")


if __name__ == "__main__":
    main()
