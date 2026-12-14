"""Combine the two published daily return series, preserving their decimal precision."""
import csv
from datetime import date
from decimal import Decimal
import gzip
from io import TextIOWrapper
import json
from .paths import OUTPUT as ROOT, RAW

SOURCE = RAW / "05_市场与无风险收益"


def load_series(path, columns):
    series = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = row["date"]
            if day != date.fromisoformat(day).isoformat() or day in series:
                raise ValueError(f"Invalid or duplicate date {day!r} in {path.name}")
            series[day] = {col: row[col] for col in columns}
    return series


def main():
    checks, data = ROOT / "checks", ROOT / "data"
    checks.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    market_cols = ["mkt_excess_ret", "rf_ret", "mkt_total_ret"]
    sp = load_series(SOURCE / "sp500tr_daily_2004-2025.csv", ["sp500_total_ret"])
    ff = load_series(SOURCE / "ff3_daily_2004-2025.csv", market_cols)
    days = sorted(sp.keys() | ff.keys())
    mismatches = sorted(sp.keys() ^ ff.keys())
    with (checks / "benchmark_calendar_exceptions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "in_sp500", "in_ff3"])
        writer.writerows((d, d in sp, d in ff) for d in mismatches)
    fields = ["date", "sp500_total_ret", *market_cols]
    issues = []
    max_error = Decimal(0)
    for d in days:
        if d not in sp or d not in ff:
            continue
        vals = {**sp[d], **ff[d]}
        if any(value == "" or not Decimal(value).is_finite() for value in vals.values()):
            issues.append([d, "missing_or_nonfinite_return", ""])
            continue
        error = abs(Decimal(vals["mkt_total_ret"]) - Decimal(vals["mkt_excess_ret"]) - Decimal(vals["rf_ret"]))
        max_error = max(max_error, error)
        if error:
            issues.append([d, "market_identity_difference", str(error)])
    with (checks / "benchmark_return_exceptions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "reason", "abs_difference"])
        writer.writerows(issues)
    if mismatches or issues:
        raise ValueError("Inspect checks/benchmark_*_exceptions.csv before publishing.")
    path = data / "benchmark_daily.csv.gz"
    with gzip.GzipFile(filename=str(path.with_suffix(".tmp")), mode="wb", mtime=0) as raw:
        with TextIOWrapper(raw, encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for d in days:
                writer.writerow({"date": d, **sp[d], **ff[d]})
    path.with_suffix(".tmp").replace(path)
    stats = {"dates": len(days), "start": days[0], "end": days[-1],
             "calendar_mismatches": len(mismatches), "missing_or_conflicting_returns": len(issues),
             "max_abs_market_total_error": str(max_error)}
    (checks / "benchmark_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"benchmark_daily: {len(days):,} dates, market-return identity verified.")


if __name__ == "__main__":
    main()
