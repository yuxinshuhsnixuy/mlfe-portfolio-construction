"""Build the daily handoff from the original CRSP CIZ CSV. Python standard library only."""

import csv
import gzip
import io
import json
import tempfile
from collections import Counter
from datetime import date
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from .paths import OUTPUT as ROOT, RAW, RAW_NAME

SOURCE = RAW / "02_股票行情/crsp_stock_daily_2004_2025.csv.gz"
DATA = ROOT / "data"
CHECKS = ROOT / "checks"
FIELDS = {
    "PERMNO": "permno",
    "DlyCalDt": "date",
    "DlyPrc": "price_usd",
    "DlyClose": "close_usd",
    "DlyPrcFlg": "price_flag",
    "DlyRet": "ret_total",
    "DlyRetx": "ret_ex_div",
    "DlyRetMissFlg": "ret_missing_flag",
    "DlyVol": "volume_shares",
    "ShrOut": "shares_out_thousands",
    "DlyCumFacPr": "cum_price_factor",
    "DlyCumFacShr": "cum_share_factor",
    "TradingStatusFlg": "trading_status",
    "DlyDelFlg": "delist_flag",
}
FLAG_COLS = ("price_flag", "ret_missing_flag", "trading_status", "delist_flag")
# These security-description columns are excluded from the deliverable. Historical
# SIC, for instance, comes from independently dated intervals in universe_monthly.
DESCRIPTION = {"HdrCUSIP", "PrimaryExch", "DelActionType", "DelReasonType", "Ticker", "PERMCO", "SICCD"}


def csv_writer(handle, header):
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(header)
    return writer


def profile_rows(source, output, duplicates, duplicate_rows, flagged):
    reader = csv.reader(source)
    header = next(reader)
    columns = list(FIELDS.values())
    index = {name: header.index(name) for name in FIELDS}
    project = itemgetter(*(index[name] for name in FIELDS))
    position = {name: columns.index(name) for name in columns}
    status_positions = [position[name] for name in FLAG_COLS]
    days = set()
    counts = Counter(raw_rows=0, output_rows=0, distinct_permno=0, duplicate_keys=0,
                     duplicate_extra_rows=0, descriptor_only_keys=0, conflict_keys=0, flagged_rows=0)
    nulls = Counter(dict.fromkeys(columns, 0))
    flags = {name: Counter() for name in FLAG_COLS}
    reasons = Counter()
    previous_permno = -1
    # Each security is stored contiguously in this WRDS extract. Sort its dates locally
    # to use bounded memory and expose every row attached to a repeated key.
    for permno, group in groupby(enumerate(reader, start=1), key=lambda pair: int(pair[1][index["PERMNO"]])):
        if permno <= previous_permno:
            raise ValueError(f"Non-contiguous or unsorted PERMNO {permno} in the source.")
        previous_permno = permno
        counts["distinct_permno"] += 1
        records = sorted(group, key=lambda pair: pair[1][index["DlyCalDt"]])
        counts["raw_rows"] += len(records)
        for day, rows in groupby(records, key=lambda pair: pair[1][index["DlyCalDt"]]):
            matches = list(rows)
            if day not in days:
                parsed = date.fromisoformat(day)
                if day != parsed.isoformat() or not 2004 <= parsed.year <= 2025:
                    raise ValueError(f"Unexpected trading date {day!r}.")
                days.add(day)
            values = project(matches[0][1])
            if len(matches) > 1:
                counts["duplicate_keys"] += 1
                counts["duplicate_extra_rows"] += len(matches) - 1
                distinct = {tuple(row) for _, row in matches}
                differing = [name for j, name in enumerate(header)
                             if len({row[j] for row in distinct}) > 1]
                rule = "exact_raw_rows"
                if differing:
                    if set(differing) <= DESCRIPTION:
                        rule = "identical_market_and_status_descriptors_differ"
                        counts["descriptor_only_keys"] += 1
                    else:
                        rule = "unresolved_conflict"
                duplicates.writerow([permno, day, len(matches), len(distinct), "|".join(differing), rule])
                for record_number, row in matches:
                    duplicate_rows.writerow([record_number, rule, *row])
                if rule == "unresolved_conflict":
                    counts["conflict_keys"] += 1
                    continue
            output.writerow(values)
            counts["output_rows"] += 1
            missing = [columns[j] for j, value in enumerate(values) if value == ""]
            nulls.update(missing)
            issues = []
            if missing:
                issues.append("missing_cell")
            for name, j in zip(FLAG_COLS, status_positions):
                flags[name][values[j]] += 1
            price, close, price_flag, ret = values[2:6]
            volume, shares, price_factor, share_factor, trading, delist = values[8:14]
            if price_flag != "TR":
                issues.append("non_trade_price_source")
            if trading != "A":
                issues.append("non_active_or_unknown_status")
            if delist == "Y":
                issues.append("delisting_record")
            if (price and float(price) <= 0) or (close and float(close) <= 0):
                issues.append("nonpositive_price_or_close")
            if volume and float(volume) <= 0:
                issues.append("nonpositive_volume")
            if any(value and float(value) <= 0 for value in (shares, price_factor, share_factor)):
                issues.append("nonpositive_shares_or_factor")
            if ret and abs(float(ret)) > 0.5:
                issues.append("abs_return_over_50pct")
            if issues:
                counts["flagged_rows"] += 1
                reasons.update(issues)
                flagged.writerow([*values, "|".join(missing), "|".join(issues)])
    if counts["output_rows"] + counts["duplicate_extra_rows"] != counts["raw_rows"] and not counts["conflict_keys"]:
        raise ValueError("Raw and delivered row counts did not reconcile.")
    return {
        **counts, "start_date": min(days), "end_date": max(days), "distinct_dates": len(days),
        "missing_cells_by_field": dict(nulls), "flag_value_counts": flags, "flagged_reason_counts": reasons,
        "source_path": str(Path(RAW_NAME) / SOURCE.relative_to(RAW)), "field_mapping_raw_to_handoff": FIELDS,
        "duplicate_rule": "All source columns are compared. Exact duplicates or differences confined to excluded security-description columns can share one identical market projection. Material conflicts require review.",
        "csv_codes": "Only the empty field is missing. Literal status codes, including NA, are retained.",
    }


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    CHECKS.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".daily-build-") as temp:
        staging = Path(temp)
        daily = staging / "daily_market.csv.gz"
        dup = staging / "daily_duplicate_keys.csv"
        dup_rows = staging / "daily_duplicate_source_rows.csv"
        anomalies = staging / "daily_observation_flags.csv"
        columns = list(FIELDS.values())
        with gzip.open(SOURCE, "rt", newline="", encoding="utf-8-sig") as file:
            raw_header = next(csv.reader(file))
        with (
            gzip.open(SOURCE, "rt", newline="", encoding="utf-8-sig") as source,
            daily.open("wb") as raw_output,
            gzip.GzipFile(filename="", fileobj=raw_output, mode="wb", mtime=0, compresslevel=4) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as output,
            dup.open("w", newline="", encoding="utf-8") as dup_file,
            dup_rows.open("w", newline="", encoding="utf-8") as dup_rows_file,
            anomalies.open("w", newline="", encoding="utf-8") as anomaly_file,
        ):
            summary = profile_rows(
                source, csv_writer(output, columns),
                csv_writer(dup_file, ["permno", "date", "source_rows", "distinct_full_rows", "differing_fields", "rule"]),
                csv_writer(dup_rows_file, ["source_record_1based", "rule", *raw_header]),
                csv_writer(anomaly_file, [*columns, "missing_fields", "review_flags"]),
            )
        for evidence in (dup, dup_rows, anomalies):
            evidence.replace(CHECKS / evidence.name)
        summary_file = staging / "daily_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary_file.replace(CHECKS / summary_file.name)
        if summary["conflict_keys"]:
            raise ValueError("Conflicting daily source rows. Inspect checks/daily_duplicate_source_rows.csv.")
        daily.replace(DATA / daily.name)
        print(f"{summary['output_rows']:,} unique daily rows, {summary['duplicate_extra_rows']} identical extra rows.")


if __name__ == "__main__":
    main()
