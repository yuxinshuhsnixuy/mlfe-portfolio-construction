"""Compare a raw-route rebuild to authorized frozen inputs and preparations."""

import argparse
import csv
import gzip
from hashlib import file_digest
from itertools import zip_longest
import json
from math import isclose
from pathlib import Path

import pandas as pd

from .paths import AUDIT_RELATIVE, PANEL_RELATIVE


AUDIT_FILES = (
    ("market_cross_month_delisting.csv", ("PERMNO", "delistingdt")),
    ("market_missing_labels_in_sample.csv", ("PERMNO", "signal_date")),
)
HANDOFF_FILES = (
    ("universe_monthly.csv.gz", ("permno", "signal_date")),
    ("daily_market.csv.gz", ("permno", "date")),
    ("delisting_events.csv.gz", ("permno", "delistingdt")),
    ("benchmark_daily.csv.gz", ("date",)),
)
PREPARED_FILES = (
    ("panel_full.csv", ("permno", "signal_date")),
    ("schedule.csv", ("signal_date",)),
    ("feature_coverage.csv", ("signal_date",)),
    ("label_coverage.csv", ("split", "signal_date", "label_status")),
    ("label_review.csv", ("permno", "signal_date")),
)


def sha256(path, *, decompress=False):
    open_file = gzip.open if decompress else open
    with open_file(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def open_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def key_frame(path, keys):
    key = pd.read_csv(path, usecols=list(keys), dtype=str, keep_default_na=False)
    if key.eq("").any().any() or key.duplicated().any():
        raise ValueError(f"Blank or duplicate key in {path.name}.")
    return key


def compare_rows(rebuilt, frozen):
    """Check uncommon serialization differences without skipping physical rows."""
    string_changes = 0
    numeric_rounding_changes = 0
    with open_csv(rebuilt) as left, open_csv(frozen) as right:
        a, b = csv.reader(left), csv.reader(right)
        if next(a) != next(b):
            raise ValueError(f"Different column order in {rebuilt.name}.")
        for new, old in zip_longest(a, b):
            if new is None or old is None or len(new) != len(old):
                raise ValueError(f"Different row shape in {rebuilt.name}.")
            for changed, archived in zip(new, old):
                if changed == archived:
                    continue
                string_changes += 1
                try:
                    matches = isclose(float(changed), float(archived), rel_tol=1e-14, abs_tol=2e-15)
                except ValueError:
                    matches = False
                if matches:
                    numeric_rounding_changes += 1
    return string_changes, numeric_rounding_changes


def compare_csv(rebuilt, frozen, keys):
    new_sha = sha256(rebuilt)
    old_sha = sha256(frozen)
    same_bytes = new_sha == old_sha
    new_key = key_frame(rebuilt, keys)
    if not same_bytes and not new_key.equals(key_frame(frozen, keys)):
        raise ValueError(f"Different keys or row order in {rebuilt.name}.")
    csv_bytes = same_bytes
    if not same_bytes and rebuilt.suffix == ".gz":
        csv_bytes = sha256(rebuilt, decompress=True) == sha256(frozen, decompress=True)
    changed, numeric = (0, 0) if csv_bytes else compare_rows(rebuilt, frozen)
    if changed != numeric:
        raise ValueError(f"{rebuilt.name}: {changed - numeric} field changes beyond numeric rounding.")
    return {
        "artifact": rebuilt.name,
        "key": "|".join(keys),
        "rows": len(new_key),
        "key_order_exact": True,
        "csv_field_values_exact": changed == 0,
        "numeric_rounding_cells": numeric,
        "sha256_exact": same_bytes,
        "decompressed_bytes_exact": csv_bytes,
        "rebuilt_sha256": new_sha,
        "frozen_sha256": old_sha,
    }


def manifest_differences(rebuilt, frozen):
    new = json.loads(rebuilt.read_bytes())
    old = json.loads(frozen.read_bytes())
    return sorted(key for key in new.keys() | old.keys() if new.get(key) != old.get(key))


def timing_appendix(rebuilt, frozen):
    """Record the historical review appendix separately from prepare's outputs."""
    if rebuilt.is_file() and frozen.is_file():
        return {
            "status": "compared",
            "rebuilt_sha256": sha256(rebuilt),
            "frozen_sha256": sha256(frozen),
            "different_top_level_keys": manifest_differences(rebuilt, frozen),
        }
    return {
        "status": "historical_appendix_not_emitted_by_prepare",
        "frozen_sha256": sha256(frozen) if frozen.is_file() else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("rebuilt", "frozen-original", "frozen-handoff", "prepared", "frozen-prepared", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    checks = [
        (args.rebuilt / "monthly_panel_base.csv", args.frozen_original / PANEL_RELATIVE, ("permno", "signal_date")),
        *((args.rebuilt / "audit" / name, args.frozen_original / AUDIT_RELATIVE / name, keys)
          for name, keys in AUDIT_FILES),
        *((args.rebuilt / "data" / name, args.frozen_handoff / name, keys)
          for name, keys in HANDOFF_FILES),
        *((args.prepared / name, args.frozen_prepared / name, keys)
          for name, keys in PREPARED_FILES),
    ]
    payload = {
        "tables": [compare_csv(*check) for check in checks],
        "prepared_metadata": {
            name: {
                "rebuilt_sha256": sha256(args.prepared / name),
                "frozen_sha256": sha256(args.frozen_prepared / name),
                "different_top_level_keys": manifest_differences(args.prepared / name, args.frozen_prepared / name),
            }
            for name in ("manifest.json", "data_quality.json")
        },
    }
    payload["prepared_metadata"]["timing_revision_check.json"] = timing_appendix(
        args.prepared / "timing_revision_check.json", args.frozen_prepared / "timing_revision_check.json",
    )
    print(json.dumps(payload, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
