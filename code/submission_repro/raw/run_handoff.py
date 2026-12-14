"""Rebuild the standardized handoff or verify its byte fingerprints."""

import argparse
import csv
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys

from .paths import AUDIT, AUDIT_RELATIVE, OUTPUT, PANEL, PANEL_RELATIVE, PROJECT, RAW, RAW_NAME


RAW_INPUTS = (
    "01_历史成分/crsp_security_name_history.csv.gz",
    "01_历史成分/sp500_constituents_daily_2004_2025.csv.gz",
    "02_股票行情/crsp_delistings_2004_2025.csv.gz",
    "02_股票行情/crsp_stock_daily_2004_2025.csv.gz",
    "02_股票行情/crsp_stock_monthly_2004_2025.csv.gz",
    "05_市场与无风险收益/ff12_sic_ranges.csv",
    "05_市场与无风险收益/ff3_daily_2004-2025.csv",
    "05_市场与无风险收益/sp500tr_daily_2004-2025.csv",
)
AUDIT_EXTRA = "02_股票行情/crsp_distributions_2004_2025.csv.gz"
AUDIT_FILES = ("market_cross_month_delisting.csv", "market_missing_labels_in_sample.csv")
STEPS = (
    "build_universe", "build_daily", "build_delisting", "build_benchmark",
    "validate_handoff", "write_summary",
)


def fingerprint(files):
    result = {}
    for name, path in sorted(files.items()):
        with path.open("rb") as stream:
            result[name] = (path.stat().st_size, file_digest(stream, "sha256").hexdigest())
    return result


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["relative_path", "bytes", "sha256"]:
            raise ValueError(f"Unexpected checksum header in {path}.")
        result = {}
        for row in reader:
            name = row["relative_path"]
            path_name = Path(name)
            if path_name.is_absolute() or ".." in path_name.parts or name in result:
                raise ValueError(f"Invalid or duplicate checksum path: {name}.")
            result[name] = (int(row["bytes"]), row["sha256"])
        return result


def verify(files, expected, manifest):
    actual = fingerprint(files)
    bad = sorted(name for name in set(expected) | set(actual) if expected.get(name) != actual.get(name))
    if bad:
        raise ValueError(f"{manifest.name} differs for {bad}")
    return len(expected)


def save(path, hashes):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["relative_path", "bytes", "sha256"])
        writer.writerows((name, *pair) for name, pair in sorted(hashes.items()))


def source_paths(raw_root, audit_root, panel, *, distributions=False):
    raw_names = (*RAW_INPUTS, AUDIT_EXTRA) if distributions else RAW_INPUTS
    return {
        **{f"{RAW_NAME}/{name}": raw_root / name for name in raw_names},
        **{(AUDIT_RELATIVE / name).as_posix(): audit_root / name for name in AUDIT_FILES},
        PANEL_RELATIVE.as_posix(): panel,
    }


def run(module, env):
    command = [sys.executable, "-B", "-m", f"submission_repro.raw.{module}"]
    print(f"Running {' '.join(command[1:])}", flush=True)
    subprocess.run(command, check=True, cwd=PROJECT, env=env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW, help="Directory containing the numbered WRDS subdirectories.")
    parser.add_argument("--audit-root", type=Path, help="Directory containing the two audited CSV files.")
    parser.add_argument("--panel", type=Path, help="Month-end base panel CSV.")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="New directory for data and checks.")
    parser.add_argument("--rebuild-upstream", action="store_true", help="Rebuild the month-end panel and audits from the original extract.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify input and output fingerprints without writing.")
    mode.add_argument("--verify-delivery", action="store_true", help="Verify output fingerprints without original inputs.")
    args = parser.parse_args(argv)

    root = args.out.resolve()
    raw = args.raw_root.resolve()
    checks = root / "checks"
    source_manifest = checks / "input_sha256.csv"
    delivery_manifest = checks / "output_sha256.csv"
    if args.rebuild_upstream and (args.verify or args.verify_delivery or args.audit_root or args.panel):
        parser.error("--rebuild-upstream is a rebuild mode and creates its own audit and panel.")
    if args.verify or args.verify_delivery:
        delivered = read_manifest(delivery_manifest)
        print(f"Verified {verify({name: root / name for name in delivered}, delivered, delivery_manifest)} delivered files.")
        if args.verify:
            expected = read_manifest(source_manifest)
            staged_panel = root / "monthly_panel_base.csv"
            staged_audit = root / "audit"
            panel = args.panel or (staged_panel if staged_panel.is_file() else PANEL)
            audit = args.audit_root or (staged_audit if staged_audit.is_dir() else AUDIT)
            paths = source_paths(raw, audit, panel, distributions=f"{RAW_NAME}/{AUDIT_EXTRA}" in expected)
            print(f"Verified {verify(paths, expected, source_manifest)} original inputs.")
        return

    audit = (root / "audit") if args.rebuild_upstream else (args.audit_root or AUDIT).resolve()
    panel = (root / "monthly_panel_base.csv") if args.rebuild_upstream else (args.panel or PANEL).resolve()
    if root == raw or root.is_relative_to(raw) or raw.is_relative_to(root):
        raise ValueError("The output and licensed raw extract must use separate directories.")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose an empty handoff output directory: {root}")

    paths = source_paths(raw, audit, panel, distributions=args.rebuild_upstream)
    original = {name: path for name, path in paths.items() if path.is_relative_to(raw)}
    original_hashes = fingerprint(original)
    checks.mkdir(parents=True)
    env = dict(os.environ, TEAM2_HANDOFF_RAW=str(raw), TEAM2_HANDOFF_AUDIT=str(audit),
               TEAM2_HANDOFF_PANEL=str(panel), TEAM2_HANDOFF_OUTPUT=str(root))
    if args.rebuild_upstream:
        run("build_monthly_panel", env)
        run("market_audit", env)
    before = fingerprint(paths)
    if original_hashes != {name: before[name] for name in original}:
        raise ValueError("An original input changed while preparing the monthly panel or audit.")
    for module in STEPS:
        run(module, env)
    if fingerprint(paths) != before:
        raise ValueError("An original input changed while standardizing the handoff.")
    save(source_manifest, before)
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    sealed = fingerprint(files)
    save(delivery_manifest, sealed)
    print(f"Completed handoff; {verify(files, sealed, delivery_manifest)} delivery checksums, {len(before)} input checksums.")


if __name__ == "__main__":
    main()
