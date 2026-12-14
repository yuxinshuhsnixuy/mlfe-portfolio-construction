"""Verify the sizes and SHA-256 hashes of mounted project dependencies."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re


INVENTORY = Path(__file__).with_name("Frozen_Dependencies.csv")
ARCHIVE_NAME = "Team_2-T1_课程项目数据与审查"
SCOPES = ("raw-source", "raw-reference", "core-preflight", "engineered-preflight", "report", "archive-audit")
FIELDS = (
    "mount_root", "mount_path", "scopes", "source", "extraction_batch", "contact",
    "license_conditions", "bytes", "sha256", "pin_reference", "preflight_command", "missing_impact",
)


def read_inventory(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected frozen dependency inventory columns.")
        rows = list(reader)
    seen = set()
    for row in rows:
        name = row["mount_path"]
        relative = PurePosixPath(name)
        scopes = set(row["scopes"].split(";"))
        if (row["mount_root"] not in {"raw", "frozen"} or not name
                or relative.is_absolute() or PureWindowsPath(name).drive
                or ".." in relative.parts or "\\" in name or relative.as_posix() != name
                or name == "."):
            raise ValueError(f"Unsafe dependency mount path: {name}")
        key = row["mount_root"], name
        if (key in seen or int(row["bytes"]) < 0 or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or not scopes <= set(SCOPES) or not all(row[field].strip() for field in FIELDS)):
            raise ValueError(f"Invalid or duplicate dependency row: {key}")
        seen.add(key)
    return rows


def digest(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            size += len(block)
            sha.update(block)
    return size, sha.hexdigest()


def check(rows, roots):
    counts = {"match": 0, "missing": 0, "mismatch": 0, "unreadable": 0}
    problems = []
    for row in rows:
        root = roots[row["mount_root"]]
        path = root / row["mount_path"]
        detail = {}
        try:
            if not path.resolve().is_relative_to(root):
                raise OSError("Mounted file resolves outside the specified root.")
            size, sha = digest(path)
            if (size, sha) == (int(row["bytes"]), row["sha256"]):
                state = "match"
            else:
                state = "mismatch"
                detail = {"expected_bytes": int(row["bytes"]), "actual_bytes": size,
                          "expected_sha256": row["sha256"], "actual_sha256": sha}
        except FileNotFoundError:
            state = "missing"
        except OSError as exc:
            state = "unreadable"
            detail = {"error": exc.strerror or str(exc)}
        counts[state] += 1
        if state != "match":
            problems.append({"mount_root": row["mount_root"], "path": row["mount_path"],
                             "status": state, "impact": row["missing_impact"], **detail})
    return counts, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparser = parser.add_subparsers(dest="action", required=True)
    command = subparser.add_parser("verify", help="Hash mounted bytes, with no build or execution.")
    command.add_argument("--inventory", type=Path, default=INVENTORY)
    command.add_argument("--frozen-root", "--source-root", "--project-root", type=Path, default=Path.cwd())
    command.add_argument("--raw-root", type=Path)
    command.add_argument("--scope", choices=("all", *SCOPES), default="all")
    command.add_argument("--allow-missing", action="store_true",
                         help="Inventory-only inspection of a partial mount. Mismatches still fail.")
    command.add_argument("--json-out", type=Path, help="Write a new metadata-only verification record.")
    args = parser.parse_args(argv)
    frozen = args.frozen_root.resolve()
    roots = {"frozen": frozen, "raw": (args.raw_root or frozen / ARCHIVE_NAME).resolve()}
    rows = [row for row in read_inventory(args.inventory)
            if args.scope == "all" or args.scope in row["scopes"].split(";")]
    counts, problems = check(rows, roots)
    summary = {"scope": args.scope, "listed_files": len(rows), **counts,
               "status": "complete" if counts["match"] == len(rows) else "incomplete"}
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    if args.json_out:
        report = {**summary, "problems": problems}
        with args.json_out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    for problem in problems[:10]:
        print(json.dumps(problem, ensure_ascii=True))
    if len(problems) > 10:
        print("Use --json-out for the complete discrepancy inventory.")
    return int(bool(counts["mismatch"] or counts["unreadable"] or (counts["missing"] and not args.allow_missing)))


if __name__ == "__main__":
    raise SystemExit(main())
