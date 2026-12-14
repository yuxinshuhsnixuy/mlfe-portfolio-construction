"""Build or verify the code-only submission from an explicit file list."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = "submission_tools/Code_Package_Allowlist.txt"
MANIFEST = "Package_Contents.json"
SUFFIXES = {".py", ".md", ".toml", ".json", ".lock", ".txt", ".csv"}
CSV_LOCATIONS = {
    "submission_tools/Frozen_Dependencies.csv",
    "submission_repro/raw/source_file_pins.csv",
}


def _validate_name(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or ":" in name or path.as_posix() != name
            or any(part.startswith(".") or part in {"approvals", "reviews", "__pycache__"}
                   for part in path.parts)):
        raise ValueError(f"Unsafe or private archive path: {name}")
    aggregate = name.startswith("submission_reporting/aggregate_inputs/")
    if path.suffix not in SUFFIXES or (path.suffix == ".csv" and not (aggregate or name in CSV_LOCATIONS)):
        raise ValueError(f"Unapproved file type or CSV location: {name}")
    if name.startswith(("results/formal_oos_v04/", "results/formal_oos_engineered_v04/",
                        "handoff_xinshu/data/", "results/settlement_evidence_completion_v04/",
                        "results/evidence_reconciliation_v04/")):
        raise ValueError(f"Frozen data, results or evidence cannot be distributed: {name}")
    return path


def _entries(text):
    names = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if len({name.casefold() for name in names}) != len(names) or MANIFEST in names:
        raise ValueError("Duplicate or generated path in allowlist.")
    for name in names:
        _validate_name(name)
    return sorted(names)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _receipt(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def _add(archive, name, content):
    info = ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
    info.external_attr = 0o644 << 16
    archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)


def build(output):
    names = _entries((ROOT / ALLOWLIST).read_text(encoding="utf-8"))
    listed = {}
    package = BytesIO()
    with ZipFile(package, "w") as bundle:
        for name in names:
            file = ROOT / name
            if not file.is_file() or file.resolve() != file.absolute():
                raise ValueError(f"Allowlisted source is missing or redirected: {name}")
            content = file.read_bytes()
            _add(bundle, name, content)
            listed[name] = _receipt(content)
        _add(bundle, MANIFEST, _json_bytes({"schema_version": 1, "files": listed}))
    data = package.getvalue()
    verify(BytesIO(data))
    with output.open("xb") as file:
        file.write(data)
    return _receipt(data)


def verify(package):
    with ZipFile(package) as bundle:
        manifest = json.loads(bundle.read(MANIFEST))
        names = _entries(bundle.read(ALLOWLIST).decode("utf-8"))
        if manifest["schema_version"] != 1 or set(names) != manifest["files"].keys():
            raise ValueError("Package manifest and allowlist differ.")
        if sorted(bundle.namelist()) != sorted([*names, MANIFEST]):
            raise ValueError("ZIP paths do not match the allowlist.")
        for name in names:
            if _receipt(bundle.read(name)) != manifest["files"][name]:
                raise ValueError(f"ZIP member size or digest differs: {name}")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("build", "verify"))
    parser.add_argument("zip_path", type=Path)
    args = parser.parse_args()
    if args.operation == "build":
        receipt = build(args.zip_path)
    else:
        receipt = _receipt(args.zip_path.read_bytes())
    receipt["allowlisted_files"] = verify(args.zip_path)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
