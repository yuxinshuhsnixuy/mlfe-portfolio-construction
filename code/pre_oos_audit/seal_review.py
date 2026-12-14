"""Seal the Phase 14 review and build an aggregate-only review archive."""

import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pre_oos_audit.provenance import OUTPUT, ROOT, file_hash, ordinary_files


REPORTS = (
    "Pre_OOS_Audit_Report.md",
    "OOS_Event_Review.csv",
    "Final_Experiment_Matrix.csv",
    "Manifest_Compatibility_Report.md",
    "Leakage_Audit.md",
    "OOS_Runbook.md",
    "Remaining_Data_Requests.csv",
)
RECEIPT = "Pre_OOS_Review_Receipt.json"
STATUS = "Readiness_Status.json"
ARCHIVE = "Pre_OOS_Audit_Review.zip"
STATES = {"READY", "READY WITH LIMITATIONS", "BLOCKED"}
STAGES = {"fit_fixed", "predict_fixed", "score_fixed", "replay", "ew", "sp500", "annual"}


def source_receipt():
    source = ROOT / "pre_oos_audit"
    files = [p for p in ordinary_files(source) if p.suffix in {".py", ".toml", ".json"}]
    files.extend((ROOT / "portfolio_fe").glob("*.py"))
    files.append(ROOT / "configs/study.toml")
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(files)}


def review_files():
    # Produced stages write only reports, hashes, source policy, logs and
    # aggregate coverage here. Official batch data belongs in a separate tree.
    allowed = {".md", ".json", ".csv", ".log", ".txt"}
    excluded = {RECEIPT, ARCHIVE, "package_sha256.txt"}
    for p in ordinary_files(OUTPUT):
        if p.name in excluded:
            continue
        if p.suffix not in allowed or p.stat().st_size > 2_500_000:
            raise ValueError(f"Unreviewed audit artifact: {p.relative_to(ROOT)}")
        if p.suffix == ".csv":
            with p.open(newline="", encoding="utf-8-sig") as source:
                header = {name.lower() for name in next(csv.reader(source))}
            if "prediction" in header or "target_rank" in header or "ret_total" in header:
                raise ValueError(f"Stock-level data must stay outside the review: {p.relative_to(ROOT)}")
        yield p


def main():
    for name in (*REPORTS, STATUS, "Settlement_Policy.json"):
        if not (OUTPUT / name).is_file():
            raise FileNotFoundError(f"Audit deliverable is missing: {name}")
    technical = json.loads((OUTPUT / STATUS).read_text(encoding="utf-8"))["technical_readiness"]
    if set(technical) != STAGES or not set(technical.values()) <= STATES:
        raise ValueError("Phase 14 stage readiness states are inconsistent")
    files = sorted(review_files())
    sources = source_receipt()
    receipt = {
        "stage": 14,
        "scope": "pre_oos_metadata_and_synthetic_only",
        "technical_readiness": technical,
        "artifact_sha256": {p.relative_to(OUTPUT).as_posix(): file_hash(p) for p in files},
        "source_sha256": sources,
    }
    receipt_path = OUTPUT / RECEIPT
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_sources = [ROOT / p for p in sources if Path(p).is_relative_to(Path("pre_oos_audit"))]
    with ZipFile(OUTPUT / ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted([*files, receipt_path, *review_sources]):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(OUTPUT / ARCHIVE) as archive:
        broken = archive.testzip()
        if broken:
            raise ValueError(f"ZIP verification failed: {broken}")
        count = len(archive.infolist())
    (OUTPUT / "package_sha256.txt").write_text(
        f"{file_hash(OUTPUT / ARCHIVE)}  {ARCHIVE}\n{file_hash(receipt_path)}  {RECEIPT}\n",
        encoding="utf-8",
    )
    print(f"Receipt covers {len(files)} review artifacts and {len(sources)} source files. Review ZIP: {count} entries.")


if __name__ == "__main__":
    main()
