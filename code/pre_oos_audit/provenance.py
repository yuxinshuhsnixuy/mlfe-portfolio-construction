"""Record inputs before and after the Stage 14 metadata and synthetic audit."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/pre_oos_audit_v04"
EVIDENCE = OUTPUT / "evidence"
RESULT_GROUPS = {
    "real_data_prepared_v04_r1": "Rui r1 model preparation",
    "raw_models_validation_v04": "Rui Raw validation and frozen selections",
    "raw_validation_backtest_v04_r1": "Rui Raw validation replay",
    "fundamental_features_v04": "Rui ordinary valuation inputs and build lineage",
    "valuation_validation_v04": "Rui ordinary valuation validation and frozen selections",
    "valuation_validation_backtest_v04": "Rui ordinary valuation validation replay",
    "valuation_pca_validation_v04": "Rui Phase 13 additional development tests",
    "valuation_pca_backtest_v04": "Rui Phase 13 additional development replays",
    "settlement_review_v04": "Rui pre-existing company-action evidence",
    "team_integration": "Stage 13 team integration",
}
SOURCE_GROUPS = {
    "portfolio_fe": "Rui-maintained shared code",
    "configs": "Shared frozen configuration",
    "tests": "Existing regression tests",
    "team_integration": "Stage 13 independent code",
    "handoff_xinshu": "Xinshu shared market input",
    "team_contributions/Xinshu_Yu/2026-12-10": "Xinshu original Stage 13 delivery",
}
FUNDAMENTAL_ASSETS = {
    "compustat_sec_proxy_build_manifest.json", "compustat_sec_proxy_quarter_provenance.csv.gz",
    "fundamental_build_manifest.json", "fundamental_config.toml", "model_pair_manifest.json",
    "model_pair_sample_audit.csv", "valuation_monthly_compustat_sec_proxy.csv.gz",
}
REFERENCE_REPORTS = (
    "Project_2_Master_Plan.md", "Real_Data_Acceptance.md", "Settlement_Review_Report.md",
    "Valuation_PCA_Extension_Report.md", "Valuation_Validation_Report.md", "pyproject.toml",
)


def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def ordinary_files(directory):
    for path in directory.rglob("*"):
        if path.is_file() and not path.is_symlink() and not any(
            part.startswith(".") or part == "__pycache__" for part in path.relative_to(directory).parts
        ):
            yield path


def protected():
    for directory, origin in SOURCE_GROUPS.items():
        for path in ordinary_files(ROOT / directory):
            yield path, origin
    for directory, origin in RESULT_GROUPS.items():
        folder = ROOT / "results" / directory
        if directory == "fundamental_features_v04":
            for name in sorted(FUNDAMENTAL_ASSETS):
                yield folder / name, origin
        else:
            for path in ordinary_files(folder):
                yield path, origin
    for path in REFERENCE_REPORTS:
        yield ROOT / path, "Pre-existing reference or specification"


def capture():
    return {
        path.relative_to(ROOT).as_posix(): (origin, path.stat().st_size, file_hash(path))
        for path, origin in protected()
    }


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def baseline():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "original_before.csv"
    if path.exists():
        raise FileExistsError(f"Baseline is immutable: {path}")
    initial = capture()
    write_csv(path, ("path", "origin", "bytes", "sha256"),
              [(path, *row) for path, row in sorted(initial.items())])
    print(f"Baseline fingerprinted {len(initial)} pre-existing files.")


def verify():
    with (EVIDENCE / "original_before.csv").open(newline="", encoding="utf-8") as source:
        original = {row["path"]: row for row in csv.DictReader(source)}
    current = capture()
    records = []
    differences = []
    for path in sorted(original.keys() | current.keys()):
        prev = original.get(path, {})
        origin, size, digest = current.get(path, (prev.get("origin", ""), "", ""))
        old = prev.get("sha256", "")
        unchanged = bool(old) and old == digest and prev["bytes"] == str(size)
        if not unchanged:
            differences.append(path)
        records.append((path, origin, prev.get("bytes", ""), size, old, digest, unchanged))
    write_csv(EVIDENCE / "original_before_after.csv",
              ("path", "origin", "bytes_before", "bytes_after", "sha256_before", "sha256_after", "unchanged"),
              records)
    print(f"Checked {len(records)} protected files; {len(differences)} differences: {differences}")
    conflicts = sorted(set(differences) - {"Project_2_Master_Plan.md"})
    if conflicts:
        raise ValueError(f"Existing sources or results changed during the audit: {conflicts}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("baseline", "verify"))
    args = cli.parse_args()
    if args.action == "baseline":
        baseline()
    else:
        verify()


if __name__ == "__main__":
    main()
