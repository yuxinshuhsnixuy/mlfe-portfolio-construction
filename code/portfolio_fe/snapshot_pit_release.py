"""Pin the local Phase 14D evidence and build an internal review-only package."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .data import file_sha256
from .pipeline import read_json, write_json
from .snapshot_pit_acceptance import STAGE


REPORTS = (
    "Snapshot_PIT_Remediation_Report.md", "Snapshot_PIT_Executive_Summary.md", "Snapshot_PIT_Data_Dictionary.md",
    "Snapshot_PIT_Handoff.md", "Snapshot_Source_and_Availability_Review.md",
)
REQUIRED = (
    *REPORTS, "valuation_monthly_snapshot_corrected.csv.gz", "snapshot_quarter_provenance_corrected.csv.gz",
    "snapshot_eligibility_audit.csv", "snapshot_version_conflicts.csv", "sec_historical_conflicts.csv",
    "snapshot_physical_prefix_invariance.csv", "snapshot_physical_prefix_manifest.json", "snapshot_pit_build_manifest.json",
    "Independent_Valuation_Acceptance.json", "diagnostics/diagnostic_manifest.json",
    "diagnostics/own_pool_transform_differences.csv", "diagnostics/own_pool_transform_differences_manifest.json",
    "snapshot_sec_public_amounts.csv", "snapshot_sec_case_comparison.csv", "phase14d_targeted_tests.log",
)
REVIEW_FILES = (
    *REPORTS, "FT02_Vintage_State_Rules.md", "snapshot_pit_build.log", "snapshot_pit_build_manifest.json",
    "snapshot_prefix_invariance.csv", "snapshot_physical_prefix_invariance.csv", "snapshot_physical_prefix_manifest.json",
    "snapshot_sec_public_amounts.csv", "snapshot_sec_cases_tests.log",
    "snapshot_sec_cases_manifest.json", "Independent_Valuation_Acceptance.json", "Protected_Inputs_At_Start.json",
    "Phase_14D_Release_Manifest.json", "phase14d_targeted_tests.log", "phase14d_acceptance.log",
)
ARCHIVE = "Snapshot_PIT_Internal_Review.zip"


def _protected(root, start):
    manifest = read_json(start)
    changed = []
    for name, digest in manifest["tracked_sha256"].items():
        path = root / name
        if not path.is_file() or file_sha256(path) != digest:
            changed.append(name)
    r1 = manifest["r1_data_file_stat_only"]
    stat = (root / r1["path"]).stat()
    if (stat.st_size, stat.st_mtime_ns) != (r1["bytes"], r1["mtime_ns"]):
        changed.append(r1["path"])
    return {"existing_files_checked_by_sha256": len(manifest["tracked_sha256"]),
            "r1_panel_checked_by_stat_only": True, "differences_since_phase14d_started": changed}


def _verify_manifest(base, files):
    for name, digest in files.items():
        if file_sha256(base / name) != digest:
            raise ValueError(f"Stored output hash differs for {base / name}.")


def release(root, output):
    missing = [name for name in REQUIRED if not (output / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Phase 14D release evidence is incomplete: {', '.join(missing)}")
    build = read_json(output / "snapshot_pit_build_manifest.json")
    prefix = read_json(output / "snapshot_physical_prefix_manifest.json")
    independent = read_json(output / "Independent_Valuation_Acceptance.json")
    diagnostics = output / "diagnostics"
    diagnostic_manifest = diagnostics / "diagnostic_manifest.json"
    development = read_json(diagnostic_manifest)
    transformations = read_json(diagnostics / "own_pool_transform_differences_manifest.json")
    if (build["predictions_or_outcomes_accessed"] or independent["formal_test_outcomes_read"]
            or development["test_outcomes_read"] or development["formal_models_fit"]
            or development["portfolio_replays"] or development["lag_scores_computed"]):
        raise ValueError("The phase output scope is inconsistent with the research-only rebuild.")
    _verify_manifest(output, build["outputs_sha256"])
    _verify_manifest(output, prefix["outputs_sha256"])
    _verify_manifest(output, independent["outputs_checked_sha256"])
    _verify_manifest(diagnostics, development["artifact_sha256"])
    _verify_manifest(diagnostics, {
        "diagnostic_manifest.json": transformations["base_diagnostic_manifest_sha256"],
        "own_pool_transform_differences.csv": transformations["output_file_sha256"],
        "reproduce_own_pool_transform_differences.py": transformations["source_file_sha256"],
    })
    sec = read_json(output / "snapshot_sec_cases_manifest.json")
    _verify_manifest(output, sec["outputs_sha256"])
    _verify_manifest(root / "portfolio_fe", build["code_sha256"])
    _verify_manifest(root / "portfolio_fe", prefix["frozen_code_sha256"])
    if (prefix["corrected_baseline_sha256"] != build["outputs_sha256"]["valuation_monthly_snapshot_corrected.csv.gz"]
            or not prefix["prefix_checks"] or not all(
                check["keys_values_statuses_dates_and_provenance_match"] for check in prefix["prefix_checks"])):
        raise ValueError("Physical-prefix evidence is incomplete or bound to a different valuation table.")
    if development["development_last_signal"] != "2019-11-29":
        raise ValueError("Development diagnostics used an unexpected end date.")
    for name in ("rank_ic_monthly.csv", "raw13_correlations_monthly.csv", "exposure_stability_monthly.csv"):
        with (output / "diagnostics" / name).open(encoding="utf-8", newline="") as stream:
            if any(row["signal_date"] > "2019-11-29" for row in csv.DictReader(stream)):
                raise ValueError(f"Out-of-scope monthly coverage in {name}.")
    code = sorted((root / "portfolio_fe").glob("snapshot_pit_*.py"))
    tests = sorted((root / "tests").glob("test_snapshot_pit_*.py"))
    helpers = sorted(output.glob("*.py"))
    files = [path for path in output.iterdir() if path.is_file() and not path.name.endswith((".zip", ".zip.sha256"))
             and path.name != "Phase_14D_Release_Manifest.json"]
    files.extend(path for path in (output / "diagnostics").rglob("*") if path.is_file())
    files.extend([*code, *tests])
    hashes = {path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
              for path in sorted(files)}
    protected = _protected(root, output / "Protected_Inputs_At_Start.json")
    write_json(output / "Phase_14D_Release_Manifest.json", {
        "phase": "14D", "intended_use": "internal exploratory proxy only",
        "source_or_distribution_certified": False, "formal_test_outcomes_read": 0,
        "formal_models_fit": 0, "official_submission_assets": False, "protected_inputs": protected,
        "artifacts_sha256": hashes,
    })

    archive = output / ARCHIVE
    paths = [output / name for name in REVIEW_FILES if (output / name).is_file()]
    paths.extend([*code, *tests, *helpers])
    # Only aggregate diagnostic outputs are eligible. Securities, vendor rows,
    # trace values, both original sources and formal data stay at their local paths.
    metadata_names = ("diagnostic_manifest.json", "Snapshot_PIT_Comparison.md", "cohort_samples.csv",
                      "lag_summary.csv", "comparison_summary.csv", "source_coverage_summary.csv",
                      "own_pool_transform_differences.csv", "own_pool_transform_differences_manifest.json",
                      "reproduce_own_pool_transform_differences.py")
    paths.extend(output / "diagnostics" / name for name in metadata_names
                 if (output / "diagnostics" / name).is_file())
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as package:
        for path in sorted(set(paths)):
            package.write(path, path.relative_to(root).as_posix())
    with ZipFile(archive) as package:
        if package.testzip() is not None or len(package.namelist()) != len(set(paths)):
            raise ValueError("The internal review archive did not verify.")
    archive.with_name(f"{archive.name}.sha256").write_text(f"{file_sha256(archive)}  {archive.name}\n", encoding="ascii")
    print(f"Verified {len(hashes)} outputs/code files and {len(set(paths))} review members. "
          f"Protected input differences: {len(protected['differences_since_phase14d_started'])}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    release(root, (args.output or root / STAGE).resolve())


if __name__ == "__main__":
    main()
