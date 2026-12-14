"""Seal or verify the rebuilt Engineered 8 inputs, or verify the historical seal."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

from portfolio_fe.data import file_sha256
from portfolio_fe.pipeline import read_json
from results.oos_engineered_buffer_input_v04.build_supervised_inputs import (
    FIT, FORECAST, SUPERVISED_MANIFEST, TRAIN,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent.relative_to(ROOT)
MANIFEST = "Input_Preparation_Manifest.json"
SCHEDULE = "engineered_oos_schedule.csv"
HISTORICAL_SHA256 = "a72eb79405407aff636d348a0fa920094350334e8eb639723b8ad3b7f10dcf06"
REBUILT_SCOPE = "engineered_8_input_rebuild_only"
SUMMARY_FIELDS = (
    "engineered_model_input_order", "engineered_selected_validation_params", "paired_raw_ids",
    "fixed_train_mature_rows", "fixed_train_mature_months", "fixed_train_mature_key_sha256",
    "fixed_train_target_and_clock_sha256", "oos_feature_eligible_rows", "oos_feature_eligible_key_sha256",
    "official_signal_months", "fit_cutoff",
)
CODE_FILES = (
    SOURCE / "prepare_engineered_inputs.py", SOURCE / "build_supervised_inputs.py",
    SOURCE / "raw_crosscheck/audit_raw_and_engineered.py", SOURCE / "input_preparation_manifest.py",
    Path("pre_oos_audit/leakage.py"),
)


def relative_file(root, name):
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or relative.as_posix() != name
            or ".." in relative.parts or "\\" in name or ":" in name):
        raise ValueError(f"Invalid relative manifest path: {name}")
    path = root.joinpath(*relative.parts)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_digests(root, digests):
    if not isinstance(digests, dict) or not digests:
        raise ValueError("Manifest must register artifact digests")
    for name, expected in digests.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid expected SHA-256: {name}")
        if file_sha256(relative_file(root, name)) != expected:
            raise ValueError(f"SHA-256 differs: {root / name}")


def reconstructed_manifest(prepared_root, frozen_root):
    features_dir, supervised_dir = prepared_root / "features", prepared_root / "raw_crosscheck"
    features = read_json(features_dir / "manifest.json")
    supervision = read_json(supervised_dir / SUPERVISED_MANIFEST)
    if (features["scope"] != "engineered_8_preparation_only"
            or supervision["stage"] != "engineered_supervision_rebuild"
            or features["official_outcomes_parsed"] is not False
            or supervision["official_outcomes_parsed"] is not False
            or features["features_in_order"] != supervision["engineered_model_input_order"]
            or features["candidate_final_fit_cutoff"] != supervision["fit_cutoff"]):
        raise ValueError("Feature and supervised preparation manifests disagree")
    feature_digests = features["artifact_sha256"]
    if (not {TRAIN, FORECAST, SCHEDULE} <= set(feature_digests)
            or any(PurePosixPath(name).name != name or not name.endswith(".csv") for name in feature_digests)
            or set(supervision["artifact_sha256"]) != {FIT}):
        raise ValueError("The feature or supervised artifact inventory is incomplete or invalid")
    verify_digests(features_dir, feature_digests)
    verify_digests(supervised_dir, supervision["artifact_sha256"])
    feature_manifest_sha = file_sha256(features_dir / "manifest.json")
    if supervision["feature_artifact_sha256"] != {
            "manifest.json": feature_manifest_sha, **{name: feature_digests[name] for name in (TRAIN, FORECAST, SCHEDULE)}}:
        raise ValueError("The supervised input was built from a different feature manifest or feature input")

    code_digests = {path.as_posix(): file_sha256(ROOT / path) for path in CODE_FILES}
    frozen_sources = dict(supervision["frozen_source_sha256"])
    for name, expected in features["source_sha256"].items():
        sources = code_digests if name.startswith("portfolio_fe/") or name == (SOURCE / "prepare_engineered_inputs.py").as_posix() else frozen_sources
        if name in sources and sources[name] != expected:
            raise ValueError(f"Preparation source digest disagrees between producers: {name}")
        sources[name] = expected
    verify_digests(ROOT, code_digests)
    verify_digests(frozen_root, frozen_sources)
    artifact_digests = {f"features/{name}": expected for name, expected in feature_digests.items()}
    artifact_digests.update({
        "features/manifest.json": feature_manifest_sha,
        f"raw_crosscheck/{FIT}": supervision["artifact_sha256"][FIT],
        f"raw_crosscheck/{SUPERVISED_MANIFEST}": file_sha256(supervised_dir / SUPERVISED_MANIFEST),
    })
    return {
        "schema_version": 1, "scope": REBUILT_SCOPE, "authorization": None,
        "formal_fits_predictions_selection_or_replays_run": False, "official_outcomes_parsed": False,
        "historical_preparation_manifest_sha256": HISTORICAL_SHA256,
        **{key: supervision[key] for key in SUMMARY_FIELDS},
        "code_sha256": code_digests, "frozen_source_sha256": frozen_sources,
        "artifact_sha256": artifact_digests,
    }


def build_manifest(prepared_root, frozen_root):
    prepared_root, frozen_root = Path(prepared_root).resolve(), Path(frozen_root).resolve()
    path = prepared_root / MANIFEST
    if path.exists():
        raise FileExistsError(f"Choose a new preparation root: {path}")
    expected = reconstructed_manifest(prepared_root, frozen_root)
    payload = (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
    return {"scope": REBUILT_SCOPE, "manifest_sha256": sha256(payload).hexdigest(),
            "verified_artifacts": len(expected["artifact_sha256"])}


def verify_manifest(prepared_root, frozen_root, expected_sha256=None):
    prepared_root, frozen_root = Path(prepared_root).resolve(), Path(frozen_root).resolve()
    payload = (prepared_root / MANIFEST).read_bytes()
    digest = sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Top-level Input_Preparation_Manifest.json SHA-256 differs")
    actual = json.loads(payload)
    if digest == HISTORICAL_SHA256:
        verify_digests(prepared_root, actual["artifact_sha256"])
        return {"scope": "historical_preparation", "manifest_sha256": digest,
                "verified_artifacts": len(actual["artifact_sha256"])}
    if actual.get("scope") != REBUILT_SCOPE or reconstructed_manifest(prepared_root, frozen_root) != actual:
        raise ValueError("Top-level manifest differs from the independently verified preparation lineage")
    return {"scope": REBUILT_SCOPE, "manifest_sha256": digest, "verified_artifacts": len(actual["artifact_sha256"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parsers = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "verify"):
        command = parsers.add_parser(action)
        command.add_argument("--prepared-root", type=Path, required=True, help="Root containing features/ and raw_crosscheck/.")
        command.add_argument("--frozen-root", type=Path, default=Path.cwd(), help="Root containing the read-only frozen inputs.")
        if action == "verify":
            command.add_argument("--expected-sha256", help="Optional independently recorded top manifest digest.")
    args = parser.parse_args()
    if args.action == "build":
        result = build_manifest(args.prepared_root, args.frozen_root)
    else:
        result = verify_manifest(args.prepared_root, args.frozen_root, args.expected_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
