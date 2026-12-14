"""Integrity checks for resumable formal portfolio replay outputs."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import file_sha256
from .pipeline import output_directory, read_json, write_json


LEDGER_FILES = frozenset({
    "daily.csv", "monthly.csv", "trades_and_events.csv", "holdings.csv", "targets.csv", "settlement.csv",
})
_KEYS = ["signal_date", "permno"]
_CALENDAR = ["signal_date", "entry_date", "exit_date"]
_PATH_SCHEMA = "formal-replay-path-v2"
_SUMMARY_SCHEMA = "formal-replay-summary-v2"
_COMPLETE_SCHEMA = "formal-replay-complete-v2"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_AUDIT_COUNTS = ("verified_day_marks", "verified_months", "estimated_events")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _fingerprint(value):
    return _sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")


def _calendar(schedule):
    return schedule.loc[:, _CALENDAR].apply(pd.to_datetime, errors="raise")


def _keys(frame):
    keys = frame.loc[:, _KEYS].copy()
    keys["signal_date"] = pd.to_datetime(keys["signal_date"], errors="raise")
    keys["permno"] = pd.to_numeric(keys["permno"], errors="raise")
    _require(not keys.isna().any().any() and not keys.duplicated().any(), "Invalid replay security-month keys")
    _require(keys.permno.mod(1).eq(0).all() and keys.permno.gt(0).all(), "Invalid replay PERMNO")
    keys["permno"] = keys["permno"].astype("int64")
    return keys


def _valid_digest(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _versions(value):
    if isinstance(value, dict):
        return bool(value) and all(isinstance(key, str) and key and _versions(item) for key, item in value.items())
    return _valid_digest(value)


def bind_path(*, model_id, training_scheme, weighting_scheme, pool, pool_keys, schedule, targets,
              predictions_sha256, market_sha256, settlement_sha256, policy_sha256, fee_bps, scenario,
              fallback, request):
    """Bind a path to independently prepared and verified inputs before reading a checkpoint."""
    _require(all(isinstance(label, str) and label for label in
                 (model_id, training_scheme, weighting_scheme, pool, scenario)), "Missing replay identity label")
    _require(_valid_digest(predictions_sha256) and _valid_digest(policy_sha256), "Missing replay input digest")
    _require(_versions(market_sha256) and _versions(settlement_sha256), "Missing market or settlement version")
    _require(isinstance(request, dict) and bool(request), "Missing replay request")
    _require(np.isfinite(fee_bps) and 0 <= fee_bps < 10_000, "Invalid replay path fee")
    _require(np.isfinite(fallback) and -1 <= fallback <= 0, "Invalid replay fallback return")

    pool_keys = _keys(pool_keys)
    target_keys = _keys(targets)
    _require(target_keys.merge(pool_keys, on=_KEYS, how="left", indicator=True)._merge.eq("both").all(),
             "Replay target outside its eligible pool")
    _require(not target_keys.empty and not pool_keys.empty, "Empty replay target or pool")
    target_weights = pd.to_numeric(targets["target_weight"], errors="raise")
    _require(np.isfinite(target_weights).all() and target_weights.gt(0).all(), "Invalid replay target weight")
    target_keys["target_weight"] = target_weights.to_numpy(dtype="float64")
    calendar = _calendar(schedule)
    _require(not calendar.empty and not calendar.isna().any().any()
             and calendar.signal_date.is_unique and calendar.signal_date.is_monotonic_increasing
             and calendar.signal_date.lt(calendar.entry_date).all() and calendar.entry_date.lt(calendar.exit_date).all()
             and target_keys.signal_date.isin(calendar.signal_date).all()
             and pool_keys.signal_date.isin(calendar.signal_date).all(), "Invalid replay execution calendar")

    target_keys = target_keys.sort_values(_KEYS)
    return {
        "request_sha256": _fingerprint(request),
        "model_id": model_id, "training_scheme": training_scheme, "weighting_scheme": weighting_scheme,
        "pool": pool, "pool_keys_sha256": _sha256(_csv_bytes(pool_keys.sort_values(_KEYS))),
        "calendar_sha256": _sha256(_csv_bytes(calendar)), "predictions_sha256": predictions_sha256,
        "target_contents_sha256": _sha256(_csv_bytes(targets)),
        "target_selection_sha256": _sha256(_csv_bytes(target_keys.loc[:, _KEYS])),
        "target_weights_sha256": _sha256(_csv_bytes(target_keys)),
        "market_sha256": market_sha256, "settlement_sha256": settlement_sha256,
        "policy_sha256": policy_sha256, "fee_bps": float(fee_bps), "scenario": scenario,
        "fallback_delret": float(fallback),
    }


def validate_bound_replay_arguments(binding, targets, schedule, fee, scenario, fallback):
    """Reject a caller's stale binding before returning or running a replay path."""
    actual = {
        "target_contents_sha256": _sha256(_csv_bytes(targets)),
        "calendar_sha256": _sha256(_csv_bytes(_calendar(schedule))),
        "fee_bps": fee, "scenario": scenario, "fallback_delret": fallback,
    }
    _require(all(binding.get(name) == value for name, value in actual.items()),
             "Replay operation arguments differ from the bound checkpoint inputs")


def _artifact_hashes(folder, required):
    folder = Path(folder)
    required = frozenset(required)
    _require(bool(required), "Missing required replay artifact list")
    hashes = {}
    for name in sorted(required):
        file = folder / name
        _require(Path(name).name == name and file.is_file() and not file.is_symlink(),
                 f"Missing or invalid replay artifact: {file}")
        _require(file.stat().st_size > 0, f"Empty replay artifact: {file}")
        hashes[name] = file_sha256(file)
    return hashes


def _manifest(folder):
    file = Path(folder) / "manifest.json"
    _require(file.is_file() and not file.is_symlink(), f"Missing replay manifest: {file}")
    value = read_json(file)
    _require(isinstance(value, dict), f"Invalid replay manifest: {file}")
    return value


def _audit_complete(audit):
    return (isinstance(audit, dict)
            and all(type(audit.get(name)) is int and audit[name] >= 0 for name in _AUDIT_COUNTS)
            and "first_unverified_date" in audit
            and (audit["first_unverified_date"] is None or isinstance(audit["first_unverified_date"], str)))


def _verify_path_manifest(folder, binding):
    manifest = _manifest(folder)
    _require(manifest.get("schema") == _PATH_SCHEMA and manifest.get("binding") == binding,
             f"Replay checkpoint input or version mismatch: {folder}")
    _require(_audit_complete(manifest.get("audit")), f"Missing or incomplete replay path audit: {folder}")
    hashes = _artifact_hashes(folder, LEDGER_FILES)
    _require(manifest.get("artifact_sha256") == hashes, f"Replay checkpoint artifact mismatch: {folder}")
    _require(hashes["targets.csv"] == binding["target_contents_sha256"],
             f"Replay checkpoint targets differ from its requested targets: {folder}")
    return manifest


def load_path_checkpoint(folder, binding):
    """Return an intact path only when verified against caller-supplied current inputs."""
    return _verify_path_manifest(folder, binding)


def publish_path_checkpoint(folder, binding, audit, frames):
    """Publish the full path atomically, discarding any failed staging directory."""
    _require(set(frames) == LEDGER_FILES, "Incomplete replay ledger set")
    _require(_audit_complete(audit), "Missing or incomplete replay path audit")
    _require(all(len(frame.columns) for frame in frames.values()) and not frames["daily.csv"].empty
             and not frames["monthly.csv"].empty, "Missing required replay ledger data or columns")
    with output_directory(Path(folder)) as stage:
        for name in sorted(LEDGER_FILES):
            (stage / name).write_bytes(_csv_bytes(frames[name]))
        hashes = _artifact_hashes(stage, LEDGER_FILES)
        _require(hashes["targets.csv"] == binding["target_contents_sha256"],
                 "Replay path output targets differ from requested targets")
        manifest = {"schema": _PATH_SCHEMA, "binding": binding, "audit": audit, "artifact_sha256": hashes}
        write_json(stage / "manifest.json", manifest)
    return manifest


def _path_name(root, path):
    relative = Path(path).resolve().relative_to(Path(root).resolve())
    _require(len(relative.parts) > 1 and relative.parts[0] == "runs", f"Unexpected replay path: {path}")
    return relative.as_posix()


def verified_receipts(root, expected):
    """Check the independently reconstructed expected path map and return its receipts."""
    return {name: receipt for name, (receipt, _manifest) in _verified_paths(root, expected).items()}


def _verified_paths(root, expected):
    _require(bool(expected), "Missing expected replay paths")
    paths = {}
    for path, binding in expected.items():
        name = _path_name(root, path)
        _require(name not in paths and not Path(path).is_symlink(), f"Duplicate or linked replay path: {path}")
        manifest = load_path_checkpoint(path, binding)
        paths[name] = (file_sha256(Path(path) / "manifest.json"), manifest)
    return paths


def seal_summary(directory, request, path_receipts, required, extra=None):
    """Write the summary manifest inside its caller's atomic staging directory."""
    _require(bool(path_receipts), "Cannot seal replay summary without verified paths")
    manifest = {
        "schema": _SUMMARY_SCHEMA, "request_sha256": _fingerprint(request),
        "path_manifest_sha256": path_receipts, "artifact_sha256": _artifact_hashes(directory, required),
        "coverage": extra or {},
    }
    write_json(Path(directory) / "manifest.json", manifest)
    return manifest


def verify_summary(root, request, path_receipts, required):
    directory = Path(root) / "summary"
    manifest = _manifest(directory)
    _require(manifest.get("schema") == _SUMMARY_SCHEMA and manifest.get("request_sha256") == _fingerprint(request)
             and manifest.get("path_manifest_sha256") == path_receipts and bool(path_receipts),
             f"Replay summary request or path receipts mismatch: {directory}")
    _require(manifest.get("artifact_sha256") == _artifact_hashes(directory, required),
             f"Replay summary artifact mismatch: {directory}")
    return manifest


def _completion_manifest(root, request, expected, summary_files):
    root = Path(root)
    _require((root / "job.json").is_file() and read_json(root / "job.json") == request,
             "Replay completion request does not match its frozen job")
    planned = request.get("planned_base_paths")
    _require(isinstance(planned, list) and bool(planned) and all(isinstance(name, str) for name in planned)
             and len(set(planned)) == len(planned), "Missing or duplicate frozen replay path plan")
    actual = {_path_name(root, path) for path in expected}
    _require(set(planned) <= actual, "Replay batch lacks one or more planned base paths")
    request_digest = _fingerprint(request)
    _require(all(binding.get("request_sha256") == request_digest for binding in expected.values()),
             "Replay path bindings do not match the completion request")
    committed = {
        _path_name(root, manifest.parent) for manifest in (root / "runs").rglob("manifest.json")
        if not any(part.startswith(".") for part in manifest.relative_to(root).parts)
    }
    _require(committed == actual, "Replay path inventory does not match the active batch plan")
    paths = _verified_paths(root, expected)
    receipts = {name: receipt for name, (receipt, _manifest) in paths.items()}
    summary = verify_summary(root, request, receipts, summary_files)
    hashes = {"job.json": file_sha256(root / "job.json"),
              "summary/manifest.json": file_sha256(root / "summary" / "manifest.json")}
    hashes.update({f"summary/{name}": digest for name, digest in summary["artifact_sha256"].items()})
    for name, (digest, path_manifest) in paths.items():
        hashes[f"{name}/manifest.json"] = digest
        hashes.update({f"{name}/{filename}": digest for filename, digest in
                       path_manifest["artifact_sha256"].items()})
    return {
        "schema": _COMPLETE_SCHEMA, "request": request, "base_path_count": len(planned),
        "path_count": len(receipts), "path_manifest_sha256": receipts, "artifact_sha256": hashes,
    }


def seal_completion(root, request, expected, summary_files):
    """Commit completion only after verifying the frozen plan and all committed artifacts."""
    manifest = _completion_manifest(root, request, expected, summary_files)
    with output_directory(Path(root) / "complete") as stage:
        write_json(stage / "manifest.json", manifest)
    return manifest


def verify_completion(root, request, expected, summary_files):
    """Recompute completion against the current expected paths and all independent receipts."""
    manifest = _manifest(Path(root) / "complete")
    _require(manifest == _completion_manifest(root, request, expected, summary_files),
             "Replay completion manifest does not match verified replay outputs")
    return manifest
