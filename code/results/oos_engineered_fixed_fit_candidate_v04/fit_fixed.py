"""Independent E1–E3 candidate. Audit the inputs or perform an explicitly approved fit."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.models import FeatureTransform, MODEL_GRIDS, _validate_ranked, _validated_panel, make_estimator


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path("results/oos_engineered_fixed_fit_candidate_v04")
RELEASE_DIR = Path("results/formal_oos_engineered_v04")
CORE_SCOPE = "engineered_8_full_pool"
MODEL_KINDS = {"E1": "ridge", "E2": "lightgbm", "E3": "random_forest"}
MODEL_IDS = tuple(MODEL_KINDS)
KEY = ["signal_date", "permno"]
META = [*KEY, "entry_date", "exit_date", "eligible"]
LABELS = ["forward_return", "target_rank", "label_known_date", "rank_known_date"]
DATES = ["signal_date", "entry_date", "exit_date", "label_known_date", "rank_known_date"]
HASH = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"e_[a-z0-9][a-z0-9_-]{0,62}")
RECORD_FIELDS = {"schema_version", "stage", "role", "status", "actions", "scope", "models", "binding"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_record(path, expected=None):
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if expected is not None:
        check(isinstance(expected, str) and HASH.fullmatch(expected) and expected == digest,
              f"JSON hash does not match: {path.name}")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            check(key not in result, f"Duplicate JSON field in {path.name}: {key}")
            result[key] = value
        return result
    value = json.loads(content, object_pairs_hook=unique_object)
    check(type(value) is dict, f"Expected a JSON record: {path.name}")
    return value, digest


def write_record(path, value):
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def scoped_path(root, path, namespace, name):
    normalized = root.joinpath(path).resolve()
    scope = (root / namespace).resolve()
    check(scope == root / namespace and normalized.parent == scope,
          f"{name} must be a direct child of {namespace.as_posix()}")
    return normalized


def source_path(root, relative):
    original = root / relative
    check(not Path(relative).is_absolute() and original.resolve() == original and original.is_file(),
          f"Invalid source or redirected file: {relative}")
    return original


def specification(root):
    spec, digest = read_record(source_path(root, (CANDIDATE_DIR / "fit_spec.json").as_posix()))
    check(spec["schema_version"] == 1 and spec["scope"] == CORE_SCOPE
          and spec["model_kinds"] == MODEL_KINDS, "Invalid E fit specification")
    names = spec["features"]
    check(len(names) == 8 and len(set(names)) == len(names) and not set(names).intersection(META + LABELS),
          "Exactly eight distinct Engineered feature names are required")
    return spec, digest


def binding(root, spec, spec_digest):
    """Seal current executable inputs and development selection, without parsing any outcomes."""
    input_hashes = spec["expected_input_sha256"]
    source_hashes = dict(spec["estimator_source_sha256"])
    for relative, expected in {**input_hashes, **source_hashes}.items():
        check(digest_file(source_path(root, relative)) == expected, f"Changed sealed source or input: {relative}")
    source_hashes[(CANDIDATE_DIR / "fit_fixed.py").as_posix()] = digest_file(
        source_path(root, (CANDIDATE_DIR / "fit_fixed.py").as_posix()))
    source_hashes[(CANDIDATE_DIR / "test_fit_fixed.py").as_posix()] = digest_file(
        source_path(root, (CANDIDATE_DIR / "test_fit_fixed.py").as_posix()))
    source_hashes[(CANDIDATE_DIR / "fit_spec.json").as_posix()] = spec_digest
    current_packages = {name: version(name) for name in spec["package_versions"]}
    check(current_packages == spec["package_versions"], "Estimator package versions differ from the fit specification")

    prep, _ = read_record(source_path(root, spec["input_manifest"]), input_hashes[spec["input_manifest"]])
    params, _ = read_record(source_path(root, spec["params_json"]), input_hashes[spec["params_json"]])
    tune, _ = read_record(source_path(root, spec["tune_manifest"]), input_hashes[spec["tune_manifest"]])
    check(set(params) == set(MODEL_IDS)
          and all(params[model] in MODEL_GRIDS[MODEL_KINDS[model]] for model in MODEL_IDS),
          "Invalid model or params outside the frozen grid")
    check(tune["validation_only"] is True and tune["stage"] == "tune" and tune["features"] == spec["features"]
          and tune["params"] == params and tune["seed"] == spec["configuration"]["seed"]
          and tune["artifact_sha256"]["selected_params.json"] == input_hashes[spec["params_json"]],
          "Selection differs from the frozen development archive")
    check(prep["engineered_model_input_order"] == spec["features"]
          and prep["engineered_selected_validation_params"] == params
          and prep["fixed_train_mature_rows"] == spec["training_rows"]
          and prep["fixed_train_mature_key_sha256"] == spec["training_key_sha256"]
          and prep["fixed_train_target_and_clock_sha256"] == spec["training_target_clock_sha256"]
          and prep["artifact_sha256"]["raw_crosscheck/engineered_fixed_fit_input.csv"] == input_hashes[spec["train_csv"]],
          "Training inputs differ from the accepted Engineered preparation")
    return {
        "spec_sha256": spec_digest,
        "input_sha256": input_hashes,
        "source_sha256": source_hashes,
        "packages": current_packages,
        "features": spec["features"],
        "configuration": spec["configuration"],
        "params": params,
        "fit_date": spec["fit_date"],
        "training_rows": spec["training_rows"],
        "training_key_sha256": spec["training_key_sha256"],
        "training_target_clock_sha256": spec["training_target_clock_sha256"],
    }


def sample_hash(rows, columns):
    return sha256(pd.util.hash_pandas_object(rows[columns], index=False).to_numpy(dtype="<u8").tobytes()).hexdigest()


def training_rows(root, spec):
    path = source_path(root, spec["train_csv"])
    content = path.read_bytes()
    check(sha256(content).hexdigest() == spec["expected_input_sha256"][spec["train_csv"]],
          "Training bytes differ from the accepted fit file")
    columns = tuple(spec["features"])
    rows = pd.read_csv(
        BytesIO(content), parse_dates=DATES, date_format="%Y-%m-%d",
        float_precision="round_trip", keep_default_na=False, na_values=[""],
    )
    check(rows.columns.tolist() == META + LABELS + list(columns), "Unexpected supervised columns or feature order")
    check(len(rows) == spec["training_rows"] and rows[DATES].notna().all().all()
          and all(pd.api.types.is_datetime64_any_dtype(rows[name]) for name in DATES)
          and pd.api.types.is_integer_dtype(rows.permno)
          and rows.permno.gt(0).all() and pd.api.types.is_bool_dtype(rows.eligible) and rows.eligible.all(),
          "Unexpected training-row count, date type, key type or eligibility")
    cutoff = pd.Timestamp(spec["fit_date"])
    check((rows[DATES] <= cutoff).all().all() and rows.signal_date.lt(cutoff).all()
          and rows.signal_date.lt(rows.entry_date).all() and rows.entry_date.lt(rows.exit_date).all(),
          "A training signal, holding interval or maturity date exceeds the fixed cutoff or is unordered")
    check(rows[["forward_return", "target_rank"]].notna().all().all(),
          "The fixed fit table must contain complete mature supervision")
    rows = _validated_panel(rows, columns, approved_features=columns)
    _validate_ranked(rows)
    months = pd.PeriodIndex(rows.signal_date.dt.to_period("M").unique())
    check(months.equals(pd.period_range(spec["train_start"], spec["train_end"], freq="M"))
          and rows.signal_date.nunique() == spec["training_months"] == len(months), "Training months are not the sealed window")
    check(sample_hash(rows, KEY) == spec["training_key_sha256"], "Training key fingerprint differs from the sealed cohort")
    check(sample_hash(rows, META + LABELS) == spec["training_target_clock_sha256"],
          "Training target, calendar or maturity fingerprint differs from the sealed cohort")
    return rows


def expected_record(stage, role, status, current):
    return {"schema_version": 1, "stage": stage, "role": role, "status": status,
            "actions": ["fit_fixed"], "scope": CORE_SCOPE, "models": list(MODEL_IDS), "binding": current}


def verify_checkpoint(run, identity, manifest_sha256=None):
    check(run.is_dir() and not run.is_symlink()
          and {p.name for p in run.iterdir()} == {"manifest.json", *MODEL_IDS}, "Invalid completed E checkpoint layout")
    manifest, _ = read_record(source_path(run, "manifest.json"), manifest_sha256)
    check(set(manifest) == {"stage", "identity", "models"} and manifest["stage"] == "complete_fit_fixed"
          and canonical_json(manifest["identity"]) == canonical_json(identity)
          and isinstance(manifest["models"], dict) and set(manifest["models"]) == set(MODEL_IDS)
          and all(isinstance(pin, str) and HASH.fullmatch(pin) for pin in manifest["models"].values()),
          "E checkpoint identity, authorization or models differ")
    for model in MODEL_IDS:
        directory = run / model
        check(directory.resolve() == directory and directory.is_dir()
              and {p.name for p in directory.iterdir()} == {"manifest.json", "model.joblib"},
              f"Invalid checkpoint layout for {model}")
        item, _ = read_record(source_path(directory, "manifest.json"), manifest["models"][model])
        expected = {"stage": "fit_fixed", "model": model, "model_kind": MODEL_KINDS[model],
                    "params": identity["binding"]["params"][model], "training_rows": identity["binding"]["training_rows"],
                    "training_key_sha256": identity["binding"]["training_key_sha256"],
                    "features": identity["binding"]["features"], "fit_date": identity["binding"]["fit_date"],
                    "artifact_sha256": digest_file(source_path(directory, "model.joblib"))}
        check(canonical_json(item) == canonical_json(expected), f"Checkpoint artifact, model or training metadata changed: {model}")
    return manifest


def execute(root, *, output, approval, approval_sha256, review, resume=False, checkpoint_sha256=None):
    root = root.resolve()
    run = scoped_path(root, output, RELEASE_DIR, "Output")
    check(RUN_ID.fullmatch(run.name) is not None, "Use a new E-specific run ID under the Engineered release directory")
    approval = scoped_path(root, approval, CANDIDATE_DIR / "approvals", "01 approval")
    review = scoped_path(root, review, CANDIDATE_DIR / "reviews", "06 review")
    approved, approval_digest = read_record(source_path(root, approval.relative_to(root).as_posix()), approval_sha256)
    check(set(approved) == RECORD_FIELDS | {"approval_id", "output_dir", "review_sha256"},
          "Approval record has unexpected fields")
    rel_out = run.relative_to(root).as_posix()
    static = expected_record("authorize_engineered_fixed_fit", "01", "active", approved["binding"])
    check(canonical_json({key: approved[key] for key in static}) == canonical_json(static)
          and approved["output_dir"] == rel_out
          and isinstance(approved["approval_id"], str) and bool(approved["approval_id"].strip()),
          "Approval is not active for this E fit-only scope, model set and output")
    check(isinstance(approved["review_sha256"], str) and HASH.fullmatch(approved["review_sha256"]),
          "Approval must bind the independent 06 receipt")
    review_file = source_path(root, review.relative_to(root).as_posix())
    reviewed, review_digest = read_record(review_file, approved["review_sha256"])
    review_static = expected_record("review_engineered_fixed_fit", "06", "passed", reviewed.get("binding"))
    check(canonical_json(reviewed) == canonical_json(review_static), "06 receipt does not cover this E fit-only scope")
    spec, spec_digest = specification(root)
    current = binding(root, spec, spec_digest)
    check(canonical_json(reviewed["binding"]) == canonical_json(current)
          and canonical_json(approved["binding"]) == canonical_json(current), "Approval or 06 receipt input/source binding differs")
    identity = {"output_dir": rel_out, "approval_id": approved["approval_id"], "approval_sha256": approval_digest,
                "review_sha256": review_digest, "binding": current}
    if resume:
        check(isinstance(checkpoint_sha256, str) and HASH.fullmatch(checkpoint_sha256),
              "Checked reuse requires the externally recorded checkpoint manifest SHA-256")
        return verify_checkpoint(run, identity, checkpoint_sha256)
    check(checkpoint_sha256 is None, "A checkpoint SHA-256 is only accepted with --resume")
    check(not run.exists(), "E output already exists; checked reuse requires --resume")

    rows = training_rows(root, spec)
    cfg = StudyConfig(**spec["configuration"])
    names = tuple(spec["features"])
    x = rows[list(names)]
    y = rows.target_rank.to_numpy()
    check(np.isfinite(x.to_numpy()).all(), "Training features must be finite")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e_fit_stage_", dir=run.parent) as staging:
        prepared = Path(staging) / "completed"
        prepared.mkdir()
        models = {}
        for model in MODEL_IDS:
            directory = prepared / model
            directory.mkdir()
            params = current["params"][model]
            estimator = make_estimator(MODEL_KINDS[model], params, len(rows), cfg)
            estimator.fit(x, y)
            artifact = directory / "model.joblib"
            joblib.dump({"transform": FeatureTransform(names), "estimator": estimator}, artifact, compress=3)
            item = {"stage": "fit_fixed", "model": model, "model_kind": MODEL_KINDS[model], "params": params,
                    "training_rows": len(rows), "training_key_sha256": spec["training_key_sha256"],
                    "features": list(names), "fit_date": spec["fit_date"], "artifact_sha256": digest_file(artifact)}
            write_record(directory / "manifest.json", item)
            models[model] = digest_file(directory / "manifest.json")
        write_record(prepared / "manifest.json", {"stage": "complete_fit_fixed", "identity": identity, "models": models})
        verify_checkpoint(prepared, identity)
        check(not run.exists() and scoped_path(root, output, RELEASE_DIR, "Output") == run,
              "The fit output path appeared or changed before publication")
        os.rename(prepared, run)
    return verify_checkpoint(run, identity)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit-inputs", help="Read-only training contract audit")
    fit = commands.add_parser("fit-fixed", help="Fit only with a separately issued 01 approval and 06 review")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--approval", type=Path, required=True)
    fit.add_argument("--approval-sha256", required=True)
    fit.add_argument("--review", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--checkpoint-sha256", help="Previously recorded manifest digest, required with --resume")
    options = parser.parse_args()
    try:
        if options.action == "audit-inputs":
            spec, spec_digest = specification(ROOT)
            current = binding(ROOT, spec, spec_digest)
            training_rows(ROOT, spec)
            print(json.dumps(current, indent=2))
        else:
            manifest = execute(ROOT, output=options.output, approval=options.approval,
                               approval_sha256=options.approval_sha256, review=options.review, resume=options.resume,
                               checkpoint_sha256=options.checkpoint_sha256)
            output = manifest["identity"]["output_dir"]
            print(json.dumps({"stage": manifest["stage"], "models": list(MODEL_IDS), "output": output,
                              "manifest_sha256": digest_file(ROOT / output / "manifest.json")}))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.exit(2, f"E fit entry rejected: {error}\n")


if __name__ == "__main__":
    main()
