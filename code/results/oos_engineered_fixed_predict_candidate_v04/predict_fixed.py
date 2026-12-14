"""Audit the E1–E3 forecast inputs or use the sealed models with a prediction-only approval."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.models import PREDICTION_COLUMNS, _predict
from portfolio_fe.pipeline import output_directory
from pre_oos_audit.fixed_batch import _forecast_panel, _load_checkpoint
from results.oos_engineered_fixed_fit_candidate_v04.fit_fixed import (
    CORE_SCOPE, HASH, KEY, MODEL_IDS, RECORD_FIELDS, RELEASE_DIR,
    canonical_json, check, digest_file, read_record, sample_hash, scoped_path, source_path,
    verify_checkpoint as verify_fit_checkpoint, write_record,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path("results/oos_engineered_fixed_predict_candidate_v04")
SPEC = CANDIDATE_DIR / "predict_spec.json"
ENTRY = CANDIDATE_DIR / "predict_fixed.py"
FIT_IDENTIFIERS = ("fit_run", "fit_manifest_sha256")
INPUT_FIELDS = ("features_csv", "schedule_csv", "core_predictions_csv", "core_predictions_manifest", "prepared_manifest")
CALENDAR_COLUMNS = ["signal_date", "entry_date", "exit_date"]
RAW_PAIRS = {"E1": "M1", "E2": "M2", "E3": "M5"}
MODEL_CLASSES = {"E1": "Ridge", "E2": "LGBMRegressor", "E3": "RandomForestRegressor"}


def specification(root):
    spec, spec_sha = read_record(source_path(root, SPEC.as_posix()))
    check(type(spec.get("schema_version")) is int and spec["schema_version"] == 1 and spec["scope"] == CORE_SCOPE,
          "Invalid Engineered forecast specification")
    features = spec["feature_columns"]
    check(isinstance(features, list) and len(features) == len(set(features)) == 8
          and all(isinstance(name, str) and name.startswith("eng_") and not name.startswith("eng_raw_") for name in features),
          "Eight distinct standardized Engineered features are required")
    fit, fit_sha = (spec[name] for name in FIT_IDENTIFIERS)
    check(HASH.fullmatch(fit_sha) and HASH.fullmatch(spec["forecast_key_sha256"]), "Expected sealed fit and signal key digests")
    fit_dir = scoped_path(root, Path(fit), RELEASE_DIR, "Fit")
    output = scoped_path(root, Path(spec["output_dir"]), RELEASE_DIR, "Prediction output")
    check(fit_dir != output and fit_dir.relative_to(root).as_posix() == fit
          and output.relative_to(root).as_posix() == spec["output_dir"], "Fit and prediction output must use distinct canonical paths")
    check(set(spec["expected_input_sha256"]) == {spec[field] for field in INPUT_FIELDS}
          and len(spec["expected_input_sha256"]) == len(INPUT_FIELDS), "Invalid forecast input digest inventory")
    return spec, spec_sha


def _verified_payload(root, relative, expected):
    payload = source_path(root, relative).read_bytes()
    check(HASH.fullmatch(expected) is not None and sha256(payload).hexdigest() == expected,
          f"Changed sealed input: {relative}")
    return payload


def _parse_dates(frame, names):
    for name in names:
        frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d", errors="raise")
    check(not frame[names].isna().any().any(), "The signal and holding calendar cannot contain missing dates")


def _eligible_inputs(feature_bytes, schedule_bytes, spec):
    features = spec["feature_columns"]
    raw_names = ["eng_raw_" + name.removeprefix("eng_") for name in features]
    header = [*KEY, "engineered_eligible", "exclusion_reason", *raw_names, *features]
    observed = pd.read_csv(BytesIO(feature_bytes), nrows=0).columns.tolist()
    check(observed == header, "The engineered feature schema or frozen column order differs")
    projection = [*KEY, "engineered_eligible", *features]
    rows = pd.read_csv(BytesIO(feature_bytes), usecols=projection, float_precision="round_trip",
                       dtype={"signal_date": "string", "permno": "int64", "engineered_eligible": "string"})
    _parse_dates(rows, ["signal_date"])
    check(rows["engineered_eligible"].isin(["True", "False"]).all() and rows.permno.gt(0).all(),
          "Invalid engineered eligibility or PERMNO")
    rows = rows.assign(eligible=rows.pop("engineered_eligible").eq("True").astype(bool))
    schedule = pd.read_csv(BytesIO(schedule_bytes), dtype="string")
    check(schedule.columns.tolist() == CALENDAR_COLUMNS, "The schedule must contain only the frozen holding dates")
    _parse_dates(schedule, CALENDAR_COLUMNS)
    periods = pd.PeriodIndex(schedule.signal_date, freq="M")
    expected_months = pd.period_range(spec["first_signal_month"], spec["last_signal_month"], freq="M")
    check(len(schedule) == spec["expected_months"] and periods.equals(expected_months)
          and schedule.signal_date.is_unique and schedule.signal_date.ge(pd.Timestamp(spec["fit_date"])).all()
          and schedule.signal_date.lt(schedule.entry_date).all() and schedule.entry_date.lt(schedule.exit_date).all()
          and schedule.exit_date.iloc[:-1].reset_index(drop=True).equals(schedule.entry_date.iloc[1:].reset_index(drop=True))
          and set(rows.signal_date) == set(schedule.signal_date), "The dates or contiguous holding intervals differ from the frozen schedule")
    dated = rows.merge(schedule, on="signal_date", validate="many_to_one")
    config = StudyConfig(test_start=spec["first_signal_month"], test_end=spec["last_signal_month"])
    eligible = _forecast_panel(dated, config, schedule, features)
    check(len(eligible) == spec["expected_rows"] and sample_hash(eligible, KEY) == spec["forecast_key_sha256"],
          "The engineered eligible-row count or forecast key fingerprint differs")
    return eligible, schedule, len(rows)


def _raw_key_audit(payload, eligible):
    """Compare only the three forecast keys; never project the Raw scores."""
    raw = pd.read_csv(BytesIO(payload), usecols=["model_id", *KEY],
                      dtype={"model_id": "string", "signal_date": "string", "permno": "int64"})
    overlaps = {}
    for raw_id in RAW_PAIRS.values():
        candidate = raw.loc[raw.model_id.eq(raw_id), KEY].sort_values(KEY, ignore_index=True)
        _parse_dates(candidate, ["signal_date"])
        check(candidate.equals(eligible[KEY]), f"Raw prediction keys differ from engineered eligibility: {raw_id}")
        overlaps[raw_id] = {"rows": len(candidate), "key_sha256": sample_hash(candidate, KEY)}
    return overlaps


def _audit(root, spec, spec_sha):
    fit_dir = root / spec["fit_run"]
    fit = read_record(source_path(fit_dir, "manifest.json"), spec["fit_manifest_sha256"])[0]
    verify_fit_checkpoint(fit_dir, fit["identity"], spec["fit_manifest_sha256"])
    fitted = fit["identity"]["binding"]
    check(fit["identity"]["output_dir"] == spec["fit_run"] and fitted["features"] == spec["feature_columns"]
          and fitted["fit_date"] == spec["fit_date"], "The accepted fit scope, feature order or cutoff differs")
    check({name: version(name) for name in fitted["packages"]} == fitted["packages"],
          "The estimator runtime differs from the sealed fit")
    model_sha = {}
    for model in MODEL_IDS:
        item, item_sha = read_record(source_path(fit_dir / model, "manifest.json"), fit["models"][model])
        model_sha[model] = {"manifest_sha256": item_sha, "model_sha256": item["artifact_sha256"]}
    sources = dict(spec["source_sha256"])
    for relative, pin in sources.items():
        check(digest_file(source_path(root, relative)) == pin, f"Changed forecast helper source: {relative}")
    sources.update({ENTRY.as_posix(): digest_file(source_path(root, ENTRY.as_posix())), SPEC.as_posix(): spec_sha})

    inputs = spec["expected_input_sha256"]

    def payload(field):
        path = spec[field]
        return _verified_payload(root, path, inputs[path])

    prepared = read_record(source_path(root, spec["prepared_manifest"]), inputs[spec["prepared_manifest"]])[0]
    check(prepared["engineered_model_input_order"] == spec["feature_columns"]
          and prepared["oos_feature_eligible_rows"] == spec["expected_rows"]
          and prepared["oos_feature_eligible_key_sha256"] == spec["forecast_key_sha256"], "The engineered preparation seal differs")
    for field in ("features_csv", "schedule_csv"):
        path = spec[field]
        check(prepared["artifact_sha256"][f"features/{Path(path).name}"] == inputs[path], "The prepared forecast input digest differs")
    raw_manifest = read_record(source_path(root, spec["core_predictions_manifest"]), inputs[spec["core_predictions_manifest"]])[0]
    raw_sha = inputs[spec["core_predictions_csv"]]
    check(raw_manifest["stage"] == "predict_fixed" and raw_manifest["model_scope"] == "core_only"
          and raw_manifest["predictions_sha256"] == raw_sha, "The core fixed predictions seal differs")
    eligible, dates, original_rows = _eligible_inputs(payload("features_csv"), payload("schedule_csv"), spec)
    overlaps = _raw_key_audit(payload("core_predictions_csv"), eligible)
    binding = {
        "spec_sha256": spec_sha, "source_sha256": sources, "input_sha256": inputs,
        "fit_manifest_sha256": spec["fit_manifest_sha256"], "model_artifact_sha256": model_sha,
        "packages": fitted["packages"], "feature_columns": spec["feature_columns"], "fit_date": spec["fit_date"],
        "output_dir": spec["output_dir"], "engineered_input_rows": original_rows, "eligible_rows": len(eligible),
        "signal_months": len(dates), "first_signal_date": str(dates.signal_date.iloc[0].date()),
        "last_signal_date": str(dates.signal_date.iloc[-1].date()), "forecast_key_sha256": spec["forecast_key_sha256"],
        "raw_pairs": RAW_PAIRS, "raw_key_matches": overlaps,
    }
    return binding, eligible


def audit_inputs(root):
    """Check current inputs, calendars and model seals without deserializing or predicting."""
    root = root.resolve()
    return _audit(root, *specification(root))[0]


def expected_record(stage, role, status, binding):
    return {"schema_version": 1, "stage": stage, "role": role, "status": status,
            "actions": ["predict_fixed"], "scope": CORE_SCOPE, "models": list(MODEL_IDS), "binding": binding}


def _approval(root, approval, approval_sha256, review, output):
    approval = scoped_path(root, approval, CANDIDATE_DIR / "approvals", "01 approval")
    review = scoped_path(root, review, CANDIDATE_DIR / "reviews", "06 review")
    check(isinstance(approval_sha256, str) and HASH.fullmatch(approval_sha256), "An independent approval SHA-256 is required")
    approved, approval_sha = read_record(approval, approval_sha256)
    check(set(approved) == RECORD_FIELDS | {"approval_id", "output_dir", "review_sha256"}, "Unexpected prediction approval fields")
    static = expected_record("authorize_engineered_fixed_predict", "01", "active", approved["binding"])
    check(canonical_json({key: approved[key] for key in static}) == canonical_json(static)
          and approved["output_dir"] == output and isinstance(approved["approval_id"], str) and approved["approval_id"].strip(),
          "Approval does not cover this prediction-only action, scope, model set or output")
    check(isinstance(approved["review_sha256"], str) and HASH.fullmatch(approved["review_sha256"]), "A bound 06 review SHA-256 is required")
    reviewed, review_sha = read_record(review, approved["review_sha256"])
    review_static = expected_record("review_engineered_fixed_predict", "06", "passed", reviewed.get("binding"))
    check(canonical_json(reviewed) == canonical_json(review_static), "06 review does not cover these fixed predictions")
    return approved, approval_sha, reviewed, review_sha


def _predict_all(root, spec, binding, eligible):
    results = []
    for model in MODEL_IDS:
        relative = f"{spec['fit_run']}/{model}/model.joblib"
        content = _verified_payload(root, relative, binding["model_artifact_sha256"][model]["model_sha256"])
        bundle = joblib.load(BytesIO(content))
        check(type(bundle) is dict and set(bundle) == {"transform", "estimator"}, f"Unexpected estimator bundle for {model}")
        transform, estimator = bundle["transform"], bundle["estimator"]
        check(list(transform.names) == spec["feature_columns"] and transform.pca is None
              and type(estimator).__name__ == MODEL_CLASSES[model] and estimator.n_features_in_ == 8
              and list(estimator.feature_names_in_) == spec["feature_columns"], f"The fitted estimator or model feature order differs: {model}")
        matrix = transform.transform(eligible)
        frame = _predict(estimator, matrix, eligible, model, pd.Timestamp(spec["fit_date"]), "test", "fixed")
        check(frame.columns.tolist() == PREDICTION_COLUMNS and frame[KEY].equals(eligible[KEY])
              and np.isfinite(frame.prediction.to_numpy()).all(), f"Prediction values or keys differ: {model}")
        results.append(frame)
    return pd.concat(results, ignore_index=True)


def _write_predictions(frame, path):
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n")


def _verify_written_predictions(frame, path):
    date_columns = ["signal_date", "fit_date"]
    reread = pd.read_csv(path, parse_dates=date_columns, dtype={"prediction": "float64"}, float_precision="round_trip")
    expected = frame.astype({name: "datetime64[ns]" for name in date_columns})
    try:
        pd.testing.assert_frame_equal(reread, expected, check_exact=True)
    except AssertionError as error:
        raise ValueError("The written prediction table does not match the validated forecast rows") from error


def verify_checkpoint(directory, identity, checkpoint_sha256=None):
    path = source_path(directory, "manifest.json")
    verified, _ = read_record(path, checkpoint_sha256)
    binding = identity["binding"]
    expected = {"stage": "complete_predict_fixed", "identity": identity,
                "fit_manifest_sha256": binding["fit_manifest_sha256"],
                "prediction_rows_by_model": {model: binding["eligible_rows"] for model in MODEL_IDS},
                "forecast_key_sha256": binding["forecast_key_sha256"], "signal_months": binding["signal_months"]}
    source_path(directory, "predictions.csv")
    checked = _load_checkpoint(directory, expected, {"predictions.csv"}, exact_artifacts=True)
    check(canonical_json(checked) == canonical_json(verified)
          and set(verified) == set(expected) | {"predictions_sha256", "artifact_sha256"}
          and verified["predictions_sha256"] == verified["artifact_sha256"]["predictions.csv"],
          "The prediction checkpoint manifest or artifact digest differs")
    return verified


def execute(root, *, output, approval, approval_sha256, review, resume=False, checkpoint_sha256=None):
    root = root.resolve()
    run = scoped_path(root, output, RELEASE_DIR, "Prediction output")
    relative = run.relative_to(root).as_posix()
    spec, spec_sha = specification(root)
    check(relative == spec["output_dir"], "Output differs from the sealed prediction destination")
    approved, approval_sha, reviewed, review_sha = _approval(root, root / approval, approval_sha256, root / review, relative)
    binding, eligible = _audit(root, spec, spec_sha)
    check(canonical_json(approved["binding"]) == canonical_json(reviewed["binding"]) == canonical_json(binding),
          "01 authorization or 06 receipt input, source or model binding differs")
    identity = {"output_dir": relative, "approval_id": approved["approval_id"], "approval_sha256": approval_sha,
                "review_sha256": review_sha, "binding": binding}
    if resume:
        check(isinstance(checkpoint_sha256, str) and HASH.fullmatch(checkpoint_sha256), "Resume requires the externally recorded prediction manifest SHA-256")
        return verify_checkpoint(run, identity, checkpoint_sha256)
    check(checkpoint_sha256 is None, "An external checkpoint SHA-256 is only accepted with --resume")

    with output_directory(run) as staging:
        forecasts = _predict_all(root, spec, binding, eligible)
        path = staging / "predictions.csv"
        _write_predictions(forecasts, path)
        _verify_written_predictions(forecasts, path)
        forecast_sha = digest_file(path)
        manifest = {"stage": "complete_predict_fixed", "identity": identity, "fit_manifest_sha256": binding["fit_manifest_sha256"],
                    "prediction_rows_by_model": {model: len(eligible) for model in MODEL_IDS},
                    "forecast_key_sha256": binding["forecast_key_sha256"], "signal_months": binding["signal_months"],
                    "predictions_sha256": forecast_sha, "artifact_sha256": {"predictions.csv": forecast_sha}}
        write_record(staging / "manifest.json", manifest)
        verify_checkpoint(staging, identity)
        check(scoped_path(root, output, RELEASE_DIR, "Prediction output") == run, "Output changed before publication")
    return verify_checkpoint(run, identity)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit-inputs", help="Read-only model, feature, schedule and forecast-key audit")
    predict = commands.add_parser("predict-fixed", help="Run the fixed estimators with a separate 01 approval and 06 review")
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--approval", type=Path, required=True)
    predict.add_argument("--approval-sha256", required=True)
    predict.add_argument("--review", type=Path, required=True)
    predict.add_argument("--resume", action="store_true")
    predict.add_argument("--checkpoint-sha256")
    options = parser.parse_args()
    try:
        if options.action == "audit-inputs":
            print(json.dumps(audit_inputs(ROOT), indent=2))
            return
        result = execute(ROOT, output=options.output, approval=options.approval, approval_sha256=options.approval_sha256,
                         review=options.review, resume=options.resume, checkpoint_sha256=options.checkpoint_sha256)
        output = result["identity"]["output_dir"]
        print(json.dumps({"stage": result["stage"], "output": output, "prediction_rows_by_model": result["prediction_rows_by_model"],
                          "predictions_sha256": result["predictions_sha256"], "manifest_sha256": digest_file(ROOT / output / "manifest.json")}))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.exit(2, f"E prediction entry rejected: {error}\n")


if __name__ == "__main__":
    main()
