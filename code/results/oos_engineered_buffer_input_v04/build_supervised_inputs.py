"""Rebuild mature Engineered 8 supervision in a new output directory."""

import argparse
import json
from pathlib import Path

import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256
from portfolio_fe.models import _validated_panel
from portfolio_fe.pipeline import output_directory, read_json, verify_artifacts
from portfolio_fe.trade_calendar import validate_holding_intervals
from pre_oos_audit.leakage import assert_calendar, read_panel
from results.oos_engineered_buffer_input_v04.raw_crosscheck.audit_raw_and_engineered import (
    KEY, LABELS, META, PAIRS, SCHEDULE, audit_ranks, fingerprint, join_eligible, maturity,
    read_engineered, window,
)


TRAIN = "engineered_features_final_train.csv"
FORECAST = "engineered_features_oos_70_months.csv"
FIT = "engineered_fixed_fit_input.csv"
SUPERVISED_MANIFEST = "supervised_manifest.json"


def build(frozen_root, features_dir, out):
    frozen_root, features_dir, out = (Path(path).resolve() for path in (frozen_root, features_dir, out))
    frozen_input_dir = frozen_root / "results/oos_engineered_buffer_input_v04"
    if out == frozen_input_dir or out.is_relative_to(frozen_input_dir):
        raise ValueError("Use a new supervised output directory outside the frozen Engineered archive")
    prepared = frozen_root / "results/real_data_prepared_v04_r1"
    archive = frozen_root / "results/factor_engineering_v04"
    tune = frozen_root / "results/engineered_validation_v04/tune"
    windows_path = frozen_root / "results/pre_oos_audit_v04/Leakage_Training_Windows.csv"
    frozen_path, released_path = archive / "screening/frozen_features.json", archive / "final/manifest.json"
    development_name = "features/engineered_features_train_validation.csv"
    prepared_manifest = read_json(prepared / "manifest.json")
    config = StudyConfig.from_dict(prepared_manifest["config"])
    release, frozen = read_json(released_path), read_json(frozen_path)
    names = list(frozen["model_input_order"])
    params, tune_manifest = read_json(tune / "selected_params.json"), read_json(tune / "manifest.json")
    features = read_json(features_dir / "manifest.json")
    if (len(names) != 8 or len(set(names)) != 8 or names != release["model_input_order"]
            or names != features["features_in_order"] or names != tune_manifest["features"]
            or frozen["scope"] != "initial_train_only"
            or features["official_outcomes_parsed"] is not False
            or features["candidate_final_fit_cutoff"] != config.final_fit_date
            or features["development_windows"] != [config.train_start, config.validation_end]
            or features["scope"] != "engineered_8_preparation_only"
            or file_sha256(frozen_path) != release["frozen_features_sha256"]
            or params != tune_manifest["params"] or set(params) != set(PAIRS)
            or tune_manifest["paired_raw_ids"] != PAIRS or tune_manifest["validation_only"] is not True
            or tune_manifest["prepared_manifest_sha256"] != file_sha256(prepared / "manifest.json")
            or features["source_sha256"].get((prepared / "manifest.json").relative_to(frozen_root).as_posix())
                != file_sha256(prepared / "manifest.json")):
        raise ValueError("Engineered feature order, frozen development archive, or preparation lineage disagrees")
    verify_artifacts(archive / "final", {development_name: release["artifacts_sha256"][development_name]})
    verify_artifacts(tune, {"selected_params.json": tune_manifest["artifact_sha256"]["selected_params.json"]})
    verify_artifacts(prepared, {name: prepared_manifest["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    verify_artifacts(features_dir, {name: features["artifact_sha256"][name] for name in (TRAIN, FORECAST, "engineered_oos_schedule.csv")})

    # Only the frozen development prefix is parsed with label columns. Forecast
    # membership is checked separately using signal-time metadata alone.
    raw_path = prepared / "panel_full.csv"
    train = window(read_panel(raw_path, [*META, *LABELS], last_signal_month=config.validation_end),
                   config.train_start, config.validation_end)
    oos = window(read_panel(raw_path, META), config.test_start, config.test_end)
    schedule = pd.read_csv(prepared / "schedule.csv", parse_dates=SCHEDULE)
    assert_calendar(train, config.train_start, config.validation_end)
    assert_calendar(oos, config.test_start, config.test_end)
    audit_ranks(train)
    for frame in (train, oos):
        expected = schedule.loc[schedule.signal_date.isin(frame.signal_date), SCHEDULE].reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[SCHEDULE].drop_duplicates(ignore_index=True), expected)
        validate_holding_intervals(frame, schedule)
    pd.testing.assert_frame_equal(
        pd.read_csv(features_dir / "engineered_oos_schedule.csv", parse_dates=SCHEDULE),
        oos[SCHEDULE].drop_duplicates(ignore_index=True),
    )
    train_join = join_eligible(train, read_engineered(features_dir / TRAIN, names, config.train_start, config.validation_end))
    oos_join = join_eligible(oos, read_engineered(features_dir / FORECAST, names, config.test_start, config.test_end))
    if not all(frame.eligible.eq(frame.engineered_eligible).all() for frame in (train_join, oos_join)):
        raise ValueError("Engineered and Raw eligible keys differ")

    fit = train_join.loc[maturity(train_join, pd.Timestamp(config.final_fit_date)), [*META, *LABELS, *names]].copy()
    fit = _validated_panel(fit, names, schedule=schedule)
    audit_ranks(fit)
    recorded = pd.read_csv(windows_path).set_index(["pool", "stage"]).loc["raw", "final"]
    if (len(fit), fit.signal_date.nunique(), fingerprint(fit)) != (
            recorded.mature_rows, recorded.mature_months, recorded.key_sha256):
        raise ValueError("Canonical Raw final-training row count, months or key hash differs")
    oos_eligible = oos_join.loc[oos_join.engineered_eligible, KEY]
    source_paths = [prepared / name for name in ("manifest.json", "panel_full.csv", "schedule.csv")]
    source_paths += [frozen_path, released_path, archive / "final" / development_name, windows_path,
                     tune / "selected_params.json", tune / "manifest.json"]
    with output_directory(out) as stage:
        fit_path = stage / FIT
        fit.to_csv(fit_path, index=False, date_format="%Y-%m-%d")
        loaded = pd.read_csv(fit_path, parse_dates=[*SCHEDULE, "label_known_date", "rank_known_date"],
                             float_precision="round_trip")
        pd.testing.assert_frame_equal(loaded, fit, check_exact=True)
        manifest = {
            "stage": "engineered_supervision_rebuild",
            "fit_cutoff": config.final_fit_date,
            "official_outcomes_parsed": False,
            "official_signal_months": int(oos.signal_date.nunique()),
            "engineered_model_input_order": names,
            "engineered_selected_validation_params": params,
            "paired_raw_ids": PAIRS,
            "fixed_train_mature_rows": len(fit),
            "fixed_train_mature_months": int(fit.signal_date.nunique()),
            "fixed_train_mature_key_sha256": fingerprint(fit),
            "fixed_train_target_and_clock_sha256": fingerprint(fit, [*META, *LABELS]),
            "oos_feature_eligible_rows": len(oos_eligible),
            "oos_feature_eligible_key_sha256": fingerprint(oos_eligible),
            "frozen_source_sha256": {path.relative_to(frozen_root).as_posix(): file_sha256(path) for path in source_paths},
            "feature_artifact_sha256": {name: file_sha256(features_dir / name) for name in
                                        ("manifest.json", TRAIN, FORECAST, "engineered_oos_schedule.csv")},
            "artifact_sha256": {FIT: file_sha256(fit_path)},
        }
        (stage / SUPERVISED_MANIFEST).write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", type=Path, default=Path.cwd(), help="Root containing the read-only frozen inputs.")
    parser.add_argument("--features-dir", type=Path, required=True, help="Directory containing the features and its manifest.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh supervised-output directory.")
    args = parser.parse_args()
    print(json.dumps(build(args.frozen_root, args.features_dir, args.out), indent=2))


if __name__ == "__main__":
    main()
