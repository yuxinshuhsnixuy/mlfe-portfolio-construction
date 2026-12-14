"""Run the locked exploratory engineered feature study on validation signals only."""

import argparse
from hashlib import sha256
from io import StringIO
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, StudyConfig
from .data import file_sha256
from .factor_engineering_study import load_r1_window
from .features import FEATURES, standardize_cross_section
from .models import MODEL_GRIDS, _sample_fingerprint, _validate_ranked, make_estimator, tune_experiment
from .pipeline import (
    PREDICTION_KEY, _write_diagnostics, output_directory, read_frame, read_json, runtime_info,
    verify_artifacts, write_json,
)
from .replay import replay


LOG = logging.getLogger(__name__)
KEY = ["signal_date", "permno"]
PAIRS = {"E1": "M1", "E2": "M2", "E3": "M5"}
ENG_FEATURES = (
    "eng_mom_6_1", "eng_rev_21d", "eng_idio_vol_252d", "eng_vol_stress_21_252",
    "eng_share_turnover_21d", "eng_log_market_cap", "eng_beta_252d", "eng_sector_mom_6_1_resid",
)
FEATURE_FILE = "features/engineered_features_train_validation.csv"
TIMINGS = ("entry_date", "exit_date", "label_known_date", "rank_known_date")
INHERITED = (*TIMINGS, "target_rank", "forward_return")
FIT_FIELDS = {
    "train_mature": "sample_sha256",
    "validation_eligible": "validation_prediction_sample_sha256",
    "validation_mature": "validation_sample_sha256",
}
EXPECTED_COUNTS = {"train": (59545, 59081, 59049, 119), "validation": (23731, 23566, 23556, 47)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _matrix_hash(frame, columns):
    values = np.ascontiguousarray(frame.loc[:, list(columns)].to_numpy(dtype="<f8"))
    return sha256(values.tobytes()).hexdigest()


def _field_hash(frame, columns):
    hashes = pd.util.hash_pandas_object(frame.loc[:, list(columns)], index=False)
    return sha256(hashes.to_numpy(dtype="<u8").tobytes()).hexdigest()


def _merge_locked_features(source, features):
    _require(pd.api.types.is_bool_dtype(features.engineered_eligible) and features.engineered_eligible.notna().all(),
             "Engineered eligibility must have a nonmissing boolean dtype.")
    panel = source.merge(features, on=KEY, how="outer", validate="one_to_one", indicator=True)
    _require(panel._merge.eq("both").all(), "Engineered and r1 security-month keys differ.")
    panel = panel.drop(columns="_merge").sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(panel[source.columns], source.sort_values(KEY, ignore_index=True), check_exact=True)
    _require(panel.engineered_eligible.equals(panel.eligible), "Engineered precedence changed the r1 eligible pool.")
    eligible = panel.engineered_eligible
    _require(np.isfinite(panel.loc[eligible, list(ENG_FEATURES)].to_numpy(dtype=float)).all()
             and panel.loc[~eligible, list(ENG_FEATURES)].isna().all().all(),
             "Engineered feature values do not conform to the frozen eligible mask.")
    return panel


def _audit_samples(panel, release, config):
    frames, output = {}, []
    release_audit = {row["window"]: row for row in release["sample_audit"]}
    for window, cutoff in (("train", config.initial_fit_date), ("validation", config.final_fit_date)):
        cutoff = pd.Timestamp(cutoff)
        source = panel.loc[panel.split.eq(window)]
        _validate_ranked(source)
        eligible = source.loc[source.eligible]
        has_label = eligible.target_rank.notna() & np.isfinite(eligible.forward_return)
        dates_available = eligible.label_known_date.le(cutoff) & eligible.rank_known_date.le(cutoff)
        mature = eligible.loc[has_label & dates_available]
        _require(eligible.signal_date.lt(eligible.entry_date).all() and eligible.entry_date.lt(eligible.exit_date).all()
                 and mature.exit_date.le(cutoff).all(), f"{window}: inconsistent effective dates.")
        _require((len(source), len(eligible), len(mature), source.signal_date.nunique()) == EXPECTED_COUNTS[window],
                 f"{window}: frozen sample counts do not match.")
        if window == "train":
            _require(mature.signal_date.lt(cutoff).all(), "Training must precede the initial fit date.")
        else:
            _require(eligible.signal_date.ge(pd.Timestamp(config.initial_fit_date)).all(),
                     "Validation score was generated before the initial fit date.")
        for name, subset in (("eligible", eligible), ("mature", mature)):
            frames[f"{window}_{name}"] = subset
            key_sha = _sample_fingerprint(subset)
            _require(key_sha == release_audit[window][f"{name}_key_sha256"], f"{window}/{name}: key hash changed.")
            output.append({
                "sample": f"{window}_{name}", "rows": len(subset), "months": subset.signal_date.nunique(),
                "label_cutoff": cutoff, "first_signal": subset.signal_date.min(), "last_signal": subset.signal_date.max(),
                "max_label_known_date": subset.label_known_date.max(),
                "max_rank_known_date": subset.rank_known_date.max(), "keys_sha256": key_sha,
                "labels_and_dates_sha256": _field_hash(subset, INHERITED),
                "raw_feature_matrix_sha256": _matrix_hash(subset, FEATURES),
                "engineered_feature_matrix_sha256": _matrix_hash(subset, ENG_FEATURES),
            })
    return frames, output


def _verify_prediction_keys(predictions, model_ids, scoring_pool, config):
    _require(set(predictions.model_id) == set(model_ids) and not predictions.duplicated(PREDICTION_KEY).any()
             and predictions.training_scheme.eq("fixed").all() and predictions.split.eq("validation").all()
             and predictions.fit_date.eq(pd.Timestamp(config.initial_fit_date)).all()
             and np.isfinite(predictions.prediction).all(), "Invalid frozen validation prediction panel.")
    pd_keys = scoring_pool[KEY].reset_index(drop=True)
    for model_id in model_ids:
        current = predictions.loc[predictions.model_id.eq(model_id), KEY].sort_values(KEY, ignore_index=True)
        pd.testing.assert_frame_equal(current, pd_keys, check_exact=True)


def _verify_raw_archive(raw, prepared, config, frames, runtime):
    tune = read_json(raw / "manifest.json")
    parent = read_json(raw.parent / "manifest.json")
    audit_files = ("manifest.json", "predictions.csv", "fit_audit.csv", "candidate_estimator_parameters.json",
                   "validation_scores.csv", "validation_monthly.csv")
    verify_artifacts(raw.parent, {f"tune/{name}": parent["artifact_sha256"][f"tune/{name}"] for name in audit_files})
    _require(tune["stage"] == "tune" and tune["prepared_manifest_sha256"] == file_sha256(prepared / "manifest.json")
             and parent["revised_panel_sha256"] == file_sha256(prepared / "panel_full.csv")
             and tuple(tune["features"]) == FEATURES and tune["seed"] == config.seed == 42
             and tune["candidate_budget_per_model"] == config.candidate_budget == 8
             and tune["params"] == parent["selected_parameters"]
             and tune["predictions_sha256"] == file_sha256(raw / "predictions.csv"),
             "Raw validation archive configuration or provenance does not match the frozen fit.")
    source_files = ("models.py", "features.py", "config.py", "metrics.py", "pipeline.py", "data.py", "label_timing.py")
    archived_runtime = tune["runtime"]
    _require(all(runtime["source_sha256"][name] == archived_runtime["source_sha256"][name] for name in source_files),
             "Training or feature source code differs from the Raw archive.")
    _require(runtime["python"] == archived_runtime["python"] and all(
        runtime["packages"][name] == value for name, value in archived_runtime["packages"].items()),
             "Use the archived Python and model package versions for the matched study.")
    audit = pd.read_csv(raw / "fit_audit.csv").set_index("model_id", verify_integrity=True)
    _require(set(audit.index) == set(PAIRS.values()) and audit.phase.eq("initial").all()
             and audit.fit_date.eq(config.initial_fit_date).all()
             and audit.validation_score_cutoff.eq(config.final_fit_date).all(), "Raw fitting chronology differs.")
    for name, field in FIT_FIELDS.items():
        _require(audit[field].eq(_sample_fingerprint(frames[name])).all(), f"Raw {name} fingerprint mismatch.")
    predictions = read_frame(raw / "predictions.csv")
    _verify_prediction_keys(predictions, PAIRS.values(), frames["validation_eligible"], config)
    archived_configs = read_json(raw / "candidate_estimator_parameters.json")
    expected_configs = []
    for model_id in PAIRS.values():
        kind = EXPERIMENTS[model_id].model_kind
        for number, params in enumerate(MODEL_GRIDS[kind], start=1):
            estimator = make_estimator(kind, params, len(frames["train_mature"]), config)
            expected_configs.append({"model_id": model_id, "candidate": number, "grid_params": params,
                                     "estimator_params": estimator.get_params()})
    _require(archived_configs == expected_configs, "At least one archived Raw candidate configuration differs.")
    raw_months = pd.read_csv(raw / "validation_monthly.csv", parse_dates=["signal_date"])
    expected_index = pd.MultiIndex.from_product(
        [list(PAIRS.values()), range(1, config.candidate_budget + 1),
         frames["validation_mature"].signal_date.unique()], names=["model_id", "candidate", "signal_date"],
    )
    actual_index = pd.MultiIndex.from_frame(raw_months.loc[raw_months.selection_ic.notna(), expected_index.names])
    _require(actual_index.sort_values().equals(expected_index.sort_values()), "Raw scoring calendar differs.")
    return {"reused": True, "refits": 0, "model_ids": list(PAIRS.values()), "candidate_configurations_checked": 24,
            "source_files_checked": {name: archived_runtime["source_sha256"][name] for name in source_files},
            "root_manifest_sha256": file_sha256(raw.parent / "manifest.json"),
            "tune_artifacts_sha256": {name: file_sha256(raw / name) for name in audit_files}}


def preflight(prepared, engineering, raw):
    """Verify the released matrices and freeze dates before fitting any candidate."""
    prep = read_json(prepared / "manifest.json")
    frozen_path = engineering / "screening" / "frozen_features.json"
    release_path = engineering / "final" / "manifest.json"
    freeze, release = read_json(frozen_path), read_json(release_path)
    _require(release["stage"] == "locked_engineered_train_validation"
             and release["test_signals"] == release["models_fit"] == 0
             and release["inputs"] == freeze["inputs"]
             and tuple(release["model_input_order"]) == tuple(freeze["model_input_order"]) == ENG_FEATURES,
             "The release is not the frozen engineered feature set for the two authorized windows.")
    actual = {"prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
              "panel_sha256": file_sha256(prepared / "panel_full.csv"),
              "schedule_sha256": file_sha256(prepared / "schedule.csv"),
              "research_plan_sha256": file_sha256(engineering / "Factor_Engineering_Research_Plan.md")}
    _require(all(release["inputs"][key] == value for key, value in actual.items())
             and actual["panel_sha256"] == prep["artifact_sha256"]["panel_full.csv"]
             and actual["schedule_sha256"] == prep["artifact_sha256"]["schedule.csv"]
             and release["frozen_features_sha256"] == file_sha256(frozen_path), "Upstream file hash mismatch.")
    verify_artifacts(engineering / "final", {name: release["artifacts_sha256"][name] for name in
                                             (FEATURE_FILE, "tables/sample_audit.csv")})
    runtime = runtime_info()
    _require(release["formula_sha256"] == {name: runtime["source_sha256"][name] for name in release["formula_sha256"]},
             "The feature engineering formula source differs from the release.")
    config = StudyConfig.from_dict(prep["config"])
    _require(config.cost_bps == (0, 5, 10, 25) and config.top_n == 50 and config.hac_lags == 3,
             "Expected the frozen portfolio design and inference settings.")
    source = pd.concat([load_r1_window(prepared / "panel_full.csv", start, end, split) for split, start, end in (
        ("train", config.train_start, config.initial_train_end),
        ("validation", config.validation_start, config.validation_end),
    )], ignore_index=True)
    features = read_frame(engineering / "final" / FEATURE_FILE).rename(
        columns={"exclusion_reason": "engineered_exclusion_reason"})
    panel = _merge_locked_features(source, features)
    eligible = panel.loc[panel.eligible]
    raw_values = eligible[[f"raw_{name}" for name in FEATURES]].set_axis(FEATURES, axis="columns")
    matched_scaled, _ = standardize_cross_section(raw_values, panel.signal_date, config.winsor_limits)
    pd.testing.assert_frame_equal(matched_scaled, eligible.loc[:, list(FEATURES)], check_exact=True)
    frames, sample_records = _audit_samples(panel, release, config)
    schedule = read_frame(prepared / "schedule.csv")
    observed_days = panel[["signal_date", "entry_date", "exit_date"]].drop_duplicates()
    reference_days = schedule.loc[schedule.signal_date.isin(observed_days.signal_date), observed_days.columns]
    pd.testing.assert_frame_equal(observed_days.reset_index(drop=True), reference_days.reset_index(drop=True))
    raw_audit = _verify_raw_archive(raw, prepared, config, frames, runtime)
    record = {"status": "pass", "panel_rows": len(panel), "r1_eligible_rows_lost": 0,
              "canonical_rank_date_exceptions": 0, "engineered_restandardized": False,
              "features": list(ENG_FEATURES), "upstream_sha256": {
                  **actual, "locked_features_sha256": release["artifacts_sha256"][FEATURE_FILE],
                  "feature_freeze_sha256": file_sha256(frozen_path), "feature_release_sha256": file_sha256(release_path),
              }, "raw_archive": raw_audit, "samples": sample_records}
    return panel, config, record


def train(prepared, engineering, raw, destination):
    panel, config, record = preflight(prepared, engineering, raw)
    LOG.info("Locked preflight passed on %s rows. Reusing Raw predictions; fitting 24 engineered candidates.", len(panel))
    with output_directory(destination) as out:
        results = [tune_experiment(panel, model_id=model_id, model_kind=EXPERIMENTS[raw_id].model_kind,
                                   features=ENG_FEATURES, config=config, capture_diagnostics=True)
                   for model_id, raw_id in PAIRS.items()]
        phase_audit = pd.concat([result.fit_audit for result in results], ignore_index=True)
        expected = {sample["sample"]: sample["keys_sha256"] for sample in record["samples"]}
        for sample, field in FIT_FIELDS.items():
            _require(phase_audit[field].eq(expected[sample]).all(), f"Engineered fit audit mismatch for {sample}.")
        scores = pd.concat([result.validation_scores for result in results], ignore_index=True)
        _require(len(scores) == 24 and scores.scoring_months.eq(47).all() and scores.selected.sum() == 3,
                 "Engineered candidates must each have all 47 scoring dates and one winner per model.")
        predictions = pd.concat([result.validation_predictions for result in results], ignore_index=True)
        _verify_prediction_keys(predictions, PAIRS, panel.loc[panel.eligible & panel.split.eq("validation")], config)
        _write_diagnostics(out, results, ("validation_scores", "validation_monthly", "fit_audit", "ridge_diagnostics",
                                          "ridge_coefficients", "tree_feature_importance"))
        predictions.to_csv(out / "predictions.csv", index=False)
        labels = dict(zip(PAIRS, (result.selected_params for result in results), strict=True))
        write_json(out / "candidate_estimator_parameters.json", [config for result in results
                                                                  for config in result.estimator_parameters])
        write_json(out / "preflight.json", record)
        write_json(out / "selected_params.json", labels)
        pd.DataFrame(record["samples"]).to_csv(out / "sample_fingerprints.csv", index=False)
        hashes = {path.name: file_sha256(path) for path in sorted(out.iterdir())}
        write_json(out / "manifest.json", {"stage": "tune", "origin": "handoff", "experiment": "engineered_validation",
                                          "validation_only": True, "paired_raw_ids": PAIRS, "params": labels,
                                          "features": list(ENG_FEATURES), "seed": config.seed, "fit_candidates": len(scores),
                                          "candidate_budget_per_model": config.candidate_budget, "raw_refits": 0,
                                          "prepared_manifest_sha256": record["upstream_sha256"]["prepared_manifest_sha256"],
                                          "predictions_sha256": hashes["predictions.csv"], "artifact_sha256": hashes,
                                          "runtime": runtime_info()})


def _args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    commands = parser.add_subparsers(required=True, dest="stage")
    for name in ("preflight", "train"):
        command = commands.add_parser(name)
        command.add_argument("--engineering", type=Path, default=Path("results/factor_engineering_v04"))
        command.add_argument("--raw", type=Path, default=Path("results/raw_models_validation_v04/tune"))
        command.add_argument("--out", type=Path, required=name == "train")
    backtest = commands.add_parser("replay")
    backtest.add_argument("--tuned", type=Path, required=True)
    backtest.add_argument("--out", type=Path, required=True)
    backtest.add_argument("--data-dir", type=Path, default=Path("handoff_xinshu/data"))
    backtest.add_argument("--settlements", type=Path, required=True)
    backtest.add_argument("--successor-history", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = _args(argv)
    logs = StringIO()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.StreamHandler(logs)])
    if args.stage == "preflight":
        _, _, record = preflight(args.prepared, args.engineering, args.raw)
        if args.out:
            with output_directory(args.out) as out:
                write_json(out / "preflight.json", record)
        print(pd.DataFrame(record["samples"])[["sample", "rows", "months", "keys_sha256"]].to_string(index=False))
        return
    if args.stage == "train":
        train(args.prepared, args.engineering, args.raw, args.out)
    else:
        frozen = read_json(args.tuned / "manifest.json")
        _require(frozen["experiment"] == "engineered_validation" and frozen["paired_raw_ids"] == PAIRS
                 and frozen["validation_only"] is True, "Replay requires the validation-only engineered run.")
        verify_artifacts(args.tuned, frozen["artifact_sha256"])
        replay(args.prepared, args.tuned, args.out, data_dir=args.data_dir, settlements=args.settlements,
               successor_history=args.successor_history, require_verified_settlements=True, validation_only=True,
               validation_references=PAIRS)
    (args.out / "run.log").write_text(logs.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
