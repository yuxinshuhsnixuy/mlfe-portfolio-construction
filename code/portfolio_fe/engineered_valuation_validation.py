"""Train and replay only the new development arms of the engineering × valuation study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import logging
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, StudyConfig
from .data import file_sha256
from .engineered_validation import ENG_FEATURES, FEATURE_FILE, _matrix_hash, _verify_prediction_keys
from .features import FEATURES, standardize_cross_section
from .fundamental_handoff import KEY, _pool_audit
from .metrics import monthly_rank_ic
from .models import MODEL_GRIDS, make_estimator, tune_experiment
from .pipeline import (
    _write_diagnostics, output_directory, read_frame, read_json, runtime_info, verify_artifacts, write_json,
)
from .replay import replay
from .valuation_validation import (
    EXPECTED, PROXY_FILE, PROXY_POOL, TIMING_LIMITATION, V_IDS, _fingerprints,
)


LOG = logging.getLogger(__name__)
BASE = Path("results/engineered_valuation_validation_v04")
V_BASE = Path("results/valuation_validation_v04")
V_REPLAY = Path("results/valuation_validation_backtest_v04")
E_FEATURES = Path("results/factor_engineering_v04")
REPLAY = Path("results/engineered_valuation_backtest_v04")
REFERENCE = {f"EV{index}": model for index, model in enumerate(V_IDS, 1)}
ENGINEERING_RAW = tuple(f"eng_raw_{name.removeprefix('eng_')}" for name in ENG_FEATURES)
WITH_VALUATION = (*ENG_FEATURES, "bm_z", "ep_z")
FINGERPRINTS = {"sample_sha256": ("train", "mature"), "validation_sample_sha256": ("validation", "mature"),
                "validation_prediction_sample_sha256": ("validation", "eligible")}
READONLY_V_TABLES = ("daily.csv", "monthly.csv", "holdings.csv", "targets.csv", "trades_and_events.csv")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match_engineering(valuation, engineering, config):
    """Scale the raw engineering columns on the frozen signal-eligible valuation pool."""
    require(valuation.split.isin(EXPECTED).all(), "This study accepts training and validation outcomes only.")
    require(not valuation[KEY].isna().any().any() and not engineering[KEY].isna().any().any(),
            "Stock-month keys must be complete.")
    panel = valuation.merge(engineering.loc[:, [*KEY, *ENGINEERING_RAW]], on=KEY,
                            how="outer", validate="one_to_one", indicator=True)
    require(panel.pop("_merge").eq("both").all(), "The engineering release and valuation panel have different keys.")
    pd.testing.assert_frame_equal(panel[valuation.columns], valuation, check_exact=True)
    eligible = panel.eligible
    raw = panel.loc[eligible, list(ENGINEERING_RAW)].set_axis(ENG_FEATURES, axis="columns")
    require(np.isfinite(raw.to_numpy(dtype=float)).all(), "Engineering input is missing on the frozen valuation pool.")
    scaled, constants = standardize_cross_section(raw, panel.signal_date, config.winsor_limits)
    panel[list(ENG_FEATURES)] = scaled.reindex(panel.index)
    require(np.isfinite(panel.loc[eligible, list(WITH_VALUATION)].to_numpy(dtype=float)).all(),
            "A matched row has an invalid final model feature.")
    return panel, constants


def _mature_sample(panel, window, cutoff):
    eligible = panel.loc[panel.eligible & panel.split.eq(window)].sort_values(KEY)
    mature = eligible.loc[eligible.target_rank.notna() & eligible.label_known_date.le(cutoff)
                          & eligible.rank_known_date.le(cutoff)]
    return eligible, mature


def _read_v_fingerprints(panel, v_prepared, config):
    samples = pd.read_csv(v_prepared / "model_pair_sample_audit.csv")
    computed = _pool_audit(panel, PROXY_POOL, config, FEATURES, (*FEATURES, "bm_z", "ep_z"))
    frame = pd.DataFrame(computed)
    pd.testing.assert_frame_equal(frame, samples[frame.columns], check_exact=True)
    require(all((row["prediction_rows"], row["mature_rows"], row["eligible_months"]) == EXPECTED[row["window"]]
                for row in computed), "Shared samples differ from the approved counts.")
    original = pd.read_csv(v_prepared / "sample_fingerprints.csv")
    fingerprints = _fingerprints(panel, computed)
    columns = [column for column in original if column.endswith("_sha256")] + ["window", "sample", "rows"]
    pd.testing.assert_frame_equal(fingerprints[columns], original[columns], check_exact=True)
    return fingerprints


def _archive_fit_check(v_tune, fingerprints, config, panel, runtime):
    scores = read_frame(v_tune / "predictions.csv")
    eligible, mature = _mature_sample(panel, "validation", pd.Timestamp(config.final_fit_date))
    _verify_prediction_keys(scores, V_IDS, eligible, config)
    audits = pd.read_csv(v_tune / "fit_audit.csv").set_index("model_id", verify_integrity=True)
    hashes = fingerprints.set_index(["window", "sample"]).key_sha256
    require(set(audits.index) == set(V_IDS) and audits.phase.eq("initial").all()
            and audits.fit_date.eq(config.initial_fit_date).all()
            and audits.validation_score_cutoff.eq(config.final_fit_date).all()
            and all(audits[field].eq(hashes.loc[sample]).all() for field, sample in FINGERPRINTS.items()),
            "V archive training and scoring digests differ from the common pool.")
    prior = read_json(v_tune / "manifest.json")
    sandbox = prior["runtime"]
    require(all(runtime["source_sha256"][name] == sandbox["source_sha256"][name]
                for name in ("data.py", "features.py", "models.py", "config.py", "metrics.py", "pipeline.py"))
            and all(runtime["packages"].get(name) == value for name, value in sandbox["packages"].items()),
            "Use the archived feature, training and scoring code and package versions.")
    expected = []
    for model in V_IDS:
        kind = EXPERIMENTS[model].model_kind
        for number, params in enumerate(MODEL_GRIDS[kind], 1):
            estimator = make_estimator(kind, params, EXPECTED["train"][1], config)
            expected.append({"model_id": model, "candidate": number, "grid_params": params,
                             "estimator_params": estimator.get_params()})
    require(read_json(v_tune / "candidate_estimator_parameters.json") == expected,
            "At least one frozen V estimator setting does not match the authorized grid.")
    trials = read_frame(v_tune / "validation_scores.csv")
    candidate_months = read_frame(v_tune / "validation_monthly.csv")
    selected = trials.loc[trials.selected, ["model_id", "candidate"]]
    require(len(trials) == 48 and len(selected) == 6 and trials.scoring_months.eq(47).all(),
            "V candidate archive does not contain the full comparable grid.")
    months = mature.signal_date.unique()
    for current, forecasts in scores.groupby("model_id", sort=True):
        best = selected.loc[selected.model_id.eq(current), "candidate"].item()
        archived_scores = trials.loc[trials.model_id.eq(current)].sort_values("candidate")
        require(best == archived_scores.loc[archived_scores.mean_rank_ic.idxmax(), "candidate"]
                and prior["params"][current] == MODEL_GRIDS[EXPERIMENTS[current].model_kind][int(best) - 1],
                f"{current}: selection does not follow the frozen rule.")
        current_months = candidate_months.loc[candidate_months.model_id.eq(current)]
        for _, group in current_months.groupby("candidate", sort=True):
            require(np.array_equal(group.signal_date.to_numpy(), months), f"{current}: archived scoring months differ.")
        reported = current_months.loc[current_months.candidate.eq(best), "rank_ic"].to_numpy()
        check = monthly_rank_ic(forecasts.merge(mature[KEY + ["forward_return"]], on=KEY, validate="1:1"),
                                date_grid=months).rank_ic.to_numpy()
        np.testing.assert_allclose(reported, check, rtol=0, atol=1e-13)


def _archive_replay_check(v_replay, v_prepared, v_tuned):
    archive = read_json(v_replay / "manifest.json")
    require(archive["stage"] == "replay" and archive["split"] == "validation" and not archive["rank_weight"]
            and archive["require_verified_settlements"] and set(archive["fee_bps"]) == {0, 5, 10, 25}
            and tuple(archive["model_ids"]) == V_IDS
            and archive["prepared_manifest_sha256"] == file_sha256(v_prepared / "manifest.json")
            and archive["prediction_manifest_sha256"] == file_sha256(v_tuned / "manifest.json")
            and archive["predictions_sha256"] == file_sha256(v_tuned / "predictions.csv"),
            "The V replay is not from the archived predictions, pool or cost design.")
    for evidence in archive["supplemental_evidence"].values():
        require(file_sha256(Path(evidence["path"])) == evidence["sha256"], "V settlement evidence has changed.")
    stats = pd.read_csv(v_replay / "replay_invariants.csv")
    require(len(stats) == 28 and stats.status.eq("pass").all() and stats.estimated_events.eq(0).all()
            and stats.loc[stats.model_id.ne("EW_VALUE"), "verified_months"].eq(47).all()
            and stats.loc[stats.model_id.eq("EW_VALUE"), "verified_months"].eq(16).all(),
            "V replay validity differs from the archived settlement audit.")
    outputs = {path.relative_to(v_replay).as_posix(): file_sha256(path)
               for path in sorted((v_replay / "runs").rglob("*.csv")) if path.name in READONLY_V_TABLES}
    require(len(outputs) == 28 * len(READONLY_V_TABLES), "V replay inputs must have all audited path artifacts.")
    return archive, outputs


def prepare(v_base, v_replay, engineering, destination):
    v_prepared, v_tune = v_base / "prepared", v_base / "tune"
    valuation_manifest = read_json(v_prepared / "manifest.json")
    v_tune_manifest = read_json(v_tune / "manifest.json")
    require(valuation_manifest["stage"] == "prepare" and valuation_manifest["validation_only"]
            and valuation_manifest["test_outcome_rows_parsed"] == 0 and valuation_manifest["source"] == PROXY_POOL
            and v_tune_manifest["stage"] == "tune" and v_tune_manifest["validation_only"]
            and v_tune_manifest["prepared_manifest_sha256"] == file_sha256(v_prepared / "manifest.json")
            and v_tune_manifest["source"] == PROXY_POOL and v_tune_manifest["fit_candidates"] == 48,
            "Use the approved valuation-only development archive.")
    verify_artifacts(v_prepared, valuation_manifest["artifact_sha256"])
    verify_artifacts(v_tune, v_tune_manifest["artifact_sha256"])
    proxy_file = Path(valuation_manifest["valuation_input"])
    require(proxy_file.name == PROXY_FILE
            and file_sha256(proxy_file) == valuation_manifest["upstream_sha256"][PROXY_FILE],
            "Use only the approved ordinary Compustat and SEC valuation proxy.")
    config = StudyConfig.from_dict(valuation_manifest["config"])
    require(config.seed == 42 and config.candidate_budget == 8 and config.winsor_limits == (0.01, 0.99),
            "Signal scaling, grid budget or seed differs from the frozen study.")
    valuation = read_frame(v_prepared / "panel_valuation.csv")
    require(valuation.split.isin(EXPECTED).all() and len(valuation) == 83276, "Unexpected development-window inputs.")
    fingerprints = _read_v_fingerprints(valuation, v_prepared, config)
    runtime = runtime_info()
    _archive_fit_check(v_tune, fingerprints, config, valuation, runtime)
    v_archive, v_outputs = _archive_replay_check(v_replay, v_prepared, v_tune)
    freeze_path = engineering / "screening/frozen_features.json"
    release_path = engineering / "final/manifest.json"
    freeze, release = read_json(freeze_path), read_json(release_path)
    require(release["stage"] == "locked_engineered_train_validation" and release["test_signals"] == release["models_fit"] == 0
            and release["frozen_features_sha256"] == file_sha256(freeze_path) and release["inputs"] == freeze["inputs"]
            and tuple(freeze["model_input_order"]) == tuple(release["model_input_order"]) == ENG_FEATURES
            and release["inputs"]["prepared_manifest_sha256"] == valuation_manifest["upstream_sha256"]["r1_manifest"]
            and all(runtime["source_sha256"][name] == digest for name, digest in release["formula_sha256"].items()),
            "The engineering release provenance or feature order does not match the archived r1 inputs.")
    feature_path = engineering / "final" / FEATURE_FILE
    verify_artifacts(engineering / "final", {FEATURE_FILE: release["artifacts_sha256"][FEATURE_FILE]})
    original = read_frame(feature_path)
    panel, constants = match_engineering(valuation, original, config)
    aligned = original.set_index(KEY).loc[pd.MultiIndex.from_frame(panel.loc[panel.eligible, KEY]), list(ENG_FEATURES)]
    per_window = []
    for window, cutoff in (("train", config.initial_fit_date), ("validation", config.final_fit_date)):
        eligible, mature = _mature_sample(panel, window, pd.Timestamp(cutoff))
        vals = aligned.loc[pd.MultiIndex.from_frame(eligible[KEY])].to_numpy(dtype=float)
        delta = vals - eligible.loc[:, ENG_FEATURES].to_numpy(dtype=float)
        for state, sample in (("eligible", eligible), ("mature", mature)):
            per_window.append({"window": window, "sample": state,
                               "engineered_matrix_sha256": _matrix_hash(sample, ENG_FEATURES),
                               "engineered_plus_value_matrix_sha256": _matrix_hash(sample, WITH_VALUATION),
                               "shared_bm_ep_sha256": _matrix_hash(sample, ("bm_z", "ep_z")),
                               "rows_with_feature_changed_vs_full_pool": int(np.any(delta != 0, axis=1).sum()),
                               "max_absolute_scaling_change_vs_full_pool": float(np.max(np.abs(delta)))})
    new_fingerprints = fingerprints.merge(pd.DataFrame(per_window), on=["window", "sample"], validate="1:1")
    with output_directory(destination) as out:
        panel.to_csv(out / "panel_valuation.csv", index=False)
        constants.to_csv(out / "engineering_constant_by_month.csv", index=False)
        new_fingerprints.to_csv(out / "sample_fingerprints.csv", index=False)
        copyfile(v_prepared / "schedule.csv", out / "schedule.csv")
        copyfile(v_prepared / "model_pair_sample_audit.csv", out / "model_pair_sample_audit.csv")
        write_json(out / "v_archive_receipt.json", {
            "fit_and_predictions_reused": True, "portfolio_replay_reused": True, "refits": 0,
            "archived_estimator_settings_checked": 48, "archived_monthly_scores_recomputed": 282,
            "common_pool_sha256": file_sha256(v_prepared / "panel_valuation.csv"),
            "archive_prepared_sha256": file_sha256(v_prepared / "manifest.json"),
            "archive_tuned_sha256": file_sha256(v_tune / "manifest.json"),
            "archive_replay_sha256": file_sha256(v_replay / "manifest.json"),
            "archive_replay_audit_sha256": file_sha256(v_replay / "replay_invariants.csv"),
            "archive_replay_files_sha256": v_outputs,
        })
        write_json(out / "manifest.json", {
            "stage": "prepare", "origin": "handoff", "validation_only": True, "source": PROXY_POOL,
            "source_limit": TIMING_LIMITATION, "input_dir": valuation_manifest["input_dir"],
            "input_sha256": valuation_manifest["input_sha256"], "config": valuation_manifest["config"],
            "engineered_model_order": list(ENG_FEATURES), "engineered_raw_order": list(ENGINEERING_RAW),
            "valuation_model_order": ["bm_z", "ep_z"], "retained_v_eligibility": True,
            "test_outcome_rows_parsed": 0, "settlement_evidence": v_archive["supplemental_evidence"],
            "source_sha256": {PROXY_FILE: file_sha256(proxy_file), "engineering_release": file_sha256(release_path),
                              "engineering_table": file_sha256(feature_path), "engineered_freeze": file_sha256(freeze_path)},
            "artifact_sha256": {path.name: file_sha256(path) for path in out.iterdir()}, "runtime": runtime,
        })
    LOG.info("V archive verified; 83,276 keys joined and eight raw factors rescaled without sample loss.")


def train(prepared, destination):
    prep = read_json(prepared / "manifest.json")
    verify_artifacts(prepared, prep["artifact_sha256"])
    panel = read_frame(prepared / "panel_valuation.csv")
    require(prep["stage"] == "prepare" and prep["source"] == PROXY_POOL and prep["validation_only"]
            and panel.split.isin(EXPECTED).all(), "Training requires the scoped matched valuation inputs.")
    config = StudyConfig.from_dict(prep["config"])
    hashes = pd.read_csv(prepared / "sample_fingerprints.csv").set_index(["window", "sample"]).key_sha256
    group_columns = {model: WITH_VALUATION if EXPERIMENTS[reference].valuation else ENG_FEATURES
                     for model, reference in REFERENCE.items()}

    def fit(model):
        return tune_experiment(panel, model_id=model, model_kind=EXPERIMENTS[REFERENCE[model]].model_kind,
                               features=group_columns[model], config=config, capture_diagnostics=True)

    with output_directory(destination) as out:
        with ThreadPoolExecutor(max_workers=len(REFERENCE)) as workers:
            results = list(workers.map(fit, REFERENCE))
        audits = pd.concat([result.fit_audit for result in results], ignore_index=True)
        require(all(audits[field].eq(hashes.loc[sample]).all() for field, sample in FINGERPRINTS.items()),
                "At least one EV model used rows outside the approved matching cohort.")
        scores = pd.concat([result.validation_scores for result in results], ignore_index=True)
        require(len(scores) == 48 and scores.selected.sum() == 6 and scores.scoring_months.eq(47).all(),
                "Expected 48 candidate results, with 47 scoring months and six winners.")
        predictions = pd.concat([result.validation_predictions for result in results], ignore_index=True)
        validation, _ = _mature_sample(panel, "validation", pd.Timestamp(config.final_fit_date))
        _verify_prediction_keys(predictions, REFERENCE, validation, config)
        _write_diagnostics(out, results, ("validation_scores", "validation_monthly", "fit_audit", "ridge_diagnostics",
                                          "ridge_coefficients", "tree_feature_importance"))
        predictions.to_csv(out / "predictions.csv", index=False)
        params = dict(zip(REFERENCE, (result.selected_params for result in results), strict=True))
        write_json(out / "selected_params.json", params)
        write_json(out / "candidate_estimator_parameters.json", [row for result in results
                                                                  for row in result.estimator_parameters])
        hashes = {path.name: file_sha256(path) for path in out.iterdir()}
        write_json(out / "manifest.json", {
            "stage": "tune", "origin": "handoff", "validation_only": True, "experiment": "engineered_valuation",
            "source": PROXY_POOL, "source_limit": TIMING_LIMITATION, "validation_reference_ids": REFERENCE,
            "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "predictions_sha256": hashes["predictions.csv"], "params": params, "fit_candidates": len(scores),
            "archive_v_refits": 0, "seed": config.seed, "candidate_budget_per_model": config.candidate_budget,
            "features_by_model": {model: list(columns) for model, columns in group_columns.items()},
            "artifact_sha256": hashes, "runtime": runtime_info(),
        })
    LOG.info("Saved six engineered valuation models and all 48 candidate results.")


def replay_ev(prepared, tuned, destination):
    frozen = read_json(tuned / "manifest.json")
    require(frozen.get("experiment") == "engineered_valuation" and frozen.get("validation_only") is True
            and frozen.get("validation_reference_ids") == REFERENCE, "Replay requires the matched validation-only EV archive.")
    verify_artifacts(tuned, frozen["artifact_sha256"])
    prep = read_json(prepared / "manifest.json")
    terms = prep["settlement_evidence"]
    for item in terms.values():
        require(file_sha256(Path(item["path"])) == item["sha256"], "Approved settlement inputs changed.")
    replay(prepared, tuned, destination, settlements=Path(terms["settlements"]["path"]),
           successor_history=Path(terms["successor_history"]["path"]), require_verified_settlements=True,
           validation_only=True, validation_references=REFERENCE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True, dest="stage")
    build = stages.add_parser("prepare")
    build.add_argument("--valuation", type=Path, default=V_BASE)
    build.add_argument("--valuation-replay", type=Path, default=V_REPLAY)
    build.add_argument("--engineering", type=Path, default=E_FEATURES)
    fit = stages.add_parser("train")
    trade = stages.add_parser("replay")
    for command in (fit, trade):
        command.add_argument("--prepared", type=Path, default=BASE / "prepared")
    trade.add_argument("--tuned", type=Path, default=BASE / "tune")
    for command, default in ((build, BASE / "prepared"), (fit, BASE / "tune"), (trade, REPLAY)):
        command.add_argument("--out", type=Path, default=default)
    args = parser.parse_args(argv)
    log = StringIO()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.StreamHandler(log)])
    if args.stage == "prepare":
        prepare(args.valuation, args.valuation_replay, args.engineering, args.out)
    elif args.stage == "train":
        train(args.prepared, args.out)
    else:
        replay_ev(args.prepared, args.tuned, args.out)
    (args.out / "run.log").write_text(log.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
