"""Prepare and tune the approved Compustat/SEC proxy on development signals only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, StudyConfig
from .data import REQUIRED_TABLES, file_sha256, identify_tables, ordered_panel_rows
from .factor_engineering_study import load_r1_window
from .features import FEATURES
from .fundamental_factors import Settings
from .fundamental_handoff import KEY, _keys_in_file_order, _pool_audit, check_lineage, validate_valuation
from .models import tune_experiment
from .pipeline import (
    _experiment_args, _load_panels, _valuation_panel, _write_diagnostics,
    output_directory, read_frame, read_json, runtime_info, verify_artifacts, write_json,
)


LOG = logging.getLogger(__name__)
PROXY_POOL = "compustat_sec_bm_ep_proxy"
PROXY_FILE = "valuation_monthly_compustat_sec_proxy.csv.gz"
TRACE_FILE = "compustat_sec_proxy_quarter_provenance.csv.gz"
V_IDS = ("V1", "V2", "V3", "V4", "V5", "V6")
PAIR_IDS = {"V4": "V1", "V5": "V2", "V6": "V3"}
COLUMNS = (*FEATURES, "bm_z", "ep_z")
INHERITED = ["entry_date", "exit_date", "forward_return", "holding_return", "label_known_date",
             "entry_executable", "exit_executable"]
EXPECTED = {"train": (52149, 52146, 119), "validation": (22307, 22307, 47)}
TIMING_LIMITATION = "SEC public dates gate the proxy; amounts can include later Compustat restatements. Not strict PIT."


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _proxy_panel(source, valuation, benchmark, config):
    if not source.split.isin(EXPECTED).all():
        raise ValueError("The valuation study accepts train and validation signals only.")
    merged_keys = source[KEY].merge(valuation[KEY], on=KEY, how="left", validate="one_to_one", indicator=True)
    _require(merged_keys._merge.eq("both").all(), "The approved valuation proxy is missing development stock-month keys.")
    panel, constants = _valuation_panel(source, SimpleNamespace(valuation=valuation, benchmark=benchmark), config)
    pd.testing.assert_frame_equal(panel[KEY + INHERITED], source[KEY + INHERITED], check_exact=True)
    candidates = source.eligible & panel[["bm", "ep"]].notna().all(axis=1)
    _require(panel.eligible.equals(candidates), "The matched eligibility differs from the verified signal-time pool.")
    _require(not panel.loc[panel.target_rank.notna(), "rank_known_date"].gt(source.rank_known_date).any(),
             "A valuation subset rank matures later than its original r1 rank.")
    return panel, constants


def _coverage(source, panel):
    eligible = source.eligible
    values = pd.DataFrame({
        "split": source.split, "signal_date": source.signal_date,
        "raw_eligible": eligible, "bm_available": eligible & panel.bm.notna(),
        "ep_available": eligible & panel.ep.notna(), "joint_eligible": panel.eligible,
        "missing_bm_only": eligible & panel.bm.isna() & panel.ep.notna(),
        "missing_ep_only": eligible & panel.bm.notna() & panel.ep.isna(),
        "missing_both": eligible & panel[["bm", "ep"]].isna().all(axis=1),
        "bm_negative": panel.eligible & panel.bm.lt(0), "ep_negative": panel.eligible & panel.ep.lt(0),
        "valuation_rank_retimed": panel.target_rank.notna() & panel.rank_known_date.ne(source.rank_known_date),
    })
    result = values.groupby(["split", "signal_date"], sort=True).sum().reset_index()
    result["lost_vs_raw"] = result.raw_eligible - result.joint_eligible
    result["joint_coverage"] = result.joint_eligible / result.raw_eligible
    return result


def _fingerprints(panel, audit):
    rows = []
    for item in audit:
        eligible = panel.loc[panel.eligible & panel.split.eq(item["window"])].sort_values(KEY)
        cutoff = pd.Timestamp(item["cutoff"])
        mature = eligible.loc[eligible.target_rank.notna() & eligible.label_known_date.le(cutoff)
                              & eligible.rank_known_date.le(cutoff)]
        _require(eligible.signal_date.lt(eligible.entry_date).all() and eligible.entry_date.lt(eligible.exit_date).all()
                 and mature.exit_date.le(cutoff).all(), "Mismatched execution timing or unavailable outcomes.")
        if item["window"] == "train":
            _require(mature.signal_date.lt(cutoff).all(), "Training label signal dates must precede fitting.")
        for label, sample in (("eligible", eligible), ("mature", mature)):
            hashed = pd.util.hash_pandas_object(sample[[*KEY, *INHERITED, "target_rank", "rank_known_date"]], index=False)
            matrix = np.ascontiguousarray(sample.loc[:, COLUMNS].to_numpy(dtype="<f8"))
            rows.append({
                "window": item["window"], "sample": label, "rows": len(sample), "cutoff": cutoff,
                "key_sha256": item[f"{label}_key_sha256"],
                "labels_and_timing_sha256": sha256(hashed.to_numpy(dtype="<u8").tobytes()).hexdigest(),
                "baseline_matrix_sha256": sha256(np.ascontiguousarray(matrix[:, :len(FEATURES)]).tobytes()).hexdigest(),
                "augmented_matrix_sha256": sha256(matrix.tobytes()).hexdigest(),
                "max_label_known_date": sample.label_known_date.max(), "max_rank_known_date": sample.rank_known_date.max(),
            })
    return pd.DataFrame(rows)


def prepare_valuation(prepared, handoff, fundamental, destination):
    r1_path = prepared / "manifest.json"
    pair_path = fundamental / "model_pair_manifest.json"
    sample_path = fundamental / "model_pair_sample_audit.csv"
    proxy_build_path = fundamental / "compustat_sec_proxy_build_manifest.json"
    r1, release, proxy_build = (read_json(path) for path in (r1_path, pair_path, proxy_build_path))
    _require(r1["stage"] == "prepare" and r1.get("label_timing_corrections")
             and release["input_pilot"] is False and release["test_outcome_rows_parsed"] == 0,
             "Use the accepted r1 and full 04 validation interface audit.")
    _require(file_sha256(r1_path) == release["prepared_manifest_sha256"]
             and file_sha256(sample_path) == release["sample_audit_sha256"]
             and file_sha256(fundamental / "fundamental_build_manifest.json") == release["fundamental_build_manifest_sha256"]
             and release["model_input_order_baseline_and_augmented"][PROXY_POOL] == [list(FEATURES), list(COLUMNS)],
             "Release identity or shared feature order changed.")
    r1_hashes = {"panel_full.csv": release["r1_panel_sha256"], "schedule.csv": release["r1_schedule_sha256"]}
    _require(all(r1["artifact_sha256"][name] == digest for name, digest in r1_hashes.items()),
             "04 and prepare disagree on the accepted r1 artifacts.")
    verify_artifacts(prepared, r1_hashes)
    market = identify_tables(handoff)
    inputs = {name: market[name] for name in REQUIRED_TABLES}
    input_hashes = {name: file_sha256(path) for name, path in inputs.items()}
    _require(input_hashes == r1["input_sha256"], "Market handoff differs from accepted r1 inputs.")
    approved = {name: release["inputs_sha256"][name] for name in (PROXY_FILE, "fundamental_config.toml")}
    approved[TRACE_FILE] = release["component_lineage_audit"][PROXY_POOL]["sha256"]
    _require(all(proxy_build["outputs_sha256"][name] == digest for name, digest in approved.items()),
             "The approved proxy build and interface manifests disagree.")
    verify_artifacts(fundamental, approved)
    config = StudyConfig.from_dict(r1["config"])
    settings = Settings.read(fundamental / "fundamental_config.toml")
    _require(settings.age_days == config.valuation_max_age == 185 and config.candidate_budget == 8 and config.seed == 42,
             "The frozen timing, model candidate or seed settings disagree.")
    keys = _keys_in_file_order(inputs["universe_monthly"])
    _require(len(keys) == release["exact_handoff_key_rows"] == 132557, "Unexpected valuation release key coverage.")
    benchmark = pd.read_csv(inputs["benchmark_daily"], usecols=["date"], parse_dates=["date"])
    calendar = pd.DatetimeIndex(benchmark.date)
    _require(calendar.is_unique and calendar.is_monotonic_increasing, "Invalid benchmark session order.")
    valuation = validate_valuation(fundamental / PROXY_FILE, keys, calendar, config)
    lineage = check_lineage(fundamental / TRACE_FILE, valuation, calendar, settings, snapshot=False)
    _require(lineage == release["component_lineage_audit"][PROXY_POOL], "Proxy component provenance disagrees with 04.")
    windows = (("train", config.train_start, config.initial_train_end),
               ("validation", config.validation_start, config.validation_end))
    source = pd.concat([load_r1_window(prepared / "panel_full.csv", start, end, name)
                        for name, start, end in windows], ignore_index=True)
    panel, constants = _proxy_panel(source, valuation, benchmark, config)
    audit = _pool_audit(panel, PROXY_POOL, config, FEATURES, COLUMNS)
    release_audit = pd.read_csv(sample_path).query("pool == @PROXY_POOL").reset_index(drop=True)
    audit_frame = pd.DataFrame(audit)
    pd.testing.assert_frame_equal(audit_frame, release_audit[audit_frame.columns], check_exact=True)
    for row in audit:
        _require((row["prediction_rows"], row["mature_rows"], row["eligible_months"]) == EXPECTED[row["window"]],
                 f"Unexpected {row['window']} cohort counts.")
    schedule = read_frame(prepared / "schedule.csv")
    schedule = schedule.loc[schedule.signal_date.isin(panel.signal_date)].reset_index(drop=True)
    expected = panel[["signal_date", "entry_date", "exit_date"]].drop_duplicates(ignore_index=True)
    pd.testing.assert_frame_equal(schedule[expected.columns], expected)
    coverage = _coverage(source, panel)
    pd.testing.assert_series_equal(coverage.groupby("split").lost_vs_raw.sum().rename(None),
                                  release_audit.set_index("window").prediction_rows_lost_vs_full_r1.rename(None),
                                  check_names=False)
    with output_directory(destination) as out:
        tables = {"panel_valuation.csv": panel, "schedule.csv": schedule, "model_pair_sample_audit.csv": release_audit,
                  "sample_fingerprints.csv": _fingerprints(panel, audit), "coverage_monthly.csv": coverage,
                  "standardization_constants.csv": constants}
        for name, frame in tables.items():
            frame.to_csv(out / name, index=False)
        with (out / "panel_valuation.csv").open(encoding="utf-8-sig", newline="") as source:
            ordered_panel_rows(source)
        write_json(out / "manifest.json", {
            "stage": "prepare", "origin": "handoff", "validation_only": True, "source": PROXY_POOL,
            "source_limit": TIMING_LIMITATION, "input_dir": handoff.as_posix(), "input_sha256": input_hashes,
            "config": r1["config"], "upstream_sha256": {"r1_manifest": file_sha256(r1_path), **r1_hashes,
                    "release_audit": file_sha256(sample_path), "release_manifest": file_sha256(pair_path),
                    "proxy_build_manifest": file_sha256(proxy_build_path), **approved},
            "valuation_input": (fundamental / PROXY_FILE).as_posix(), "component_lineage_audit": lineage,
            "model_input_order_baseline_and_augmented": [list(FEATURES), list(COLUMNS)],
            "test_outcome_rows_parsed": 0, "artifact_sha256": {name: file_sha256(out / name) for name in tables},
            "runtime": runtime_info(),
        })
    LOG.info("Approved proxy preflight passed. Train and validation sample hashes match 04.")


def tune_valuation(prepared, destination):
    manifest, config, panels = _load_panels(prepared, V_IDS)
    panel = panels["valuation"]
    _require(manifest.get("source") == PROXY_POOL and manifest.get("validation_only") is True
             and panel.split.isin(EXPECTED).all(), "Use the approved validation-only proxy preparation.")
    original_file = Path(manifest["valuation_input"])
    _require(file_sha256(original_file) == manifest["upstream_sha256"][PROXY_FILE], "Approved proxy changed after prepare.")
    sample = pd.read_csv(prepared / "model_pair_sample_audit.csv").set_index("window")
    mature_hashes = sample.mature_key_sha256
    expected = {"sample_sha256": mature_hashes["train"], "validation_sample_sha256": mature_hashes["validation"],
                "validation_prediction_sample_sha256": sample.eligible_key_sha256["validation"]}

    def fit(model):
        model_panel, options = _experiment_args(panels, model, config)
        LOG.info("Tuning %s %s on the shared valuation pool", model, EXPERIMENTS[model].model_kind)
        return tune_experiment(model_panel, **options, capture_diagnostics=True)

    with output_directory(destination) as out:
        with ThreadPoolExecutor(max_workers=len(V_IDS)) as workers:
            results = list(workers.map(fit, V_IDS))
        fit_audit = pd.concat([result.fit_audit for result in results], ignore_index=True)
        _require(all(fit_audit[field].eq(digest).all() for field, digest in expected.items()),
                 "At least one of the six fits does not match the audited samples.")
        scores = pd.concat([result.validation_scores for result in results], ignore_index=True)
        _require(len(scores) == 48 and scores.selected.sum() == 6 and scores.scoring_months.eq(47).all(),
                 "Expected 48 complete candidate comparisons and six selected models.")
        calendar = panel.loc[panel.split.eq("validation"), "signal_date"].unique()
        for result in results:
            for _, candidate in result.validation_monthly.groupby("candidate", sort=True):
                _require(np.array_equal(candidate.signal_date.to_numpy(), calendar), "Candidate validation calendars differ.")
        val_pool = panel.loc[panel.eligible & panel.split.eq("validation"), KEY].reset_index(drop=True)
        for result in results:
            predicted = result.validation_predictions
            pd.testing.assert_frame_equal(predicted[KEY], val_pool, check_exact=True)
            _require(predicted.split.eq("validation").all() and predicted.training_scheme.eq("fixed").all()
                     and predicted.fit_date.eq(config.initial_fit_date).all() and np.isfinite(predicted.prediction).all(),
                     "Unexpected scope, dates or invalid validation predictions.")
        _write_diagnostics(out, results, ("validation_scores", "validation_monthly", "fit_audit",
                                          "ridge_diagnostics", "ridge_coefficients", "tree_feature_importance"))
        predictions = pd.concat([result.validation_predictions for result in results], ignore_index=True)
        predictions.to_csv(out / "predictions.csv", index=False)
        params = dict(zip(V_IDS, (result.selected_params for result in results), strict=True))
        write_json(out / "selected_params.json", params)
        write_json(out / "candidate_estimator_parameters.json", [row for result in results
                                                                  for row in result.estimator_parameters])
        hashes = {path.name: file_sha256(path) for path in sorted(out.iterdir())}
        write_json(out / "manifest.json", {
            "stage": "tune", "origin": "handoff", "validation_only": True, "source": PROXY_POOL,
            "source_limit": TIMING_LIMITATION, "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "predictions_sha256": hashes["predictions.csv"], "params": params, "pairs": PAIR_IDS, "fit_candidates": len(scores),
            "seed": config.seed, "candidate_budget_per_model": config.candidate_budget,
            "features_by_model": {model: list(COLUMNS if EXPERIMENTS[model].valuation else FEATURES) for model in V_IDS},
            "artifact_sha256": hashes, "runtime": runtime_info(),
        })
    LOG.info("Saved six matched validation runs and 48 candidates to %s", destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="stage")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--r1", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    prepare.add_argument("--handoff", type=Path, default=Path("handoff_xinshu/data"))
    prepare.add_argument("--fundamental", type=Path, default=Path("results/fundamental_features_v04"))
    prepare.add_argument("--out", type=Path, default=Path("results/valuation_validation_v04/prepared"))
    train = commands.add_parser("train")
    train.add_argument("--prepared", type=Path, default=Path("results/valuation_validation_v04/prepared"))
    train.add_argument("--out", type=Path, default=Path("results/valuation_validation_v04/tune"))
    args = parser.parse_args(argv)
    log = StringIO()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.StreamHandler(log)])
    if args.stage == "prepare":
        prepare_valuation(args.r1, args.handoff, args.fundamental, args.out)
    else:
        tune_valuation(args.prepared, args.out)
    (args.out / "run.log").write_text(log.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
