"""Plan and run the development-only Feature Selection V2 model matrix."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .engineered_validation import ENG_FEATURES, _field_hash, _matrix_hash, _verify_prediction_keys
from .features import FEATURES
from .metrics import monthly_rank_ic
from .models import MODEL_GRIDS, _sample_fingerprint, make_estimator, tune_experiment
from .pipeline import _write_diagnostics, output_directory, read_frame, read_json, runtime_info, verify_artifacts, write_json


LOG = logging.getLogger(__name__)
ROOT = Path("results/feature_v2_validation_v04")
R1 = Path("results/real_data_prepared_v04_r1")
E_FEATURES = Path("results/factor_engineering_v04/final/features/engineered_features_train_validation.csv")
FROZEN = Path("results/comprehensive_factor_diagnostics_v04/feature_selection_v2/frozen_config.json")
MATRIX = "Feature_V2_Experiment_Matrix.csv"
KEY = ["signal_date", "permno"]
OUTCOMES = ("entry_date", "exit_date", "forward_return", "target_rank", "label_known_date", "rank_known_date")
AUDIT_FIELDS = ("sample_sha256", "validation_sample_sha256", "validation_prediction_sample_sha256")
FIT_TABLES = ("validation_scores", "validation_monthly", "fit_audit", "ridge_diagnostics",
              "ridge_coefficients", "tree_feature_importance")
CORE = ("mom_12_1", "idio_vol_252d", "avg_dollar_volume_21d", "beta_252d", "vol_stress_21_252",
        "sector_relative_6m_resid")
ORDINARY = ("ordinary_bm_z", "ordinary_ep_z")
SNAP_EP = ("snapshot_bm_z", "snapshot_ep_z")
SNAP_GP = ("snapshot_bm_z", "snapshot_gp_z")
KINDS = ("ridge", "random_forest", "lightgbm")

# Fields: identifier stem, cohort, feature list, recipe, group.
DESIGNS = (
    ("A", "full", CORE, "Core V2", "A"),
    ("B", "ordinary", (*CORE, *ORDINARY), "Core V2 + Ordinary BM/EP", "B"),
    ("C", "snapshot_ep", (*CORE, *SNAP_EP), "Core V2 + Snapshot BM/EP", "C"),
    ("D", "snapshot_gp", (*CORE, *SNAP_GP), "Core V2 + Snapshot BM/GP", "D"),
    ("FULL_RAW", "full", FEATURES, "Raw 13", ""),
    ("FULL_ENG", "full", ENG_FEATURES, "Engineered 8", ""),
    ("ORD_CORE", "ordinary", CORE, "Core V2", ""),
    ("ORD_RAW", "ordinary", (*FEATURES, "bm_z", "ep_z"), "Raw 13 + Ordinary BM/EP", ""),
    ("ORD_ENG", "ordinary", (*ENG_FEATURES, "bm_z", "ep_z"), "Engineered 8 + Ordinary BM/EP", ""),
    ("SEP_CORE", "snapshot_ep", CORE, "Core V2", ""),
    ("VINT_ORD", "vintage", (*CORE, *ORDINARY), "Core V2 + Ordinary BM/EP", ""),
    ("VINT_SNAP", "vintage", (*CORE, *SNAP_EP), "Core V2 + Snapshot BM/EP", ""),
    ("QTR_ORD", "vintage_same_quarters", (*CORE, *ORDINARY), "Core V2 + Ordinary BM/EP", ""),
    ("QTR_SNAP", "vintage_same_quarters", (*CORE, *SNAP_EP), "Core V2 + Snapshot BM/EP", ""),
    ("TRI_CORE", "snapshot_triple", CORE, "Core V2", ""),
    ("TRI_EP", "snapshot_triple", (*CORE, *SNAP_EP), "Core V2 + Snapshot BM/EP", ""),
    ("TRI_GP", "snapshot_triple", (*CORE, *SNAP_GP), "Core V2 + Snapshot BM/GP", ""),
    ("SGP_CORE", "snapshot_gp", CORE, "Core V2", ""),
)
ARCHIVES = {
    "FULL_RAW": ("raw_models_validation_v04", "raw_validation_backtest_v04_r1", ("M1", "M5", "M2")),
    "FULL_ENG": ("engineered_validation_v04", "engineered_validation_backtest_v04", ("E1", "E3", "E2")),
    "ORD_RAW": ("valuation_validation_v04", "valuation_validation_backtest_v04", ("V4", "V5", "V6")),
    "ORD_ENG": ("engineered_valuation_validation_v04", "engineered_valuation_backtest_v04", ("EV4", "EV5", "EV6")),
}
PAIRS = (
    ("core_minus_engineered", "full", "A", "FULL_ENG", "primary", "Core V2 minus Engineered 8"),
    ("ordinary_increment", "ordinary", "B", "ORD_CORE", "primary", "Ordinary BM/EP minus Core V2"),
    ("snapshot_ep_increment", "snapshot_ep", "C", "SEP_CORE", "primary", "Snapshot BM/EP minus Core V2"),
    ("snapshot_gp_increment", "snapshot_gp", "D", "SGP_CORE", "primary", "Snapshot BM/GP minus Core V2"),
    ("snapshot_minus_ordinary", "vintage", "VINT_SNAP", "VINT_ORD", "primary", "Snapshot minus Ordinary BM/EP"),
    ("gp_minus_ep", "snapshot_triple", "TRI_GP", "TRI_EP", "primary", "Snapshot BM/GP minus Snapshot BM/EP"),
    ("same_quarter_vintage", "vintage_same_quarters", "QTR_SNAP", "QTR_ORD", "sensitivity",
     "Snapshot minus Ordinary BM/EP (same fiscal quarters)"),
    ("core_minus_raw", "full", "A", "FULL_RAW", "descriptive", "Core V2 minus Raw 13"),
    ("core_ordinary_minus_raw_ordinary", "ordinary", "B", "ORD_RAW", "descriptive",
     "Core V2 plus Ordinary BM/EP minus Raw 13 plus Ordinary BM/EP"),
    ("core_ordinary_minus_eng_ordinary", "ordinary", "B", "ORD_ENG", "descriptive",
     "Core V2 plus Ordinary BM/EP minus Engineered 8 plus Ordinary BM/EP"),
    ("triple_ep_increment", "snapshot_triple", "TRI_EP", "TRI_CORE", "descriptive",
     "Snapshot BM/EP minus Core V2 on the BM/EP/GP pool"),
    ("triple_gp_increment", "snapshot_triple", "TRI_GP", "TRI_CORE", "descriptive",
     "Snapshot BM/GP minus Core V2 on the BM/EP/GP pool"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_matrix():
    return pd.DataFrame([
        {"comparison_id": name, "model_kind": kind, "cohort": cohort, "left_id": f"{left}{suffix}",
         "right_id": f"{right}{suffix}", "inference_family": family, "description": description}
        for name, cohort, left, right, family, description in PAIRS
        for suffix, kind in enumerate(KINDS, 1)
    ])


def model_samples(panel, config):
    ordered = panel.sort_values(KEY, ignore_index=True)
    require(ordered.split.isin(["train", "validation"]).all() and not ordered.duplicated(KEY).any(),
            "Only unique development stock-months are permitted.")
    masks = ordered.signal_date.dt.to_period("M")
    for split, start, end in (("train", config.train_start, config.initial_train_end),
                              ("validation", config.validation_start, config.validation_end)):
        require(masks.loc[ordered.split.eq(split)].between(pd.Period(start), pd.Period(end)).all(),
                f"{split}: signal outside the authorized window.")
    train = ordered.loc[ordered.eligible & ordered.split.eq("train")]
    val = ordered.loc[ordered.eligible & ordered.split.eq("validation")]
    fit_cutoff, score_cutoff = map(pd.Timestamp, (config.initial_fit_date, config.final_fit_date))
    fit = train.loc[train.target_rank.notna() & train.label_known_date.le(fit_cutoff)
                    & train.rank_known_date.le(fit_cutoff)]
    score = val.loc[np.isfinite(val.forward_return) & val.label_known_date.le(score_cutoff)
                    & val.rank_known_date.le(score_cutoff)]
    return fit, score, val


def fingerprints(samples, features):
    return [
        {"keys": _sample_fingerprint(rows), "outcomes": _field_hash(rows, OUTCOMES),
         "matrix": _matrix_hash(rows, features), "rows": len(rows), "months": rows.signal_date.nunique()}
        for rows in samples
    ]


def archive_source(prefix, archive_tune, frozen):
    manifest = read_json(archive_tune / "manifest.json")
    verify_artifacts(archive_tune, manifest.get("artifact_sha256", {}))
    if prefix == "FULL_RAW":
        parent = read_json(archive_tune.parent / "manifest.json")
        verify_artifacts(archive_tune.parent, {name: digest for name, digest in parent["artifact_sha256"].items()
                                              if name.startswith("tune/")})
    if prefix.startswith("FULL_"):
        prepared, table = R1, "panel_full.csv"
        # Bound pandas parsing to development rows. The helper checks the r1 hashes.
        from .factor_engineering_study import load_r1_window
        panel = pd.concat([
            load_r1_window(R1 / table, "2006-01", "2015-11", "train"),
            load_r1_window(R1 / table, "2016-01", "2019-11", "validation"),
        ], ignore_index=True)
        if prefix == "FULL_ENG":
            release = read_json(E_FEATURES.parents[1] / "manifest.json")
            verify_artifacts(E_FEATURES.parents[1], {"features/engineered_features_train_validation.csv":
                                                   release["artifacts_sha256"]["features/engineered_features_train_validation.csv"]})
            panel = panel.merge(read_frame(E_FEATURES)[KEY + list(ENG_FEATURES)], on=KEY, validate="one_to_one")
    else:
        prepared, table = archive_tune.parent / "prepared", "panel_valuation.csv"
        source = read_json(prepared / "manifest.json")
        verify_artifacts(prepared, {table: source["artifact_sha256"][table], "schedule.csv": source["artifact_sha256"]["schedule.csv"]})
        panel = read_frame(prepared / table)
    require(file_sha256(prepared / "manifest.json") == manifest["prepared_manifest_sha256"],
            "Archive prepared-input manifest differs.")
    names = ("manifest.json", "predictions.csv")
    for name in names:
        path = archive_tune / name
        require(file_sha256(path) == frozen["old_archives_sha256"][path.as_posix()],
                f"Stage 11 archive fingerprint changed: {path}.")
    require(file_sha256(archive_tune / "predictions.csv") == manifest["predictions_sha256"],
            "Archived predictions failed their manifest digest.")
    return manifest, panel


def validate_archive(row, current_samples, archive, config, runtime):
    manifest, archive_panel, tables, settings = archive
    old_id = row["archive_model_id"]
    features = json.loads(row["features"])
    archived_features = manifest.get("features_by_model", {}).get(old_id, manifest.get("features"))
    require(archived_features == features and manifest["seed"] == config.seed
            and manifest["candidate_budget_per_model"] == config.candidate_budget,
            "Archive feature order or candidate budget differs.")
    archived_runtime = manifest["runtime"]
    require(runtime["python"] == archived_runtime["python"]
            and runtime["packages"] == archived_runtime["packages"]
            and all(runtime["source_sha256"][key] == archived_runtime["source_sha256"][key]
                    for key in ("models.py", "features.py", "config.py", "metrics.py", "data.py", "pipeline.py")),
            "Archive model runtime or relevant source differs.")
    archive_samples = model_samples(archive_panel, config)
    require(fingerprints(archive_samples, features) == fingerprints(current_samples, features),
            "Archive matrix, labels/availability, execution dates or stock-months differ.")
    old_calendar = archive_panel.loc[archive_panel.split.eq("validation"), "signal_date"].drop_duplicates().sort_values()
    stored_calendar = tables["validation_monthly"].loc[
        tables["validation_monthly"].model_id.eq(old_id) & tables["validation_monthly"].candidate.eq(1), "signal_date"]
    require(np.array_equal(old_calendar.to_numpy(), stored_calendar.to_numpy()), "Archive validation calendar differs.")
    fit, score, val = current_samples
    audit = tables["fit_audit"].loc[tables["fit_audit"].model_id.eq(old_id)]
    require(len(audit) == 1 and audit.phase.item() == "initial" and audit.fit_date.item() == pd.Timestamp(config.initial_fit_date)
            and pd.Timestamp(audit.validation_score_cutoff.item()) == pd.Timestamp(config.final_fit_date)
            and all(audit[name].item() == _sample_fingerprint(rows) for name, rows in zip(AUDIT_FIELDS, current_samples)),
            "Archive fit audit differs.")
    predictions = tables["predictions"].loc[tables["predictions"].model_id.eq(old_id)]
    _verify_prediction_keys(predictions, [old_id], val, config)
    grid = MODEL_GRIDS[row["model_kind"]]
    expected_settings = [{"model_id": old_id, "candidate": i, "grid_params": params,
                          "estimator_params": make_estimator(row["model_kind"], params, len(fit), config).get_params()}
                         for i, params in enumerate(grid, 1)]
    require([x for x in settings if x["model_id"] == old_id] == expected_settings, "Archive estimator settings differ.")
    candidates = tables["validation_scores"].loc[tables["validation_scores"].model_id.eq(old_id)].sort_values("candidate")
    require(candidates.candidate.tolist() == list(range(1, 9)) and candidates.selected.sum() == 1
            and candidates.loc[candidates.mean_rank_ic.idxmax(), "selected"],
            "Archive selection differs from maximum mean IC with frozen tie breaks.")
    best = int(candidates.loc[candidates.selected, "candidate"].item())
    require(manifest["params"][old_id] == grid[best - 1], "Archive selected parameters differ.")
    observed = tables["validation_monthly"].loc[
        tables["validation_monthly"].model_id.eq(old_id) & tables["validation_monthly"].candidate.eq(best)]
    check = monthly_rank_ic(predictions.merge(score[KEY + ["forward_return"]], on=KEY, validate="one_to_one"),
                            date_grid=old_calendar)
    np.testing.assert_allclose(observed.rank_ic, check.rank_ic, rtol=0, atol=1e-13)


def load_prepared(root, cohort):
    prepared = root / "prepared" / cohort
    manifest = read_json(prepared / "manifest.json")
    verify_artifacts(prepared, manifest.get("artifact_sha256", {}))
    panel = read_frame(prepared / "panel_full.csv")
    config = StudyConfig.from_dict(manifest["config"])
    require(config.seed == 42 and config.candidate_budget == 8 and config.lightgbm_threads == 4,
            "Requested grid, seed and LightGBM threads are frozen.")
    return prepared, panel, config


def source_description(recipe):
    if "Snapshot" in recipe:
        return "r1 prices + historical monthly Snapshot"
    if "Ordinary" in recipe:
        return "r1 prices + ordinary Compustat + SEC"
    return "r1 prices"


def plan(root):
    frozen = read_json(FROZEN)
    require(tuple(frozen["plans"]["core"]) == CORE, "Frozen Core V2 feature order differs.")
    runtime = runtime_info()
    original = {}
    output = []
    samples_by_cohort = {}
    cache = {}
    for prefix, cohort, features, recipe, group in DESIGNS:
        if cohort not in samples_by_cohort:
            try:
                prepared, panel, config = load_prepared(root, cohort)
                samples_by_cohort[cohort] = model_samples(panel, config), config, file_sha256(prepared / "manifest.json")
            except (ValueError, FileNotFoundError) as error:
                if cohort != "vintage_same_quarters":
                    raise
                samples_by_cohort[cohort] = (), None, str(error)
        current_samples, config, prepared_sha = samples_by_cohort[cohort]
        for suffix, kind in enumerate(KINDS, 1):
            model_id = f"{prefix}{suffix}"
            row = {"model_id": model_id, "cohort": cohort, "recipe": recipe, "model_kind": kind, "group": group,
                   "role": "target" if group else "sensitivity" if prefix.startswith("QTR_") else "control",
                   "features": json.dumps(features), "source": source_description(recipe),
                   "archive_model_id": "", "archive_tune": "", "archive_replay": "",
                   "expected_new_fits": 8, "status": "new", "reason": "", "cached_from": "", "task_sha256": "",
                   "prepared_manifest_sha256": prepared_sha,
                   "train_mature_rows": len(current_samples[0]) if current_samples else 0,
                   "validation_mature_rows": len(current_samples[1]) if current_samples else 0,
                   "validation_prediction_rows": len(current_samples[2]) if current_samples else 0}
            if not current_samples or any(rows.empty for rows in current_samples):
                row.update(expected_new_fits=0, status="blocked", reason="No auditable train or validation sample.")
                output.append(row)
                continue
            details = fingerprints(current_samples, features)
            signature = sha256(json.dumps([kind, tuple(features), asdict(config), details], sort_keys=True).encode()).hexdigest()
            row["task_sha256"] = signature
            if prefix in ARCHIVES:
                old_tune, old_replay, ids = ARCHIVES[prefix]
                folder = Path("results", old_tune, "tune")
                row.update(archive_model_id=ids[suffix - 1], archive_tune=folder.as_posix(),
                           archive_replay=Path("results", old_replay).as_posix())
                try:
                    if prefix not in original:
                        manifest, preserved = archive_source(prefix, folder, frozen)
                        tables = {name: read_frame(folder / f"{name}.csv")
                                  for name in ("predictions", "fit_audit", "validation_monthly", "validation_scores")}
                        original[prefix] = (manifest, preserved, tables, read_json(folder / "candidate_estimator_parameters.json"))
                    validate_archive(row, current_samples, original[prefix], config, runtime)
                    row.update(status="archive", expected_new_fits=0, reason="Exact matched archive verified.")
                except (AssertionError, KeyError, FileNotFoundError, ValueError) as error:
                    row["reason"] = f"Refit required: {error!s}".splitlines()[0][:300]
            if row["status"] == "new" and signature in cache:
                row.update(status="cache", expected_new_fits=0, cached_from=cache[signature],
                           reason="Identical ordered matrices, labels, dates, forecast keys and model config.")
            if row["status"] in {"new", "archive"}:
                cache[signature] = model_id
            output.append(row)
    result = pd.DataFrame(output)
    require(not (root / MATRIX).exists(), "A frozen experiment matrix already exists in this directory.")
    result.to_csv(root / MATRIX, index=False)
    pair_matrix().to_csv(root / "Pair_Matrix.csv", index=False)
    write_json(root / "inference_protocol.json", {
        "selection": "Mean monthly validation Spearman Rank IC; existing deterministic grid tie rule.",
        "primary_families": {"monthly_rank_ic_difference": 18, "monthly_net_return_5bps_difference": 18},
        "newey_west_lags": 3, "confidence": 0.95, "two_sided": True, "multiplicity": "Holm per endpoint",
        "scope": "Same eligible and mature stock-months within each matched cohort. Same-quarter sensitivity separate.",
        "window": "Development only. Continuous verified settlement for net returns; no gap stitching.",
        "validation_selected": True, "matrix_sha256": file_sha256(root / MATRIX),
        "pair_matrix_sha256": file_sha256(root / "Pair_Matrix.csv"), "feature_freeze_sha256": file_sha256(FROZEN),
    })
    LOG.info("Frozen %d model tasks (new candidate fits %d target / %d additional), %s", len(result),
             result.loc[result.role.eq("target"), "expected_new_fits"].sum(),
             result.loc[result.role.ne("target"), "expected_new_fits"].sum(), result.status.value_counts().to_dict())


def use_results(row, folder, destination):
    old_id = row["archive_model_id"] if row["status"] == "archive" else row["cached_from"]
    model_id = row["model_id"]
    manifest = read_json(folder / "manifest.json")
    verify_artifacts(folder, manifest.get("artifact_sha256", {}))
    for name in ("predictions", *FIT_TABLES):
        path = folder / f"{name}.csv"
        if path.exists():
            dates = read_frame(path)
            dates.loc[dates.model_id.eq(old_id)].assign(model_id=model_id).to_csv(destination / path.name, index=False)
    selected = manifest["params"][old_id]
    grid = read_json(folder / "candidate_estimator_parameters.json")
    write_json(destination / "candidate_estimator_parameters.json",
               [dict(item, model_id=model_id) for item in grid if item["model_id"] == old_id])
    return selected


def run_model(row, prepared_panel, samples, config, root):
    model_id = row["model_id"]
    job = root / "fits" / model_id
    if job.exists():
        manifest = read_json(job / "manifest.json")
        require(manifest["task_sha256"] == row["task_sha256"], f"Stale model checkpoint for {model_id}.")
        verify_artifacts(job, manifest["artifact_sha256"])
        return
    with output_directory(job) as out:
        if row["status"] == "archive":
            params = use_results(row, Path(row["archive_tune"]), out)
            fits = 0
        elif row["status"] == "cache":
            params = use_results(row, root / "fits" / row["cached_from"], out)
            fits = 0
        else:
            result = tune_experiment(prepared_panel, model_id=model_id, model_kind=row["model_kind"],
                                     features=json.loads(row["features"]), config=config, capture_diagnostics=True)
            params = result.selected_params
            _write_diagnostics(out, [result], FIT_TABLES)
            result.validation_predictions.to_csv(out / "predictions.csv", index=False)
            write_json(out / "candidate_estimator_parameters.json", result.estimator_parameters)
            fits = len(result.validation_scores)
        _verify_prediction_keys(read_frame(out / "predictions.csv"), [model_id], samples[2], config)
        audit = read_frame(out / "fit_audit.csv")
        require(all(audit[field].item() == _sample_fingerprint(sample) for field, sample in zip(AUDIT_FIELDS, samples)),
                f"{model_id}: unexpected sample used in fit or scoring.")
        counts = read_frame(out / "validation_scores.csv")
        require(len(counts) == 8 and counts.selected.sum() == 1, f"{model_id}: candidate budget changed.")
        write_json(out / "manifest.json", {
            "stage": "feature_v2_model", "model_id": model_id, "params": {model_id: params}, "new_fits": fits,
            "split": "validation", "task_sha256": row["task_sha256"], "fit_source": row["status"],
            "archive_model_id": row["archive_model_id"], "archive_tune": row["archive_tune"],
            "archive_predictions_sha256": file_sha256(Path(row["archive_tune"]) / "predictions.csv")
            if row["status"] == "archive" else None,
            "sample_fingerprints": fingerprints(samples, json.loads(row["features"])),
            "artifact_sha256": {path.name: file_sha256(path) for path in out.iterdir()},
        })


def publish(root, cohort, rows, runtime):
    destination = root / "tune" / cohort
    if destination.exists():
        manifest = read_json(destination / "manifest.json")
        verify_artifacts(destination, manifest["artifact_sha256"])
        return
    folders = [root / "fits" / model_id for model_id in rows.model_id]
    manifests = [read_json(path / "manifest.json") for path in folders]
    with output_directory(destination) as out:
        for name in ("predictions", *FIT_TABLES):
            frames = [read_frame(path / f"{name}.csv") for path in folders if (path / f"{name}.csv").exists()]
            if frames:
                pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
        parameters = {key: params for manifest in manifests for key, params in manifest["params"].items()}
        write_json(out / "selected_params.json", parameters)
        write_json(out / "candidate_estimator_parameters.json",
                   [parameters for path in folders for parameters in read_json(path / "candidate_estimator_parameters.json")])
        artifacts = {path.name: file_sha256(path) for path in out.iterdir()}
        write_json(out / "manifest.json", {
            "stage": "tune", "experiment": "feature_v2", "validation_only": True, "cohort": cohort,
            "prepared_manifest_sha256": rows.prepared_manifest_sha256.iloc[0],
            "predictions_sha256": artifacts["predictions.csv"], "params": parameters,
            "new_fits": sum(x["new_fits"] for x in manifests), "fit_candidates": len(rows) * 8,
            "seed": 42, "candidate_budget_per_model": 8, "runtime": runtime,
            "features_by_model": {row.model_id: json.loads(row.features) for row in rows.itertuples(index=False)},
            "archive_reuse": rows.loc[rows.status.eq("archive"), ["model_id", "archive_model_id", "archive_tune",
                                                                "archive_replay"]].to_dict("records"),
            "artifact_sha256": artifacts,
        })
    LOG.info("Published model cohort %s (%d models)", cohort, len(rows))


def train(root, workers, cohorts=None):
    protocol = read_json(root / "inference_protocol.json")
    require(protocol["matrix_sha256"] == file_sha256(root / MATRIX), "Frozen experiment matrix changed.")
    rows = pd.read_csv(root / MATRIX, keep_default_na=False)
    rows = rows.loc[rows.status.ne("blocked")]
    if cohorts:
        rows = rows.loc[rows.cohort.isin(cohorts)]
    runtime = runtime_info()
    loaded = {}
    for cohort, group in rows.groupby("cohort", sort=False):
        prepared, panel, config = load_prepared(root, cohort)
        require(group.prepared_manifest_sha256.eq(file_sha256(prepared / "manifest.json")).all(),
                f"{cohort} input manifest changed after planning.")
        loaded[cohort] = panel, model_samples(panel, config), config
    remaining = rows.groupby("cohort").size().to_dict()
    tasks = rows.to_dict("records")
    priority = {name: index for index, name in enumerate(
        ("full", "ordinary", "snapshot_ep", "snapshot_gp", "vintage", "snapshot_triple", "vintage_same_quarters"))}
    tasks.sort(key=lambda row: (priority[row["cohort"]], row["model_kind"] != "random_forest"))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_model, row, *loaded[row["cohort"]], root): row
                   for row in tasks if row["status"] != "cache"}
        for future in as_completed(futures):
            row = futures[future]
            future.result()
            cohort = row["cohort"]
            remaining[cohort] -= 1
            if remaining[cohort] == 0:
                publish(root, cohort, rows.loc[rows.cohort.eq(cohort)], runtime)
    for row in (task for task in tasks if task["status"] == "cache"):
        cohort = row["cohort"]
        run_model(row, *loaded[cohort], root)
        remaining[cohort] -= 1
        if remaining[cohort] == 0:
            publish(root, cohort, rows.loc[rows.cohort.eq(cohort)], runtime)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cohort", action="append")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "plan":
        plan(args.root)
    else:
        train(args.root, args.workers, args.cohort)


if __name__ == "__main__":
    main()
