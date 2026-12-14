"""Verify the three frozen validation lineages without fitting or scoring models."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import pandas as pd

from portfolio_fe.config import EXPERIMENTS, StudyConfig, load_config
from portfolio_fe.data import REQUIRED_TABLES, file_sha256, identify_tables
from portfolio_fe.factor_engineering_study import load_r1_window
from portfolio_fe.features import FEATURES
from portfolio_fe.fundamental_handoff import _pool_audit
from portfolio_fe.models import MODEL_GRIDS, make_estimator
from portfolio_fe.pipeline import read_frame, read_json, verify_artifacts, write_json
from portfolio_fe.valuation_validation import COLUMNS, PAIR_IDS, PROXY_FILE, PROXY_POOL, TRACE_FILE, _fingerprints
from team_integration.scripts.pca_audit import check_forecasts, verify_selections


R1 = Path("results/real_data_prepared_v04_r1")
RAW = Path("results/raw_models_validation_v04/tune")
XINSHU = Path("team_contributions/Xinshu_Yu/2026-12-10")
PCA = XINSHU / "01_pca_r1/pca"
VALUATION = Path("results/valuation_validation_v04")
PCA_ACCEPTANCE = Path("results/team_integration/pca_validation/audit.json")
FUNDAMENTALS = Path("results/fundamental_features_v04")
R1_SHA256 = "48c80ac21cb6275f4867630d2dcaddb0d27d0cc454d6e9e0139d2b515089ab1b"
CONFIG = Path("configs/study.toml")
PHASE13_HASH_LIST = Path("results/team_integration/handoff_audit/original_sha256_recheck.csv")
PHASE13_HASH_LIST_SHA256 = "31bb348f4a6db164b94f089c849061db4d0127666b516c9dd137bc911e50a7ae"
PCA_ACCEPTANCE_SHA256 = "d1880f64130258e2e61c2af1d2bd07924cebedcffc722c3d7bb30be2c342353d"
FIT_CODE_MODULES = ("models.py", "config.py", "features.py", "metrics.py", "pipeline.py", "label_timing.py")


@dataclass(frozen=True)
class Archive:
    prepared: Path
    tuned: Path
    prepared_sha256: str
    selection_sha256: str
    ids: tuple[str, ...]


ARCHIVES = {
    "rui_raw": Archive(R1, RAW, R1_SHA256,
                        "90a045c58abb9671b60e98c0d411f1fc230ca9dc95f160944cd44c1c6a9ed6ae", ("M1", "M2", "M5")),
    "xinshu_pca": Archive(R1, PCA, R1_SHA256,
                          "49cd8f12c681742948ac6f02ed7cf7c91384225b8e149443f1ee0042e0cd0712", ("M3", "M4", "M6")),
    "ordinary_valuation": Archive(
        VALUATION / "prepared", VALUATION / "tune",
        "055801548ce19fb5406b03f68022162719f195240423e2916122e22dd1439dd0",
        "f7615ff920e1a74d2f92dc799e1609e7d46737f6932f7849d28bad45b7f71ca3",
        ("V1", "V2", "V3", "V4", "V5", "V6")),
}


@dataclass(frozen=True)
class FrozenWorkflow:
    name: str
    prepared: Path
    tuned: Path
    config: StudyConfig
    params: dict
    prepared_sha256: str
    selection_sha256: str
    input_sha256: dict

    def features(self, model_id: str) -> tuple[str, ...]:
        if model_id not in self.params:
            raise ValueError(f"{model_id} does not belong to {self.name}")
        return COLUMNS if EXPERIMENTS[model_id].valuation else FEATURES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned_json(path, digest):
    require(file_sha256(path) == digest, f"Frozen manifest digest differs: {path}")
    return read_json(path)


def _check_archive_sources(root, name, archived_sources, compatibility):
    workflow = ARCHIVES[name]
    current = {filename: file_sha256(root / "portfolio_fe" / filename) for filename in FIT_CODE_MODULES}
    changed = {
        filename: {"archived_sha256": archived_sources[filename], "current_sha256": digest}
        for filename, digest in current.items() if digest != archived_sources[filename]
    }
    if compatibility is None:
        require(not changed, f"{name}: frozen estimator/preprocess code changed: {sorted(changed)}. "
                "A new 06 archive compatibility review is required.")
        return
    require(isinstance(compatibility, dict)
            and compatibility.get("schema_version") == 1
            and compatibility.get("stage") == 14
            and compatibility.get("reviewed_by") == "06"
            and compatibility.get("decision") == "compatible"
            and compatibility.get("scope") == "frozen_validation_selection_reuse",
            "Invalid 06 archive compatibility review header.")
    archives = compatibility.get("archives")
    require(isinstance(archives, dict) and name in archives and set(archives) <= set(ARCHIVES),
            "06 archive compatibility review must enumerate the selected frozen workflows.")
    require(archives[name] == {
        "prepared_manifest_sha256": workflow.prepared_sha256,
        "selection_manifest_sha256": workflow.selection_sha256,
        "model_ids": list(workflow.ids),
        "source_changes": changed,
    }, f"{name}: 06 archive compatibility review does not match the frozen and current digests or model scope.")


def _check_selection_metadata(root, name, selection, params, config, compatibility=None):
    require(selection["origin"] == "handoff" and selection["stage"] == "tune"
            and selection["seed"] == config.seed and selection["candidate_budget_per_model"] == config.candidate_budget,
            f"{name}: selection origin, stage, seed, or budget differs")
    for model, parameters in params.items():
        require(parameters in MODEL_GRIDS[EXPERIMENTS[model].model_kind], f"{model}: parameters outside frozen grid")
    if name == "ordinary_valuation":
        expected = {model: list(COLUMNS if EXPERIMENTS[model].valuation else FEATURES) for model in params}
        require(selection["source"] == PROXY_POOL and selection["validation_only"] is True
                and selection["features_by_model"] == expected and selection["pairs"] == PAIR_IDS,
                "V selection must preserve the frozen ordinary proxy and per-model feature ordering")
    elif name == "rui_raw":
        require(selection["features"] == list(FEATURES), "Raw feature order differs")
    else:
        audit = pinned_json(root / PCA_ACCEPTANCE, PCA_ACCEPTANCE_SHA256)
        require(audit["status"] == "accepted" and audit["features"] == list(FEATURES)
                and audit["prepared_manifest_sha256"] == R1_SHA256
                and audit["pca_predictions_sha256"] == selection["predictions_sha256"]
                and audit["pca_variance_threshold"] == config.pca_variance,
                "Xinshu PCA acceptance no longer links this selection, r1 panel, and threshold")

    runtime = selection["runtime"]
    require(platform.python_version() == runtime["python"].split()[0], f"{name}: archived Python version differs")
    for package, expected in runtime["packages"].items():
        require(version(package) == expected, f"{name}: archive requires {package} {expected}")
    _check_archive_sources(root, name, runtime["source_sha256"], compatibility)


def _valuation_lineage(root, prepared, r1):
    upstream = prepared["upstream_sha256"]
    require(prepared["source"] == PROXY_POOL and prepared["valuation_input"] == (FUNDAMENTALS / PROXY_FILE).as_posix()
            and prepared["validation_only"] is True and prepared["test_outcome_rows_parsed"] == 0
            and prepared["model_input_order_baseline_and_augmented"] == [list(FEATURES), list(COLUMNS)],
            "Valuation preparation must be Rui's development-only ordinary proxy")
    require(upstream["r1_manifest"] == R1_SHA256
            and all(upstream[f] == r1["artifact_sha256"][f] for f in ("panel_full.csv", "schedule.csv"))
            and prepared["input_sha256"] == r1["input_sha256"], "Valuation base r1 lineage is incompatible")
    names = {
        "release_audit": "model_pair_sample_audit.csv",
        "release_manifest": "model_pair_manifest.json",
        "proxy_build_manifest": "compustat_sec_proxy_build_manifest.json",
        PROXY_FILE: PROXY_FILE,
        TRACE_FILE: TRACE_FILE,
        "fundamental_config.toml": "fundamental_config.toml",
    }
    verify_artifacts(root / FUNDAMENTALS, {filename: upstream[key] for key, filename in names.items()})
    require(prepared["component_lineage_audit"]["sha256"] == upstream[TRACE_FILE]
            and prepared["component_lineage_audit"]["source"] == "compustat_sec_proxy_ex_post_amounts",
            "Valuation component lineage differs from the frozen ordinary release")


def load_workflow(root: Path, name: str, *, compatibility=None) -> FrozenWorkflow:
    """Load pin-checked manifest parameters and verify artifacts. Never execute fitting."""
    root = root.resolve()
    if name not in ARCHIVES:
        raise ValueError(f"Unknown formal workflow: {name}")
    archive = ARCHIVES[name]
    prepared_dir, tuned = root / archive.prepared, root / archive.tuned
    prepared = pinned_json(prepared_dir / "manifest.json", archive.prepared_sha256)
    selection = pinned_json(tuned / "manifest.json", archive.selection_sha256)
    require(prepared["origin"] == "handoff" and prepared["stage"] == "prepare"
            and selection["prepared_manifest_sha256"] == archive.prepared_sha256,
            f"{name}: prepared manifest does not match its archived selection")
    require(tuple(selection["params"]) == archive.ids, f"{name}: formal model IDs or order differ")
    config = StudyConfig.from_dict(prepared["config"])
    require(config == load_config(root / CONFIG), f"{name}: study config differs from preparation")
    _check_selection_metadata(root, name, selection, selection["params"], config, compatibility)

    verify_artifacts(prepared_dir, prepared["artifact_sha256"])
    if name == "ordinary_valuation":
        r1 = pinned_json(root / R1 / "manifest.json", R1_SHA256)
        _valuation_lineage(root, prepared, r1)
    verify_artifacts(tuned, selection.get("artifact_sha256", {}))
    require(file_sha256(tuned / "predictions.csv") == selection["predictions_sha256"],
            f"{name}: frozen validation prediction artifact differs")
    return FrozenWorkflow(name, prepared_dir, tuned, config, selection["params"], archive.prepared_sha256,
                          archive.selection_sha256, prepared["input_sha256"])


def _verify_archive_inputs(root, workflows):
    handoff = identify_tables(root / "handoff_xinshu/data")
    observed = {key: file_sha256(handoff[key]) for key in REQUIRED_TABLES}
    require(all(workflow.input_sha256 == observed for workflow in workflows),
            "Normalized market input files no longer match frozen manifests")

    history = root / PHASE13_HASH_LIST
    require(file_sha256(history) == PHASE13_HASH_LIST_SHA256, "Phase 13 preserved inventory changed")
    hashes = pd.read_csv(history).set_index("path")
    paths = (
        [RAW / filename for filename in ("fit_audit.csv", "validation_scores.csv", "validation_monthly.csv",
                                         "candidate_estimator_parameters.json")]
        + [PCA / filename for filename in ("fit_audit.csv", "validation_monthly.csv", "validation_scores.csv",
                                           "pca_diagnostics.csv", "pca_loadings.csv")]
    )
    for path in paths:
        row = hashes.loc[path.as_posix()]
        require(row.unchanged and file_sha256(root / path) == row.sha256_after,
                f"Frozen validation evidence differs: {path.as_posix()}")

    accepted = pinned_json(root / PCA_ACCEPTANCE, PCA_ACCEPTANCE_SHA256)
    pca_archives = sorted((root / XINSHU / "originals").glob("*PCA*.zip"))
    require(len(pca_archives) == 1
            and file_sha256(pca_archives[0]) == accepted["pca_handoff_archive_sha256"],
            "Original Xinshu PCA ZIP differs")
    with ZipFile(pca_archives[0]) as source:
        for path in paths:
            if path.parent == PCA:
                require(source.read(f"pca/{path.name}") == (root / path).read_bytes(),
                        f"Unpacked Xinshu PCA artifact differs from original ZIP: {path.name}")
    frozen_r1 = root / "results/delivery/Xinshu_Validation_r1.zip"
    require(file_sha256(frozen_r1) == accepted["rui_frozen_archive_sha256"], "Original Rui cross-platform r1 ZIP differs")
    evidenced = {path.as_posix(): file_sha256(root / path)
                 for path in [*paths, CONFIG, PCA_ACCEPTANCE, PHASE13_HASH_LIST]}
    for path in (*pca_archives, frozen_r1, *(handoff[key] for key in REQUIRED_TABLES)):
        evidenced[path.relative_to(root).as_posix()] = file_sha256(path)
    return evidenced


def _windows(workflow):
    config = workflow.config
    if workflow.name != "ordinary_valuation":
        panel = workflow.prepared / "panel_full.csv"
        return (load_r1_window(panel, config.train_start, config.initial_train_end, "train"),
                load_r1_window(panel, config.validation_start, config.validation_end, "validation"))
    panel_path = workflow.prepared / "panel_valuation.csv"
    scopes = pd.read_csv(panel_path, usecols=["split"])["split"]
    require(set(scopes) == {"train", "validation"}, "V development panel contains out-of-scope rows")
    panel = read_frame(panel_path)
    audit = _pool_audit(panel, PROXY_POOL, config, FEATURES, COLUMNS)
    preserved = pd.read_csv(workflow.prepared / "model_pair_sample_audit.csv")
    actual = pd.DataFrame(audit)
    pd.testing.assert_frame_equal(actual, preserved[actual.columns], check_exact=True)
    sealed = pd.read_csv(workflow.prepared / "sample_fingerprints.csv",
                         parse_dates=["cutoff", "max_label_known_date", "max_rank_known_date"])
    pd.testing.assert_frame_equal(_fingerprints(panel, audit), sealed, check_exact=True)
    return tuple(panel.loc[panel.split.eq(split)].sort_values(["signal_date", "permno"], ignore_index=True)
                 for split in ("train", "validation"))


def _mature(rows, cutoff):
    return rows.loc[rows.eligible & rows.target_rank.notna() & rows.label_known_date.le(cutoff)
                    & rows.rank_known_date.le(cutoff) & rows.exit_date.le(cutoff)]


def _check_candidate_settings(workflow, fit_rows):
    path = workflow.tuned / "candidate_estimator_parameters.json"
    if not path.exists():
        require(workflow.name == "xinshu_pca", "Archived estimator candidate settings are missing")
        return "Derived from exact shared model code, config, fit size, and archived grid"
    expected = []
    for model in workflow.params:
        kind = EXPERIMENTS[model].model_kind
        for candidate, parameters in enumerate(MODEL_GRIDS[kind], 1):
            estimator = make_estimator(kind, parameters, fit_rows, workflow.config)
            expected.append({"model_id": model, "candidate": candidate, "grid_params": parameters,
                             "estimator_params": estimator.get_params(deep=False)})
    require(read_json(path) == expected, f"{workflow.name}: estimator parameter archive differs")
    return "All archived candidate estimators verified without fitting"


def _pca_archive(workflow):
    diagnostics = pd.read_csv(workflow.tuned / "pca_diagnostics.csv", float_precision="round_trip")
    loadings = pd.read_csv(workflow.tuned / "pca_loadings.csv", float_precision="round_trip")
    result = {}
    for model in workflow.params:
        retained = diagnostics.loc[diagnostics.model_id.eq(model)].sort_values("component")
        expected = retained.cumulative_variance_ratio.ge(workflow.config.pca_variance).idxmax()
        first = retained.loc[expected]
        require(len(retained) == len(FEATURES) and retained.phase.eq("initial").all()
                and retained.fit_date.eq(workflow.config.initial_fit_date).all()
                and retained.n_retained.eq(first.component).all()
                and retained.retained.eq(retained.component.le(first.component)).all()
                and first.cumulative_variance_ratio >= workflow.config.pca_variance
                and list(loadings.loc[loadings.model_id.eq(model) & loadings.component.eq(1), "feature"])
                == list(FEATURES), f"{model}: archived PCA calibration or feature order differs")
        result[model] = int(first.component), float(first.cumulative_variance_ratio)
    return result


def audit_workflows(root: Path) -> dict:
    root = root.resolve()
    workflows = [load_workflow(root, name) for name in ARCHIVES]
    evidence = _verify_archive_inputs(root, workflows)
    observed, matrix = {}, []
    r1_windows = _windows(workflows[0])
    for workflow in workflows:
        config = workflow.config
        train, validation = _windows(workflow) if workflow.name == "ordinary_valuation" else r1_windows
        fit, cutoff = pd.Timestamp(config.initial_fit_date), pd.Timestamp(config.final_fit_date)
        fixed_train = _mature(train, fit)
        eligible = validation.loc[validation.eligible]
        scored = _mature(validation, cutoff)
        ids = tuple(workflow.params)
        check_forecasts(workflow.tuned, ids, eligible, fit)
        samples, winners, _, _ = verify_selections(workflow.tuned, ids, fixed_train, eligible, scored,
                                                    fit, cutoff, config)
        checked = _check_candidate_settings(workflow, len(fixed_train))
        pca = _pca_archive(workflow) if workflow.name == "xinshu_pca" else {}
        selected = winners.set_index("model_id")
        observed[workflow.name] = {"models": list(ids), "samples": samples, "candidate_settings": checked,
                                   "validated_candidates": len(ids) * config.candidate_budget,
                                   "prepared_manifest_sha256": workflow.prepared_sha256,
                                   "selection_manifest_sha256": workflow.selection_sha256,
                                   "archived_pca": pca}
        for model in ids:
            spec, params = EXPERIMENTS[model], workflow.params[model]
            estimator = make_estimator(spec.model_kind, params, len(fixed_train), config)
            matrix.append({
                "model_id": model,
                "workflow": workflow.name,
                "origin": {"rui_raw": "Rui prior validation", "xinshu_pca": "Xinshu handoff, Phase 13 accepted",
                           "ordinary_valuation": "Rui ordinary Compustat Quarterly + SEC"}[workflow.name],
                "pool": PROXY_POOL if spec.pool == "valuation" else "r1_full",
                "model_kind": spec.model_kind,
                "ordered_features": "|".join(workflow.features(model)),
                "valuation_restatement_limitation": "possible ex-post amounts" if spec.pool == "valuation" else "",
                "validation_winner": int(selected.at[model, "candidate"]),
                "selected_grid_parameters": json.dumps(params, sort_keys=True),
                "validation_estimator_parameters": json.dumps(estimator.get_params(deep=False), sort_keys=True),
                "final_fit_estimator_rule": "alpha=n_mature_final*lambda" if spec.model_kind == "ridge"
                                           else "fixed selected and constructor parameters",
                "rng_seed": config.seed,
                "estimator_threads": estimator.get_params().get("n_jobs", "NA (Ridge solver)"),
                "pca_rule_final": "full SVD; no whitening; least dimension cumulative variance >=90%; train only"
                                  if spec.pca else "",
                "pca_validation_dimension": pca[model][0] if model in pca else "",
                "validation_training_rows": len(fixed_train),
                "validation_scored_rows": len(scored),
                "validation_key_sha256": samples["validation_prediction_sample_sha256"],
                "validation_tune_fit_sha256": samples["sample_sha256"],
                "final_fit_first_month": config.train_start,
                "final_fit_last_month": config.validation_end,
                "final_fit_cutoff": config.final_fit_date,
                "final_fit_2015_12": "include matured",
                "test_first_month": config.test_start,
                "test_last_month": config.test_end,
                "top_n": config.top_n,
                "weight_rule": "equal 2%; residual cash if fewer than 50",
                "cost_grid_bps": "|".join(map(str, config.cost_bps)),
                "principal_cost_bps": config.main_cost_bps,
                "prepared_manifest": (workflow.prepared / "manifest.json").relative_to(root).as_posix(),
                "selection_manifest": (workflow.tuned / "manifest.json").relative_to(root).as_posix(),
                "prepared_manifest_sha256": workflow.prepared_sha256,
                "selection_manifest_sha256": workflow.selection_sha256,
            })
        for directory in (workflow.prepared, workflow.tuned):
            manifest = read_json(directory / "manifest.json")
            names = {"manifest.json", *manifest.get("artifact_sha256", {})}
            names |= {"predictions.csv"} if manifest["stage"] == "tune" else set()
            for filename in names:
                path = directory / filename
                evidenced_path = path.relative_to(root).as_posix()
                evidence[evidenced_path] = file_sha256(path)
    evidence.update({(FUNDAMENTALS / filename).as_posix(): file_sha256(root / FUNDAMENTALS / filename)
                     for filename in ("model_pair_sample_audit.csv", "model_pair_manifest.json",
                                      "compustat_sec_proxy_build_manifest.json", PROXY_FILE, TRACE_FILE,
                                      "fundamental_config.toml")})
    evidence.update({f"portfolio_fe/{name}": file_sha256(root / "portfolio_fe" / name) for name in FIT_CODE_MODULES})
    return {"scope": "validation artifacts, metadata, input hashes; no fit, transform or test forecasts",
            "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib")}},
            "workflows": observed, "matrix": sorted(matrix, key=lambda row: row["model_id"]),
            "evidence_sha256": dict(sorted(evidence.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matrix = args.out / "Final_Experiment_Matrix.csv"
    receipt = args.out / "Manifest_Compatibility.json"
    if matrix.exists() or receipt.exists():
        raise FileExistsError("Manifest audit outputs already exist; choose a new --out.")
    audit = audit_workflows(args.root)
    pd.DataFrame(audit.pop("matrix")).to_csv(matrix, index=False, encoding="utf-8", lineterminator="\n")
    audit["matrix_sha256"] = file_sha256(matrix)
    write_json(receipt, audit)
    print(f"Verified {sum(len(w['models']) for w in audit['workflows'].values())} models and "
          f"{sum(w['validated_candidates'] for w in audit['workflows'].values())} frozen candidate records.")


if __name__ == "__main__":
    main()
