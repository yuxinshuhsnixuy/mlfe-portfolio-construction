"""Prepare canonical model panels, freeze parameters, and save predictions."""

from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
import logging
from pathlib import Path
import platform
from shutil import rmtree
import sys
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, RAW_IDS, StudyConfig, assign_split
from .data import KEY, data_quality, file_sha256, load_market, ordered_panel_rows
from .features import FEATURES, build_features, standardize_cross_section
from .label_timing import apply_label_timing_correction
from .models import predict_experiment, tune_experiment
from .returns import MarketEngine, attach_labels, build_schedule, rank_labels


LOG = logging.getLogger(__name__)
PREDICTION_KEY = ["model_id", "training_scheme", "signal_date", "permno"]


def _json_token(value):
    if value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def write_json(path, value):
    path.write_text(
        json.dumps(value, default=_json_token, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runtime_info(*, source_paths=None):
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")
    versions = {name: version(name) for name in packages}
    try:
        versions["pyarrow"] = version("pyarrow")
    except PackageNotFoundError:
        pass
    paths = Path(__file__).parent.glob("*.py") if source_paths is None else source_paths
    sources = {path.name: file_sha256(path) for path in sorted(paths)}
    return {
        "python": sys.version, "platform": platform.platform(),
        "packages": versions, "source_sha256": sources,
    }


@contextmanager
def output_directory(destination):
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Choose a new output directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        yield staging
        if destination.exists():
            raise FileExistsError(f"Output was created by another run: {destination}.")
        staging.rename(destination)
    finally:
        if staging.exists():
            rmtree(staging)


def _artifact_hashes(directory, names):
    return {name: file_sha256(directory / name) for name in names}


def verify_artifacts(directory, expected):
    for name, digest in expected.items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Artifact changed after creation: {directory / name}.")


def read_frame(path):
    frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""],
                        dtype={"gvkey": "string", "siccd": "string"})
    for column in ("signal_date", "entry_date", "exit_date", "fit_date", "label_known_date", "rank_known_date"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d")
    return frame


def _valuation_panel(panel, market, config):
    valuation = market.valuation
    combined = panel.merge(valuation, on=KEY, how="left", validate="one_to_one")
    calendar = pd.DatetimeIndex(market.benchmark.date)
    candidate = combined[["bm", "ep"]].notna().all(axis=1)
    timestamped = combined[["fiscal_period_end", "public_date", "available_date"]].notna().all(axis=1)
    reported = combined.loc[candidate & timestamped]
    next_day_index = calendar.searchsorted(reported.public_date, side="right")
    next_day = calendar.take(next_day_index.clip(max=len(calendar) - 1))
    timing = (
        reported.public_date.ge(reported.fiscal_period_end)
        & reported.available_date.eq(next_day)
        & (next_day_index < len(calendar))
        & reported.available_date.le(reported.signal_date)
        & (reported.signal_date - reported.fiscal_period_end).dt.days.between(0, config.valuation_max_age)
        & reported.gvkey.notna()
    )
    combined["valuation_eligible"] = False
    combined.loc[timing[timing].index, "valuation_eligible"] = True
    combined["valuation_exclusion"] = np.select(
        [~candidate, ~timestamped, ~combined.valuation_eligible, ~combined.eligible],
        ["missing_value", "missing_timing", "invalid_timing_or_identifier", "missing_raw_features"],
        default="",
    )
    combined["eligible"] = combined.eligible & combined.valuation_eligible
    raw = [f"raw_{name}" for name in FEATURES]
    shared = combined.loc[combined.eligible, raw + ["bm", "ep"]].copy()
    shared.columns = list(FEATURES) + ["bm_z", "ep_z"]
    scaled, constants = standardize_cross_section(
        shared, combined.loc[shared.index, "signal_date"], config.winsor_limits,
    )
    combined[shared.columns] = scaled
    combined = rank_labels(combined)
    return combined, constants


def prepare(data_dir: Path, destination: Path, config: StudyConfig, *, origin="handoff", input_reference=None):
    market = load_market(data_dir)
    quality = data_quality(market)
    schedule = build_schedule(
        market.benchmark, config.train_start, config.test_end, require_exchange_sessions=(origin == "handoff"),
    )
    scheduled_dates = pd.DatetimeIndex(schedule.signal_date)
    fitted_at = pd.DatetimeIndex([config.initial_fit_date, config.final_fit_date])
    if not fitted_at.isin(scheduled_dates).all():
        raise ValueError("Frozen fit dates must occur on scheduled market month ends.")
    if not schedule.signal_date.isin(market.universe.signal_date).all():
        raise ValueError("Universe is missing an entire scheduled signal month.")
    LOG.info("Computing historical features and shared labels.")
    feature_panel, coverage = build_features(market, config)
    feature_panel = feature_panel.loc[feature_panel.signal_date.isin(scheduled_dates)].reset_index(drop=True)
    coverage = coverage.loc[coverage.signal_date.isin(scheduled_dates)]
    engine = MarketEngine(market)
    panel = attach_labels(feature_panel, schedule, engine)
    timing_correction = apply_label_timing_correction(panel, market.events)
    panel["split"] = assign_split(panel.signal_date, config)
    tables = {"panel_full.csv": panel, "schedule.csv": schedule, "feature_coverage.csv": coverage}
    tables["label_coverage.csv"] = (
        panel.groupby(["split", "signal_date", "label_status"], dropna=False)
        .size().rename("rows").reset_index()
    )
    tables["label_review.csv"] = panel.loc[
        panel.eligible & (panel.forward_return.isna() | ~panel.exit_executable),
        KEY + ["entry_date", "exit_date", "entry_executable", "exit_executable",
               "label_status", "label_known_date", "rank_known_date"],
    ]
    if "delnextdt" in market.events:
        events = market.events.loc[market.events.delnextdt.gt(market.events.deldlydt),
                                   ["permno", "deldlydt", "delnextdt", "reconciliation_status"]].copy()
        annual_fit_dates = schedule.loc[
            schedule.signal_date.dt.month.eq(1) & schedule.signal_date.gt(pd.Timestamp(config.final_fit_date)),
            "signal_date",
        ]
        cuts = [*fitted_at, *annual_fit_dates]
        for cutoff in cuts:
            events[f"crosses_fit_{cutoff.date()}"] = events.deldlydt.le(cutoff) & events.delnextdt.gt(cutoff)
        tables["delisting_timing_review.csv"] = events
    if market.valuation is not None:
        valuation, constants = _valuation_panel(panel, market, config)
        tables["panel_valuation.csv"] = valuation
        tables["valuation_constants.csv"] = constants
        counts = valuation.groupby("signal_date").eligible.agg(["sum", "size"])
        counts = counts.rename(columns={"sum": "valuation_eligible", "size": "universe"})
        counts["full_eligible"] = panel.groupby("signal_date").eligible.sum()
        tables["valuation_coverage.csv"] = counts.reset_index()
    with output_directory(destination) as out:
        for name, frame in tables.items():
            frame.to_csv(out / name, index=False)
            if name in {"panel_full.csv", "panel_valuation.csv"}:
                with (out / name).open(encoding="utf-8-sig", newline="") as source:
                    ordered_panel_rows(source)
        input_hashes = {name: meta["sha256"] for name, meta in quality["tables"].items()}
        write_json(out / "data_quality.json", quality)
        write_json(out / "manifest.json", {
            "stage": "prepare", "origin": origin, "config": asdict(config),
            "input_dir": str(data_dir if input_reference is None else input_reference),
            "input_sha256": input_hashes,
            "artifact_sha256": _artifact_hashes(out, tables), "runtime": runtime_info(),
            "label_timing_corrections": [timing_correction] if timing_correction else [],
        })


def _load_panels(prepared, model_ids):
    manifest = read_json(prepared / "manifest.json")
    if manifest["stage"] != "prepare":
        raise ValueError("Use the output of prepare for --prepared.")
    verify_artifacts(prepared, manifest["artifact_sha256"])
    pools = {EXPERIMENTS[model_id].pool for model_id in model_ids}
    panels = {}
    for pool in sorted(pools):
        path = prepared / f"panel_{pool}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{pool} panel is unavailable. Check the corresponding handoff table.")
        panels[pool] = read_frame(path)
    return manifest, StudyConfig.from_dict(manifest["config"]), panels


def _experiment_args(panels, model_id, config):
    spec = EXPERIMENTS[model_id]
    columns = (*FEATURES, "bm_z", "ep_z") if spec.valuation else FEATURES
    return panels[spec.pool], {
        "model_id": model_id, "model_kind": spec.model_kind, "features": columns,
        "config": config, "pca": spec.pca,
    }


def _concat(frames):
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _write_diagnostics(directory, results, fields):
    for field in fields:
        frames = [getattr(result, field) for result in results]
        frame = _concat([frame for frame in frames if not frame.empty])
        if not frame.empty:
            frame.to_csv(directory / f"{field}.csv", index=False)


def tune(prepared, destination, model_ids, *, capture_diagnostics=False):
    manifest, config, panels = _load_panels(prepared, model_ids)
    if capture_diagnostics and set(model_ids) != set(RAW_IDS):
        raise ValueError("Raw validation diagnostics require M1, M2 and M5.")
    results, params, repeats = [], {}, {}
    for model_id in model_ids:
        LOG.info("Tuning %s on the validation fold", model_id)
        panel, kwargs = _experiment_args(panels, model_id, config)
        result = tune_experiment(
            panel, **kwargs, check_repeat=manifest["origin"] == "synthetic" and model_id == "M2",
            capture_diagnostics=capture_diagnostics,
        )
        results.append(result)
        params[model_id] = result.selected_params
        repeats[model_id] = result.repeat_max_abs_diff
    if capture_diagnostics:
        audit = _concat([result.fit_audit for result in results])
        for field in ("sample_sha256", "validation_sample_sha256", "validation_prediction_sample_sha256"):
            if audit[field].nunique() != 1:
                raise ValueError(f"The raw models use different rows according to {field}.")
        grids = [
            result.validation_monthly.loc[
                result.validation_monthly.selection_ic.notna(), ["candidate", "signal_date"]
            ].reset_index(drop=True) for result in results
        ]
        for grid in grids[1:]:
            pd.testing.assert_frame_equal(grids[0], grid)
    with output_directory(destination) as out:
        _write_diagnostics(out, results, (
            "validation_scores", "validation_monthly", "fit_audit",
            "ridge_diagnostics", "pca_diagnostics", "pca_loadings",
        ))
        if capture_diagnostics:
            _write_diagnostics(out, results, ("ridge_coefficients", "tree_feature_importance"))
            write_json(out / "candidate_estimator_parameters.json", [
                candidate for result in results for candidate in result.estimator_parameters
            ])
        predictions = _concat([result.validation_predictions for result in results])
        if predictions.duplicated(PREDICTION_KEY).any():
            raise ValueError("Duplicate validation prediction keys.")
        predictions.to_csv(out / "predictions.csv", index=False)
        write_json(out / "manifest.json", {
            "stage": "tune", "origin": manifest["origin"],
            "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "params": params, "repeat_max_abs_diff": repeats,
            "capture_raw_diagnostics": capture_diagnostics,
            "features": list(FEATURES) if capture_diagnostics else None,
            "seed": config.seed, "candidate_budget_per_model": config.candidate_budget,
            "predictions_sha256": file_sha256(out / "predictions.csv"), "runtime": runtime_info(),
        })


def predict(prepared, tuned, destination, *, annual=False):
    if read_json(prepared / "manifest.json").get("origin") != "synthetic":
        raise ValueError("Held-out forecasting requires the reviewed pre_oos_audit fixed or annual entry point.")
    frozen = read_json(tuned / "manifest.json")
    if frozen["stage"] != "tune" or frozen["prepared_manifest_sha256"] != file_sha256(prepared / "manifest.json"):
        raise ValueError("Frozen parameters must come from a tune run on this prepared panel.")
    model_ids = tuple(frozen["params"])
    manifest, config, panels = _load_panels(prepared, model_ids)
    frozen_models = frozen["runtime"]["source_sha256"]["models.py"]
    if frozen_models != file_sha256(Path(__file__).parent / "models.py"):
        raise ValueError("The model code changed after validation. Freeze a new tuning run first.")
    results = []
    for model_id in model_ids:
        LOG.info("Generating held-out predictions for %s", model_id)
        panel, kwargs = _experiment_args(panels, model_id, config)
        result = predict_experiment(
            panel, **kwargs, tuning=frozen["params"][model_id], annual=annual and model_id in RAW_IDS,
        )
        results.append(result)
    predictions = _concat([result.predictions for result in results])
    if predictions.duplicated(PREDICTION_KEY).any():
        raise ValueError("Duplicate held-out prediction keys.")
    with output_directory(destination) as out:
        predictions.to_csv(out / "predictions.csv", index=False)
        _write_diagnostics(out, results, ("fit_audit", "ridge_diagnostics", "pca_diagnostics", "pca_loadings"))
        write_json(out / "manifest.json", {
            "stage": "predict", "origin": manifest["origin"],
            "prepared_manifest_sha256": frozen["prepared_manifest_sha256"],
            "tuned_manifest_sha256": file_sha256(tuned / "manifest.json"),
            "predictions_sha256": file_sha256(out / "predictions.csv"), "runtime": runtime_info(),
        })
