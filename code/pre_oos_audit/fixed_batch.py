"""Fit or forecast one authorized cohort using its frozen workflows."""

import argparse
from dataclasses import asdict
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.data import file_sha256, identify_tables
from portfolio_fe.features import FEATURES
from portfolio_fe.models import (
    FitTrace,
    MODEL_GRIDS,
    _feature_transform,
    _predict,
    _refit_rows,
    _validated_panel,
    make_estimator,
)
from portfolio_fe.pipeline import output_directory, read_json, runtime_info, verify_artifacts, write_json
from portfolio_fe.returns import build_schedule
from portfolio_fe.trade_calendar import validate_holding_intervals

from .authorization import (
    MODEL_SCOPES, RELEASE_PATH, REVIEW_DIR, ROOT, checkpoint_review_fields, fixed_models, require_authorization,
    reviewed_portfolio_paths,
)


WORKFLOW_MODELS = {
    "rui_raw": ("M1", "M2", "M5"),
    "xinshu_pca": ("M3", "M4", "M6"),
    "ordinary_valuation": ("V1", "V2", "V3", "V4", "V5", "V6"),
}
KEY = ["signal_date", "permno"]
FEATURE_META = ["signal_date", "permno", "entry_date", "exit_date", "eligible"]
DATE_COLUMNS = ["signal_date", "entry_date", "exit_date"]
OUTCOME_COLUMNS = ["forward_return", "target_rank", "label_known_date", "rank_known_date"]
PREDICTION_KEY = ["model_id", "training_scheme", *KEY]
UNIVERSE_INPUT_DIR = Path("handoff_xinshu/data")


def read_raw_training(path, config):
    """Read only the bounded training slice and the fields needed by Model 1–6."""
    from .leakage import assert_calendar, read_panel

    fields = FEATURE_META + OUTCOME_COLUMNS + list(FEATURES)
    frame = read_panel(path, fields, last_signal_month=config.validation_end)
    train = frame.loc[frame.signal_date.dt.to_period("M").ge(config.train_start)]
    assert_calendar(train, config.train_start, config.validation_end)
    return train


def _expected_months(start, end):
    return pd.period_range(start, end, freq="M")


def _forecast_panel(frame, config, schedule, features):
    # Deliberately use a feature-only projection, even if the upstream API adds columns.
    columns = [*FEATURE_META, *features]
    forecast = frame.loc[:, columns].copy()
    for field in DATE_COLUMNS:
        forecast[field] = pd.to_datetime(forecast[field], format="%Y-%m-%d")
    if (
        forecast[FEATURE_META].isna().any().any()
        or forecast.duplicated(KEY).any()
        or not pd.api.types.is_bool_dtype(forecast.eligible)
    ):
        raise ValueError("Invalid signal-date eligibility or prediction keys.")
    months = forecast.signal_date.dt.to_period("M")
    if not months.between(config.test_start, config.test_end).all():
        raise ValueError("Forecast features fall outside the approved formal months.")
    validate_holding_intervals(forecast, schedule)
    eligible = forecast.loc[forecast.eligible].sort_values(KEY, ignore_index=True)
    monthly = pd.PeriodIndex(eligible.signal_date.dt.to_period("M").unique()).sort_values()
    if not monthly.equals(_expected_months(config.test_start, config.test_end)):
        raise ValueError("At least one formal month has no eligible forecast rows.")
    if not np.isfinite(eligible[list(features)].to_numpy(float)).all():
        raise ValueError("Eligible forecast features must be finite.")
    return eligible


def _matrix_digest(frame):
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8")
    identity = json.dumps(list(frame.columns), ensure_ascii=False).encode("utf-8")
    return sha256(identity + b"\n" + values.tobytes()).hexdigest()


def _features(model_id):
    return (*FEATURES, "bm_z", "ep_z") if EXPERIMENTS[model_id].valuation else FEATURES


def fit_model(panel, model_id, params, config, *, schedule=None):
    """Run the frozen fixed algorithm on training-only input, with an auditable transform."""
    if (
        not panel.signal_date.dt.to_period("M").between(config.train_start, config.validation_end).all()
        or panel.signal_date.empty
    ):
        raise ValueError("Final fit input contains an inadmissible signal month or no rows.")
    spec = EXPERIMENTS[model_id]
    if params not in MODEL_GRIDS[spec.model_kind]:
        raise ValueError(f"{model_id} is not using the frozen candidate grid.")
    columns = _features(model_id)
    panel = _validated_panel(panel, columns, schedule=schedule)
    trace = FitTrace()
    fit_date = pd.Timestamp(config.final_fit_date)
    sample = _refit_rows(panel, config.train_start, config.validation_end, fit_date, model_id, "final", trace)
    if (
        sample["exit_date"].gt(fit_date).any()
        or sample["label_known_date"].gt(fit_date).any()
        or sample["rank_known_date"].gt(fit_date).any()
    ):
        raise ValueError("A label or rank is unavailable at the approved final fit date.")
    transform, features = _feature_transform(
        sample, columns, spec.model_kind, spec.pca, config.pca_variance, trace,
    )
    estimator = make_estimator(spec.model_kind, params, len(sample), config)
    estimator.fit(features, sample.target_rank.to_numpy())
    return {"transform": transform, "estimator": estimator}, trace, _matrix_digest(sample)


def _artifact_digests(directory):
    return {p.name: file_sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}


def _load_checkpoint(directory, expected, required, *, exact_artifacts=False):
    manifest = read_json(directory / "manifest.json")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Cannot resume {directory}: {key} differs from the authorized batch.")
    artifacts = manifest.get("artifact_sha256", {})
    if not required <= set(artifacts) or any(Path(name).name != name for name in artifacts):
        raise ValueError(f"Invalid checkpoint artifact manifest: {directory}")
    if exact_artifacts and (set(artifacts) != required or {path.name for path in directory.iterdir()} != required | {"manifest.json"}):
        raise ValueError(f"The checkpoint files do not match the authorized output scope: {directory}")
    verify_artifacts(directory, artifacts)
    return manifest


class FixedBatch:
    def __init__(self, run, authorization, *, root=ROOT):
        self.root = root.resolve()
        self.run = run
        self.authorization = authorization
        self.model_scope = authorization.get("model_scope", "full")
        self.model_ids = fixed_models(self.model_scope)
        self.current_runtime = {**runtime_info(source_paths=reviewed_portfolio_paths(ROOT)), "joblib": joblib.__version__}

    @property
    def workflow_models(self):
        return {name: models for name, models in WORKFLOW_MODELS.items() if set(models) <= set(self.model_ids)}

    @property
    def forecast_artifacts(self):
        return {"predictions.csv", "valuation_pool.csv"} if self.model_scope == "full" else {"predictions.csv"}

    @cached_property
    def workflows(self):
        from .manifests import _verify_archive_inputs, load_workflow

        compatibility = self.authorization.get("archive_source_compatibility")
        workflows = {
            name: load_workflow(self.root, name, compatibility=compatibility) for name in self.workflow_models
        }
        _verify_archive_inputs(self.root, workflows.values())
        raw = workflows["rui_raw"]
        for name, workflow in workflows.items():
            if set(workflow.params) != set(WORKFLOW_MODELS[name]):
                raise ValueError(f"{name} is not the frozen formal model set.")
            if workflow.config != raw.config or workflow.input_sha256 != raw.input_sha256:
                raise ValueError(f"{name} has different split/cost settings or market inputs.")
            if any(tuple(workflow.features(model)) != tuple(_features(model)) for model in workflow.params):
                raise ValueError(f"{name} forecast feature order differs from the frozen selection.")
        for artifact in ("panel_full.csv", "schedule.csv"):
            if file_sha256(raw.prepared / artifact) != file_sha256(workflows["xinshu_pca"].prepared / artifact):
                raise ValueError(f"Raw and PCA use different {artifact}.")
        return workflows

    @property
    def raw(self):
        return self.workflows["rui_raw"]

    @property
    def valuation(self):
        return self.workflows["ordinary_valuation"]

    @cached_property
    def sources(self):
        benchmark = identify_tables(self.root / UNIVERSE_INPUT_DIR)["benchmark_daily"]
        benchmark_hash = file_sha256(benchmark)
        if benchmark_hash != self.raw.input_sha256["benchmark_daily"]:
            raise ValueError("The frozen benchmark hash changed.")
        hashes = {
            "benchmark_daily_sha256": benchmark_hash,
            "raw_panel_sha256": file_sha256(self.raw.prepared / "panel_full.csv"),
            "schedule_sha256": file_sha256(self.raw.prepared / "schedule.csv"),
        }
        valuation = None
        if self.model_scope == "full":
            manifest = read_json(self.valuation.prepared / "manifest.json")
            if manifest.get("source") != "compustat_sec_bm_ep_proxy":
                raise ValueError("The authorized valuation source must be the Ordinary Compustat + SEC proxy.")
            valuation = self.root / manifest["valuation_input"]
            value_hash = file_sha256(valuation)
            if value_hash != manifest["upstream_sha256"][valuation.name]:
                raise ValueError("The frozen Ordinary valuation proxy hash changed.")
            hashes["ordinary_valuation_input_sha256"] = value_hash
        return valuation, benchmark, hashes

    def model_metadata(self, workflow_name, model_id):
        workflow = self.workflows[workflow_name]
        return {
            "stage": "fit_fixed",
            "origin": "handoff",
            "model_scope": self.model_scope,
            "workflow": workflow_name,
            "model_id": model_id,
            "model_kind": EXPERIMENTS[model_id].model_kind,
            "selected_params": workflow.params[model_id],
            "feature_order": list(_features(model_id)),
            "pca": EXPERIMENTS[model_id].pca,
            "pca_threshold": workflow.config.pca_variance,
            "config": json.loads(json.dumps(asdict(workflow.config))),
            "runtime": self.current_runtime,
            **checkpoint_review_fields(self.authorization),
            "prepared_manifest_sha256": workflow.prepared_sha256,
            "selection_manifest_sha256": workflow.selection_sha256,
            "input_sha256": workflow.input_sha256,
            "phase14_input_sha256": self.sources[2],
        }

    @cached_property
    def schedule(self):
        _, path, _ = self.sources
        config = self.raw.config
        archived = pd.read_csv(self.raw.prepared / "schedule.csv", parse_dates=DATE_COLUMNS)
        benchmark = pd.read_csv(path, usecols=["date"], parse_dates=["date"])
        expected = build_schedule(
            benchmark, config.train_start, config.test_end, require_exchange_sessions=True,
        )
        if not archived.equals(expected):
            raise ValueError("Frozen schedule disagrees with the independently verified benchmark sessions.")
        return archived

    @cached_property
    def raw_training(self):
        return read_raw_training(self.raw.prepared / "panel_full.csv", self.raw.config)

    @cached_property
    def valuation_training(self):
        from .leakage import load_ordinary_final_training

        value, benchmark, _ = self.sources
        return load_ordinary_final_training(
            self.raw.prepared, self.valuation.prepared, value, benchmark, self.valuation.config,
        )

    def fit_fixed(self):
        self._check_fit_scope()
        for name, models in self.workflow_models.items():
            for model in models:
                metadata = self.model_metadata(name, model)
                destination = self.run / "fits" / model
                if destination.exists():
                    _load_checkpoint(destination, metadata, {"model.joblib", "fit_audit.csv"})
                    print(f"Verified existing checkpoint {model}; skipped fitting.")
                    continue
                panel = self.valuation_training if name == "ordinary_valuation" else self.raw_training
                bundle, trace, matrix_digest = fit_model(
                    panel, model, metadata["selected_params"], self.raw.config, schedule=self.schedule,
                )
                with output_directory(destination) as stage:
                    joblib.dump(bundle, stage / "model.joblib", compress=3)
                    for field in ("fit_audit", "pca_diagnostics", "pca_loadings", "ridge_diagnostics"):
                        frame = getattr(trace, field)
                        if not frame.empty:
                            frame.to_csv(stage / f"{field}.csv", index=False)
                    write_json(stage / "manifest.json", {
                        **metadata,
                        "review_receipt_sha256": self.authorization["review_receipt_sha256"],
                        "authorization_sha256": self.authorization["authorization_sha256"],
                        "training_matrix_sha256": matrix_digest,
                        "artifact_sha256": _artifact_digests(stage),
                    })
                print(f"Committed final fit checkpoint {model} to {destination}.")

    def _test_features(self):
        from .leakage import load_ordinary_test_features, read_panel

        config = self.raw.config
        schedule = self.schedule
        projected = read_panel(self.raw.prepared / "panel_full.csv", [*FEATURE_META, *FEATURES, "split"])
        raw = projected.loc[projected.signal_date.dt.to_period("M").between(config.test_start, config.test_end)]
        if not raw.split.eq("test").all():
            raise ValueError("Frozen Raw test months differ from the stored split.")
        pools = {"full": _forecast_panel(raw, config, schedule, FEATURES)}
        if self.model_scope == "full":
            value, benchmark, _ = self.sources
            valuation = load_ordinary_test_features(self.raw.prepared, value, benchmark, config)
            pools["valuation"] = _forecast_panel(valuation, config, schedule, (*FEATURES, "bm_z", "ep_z"))
        return pools

    def _check_fit_scope(self):
        directory = self.run / "fits"
        if not directory.exists():
            return
        for model in directory.iterdir():
            # Ignore only atomic staging directories, never committed model directories.
            if model.name.startswith("."):
                continue
            if model.name not in self.model_ids or read_json(model / "manifest.json").get("model_scope") != self.model_scope:
                raise ValueError("The fit directory belongs to a different model scope. Use a separate batch.")

    def _fit_artifacts(self):
        self._check_fit_scope()
        paths = {}
        for name, models in self.workflow_models.items():
            for model in models:
                directory = self.run / "fits" / model
                _load_checkpoint(directory, self.model_metadata(name, model), {"model.joblib", "fit_audit.csv"})
                paths[model] = directory
        return paths

    def prediction_metadata(self, paths):
        return {
            "stage": "predict_fixed",
            "origin": "handoff",
            "model_scope": self.model_scope,
            **checkpoint_review_fields(self.authorization),
            "fit_manifest_sha256": {model: file_sha256(path / "manifest.json") for model, path in paths.items()},
            "runtime": self.current_runtime,
            "phase14_input_sha256": self.sources[2],
            "workflows": {
                name: {
                    "prepared_manifest_sha256": self.workflows[name].prepared_sha256,
                    "selection_manifest_sha256": self.workflows[name].selection_sha256,
                    "input_sha256": self.workflows[name].input_sha256,
                    "model_ids": list(models),
                }
                for name, models in self.workflow_models.items()
            },
        }

    def predict_fixed(self):
        paths = self._fit_artifacts()
        destination = self.run / "predictions"
        metadata = self.prediction_metadata(paths)
        if destination.exists():
            _load_checkpoint(destination, metadata, self.forecast_artifacts, exact_artifacts=True)
            print(f"Verified existing prediction bundle {destination}; skipped scoring.")
            return
        pools = self._test_features()
        predictions = []
        fit_date = pd.Timestamp(self.raw.config.final_fit_date)
        for model, path in paths.items():
            # Only read our local immutable, hash-checked checkpoints.
            bundle = joblib.load(path / "model.joblib")
            rows = pools[EXPERIMENTS[model].pool]
            x = bundle["transform"].transform(rows)
            predictions.append(
                _predict(bundle["estimator"], x, rows, model, fit_date, "test", "fixed"),
            )
        forecasts = pd.concat(predictions, ignore_index=True)
        if forecasts.duplicated(PREDICTION_KEY).any():
            raise ValueError("The fixed batch contains duplicate forecast keys.")
        with output_directory(destination) as stage:
            forecasts.to_csv(stage / "predictions.csv", index=False)
            if self.model_scope == "full":
                pools["valuation"].loc[:, FEATURE_META].to_csv(stage / "valuation_pool.csv", index=False)
            digests = _artifact_digests(stage)
            valuation_metadata = {
                "valuation_pool_sha256": digests["valuation_pool.csv"],
                "formal_valuation_features_sha256": _matrix_digest(pools["valuation"]),
            } if self.model_scope == "full" else {}
            write_json(stage / "manifest.json", {
                **metadata,
                "review_receipt_sha256": self.authorization["review_receipt_sha256"],
                "authorization_sha256": self.authorization["authorization_sha256"],
                "predictions_sha256": digests["predictions.csv"],
                **valuation_metadata,
                "prediction_rows_by_model": forecasts.groupby("model_id").size().to_dict(),
                "artifact_sha256": digests,
            })
        print(f"Committed fixed batch forecasts to {destination}.")


def _run_path(path, root):
    path = path.resolve()
    allowed = (root / RELEASE_PATH).resolve()
    if path.parent != allowed:
        raise ValueError(f"Choose a separate child batch directory of {allowed}.")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit_fixed", "predict_fixed"))
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, default=REVIEW_DIR)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="full")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    output_name = "fits" if args.action == "fit_fixed" else "predictions"
    authorization = require_authorization(
        args.authorization, args.review_dir, args.action, run=run, models=fixed_models(args.model_scope),
        training_scheme="fixed", output_paths=(run / output_name,), model_scope=args.model_scope,
    )
    batch = FixedBatch(run, authorization)
    if args.action == "fit_fixed":
        batch.fit_fixed()
    else:
        batch.predict_fixed()


if __name__ == "__main__":
    main()
