"""Authorized annual Raw refits, using the sealed fixed bundle for the first year."""

import argparse
from pathlib import Path

import pandas as pd

from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES
from portfolio_fe.models import FitTrace, _predict, _refit_rows, _validated_panel, make_estimator
from portfolio_fe.pipeline import output_directory, write_json

from .authorization import MODEL_SCOPES, REVIEW_DIR, checkpoint_review_fields, require_authorization
from .fixed_batch import (
    DATE_COLUMNS, FEATURE_META, OUTCOME_COLUMNS, PREDICTION_KEY,
    FixedBatch, _artifact_digests, _forecast_panel, _load_checkpoint,
)
from .leakage import read_panel


RAW_IDS = ("M1", "M2", "M5")


def annual_windows(schedule, config):
    first = pd.Period(config.test_start, "M")
    last = pd.Period(config.test_end, "M")
    in_test = schedule.signal_date.dt.to_period("M").between(first, last)
    dates = schedule.loc[in_test, "signal_date"].sort_values(ignore_index=True)
    expected = pd.period_range(first, last, freq="M")
    if not pd.PeriodIndex(dates, freq="M").equals(expected) or first.month != 1:
        raise ValueError("Annual refits require the complete frozen monthly calendar from January.")
    for year in range(first.year + 1, last.year + 1):
        january = dates.loc[dates.dt.year.eq(year) & dates.dt.month.eq(1)].iloc[0]
        yield year, january, str(january.to_period("M") - 1)


def run_year(batch, year, cutoff, last_candidate, raw_rows, source_digest):
    destination = batch.run / "annual_checkpoints" / str(year)
    metadata = {
        "stage": "annual_raw_year",
        **checkpoint_review_fields(batch.authorization),
        "fixed_predictions_sha256": source_digest,
        "fit_date": cutoff.date().isoformat(),
        "last_candidate_month": last_candidate,
        "raw_panel_sha256": batch.sources[2]["raw_panel_sha256"],
        "selection_manifest_sha256": batch.raw.selection_sha256,
        "runtime": batch.current_runtime,
    }
    required = {"predictions.csv", "fit_audit.csv"}
    if destination.exists():
        _load_checkpoint(destination, metadata, required)
        return destination

    config = batch.raw.config
    history = read_panel(
        batch.raw.prepared / "panel_full.csv", [*FEATURE_META, *OUTCOME_COLUMNS, *FEATURES],
        last_signal_month=last_candidate,
    )
    history = _validated_panel(history, FEATURES, schedule=batch.schedule)
    rows = raw_rows.loc[raw_rows.signal_date.dt.year.eq(year)]
    if rows.empty:
        raise ValueError(f"No eligible Raw prediction rows in {year}.")
    trace = FitTrace()
    scores = []
    for model in RAW_IDS:
        train = _refit_rows(history, config.train_start, last_candidate, cutoff, model, "annual", trace)
        kind = EXPERIMENTS[model].model_kind
        estimator = make_estimator(kind, batch.raw.params[model], len(train), config)
        estimator.fit(train.loc[:, list(FEATURES)], train.target_rank.to_numpy())
        scores.append(_predict(estimator, rows.loc[:, list(FEATURES)], rows, model, cutoff, "test", "annual"))
    with output_directory(destination) as stage:
        pd.concat(scores, ignore_index=True).to_csv(stage / "predictions.csv", index=False)
        trace.fit_audit.to_csv(stage / "fit_audit.csv", index=False)
        write_json(stage / "manifest.json", {
            **metadata, "artifact_sha256": _artifact_digests(stage),
            "review_receipt_sha256": batch.authorization["review_receipt_sha256"],
            "authorization_sha256": batch.authorization["authorization_sha256"],
        })
    return destination


def read_predictions(path):
    return pd.read_csv(path, parse_dates=["signal_date", "fit_date"], float_precision="round_trip")


def run_annual(batch):
    paths = batch._fit_artifacts()
    fixed = batch.run / "predictions"
    fixed_metadata = batch.prediction_metadata(paths)
    _load_checkpoint(fixed, fixed_metadata, batch.forecast_artifacts, exact_artifacts=True)
    fixed_hash = file_sha256(fixed / "predictions.csv")
    metadata = {
        "stage": "annual_raw_predictions",
        "model_scope": batch.model_scope,
        **checkpoint_review_fields(batch.authorization),
        "fixed_predictions_sha256": fixed_hash,
        "fixed_prediction_manifest_sha256": file_sha256(fixed / "manifest.json"),
        "raw_selection_manifest_sha256": batch.raw.selection_sha256,
        "runtime": batch.current_runtime,
    }
    output = batch.run / "annual_predictions"
    if output.exists():
        _load_checkpoint(output, metadata, {"predictions.csv", "fit_audit.csv"})
        print(f"Verified existing annual forecast bundle {output}.")
        return

    config = batch.raw.config
    schedule = batch.schedule
    years = list(annual_windows(schedule, config))
    projected = read_panel(batch.raw.prepared / "panel_full.csv", [*FEATURE_META, *FEATURES])
    in_test = projected.signal_date.dt.to_period("M").between(config.test_start, config.test_end)
    rows = _forecast_panel(projected.loc[in_test], config, schedule, FEATURES)
    raw_fixed = read_predictions(fixed / "predictions.csv")
    raw_fixed = raw_fixed.loc[raw_fixed.model_id.isin(RAW_IDS)]
    if set(raw_fixed.model_id) != set(RAW_IDS) or not raw_fixed.training_scheme.eq("fixed").all():
        raise ValueError("The sealed fixed Raw bundle has inconsistent model or scheme keys.")
    first_year = pd.Period(config.test_start, "M").year
    first = raw_fixed.loc[raw_fixed.signal_date.dt.year.eq(first_year)].assign(training_scheme="annual")
    checkpoints = [run_year(batch, year, cutoff, limit, rows, fixed_hash) for year, cutoff, limit in years]
    forecasts = pd.concat(
        [first, *(read_predictions(path / "predictions.csv") for path in checkpoints)], ignore_index=True,
    )
    keys = ["model_id", "signal_date", "permno"]
    if forecasts.duplicated(PREDICTION_KEY).any() or not forecasts.split.eq("test").all():
        raise ValueError("Annual forecast keys or split are invalid.")
    pd.testing.assert_frame_equal(
        forecasts[keys].sort_values(keys, ignore_index=True),
        raw_fixed[keys].sort_values(keys, ignore_index=True),
        check_exact=True,
    )
    traces = [pd.read_csv(path / "fit_audit.csv") for path in checkpoints]
    fit_audit = pd.concat(traces, ignore_index=True)
    if len(fit_audit) != len(RAW_IDS) * len(years):
        raise ValueError("Unexpected number of annual model checkpoints.")
    with output_directory(output) as stage:
        forecasts.to_csv(stage / "predictions.csv", index=False)
        fit_audit.to_csv(stage / "fit_audit.csv", index=False)
        write_json(stage / "manifest.json", {
            **metadata, "annual_refits": len(fit_audit),
            "checkpoint_sha256": {path.name: file_sha256(path / "manifest.json") for path in checkpoints},
            "artifact_sha256": _artifact_digests(stage),
            "review_receipt_sha256": batch.authorization["review_receipt_sha256"],
            "authorization_sha256": batch.authorization["authorization_sha256"],
        })
    print(f"Committed annual forecasts to {output}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, default=REVIEW_DIR)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="full")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    approval = require_authorization(
        args.authorization, args.review_dir, "annual", run=run, models=RAW_IDS, training_scheme="annual",
        output_paths=(run / "annual_checkpoints", run / "annual_predictions"),
        model_scope=args.model_scope,
    )
    run_annual(FixedBatch(run, approval))


if __name__ == "__main__":
    main()
