"""Score the already sealed fixed forecasts after separately authorized release."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.data import _load_table, file_sha256
from portfolio_fe.oos_evaluation import formal_pair_evaluation, formal_rank_ic
from portfolio_fe.models import PREDICTION_COLUMNS, _validate_ranked
from portfolio_fe.pipeline import output_directory, write_json

from .authorization import MODEL_SCOPES, REVIEW_DIR, checkpoint_review_fields, fixed_models, require_authorization
from .fixed_batch import DATE_COLUMNS, KEY, FixedBatch, _artifact_digests, _load_checkpoint
from .leakage import LABEL_COLUMNS, attach_ordinary_outcomes, read_panel


def _outcome_panel(pool, outcome_source, cutoff, *, valuation=False):
    if valuation:
        frame = attach_ordinary_outcomes(pool, outcome_source)
    else:
        frame = pool.merge(outcome_source[[*KEY, *LABEL_COLUMNS]], on=KEY, how="left",
                           validate="one_to_one", indicator=True)
        if not frame.pop("_merge").eq("both").all():
            raise ValueError("An eligible Raw stock-month lacks a corresponding outcome key.")
    _validate_ranked(frame)
    settled_labels = (
        frame["exit_date"].le(cutoff)
        & frame["label_known_date"].le(cutoff)
        & frame["rank_known_date"].le(cutoff)
        & frame["target_rank"].notna()
    )
    frame["forward_return"] = frame["forward_return"].where(settled_labels)
    return frame


def _check_forecasts(forecast, pools, config, *, model_scope="full"):
    if (
        set(forecast) != set(PREDICTION_COLUMNS)
        or forecast.duplicated(["model_id", "training_scheme", *KEY]).any()
        or not forecast["split"].eq("test").all()
        or not forecast["training_scheme"].eq("fixed").all()
        or not forecast["fit_date"].eq(pd.Timestamp(config.final_fit_date)).all()
        or not np.isfinite(forecast["prediction"].to_numpy(float)).all()
        or set(forecast["model_id"]) != set(fixed_models(model_scope))
    ):
        raise ValueError("The formal forecast bundle has invalid schema, keys, or batch metadata.")
    for model, rows in forecast.groupby("model_id", sort=False):
        actual = rows.loc[:, KEY].sort_values(KEY, ignore_index=True)
        expected = pools[EXPERIMENTS[model].pool].loc[:, KEY]
        pd.testing.assert_frame_equal(actual, expected)


SCORE_ARTIFACTS = {
    "monthly_prediction_metrics.csv", "prediction_summary.csv",
    "paired_rank_ic_monthly.csv", "paired_rank_ic_summary.csv",
    "preregistered_rank_ic_monthly.csv", "preregistered_rank_ic_summary.csv",
}


def _score_metadata(batch, prediction_manifest):
    return {
        "stage": "score_fixed",
        "origin": "sealed_mature_rank_ic_v2",
        "model_scope": batch.model_scope,
        **checkpoint_review_fields(batch.authorization),
        "prediction_manifest_sha256": file_sha256(batch.run / "predictions" / "manifest.json"),
        "predictions_sha256": prediction_manifest["predictions_sha256"],
        "phase14_input_sha256": batch.sources[2],
        "runtime": batch.current_runtime,
    }


def read_verified_monthly_ic(batch, score_dir, prediction_manifest):
    """Read only the sealed score for this batch and this already verified prediction manifest."""
    if score_dir.resolve() != (batch.run / "forecast_evaluation").resolve():
        raise ValueError("Forecast scores must belong to the same authorized batch.")
    _load_checkpoint(score_dir, _score_metadata(batch, prediction_manifest), SCORE_ARTIFACTS)
    return pd.read_csv(score_dir / "monthly_prediction_metrics.csv", parse_dates=DATE_COLUMNS,
                       float_precision="round_trip")


def score(batch):
    directory = batch.run / "predictions"
    manifest = _load_checkpoint(directory, batch.prediction_metadata(batch._fit_artifacts()),
                                batch.forecast_artifacts, exact_artifacts=True)
    destination = batch.run / "forecast_evaluation"
    metadata = _score_metadata(batch, manifest)
    if destination.exists():
        _load_checkpoint(destination, metadata, SCORE_ARTIFACTS)
        print(f"Verified existing forecast evaluation {destination}; skipped scoring.")
        return
    forecast = pd.read_csv(
        directory / "predictions.csv", parse_dates=["signal_date", "fit_date"], float_precision="round_trip",
    )
    cfg = batch.raw.config
    pools = batch._test_features()
    _check_forecasts(forecast, pools, cfg, model_scope=batch.model_scope)
    planned = pd.read_csv(batch.raw.prepared / "schedule.csv", parse_dates=DATE_COLUMNS)
    periods = planned.loc[planned.signal_date.dt.to_period("M").between(cfg.test_start, cfg.test_end), DATE_COLUMNS]
    benchmark = _load_table("benchmark_daily", batch.sources[1])
    cutoff = benchmark.date.max()
    if periods.exit_date.max() > cutoff:
        raise ValueError("The pinned calendar does not cover the final planned exit.")
    # Formal outcomes are first read here, after the action-specific approval.
    outcomes = read_panel(batch.raw.prepared / "panel_full.csv", [*KEY, *LABEL_COLUMNS])
    monthly_parts, summaries = [], []
    for pool_name, pool in pools.items():
        panel = _outcome_panel(pool, outcomes, cutoff, valuation=pool_name == "valuation")
        model_ids = {model for model in batch.model_ids if EXPERIMENTS[model].pool == pool_name}
        monthly, summary = formal_rank_ic(
            forecast.loc[forecast.model_id.isin(model_ids)], panel, periods, lags=cfg.hac_lags,
        )
        monthly_parts.append(monthly.assign(pool=pool_name))
        summaries.append(summary.assign(pool=pool_name))
    monthly = pd.concat(monthly_parts, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    episode, cohort = formal_pair_evaluation(periods, rank_ic=monthly, lags=cfg.hac_lags, model_scope=batch.model_scope)
    # Keep the earlier six-increment extract available to existing readers.
    # In the monthly table candidate/baseline contain observations, with IDs in separate columns.
    prior_families = {"H2": "pca", "H3": "valuation"}
    prior_episode = episode.loc[episode.family.isin(prior_families)].rename(columns={
        "difference": "rank_ic_difference",
    })
    prior_cohort = cohort.loc[cohort.family.isin(prior_families)].rename(columns={
        "candidate_id": "candidate", "baseline_id": "baseline", "holm_family_p": "holm_p_value",
    })
    prior_episode["family"] = prior_episode.family.map(prior_families)
    prior_cohort["family"] = prior_cohort.family.map(prior_families)
    with output_directory(destination) as out:
        tables = {
            "monthly_prediction_metrics.csv": monthly, "prediction_summary.csv": summary,
            "paired_rank_ic_monthly.csv": prior_episode, "paired_rank_ic_summary.csv": prior_cohort,
            "preregistered_rank_ic_monthly.csv": episode, "preregistered_rank_ic_summary.csv": cohort,
        }
        for path, table in tables.items():
            if not table.columns.is_unique:
                raise ValueError(f"Duplicate columns in forecast evaluation table: {path}")
            table.to_csv(out / path, index=False)
        write_json(out / "manifest.json", {
            **metadata, "authorization_sha256": batch.authorization["authorization_sha256"],
            "review_receipt_sha256": batch.authorization["review_receipt_sha256"],
            "outcome_cutoff": cutoff, "rank_ic_maturity": "exit, security label and eligible-pool rank",
            "decile_basis": "policy-verified replay only",
            "artifact_sha256": _artifact_digests(out),
        })
    print(f"Committed forecast evaluation to {destination}.")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, default=REVIEW_DIR)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="full")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    approval = require_authorization(
        args.authorization, args.review_dir, "score_fixed", run=run, models=fixed_models(args.model_scope),
        training_scheme="fixed", output_paths=(run / "forecast_evaluation",), model_scope=args.model_scope,
    )
    score(FixedBatch(run, approval))


if __name__ == "__main__":
    main()
