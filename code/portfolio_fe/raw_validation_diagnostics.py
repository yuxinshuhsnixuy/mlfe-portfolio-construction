"""Evaluate already selected raw-model forecasts on the validation fold."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_IDS, StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean, prediction_metrics
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json


def monthly_risk_free(schedule, benchmark):
    """Compound the daily cash return from the close after entry through exit."""
    daily = benchmark.set_index("date", verify_integrity=True).sort_index()["rf_ret"]
    rows = []
    for signal, entry, exit_ in schedule[HOLDING_KEYS].itertuples(index=False, name=None):
        if entry >= exit_ or entry not in daily.index or exit_ not in daily.index:
            raise ValueError("The risk-free calendar must cover both holding endpoints.")
        holding_days = daily.loc[entry:exit_].iloc[1:]
        if not np.isfinite(holding_days).all() or holding_days.lt(-1).any():
            raise ValueError("Invalid daily risk-free return inside a validation interval.")
        rows.append((signal, entry, exit_, len(holding_days), float((1 + holding_days).prod() - 1)))
    return pd.DataFrame(rows, columns=HOLDING_KEYS + ["cash_holding_days", "rf_return"])


def _window(frame, config):
    return frame.loc[frame.signal_date.dt.to_period("M").between(
        pd.Period(config.validation_start, "M"), pd.Period(config.validation_end, "M")
    )].copy()


def _key_hash(frame, columns):
    rows = frame.loc[:, columns].drop_duplicates().sort_values(columns)
    return sha256(rows.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode()).hexdigest()


def _aligned_inputs(predictions, panel, schedule, config):
    periods = _window(schedule, config).sort_values("signal_date")
    dates = pd.DatetimeIndex(periods.signal_date)
    if not dates.to_period("M").equals(pd.period_range(config.validation_start, config.validation_end, freq="M")):
        raise ValueError("The validation calendar must contain one signal in every configured month.")
    validation = _window(panel, config)
    if not (validation["split"].eq("validation").fillna(False).all()
            and validation[FORECAST_KEYS].notna().all().all()
            and not validation.duplicated(FORECAST_KEYS).any()
            and pd.api.types.is_bool_dtype(validation.eligible)
            and validation.eligible.notna().all()):
        raise ValueError("The validation panel has invalid split metadata, keys or eligibility.")
    panel_periods = validation[HOLDING_KEYS].drop_duplicates().sort_values("signal_date").reset_index(drop=True)
    if not panel_periods.equals(periods[HOLDING_KEYS].reset_index(drop=True)):
        raise ValueError("The validation panel and schedule have different holding dates.")
    eligible = validation.loc[validation.eligible].copy()
    if eligible.signal_date.nunique() != len(dates):
        raise ValueError("Every validation month must have an eligible forecast cross-section.")
    required_fit_date = pd.Timestamp(config.initial_fit_date)
    if not (predictions.model_id.isin(RAW_IDS).all()
            and set(predictions.model_id) == set(RAW_IDS)
            and predictions.training_scheme.eq("fixed").fillna(False).all()
            and predictions["split"].eq("validation").fillna(False).all()
            and predictions.fit_date.eq(required_fit_date).all()
            and np.isfinite(predictions.prediction).all()
            and not predictions.duplicated(["model_id", *FORECAST_KEYS]).any()):
        raise ValueError("Expected complete fixed validation forecasts for M1, M2 and M5.")
    eligible_keys = pd.MultiIndex.from_frame(eligible[FORECAST_KEYS]).sort_values()
    if any(
        not pd.MultiIndex.from_frame(scores[FORECAST_KEYS]).sort_values().equals(eligible_keys)
        for _, scores in predictions.groupby("model_id")
    ):
        raise ValueError("The three models must forecast exactly the same eligible keys.")
    cutoff = pd.Timestamp(config.final_fit_date)
    if not (required_fit_date <= dates.min() and periods.exit_date.le(cutoff).all()):
        raise ValueError("Validation signals or exits fall outside the fit/scoring information window.")
    mature = eligible.label_known_date.le(cutoff) & eligible.rank_known_date.le(cutoff)
    verified = eligible.loc[mature & np.isfinite(eligible.forward_return)]
    if verified.empty or not verified.target_rank.between(0, 1).fillna(False).all():
        raise ValueError("Mature scoring labels must have corresponding rank targets.")
    if not (verified.label_known_date.ge(verified.exit_date).all()
            and verified.rank_known_date.ge(verified.label_known_date).all()):
        raise ValueError("A scoring label or its rank predates availability.")
    eligible["forward_return"] = eligible.forward_return.where(mature)
    eligible["holding_return"] = eligible.holding_return.mask(eligible.label_known_date.gt(cutoff))
    return eligible, periods, verified


def _score_comparison(predictions, top_n):
    score_rows, pairs, all_three = [], [], []
    for date, group in predictions.groupby("signal_date", sort=True):
        scores = group.pivot(index="permno", columns="model_id", values="prediction").sort_index()
        correlations = scores.rank(method="average").corr()
        selected = {}
        for model in RAW_IDS:
            values = scores[model]
            # The index is PERMNO order and the stable sort carries it into ties.
            selected[model] = set(values.sort_values(ascending=False, kind="stable").head(top_n).index)
            score_rows.append({
                "signal_date": date, "model_id": model, "prediction_rows": len(values),
                "prediction_unique": values.nunique(), "prediction_std": values.std(ddof=1),
                "prediction_min": values.min(), "prediction_max": values.max(),
            })
        for a, b in combinations(RAW_IDS, 2):
            overlap = len(selected[a] & selected[b])
            slots = len(selected[a])
            pairs.append({
                "signal_date": date, "model_a": a, "model_b": b, "prediction_rows": len(scores),
                "prediction_spearman": correlations.at[a, b], "top50_slots": slots,
                "top50_overlap_count": overlap, "top50_overlap_fraction": overlap / slots,
            })
        shared = len(set.intersection(*selected.values()))
        all_three.append({
            "signal_date": date, "top50_slots": slots, "top50_intersection_count": shared,
            "top50_intersection_fraction": shared / slots,
        })
    pair_monthly = pd.DataFrame(pairs)
    pair_summary = pair_monthly.groupby(["model_a", "model_b"], sort=False).agg(
        mean_prediction_spearman=("prediction_spearman", "mean"),
        std_prediction_spearman=("prediction_spearman", "std"),
        spearman_months=("prediction_spearman", "count"),
        mean_top50_overlap_count=("top50_overlap_count", "mean"),
        mean_top50_overlap_fraction=("top50_overlap_fraction", "mean"),
        overlap_months=("top50_overlap_fraction", "count"),
    ).reset_index()
    return pd.DataFrame(score_rows), pair_monthly, pair_summary, pd.DataFrame(all_three)


def _paired_ic(monthly, hac_lags):
    values = monthly.pivot(index="signal_date", columns="model_id", values="rank_ic").sort_index()
    rows = []
    for baseline, comparison in combinations(RAW_IDS, 2):
        stats = hac_mean(values[comparison] - values[baseline], values.index, lags=hac_lags)
        rows.append({
            "baseline_model_id": baseline, "comparison_model_id": comparison,
            "mean_rank_ic_difference": stats["mean"],
            "rank_ic_difference_hac_se": stats["hac_se"], "rank_ic_difference_hac_t": stats["t_stat"],
            "rank_ic_difference_months": stats["observations"], "hac_lags": stats["hac_lags"],
        })
    return pd.DataFrame(rows)


def write_raw_validation_diagnostics(result_dir, predictions, validation_panel, schedule, benchmark, config):
    """Write sample, rank, decile, and pairwise diagnostics without model fitting."""
    eligible, periods, verified = _aligned_inputs(predictions, validation_panel, schedule, config)
    rf = monthly_risk_free(periods, benchmark)
    monthly, overall = prediction_metrics(
        predictions, eligible, rf_monthly=rf, hac_lags=config.hac_lags, date_grid=periods.signal_date
    )
    monthly = monthly.sort_values(["model_id", "signal_date"], ignore_index=True)
    monthly["selection_rank_ic"] = monthly.rank_ic.mask(monthly.status.eq("constant_prediction"), 0.0)
    monthly["cumulative_rank_ic"] = monthly.groupby("model_id").rank_ic.cumsum()
    monthly["positive_ic"] = monthly.rank_ic.gt(0).where(monthly.rank_ic.notna()).astype(float)
    monthly["year"] = monthly.signal_date.dt.year
    annual = monthly.groupby(["model_id", "year"], sort=True).agg(
        months=("rank_ic", "size"),
        rank_ic_mean=("rank_ic", "mean"),
        rank_ic_std=("rank_ic", "std"),
        rank_ic_months=("rank_ic", "count"),
        selection_rank_ic_mean=("selection_rank_ic", "mean"),
        positive_ic_ratio=("positive_ic", "mean"),
        decile_spread_mean=("decile_spread", "mean"),
        decile_spread_months=("decile_spread", "count"),
    ).reset_index()
    score_monthly, pair_monthly, pair_summary, top50_threeway = _score_comparison(predictions, config.top_n)
    overall = overall.merge(monthly.groupby("model_id").agg(
        rank_ic_std=("rank_ic", "std"),
        positive_ic_ratio=("positive_ic", "mean"),
        selection_rank_ic_mean=("selection_rank_ic", "mean"),
        selection_scoring_months=("selection_rank_ic", "count"),
    ).reset_index(), on="model_id", validate="1:1")
    overall = overall.merge(score_monthly.groupby("model_id").agg(
        mean_monthly_prediction_std=("prediction_std", "mean"),
        min_monthly_prediction_unique=("prediction_unique", "min"),
        mean_monthly_prediction_unique=("prediction_unique", "mean"),
    ).reset_index(), on="model_id", validate="1:1")
    scored_dates = [_key_hash(group.loc[group.selection_rank_ic.notna()], ["signal_date"])
                    for _, group in monthly.groupby("model_id")]
    if len(set(scored_dates)) != 1:
        raise ValueError("The three models must have the same selection scoring dates.")
    known = verified[["label_known_date", "rank_known_date"]].max()
    audit = pd.DataFrame([{
        "model_id": model, "scoring_cutoff": pd.Timestamp(config.final_fit_date),
        "prediction_rows": len(scores), "verified_scoring_rows": len(verified),
        "prediction_keys_sha256": _key_hash(scores, FORECAST_KEYS),
        "verified_scoring_keys_sha256": _key_hash(verified, FORECAST_KEYS),
        "selection_dates_sha256": scored_dates[0],
        "max_label_known_date": known.label_known_date, "max_rank_known_date": known.rank_known_date,
    } for model, scores in predictions.groupby("model_id", sort=True)])
    tables = {
        "validation_selected_monthly": monthly, "validation_selected_summary": overall,
        "validation_selected_annual": annual, "prediction_pair_monthly": pair_monthly,
        "prediction_pair_summary": pair_summary, "prediction_score_monthly": score_monthly,
        "prediction_top50_threeway": top50_threeway,
        "validation_risk_free": rf, "validation_sample_audit": audit,
        "validation_paired_ic": _paired_ic(monthly, config.hac_lags),
    }
    for name, frame in tables.items():
        frame.to_csv(result_dir / f"{name}.csv", index=False)
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="Override the input location while retaining its hash.")
    args = parser.parse_args(argv)
    prepared_file = args.prepared / "manifest.json"
    tuned_file = args.tuned / "manifest.json"
    prepared, tuned = read_json(prepared_file), read_json(tuned_file)
    prepared_hash = file_sha256(prepared_file)
    if (prepared["stage"] != "prepare" or tuned["stage"] != "tune"
            or tuned["prepared_manifest_sha256"] != prepared_hash):
        raise ValueError("Use tuning results generated from this prepared panel.")
    verify_artifacts(args.prepared, {
        name: prepared["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")
    })
    predictions_file = args.tuned / "predictions.csv"
    if file_sha256(predictions_file) != tuned["predictions_sha256"]:
        raise ValueError("Saved validation predictions have changed since tuning.")
    benchmark = identify_tables(args.data_dir or Path(prepared["input_dir"]))["benchmark_daily"]
    if file_sha256(benchmark) != prepared["input_sha256"]["benchmark_daily"]:
        raise ValueError("The benchmark has changed since data preparation.")
    config = StudyConfig.from_dict(prepared["config"])
    panel = _window(read_frame(args.prepared / "panel_full.csv"), config)
    with output_directory(args.out) as out:
        write_raw_validation_diagnostics(
            out, read_frame(predictions_file), panel,
            read_frame(args.prepared / "schedule.csv"), _load_table("benchmark_daily", benchmark),
            config,
        )
        write_json(out / "manifest.json", {
            "stage": "raw_validation_diagnostics", "prepared_manifest_sha256": prepared_hash,
            "tuning_manifest_sha256": file_sha256(tuned_file), "benchmark_sha256": file_sha256(benchmark),
            "artifact_sha256": {path.name: file_sha256(path) for path in sorted(out.glob("*.csv"))},
        })
    print(f"Wrote validation diagnostics to {args.out}")


if __name__ == "__main__":
    main()
