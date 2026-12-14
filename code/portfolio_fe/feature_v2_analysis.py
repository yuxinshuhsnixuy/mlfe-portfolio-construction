"""Analyze fixed validation forecasts and verified Feature V2 holding paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .engineered_valuation_factorial import FIT_KEY_FIELDS, _inference, holm_adjust
from .metrics import FORECAST_KEYS, HOLDING_KEYS, monthly_rank_ic
from .models import _sample_fingerprint
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json


VALIDATION = Path("results/feature_v2_validation_v04")
BACKTEST = Path("results/feature_v2_backtest_v04")
PAIR_FIELDS = ("comparison_id", "model_kind", "cohort", "left_id", "right_id", "inference_family", "description")
TRAIN_FILES = ("fit_audit.csv", "predictions.csv", "validation_scores.csv", "validation_monthly.csv")
PRIMARY_TESTS = 18
ROLLING_MONTHS = 12
PLANNED_METHOD = {
    "endpoint_families": {"rank_ic": PRIMARY_TESTS, "net_return_5bps": PRIMARY_TESTS},
    "primary_multiple_testing": "Holm within each endpoint",
    "paired_direction": "Left minus right using exact signal, entry and exit dates",
    "hac_lags": 3,
    "confidence_intervals": "Pointwise two-sided 95% normal approximation with Newey-West HAC",
    "constant_predictions": "Tuning assigns zero. Actual Spearman IC is unavailable.",
    "predeclared_comparisons": [
        "Core V2 minus Engineered 8", "Ordinary BM/EP minus local Core V2",
        "Snapshot BM/EP minus local Core V2", "Snapshot BM/GP minus local Core V2",
        "Snapshot BM/EP minus ordinary BM/EP", "Snapshot BM/GP minus Snapshot BM/EP",
    ],
    "secondary_scope": "Same fiscal-quarter vintage sensitivity and all unplanned comparisons reported separately",
    "annual": "Calendar signal-year descriptive comparisons",
    "vintage_limit": "Ordinary amounts can be restated. Actual historical snapshot availability is unverified.",
    "split": "validation",
}


def load_matrices(directory):
    matrix_file = directory / "Feature_V2_Experiment_Matrix.csv"
    pair_file = directory / "Pair_Matrix.csv"
    protocol = read_json(directory / "inference_protocol.json")
    endpoint_sizes = {"monthly_rank_ic_difference": PRIMARY_TESTS, "monthly_net_return_5bps_difference": PRIMARY_TESTS}
    if (protocol["matrix_sha256"] != file_sha256(matrix_file)
            or protocol["pair_matrix_sha256"] != file_sha256(pair_file)
            or protocol["primary_families"] != endpoint_sizes or protocol["newey_west_lags"] != 3
            or protocol["confidence"] != 0.95 or not protocol["two_sided"]
            or protocol["multiplicity"] != "Holm per endpoint"):
        raise ValueError("Inference requires the unchanged, frozen Stage 12 design.")
    arms = pd.read_csv(matrix_file).set_index("model_id", verify_integrity=True)
    pairs = pd.read_csv(pair_file)
    if pairs.duplicated(["comparison_id", "model_kind"]).any():
        raise ValueError("Comparison and model kind must identify exactly one pair.")
    if not pairs.inference_family.isin(("primary", "descriptive", "sensitivity")).all():
        raise ValueError("Unexpected pairing scope.")
    primary = pairs.loc[pairs.inference_family.eq("primary")]
    if len(primary) != PRIMARY_TESTS or not primary.groupby("comparison_id").size().eq(3).all():
        raise ValueError("Expected six primary comparisons with three model kinds each.")
    for pair in pairs[list(PAIR_FIELDS)].itertuples(index=False):
        model = arms.loc[[pair.left_id, pair.right_id]]
        if pair.left_id == pair.right_id or not model.cohort.eq(pair.cohort).all() or not model.model_kind.eq(pair.model_kind).all():
            raise ValueError(f"{pair.comparison_id}: pair uses differing model kinds or sample pools.")
    return arms, pairs


def _dates(schedule, config):
    allowed = pd.period_range(config.validation_start, config.validation_end, freq="M")
    periods = schedule.signal_date.dt.to_period("M")
    frame = schedule.loc[periods.isin(allowed), HOLDING_KEYS].sort_values("signal_date", ignore_index=True)
    if frame.isna().any().any() or frame.signal_date.dt.to_period("M").duplicated().any():
        raise ValueError("Validation schedule requires a dated unique row each month.")
    return frame


def _require_dates(months, schedule):
    if months.signal_date.duplicated().any():
        raise ValueError("Duplicated monthly outcome for one arm.")
    if not months.empty:
        dates = months[HOLDING_KEYS].merge(schedule, on=HOLDING_KEYS, how="left", indicator=True, validate="1:1")
        if not dates["_merge"].eq("both").all():
            raise ValueError("Observed months do not align to the exact validation holding dates.")


def paired_tables(months, pairs, schedules, fit_audits, endpoint, value):
    """Keep unavailable planned tests and account for actual gaps in HAC lags."""
    if months.duplicated(["model_id", *HOLDING_KEYS]).any():
        raise ValueError("A model has duplicate observations on a holding interval.")
    all_months, summaries, year_rows = [], [], []
    for pair in pairs[list(PAIR_FIELDS)].itertuples(index=False):
        identifier = pair._asdict()
        selected = months.loc[months.model_id.isin((pair.left_id, pair.right_id))]
        schedule = schedules.get(pair.cohort)
        if schedule is None:
            schedule = schedules["full"]
        audit_ids = {pair.left_id, pair.right_id}.intersection(fit_audits.index)
        if len(audit_ids) == 2:
            fingerprints = fit_audits.loc[[pair.left_id, pair.right_id], list(FIT_KEY_FIELDS)]
            if fingerprints.nunique(dropna=False).ne(1).any():
                raise ValueError(f"{pair.comparison_id}: fitted and scoring sample fingerprints differ.")
        elif len(selected):
            if not set(selected.model_id).issubset(audit_ids):
                raise ValueError(f"{pair.comparison_id}: outcomes lack their corresponding fit audits.")
        joined = schedule.copy()
        for model, column in ((pair.left_id, "left_value"), (pair.right_id, "right_value")):
            observed = selected.loc[selected.model_id.eq(model), HOLDING_KEYS + [value]]
            _require_dates(observed, schedule)
            joined = joined.merge(observed.rename(columns={value: column}), on=HOLDING_KEYS, how="left", validate="1:1")
        joined["difference"] = (joined.left_value - joined.right_value).replace([np.inf, -np.inf], np.nan)
        joined["common_month"] = joined.difference.notna()
        joined["signal_year"] = joined.signal_date.dt.year
        joined = joined.assign(endpoint=endpoint, **identifier)
        all_months.append(joined)
        used = joined.loc[joined.common_month, "signal_date"]
        years = []
        for year, group in joined.groupby("signal_year", sort=True):
            mean = group.difference.mean()
            years.append(mean)
            year_rows.append({
                "endpoint": endpoint, **identifier, "signal_year": year, "n_months": group.difference.count(),
                "scheduled_months": len(group), "mean_difference": mean,
            })
        annual = pd.Series(years, dtype=float)
        summaries.append({
            "endpoint": endpoint, **identifier, "scheduled_months": len(joined),
            "left_valid_months": int(joined.left_value.count()), "right_valid_months": int(joined.right_value.count()),
            "first_common_month": used.min(), "last_common_month": used.max(),
            "positive_years": int(annual.gt(0).sum()), "negative_years": int(annual.lt(0).sum()),
            "available_years": int(annual.count()), **_inference(joined.difference, joined.signal_date),
        })
    summary = pd.DataFrame(summaries)
    primary = summary.inference_family.eq("primary")
    summary["p_holm"] = np.nan
    summary.loc[primary, "p_holm"] = holm_adjust(summary.loc[primary, "p_value"])
    summary["holm_family_size"] = np.where(primary, PRIMARY_TESTS, np.nan)
    summary["reject_holm_5pct"] = pd.array(summary.p_holm.le(0.05).where(summary.p_holm.notna()), dtype="boolean")
    return summary, pd.concat(all_months, ignore_index=True), pd.DataFrame(year_rows)


def _fold_rows(panel, config):
    month = panel.signal_date.dt.to_period("M")
    initial = panel.eligible & month.between(pd.Period(config.train_start), pd.Period(config.initial_train_end))
    training = panel.loc[initial & panel.target_rank.notna()
                         & panel.label_known_date.le(config.initial_fit_date)
                         & panel.rank_known_date.le(config.initial_fit_date)]
    validation = panel.loc[panel.eligible & month.between(pd.Period(config.validation_start), pd.Period(config.validation_end))]
    mature = (validation.label_known_date.le(config.final_fit_date)
              & validation.rank_known_date.le(config.final_fit_date)
              & validation.forward_return.notna())
    score = validation.loc[mature]
    return training, validation, score


def _audit_samples(fits, train, validation, score):
    checks = {
        "training_rows": len(train), "validation_prediction_rows": len(validation),
        "validation_scoring_rows": len(score), "sample_sha256": _sample_fingerprint(train),
        "validation_prediction_sample_sha256": _sample_fingerprint(validation),
        "validation_sample_sha256": _sample_fingerprint(score),
    }
    if not all(fits[field].eq(expected).all() for field, expected in checks.items()):
        raise ValueError("Stored fit audit does not reproduce the prepared mature training and scoring keys.")
    dates = {
        "max_label_known_date": train.label_known_date.max(), "max_rank_known_date": train.rank_known_date.max(),
        "validation_max_label_known_date": score.label_known_date.max(),
        "validation_max_rank_known_date": score.rank_known_date.max(),
    }
    if not all(pd.to_datetime(fits[field]).eq(expected).all() for field, expected in dates.items()):
        raise ValueError("Stored fit audit does not reproduce the latest training and scoring label availability.")


def _design_diagnostics(train, arms):
    records, cache = [], {}
    for model_id, arm in arms.iterrows():
        columns = tuple(json.loads(arm.features))
        if columns not in cache:
            features = train[list(columns)].to_numpy(dtype=float)
            std = features.std(axis=0)
            if not np.isfinite(features).all():
                raise ValueError(f"{model_id}: training design contains a nonfinite feature.")
            centered = features - features.mean(axis=0)
            gram = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(centered)), 0.0)
            standardized = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
            corr = standardized.T @ standardized / len(standardized)
            shape = len(columns)
            eig = np.linalg.eigvalsh(corr)
            singular = np.sqrt(eig[-1] / eig[0]) if eig[0] > np.finfo(float).eps else np.nan
            positive = eig[eig > 0]
            weights = positive / positive.sum()
            cache[columns] = {
                "features": shape, "training_rows": len(train),
                "mean_absolute_correlation": float(np.abs(corr[np.triu_indices(shape, 1)]).mean()),
                "correlation_design_condition": singular, "min_correlation_eigenvalue": eig[0],
                "effective_rank": float(np.exp(-np.sum(weights * np.log(weights)))),
                "centered_gram_max_eigenvalue": gram[-1], "centered_gram_min_eigenvalue": gram[0],
                "centered_gram_eigenvalue_ratio": gram[-1] / gram[0] if gram[0] else np.nan,
                "constant_features": int((std == 0).sum()),
            }
        records.append({"model_id": model_id, **cache[columns]})
    return records


def _ic_for_cohort(root, cohort, arms, master_schedule):
    prepare, tune = root / "prepared" / cohort, root / "tune" / cohort
    train_manifest = tune / "manifest.json"
    prep_manifest = prepare / "manifest.json"
    artifacts = [train_manifest, prep_manifest, prepare / "panel_full.csv", prepare / "schedule.csv",
                 *(tune / name for name in TRAIN_FILES)]
    fitted = read_json(train_manifest)
    prepared = read_json(prep_manifest)
    if fitted.get("stage") != "tune" or fitted.get("validation_only") is not True:
        raise ValueError(f"{cohort}: expected a frozen validation-only tune archive.")
    if fitted["prepared_manifest_sha256"] != file_sha256(prep_manifest):
        raise ValueError(f"{cohort}: model fitting references a different prepared manifest.")
    verify_artifacts(tune, {name: fitted["artifact_sha256"][name] for name in TRAIN_FILES})
    verify_artifacts(prepare, {name: prepared["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    config = StudyConfig.from_dict(prepared["config"])
    if config.hac_lags != 3 or config.main_cost_bps != 5:
        raise ValueError("Inference requires the frozen HAC lag and main fee.")
    scope = _dates(read_frame(prepare / "schedule.csv"), config)
    _require_dates(scope, master_schedule)
    panel = read_frame(prepare / "panel_full.csv").sort_values(FORECAST_KEYS, ignore_index=True)
    if panel.duplicated(FORECAST_KEYS).any() or panel.signal_date.dt.to_period("M").gt(pd.Period(config.validation_end)).any():
        raise ValueError(f"{cohort}: unexpected prepared forecast keys or post-validation data.")
    train, validation, score = _fold_rows(panel, config)
    _require_dates(validation[HOLDING_KEYS].drop_duplicates(), master_schedule)
    fits = read_frame(tune / "fit_audit.csv").set_index("model_id", verify_integrity=True)
    if not set(fits.index).issubset(arms.index):
        raise ValueError(f"{cohort}: tune archive contains undeclared arms.")
    _audit_samples(fits, train, validation, score)
    design = _design_diagnostics(train, arms.loc[fits.index])
    candidates = read_frame(tune / "validation_scores.csv")
    selected = candidates.loc[candidates.selected, ["model_id", "candidate", "mean_rank_ic"]]
    if (selected.model_id.duplicated().any() or set(selected.model_id) != set(fits.index)
            or candidates.duplicated(["model_id", "candidate"]).any()
            or not candidates.groupby("model_id").candidate.nunique().eq(8).all()):
        raise ValueError(f"{cohort}: incorrect frozen candidate budget or selection.")
    winners = candidates.loc[candidates.groupby("model_id").mean_rank_ic.idxmax(), ["model_id", "candidate"]]
    if not winners.set_index("model_id").candidate.sort_index().equals(
            selected.set_index("model_id").candidate.sort_index()):
        raise ValueError(f"{cohort}: at least one winner does not follow the Rank IC rule.")
    archived_monthly = read_frame(tune / "validation_monthly.csv").merge(
        selected[["model_id", "candidate"]], on=["model_id", "candidate"], validate="m:1",
    )
    prediction = read_frame(tune / "predictions.csv")
    if (not prediction.split.eq("validation").all() or not prediction.training_scheme.eq("fixed").all()
            or not prediction.fit_date.eq(pd.Timestamp(config.initial_fit_date)).all()
            or not np.isfinite(prediction.prediction.to_numpy(dtype=float)).all() or set(prediction.model_id) != set(fits.index)):
        raise ValueError(f"{cohort}: unexpected validation prediction artifact.")
    forecast_keys = pd.MultiIndex.from_frame(validation[FORECAST_KEYS])
    recorded, annual, summary = [], [], []
    for model_id, forecasts in prediction.groupby("model_id", sort=False):
        keys = pd.MultiIndex.from_frame(forecasts[FORECAST_KEYS])
        if keys.has_duplicates or len(keys) != len(forecast_keys) or not keys.isin(forecast_keys).all():
            raise ValueError(f"{model_id}: forecast keys differ from the eligible pool.")
        evaluated = forecasts.merge(score[FORECAST_KEYS + ["forward_return"]], on=FORECAST_KEYS, how="left", validate="1:1")
        months = monthly_rank_ic(evaluated, master_schedule.signal_date)
        audit_grid = archived_monthly.loc[archived_monthly.model_id.eq(model_id),
                                          ["signal_date", "rank_ic", "rank_ic_observations", "status"]]
        check = audit_grid.merge(months, on="signal_date", how="left", validate="1:1", suffixes=("_saved", "_check"))
        np.testing.assert_allclose(check.rank_ic_saved, check.rank_ic_check, rtol=0, atol=1e-13)
        if (not check.rank_ic_observations_saved.eq(check.rank_ic_observations_check).all()
                or not check.status_saved.eq(check.status_check).all()):
            raise ValueError(f"{model_id}: selected monthly tune outcome could not be reproduced.")
        months = master_schedule.merge(months, on="signal_date", validate="1:1")
        roll = months.rank_ic.rolling(ROLLING_MONTHS, min_periods=1)
        count = roll.count()
        months["rolling_rank_ic_months"] = count
        months["rolling_rank_ic"] = roll.mean().where(months.index >= ROLLING_MONTHS - 1)
        months["model_id"] = model_id
        months["cohort"] = cohort
        recorded.append(months)
        annual_months = (months.assign(signal_year=months.signal_date.dt.year)
                         .groupby("signal_year").rank_ic.agg(["mean", "count"]).reset_index())
        annual.append(annual_months.rename(columns={"mean": "mean_rank_ic", "count": "rank_ic_months"})
                      .assign(model_id=model_id, cohort=cohort))
        stats = _inference(months.rank_ic, months.signal_date)
        deviation = months.rank_ic.std(ddof=1)
        selected_row = selected.loc[selected.model_id.eq(model_id)].iloc[0]
        summary.append({
            "model_id": model_id, "cohort": cohort, "candidate": selected_row.candidate,
            "selection_mean_rank_ic": selected_row.mean_rank_ic, "mean_rank_ic": stats.pop("mean_difference"),
            "rank_ic_std": deviation, "icir": months.rank_ic.mean() / deviation if deviation > 0 else np.nan,
            "positive_ic_ratio": months.rank_ic.dropna().gt(0).mean(), "scheduled_months": len(months),
            "prediction_rows": len(forecasts), "rank_ic_observations": int(months.rank_ic_observations.sum()),
            "constant_prediction_months": int(months.status.eq("constant_prediction").sum()), **stats,
        })
    fits = fits.assign(cohort=cohort)
    return pd.concat(recorded, ignore_index=True), pd.concat(annual, ignore_index=True), summary, design, fits, artifacts


def _replay_diagnostics(backtest, arms, portfolio, master_schedule):
    sources = []
    decile_months = []
    for cohort in arms.cohort.unique():
        replay = backtest / "replays" / cohort
        path = replay / "prediction_monthly_all_blocks.csv"
        if not path.is_file():
            path = replay / "prediction_monthly.csv"
        if not path.is_file():
            continue
        cols = ["model_id", "signal_date", "decile_spread", "decile_status",
                "decile_target_rows", "decile_observed_rows"]
        values = read_frame(path)
        if {"top50_gross_return", "top50_gross_verified"}.issubset(values.columns):
            if (values.top50_gross_return.notna() != values.top50_gross_verified).any():
                raise ValueError(f"{cohort}: a diagnostic Top 50 return requires complete strict outcomes.")
            values["top50_diagnostic_gross_return"] = values.top50_gross_return
        else:
            values["top50_diagnostic_gross_return"] = np.nan
        values = values[cols + ["top50_diagnostic_gross_return"]]
        ids = arms.index[arms.cohort.eq(cohort)]
        if not values.model_id.isin(ids).all() or values.duplicated(["signal_date", "model_id"]).any():
            raise ValueError(f"{cohort}: incorrect or duplicate verified decile rows.")
        if not values.signal_date.isin(master_schedule.signal_date).all():
            raise ValueError(f"{cohort}: inconsistent dates for verified decile observations.")
        if (values.decile_spread.notna() != values.decile_status.eq("ok")).any():
            raise ValueError(f"{cohort}: a decile return requires complete strict holding evidence.")
        decile_months.append(values)
        sources.append(path)
    deciles = pd.concat(decile_months, ignore_index=True) if decile_months else pd.DataFrame(
        columns=["model_id", "signal_date", "decile_spread", "decile_status",
                 "decile_target_rows", "decile_observed_rows", "top50_diagnostic_gross_return"],
    )
    gross = portfolio.loc[portfolio.cost_bps.eq(0), ["model_id"] + HOLDING_KEYS + ["net_return"]]
    gross = gross.rename(columns={"net_return": "top50_gross_return"})
    return deciles, gross, sources


def _attach_replay(monthly, summary, deciles, gross):
    months = monthly.merge(deciles, on=["model_id", "signal_date"], how="left", validate="1:1")
    months = months.merge(gross, on=["model_id", *HOLDING_KEYS], how="left", validate="1:1")
    aggregate = months.groupby("model_id", sort=False).agg(
        d10_minus_d1_gross_spread=("decile_spread", "mean"),
        verified_decile_months=("decile_spread", "count"),
        decile_target_rows=("decile_target_rows", "sum"),
        decile_observed_rows=("decile_observed_rows", "sum"),
        top50_diagnostic_mean_gross_return=("top50_diagnostic_gross_return", "mean"),
        verified_top50_diagnostic_months=("top50_diagnostic_gross_return", "count"),
        top50_mean_gross_return=("top50_gross_return", "mean"),
        verified_top50_months=("top50_gross_return", "count"),
    )
    aggregate["decile_coverage"] = (aggregate.decile_observed_rows
                                    / aggregate.decile_target_rows.where(aggregate.decile_target_rows.gt(0)))
    return months, summary.merge(aggregate, on="model_id", validate="1:1")


def _write_outputs(destination, tables, sources, *, plot=None):
    with output_directory(destination) as out:
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        if plot:
            plot(out / "figures")
        write_json(out / "manifest.json", {
            "inference": PLANNED_METHOD, "rolling_rank_ic_months": ROLLING_MONTHS,
            "inputs_sha256": {file.as_posix(): file_sha256(file) for file in dict.fromkeys(sources)},
            "source_code_sha256": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in (Path(__file__).name, "feature_v2_plots.py", "metrics.py", "engineered_valuation_factorial.py")
            },
            "artifact_sha256": {file.relative_to(out).as_posix(): file_sha256(file)
                                for file in sorted(out.rglob("*")) if file.is_file()},
        })


def analyze(validation, backtest, validation_out, backtest_out, *, validation_only=False, plots=True):
    arms, pairs = load_matrices(validation)
    master_file = validation / "prepared/full/schedule.csv"
    master_schedule = _dates(read_frame(master_file), StudyConfig())
    if len(master_schedule) != 47:
        raise ValueError("The r1 validation calendar must retain 47 monthly holding intervals.")
    schedules = dict.fromkeys(arms.cohort.unique(), master_schedule)
    sources = [validation / name for name in ("Feature_V2_Experiment_Matrix.csv", "Pair_Matrix.csv", "inference_protocol.json")]
    sources.append(master_file)
    months, years, summaries, designs, audits = [], [], [], [], []
    for cohort, group in arms.groupby("cohort", sort=False):
        if not (validation / "tune" / cohort / "manifest.json").is_file():
            if group.role.eq("sensitivity").all() or group.status.isin(("blocked", "unavailable")).all():
                continue
            raise FileNotFoundError(f"{cohort}: expected planned new or normalized archived validation fits.")
        measured = _ic_for_cohort(validation, cohort, group, master_schedule)
        monthly, yearly, summary, design, audit, files = measured
        months.append(monthly)
        years.append(yearly)
        summaries.extend(summary)
        designs.extend(design)
        audits.append(audit)
        sources.extend(files)
    monthly = pd.concat(months, ignore_index=True)
    audit = pd.concat(audits, verify_integrity=True)
    summary = pd.DataFrame(summaries)
    ic_summary, ic_monthly, ic_annual = paired_tables(monthly, pairs, schedules, audit, "rank_ic", "rank_ic")
    portfolio_sources = []
    if not validation_only:
        analytics = backtest / "analysis"
        monthly_path = analytics / "monthly_returns.csv"
        portfolio = read_frame(monthly_path)
        portfolio = portfolio.loc[portfolio.model_id.isin(arms.index) & portfolio.segment.eq(1)]
        portfolio_sources.append(monthly_path)
        deciles, gross, diagnostic_paths = _replay_diagnostics(backtest, arms, portfolio, master_schedule)
        monthly, summary = _attach_replay(monthly, summary, deciles, gross)
        portfolio_sources.extend(diagnostic_paths)
        returns = portfolio.loc[portfolio.cost_bps.eq(5)]
        net_summary, net_monthly, net_annual = paired_tables(returns, pairs, schedules, audit, "net_return_5bps", "net_return")
    levels = summary.merge(arms[["model_kind", "recipe", "group", "role"]], on="model_id", validate="1:1")
    validation_tables = {
        "model_prediction_summary": levels, "model_prediction_monthly": monthly,
        "model_prediction_annual": pd.concat(years, ignore_index=True),
        "model_training_design": pd.DataFrame(designs),
        "paired_rank_ic_summary": ic_summary, "paired_rank_ic_monthly": ic_monthly, "paired_rank_ic_annual": ic_annual,
    }
    if plots:
        from .feature_v2_plots import plot_ic, plot_portfolios

    def forecast_figures(destination):
        plot_ic(destination, levels)

    _write_outputs(validation_out, validation_tables, [*sources, *portfolio_sources],
                   plot=forecast_figures if plots else None)
    if not validation_only:
        tables = {"paired_net_return_summary": net_summary, "paired_net_return_monthly": net_monthly,
                  "paired_net_return_annual": net_annual}
        performance_file = analytics / "performance_extended.csv"
        nav_file = analytics / "strategy_nav_paths.csv"
        portfolio_sources.extend([performance_file, nav_file])

        def backtest_figures(destination):
            plot_portfolios(destination, arms, read_frame(performance_file), read_frame(nav_file), ic_summary, net_summary)

        _write_outputs(backtest_out, tables, [*sources, *portfolio_sources],
                       plot=backtest_figures if plots else None)
    return levels, ic_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--backtest", type=Path, default=BACKTEST)
    parser.add_argument("--validation-out", type=Path)
    parser.add_argument("--backtest-out", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args(argv)
    levels, comparisons = analyze(
        args.validation, args.backtest,
        args.validation_out or args.validation / "analysis",
        args.backtest_out or args.backtest / "inference",
        validation_only=args.validation_only, plots=not args.tables_only,
    )
    print(f"Scored {len(levels)} fitted models and evaluated {len(comparisons)} planned comparisons.")


if __name__ == "__main__":
    main()
