"""Diagnose the 13 project factors on the initial training and validation windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import RAW_IDS, StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .features import FEATURES
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean, prediction_metrics
from .models import _sample_fingerprint
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .raw_validation_diagnostics import _aligned_inputs, monthly_risk_free


REPRESENTATIONS = {
    "raw": {f"raw_{feature}": feature for feature in FEATURES},
    "model_ready": {feature: feature for feature in FEATURES},
}


def select_windows(panel, schedule, config):
    windows, calendars, scored, audit = {}, {}, {}, []
    periods = panel.signal_date.dt.to_period("M")
    calendar_months = schedule.signal_date.dt.to_period("M")
    limits = {
        "train": (config.train_start, config.initial_train_end, config.initial_fit_date),
        "validation": (config.validation_start, config.validation_end, config.final_fit_date),
    }
    for window, (start, end, fit_date) in limits.items():
        start, end = pd.Period(start, "M"), pd.Period(end, "M")
        cutoff = pd.Timestamp(fit_date)
        candidates = panel.loc[periods.between(start, end)].sort_values(FORECAST_KEYS)
        calendar = schedule.loc[calendar_months.between(start, end), HOLDING_KEYS]
        calendar = calendar.sort_values("signal_date", ignore_index=True)
        windows[window], calendars[window] = candidates, calendar
        dates = pd.DatetimeIndex(calendar.signal_date)
        if not dates.to_period("M").equals(pd.period_range(start, end, freq="M")):
            raise ValueError(f"{window}: expected one entry/exit interval per configured month.")
        if not candidates.split.eq(window).all() or candidates.duplicated(FORECAST_KEYS).any():
            raise ValueError(f"{window}: panel splits or stock-month keys are invalid.")
        if candidates.eligible.isna().any() or not pd.api.types.is_bool_dtype(candidates.eligible):
            raise ValueError(f"{window}: panel eligibility is invalid.")
        intervals = candidates[HOLDING_KEYS].drop_duplicates().reset_index(drop=True)
        if not intervals.equals(calendar) or not calendar.exit_date.le(cutoff).all():
            raise ValueError(f"{window}: inconsistent or immature holding intervals.")

        eligible = candidates.loc[candidates.eligible].copy()
        features = [*FEATURES, *REPRESENTATIONS["raw"]]
        if not np.isfinite(eligible[features]).all().all():
            raise ValueError(f"{window}: an eligible row has a missing or nonfinite feature.")
        if eligible.signal_date.nunique() != len(dates):
            raise ValueError(f"{window}: eligible rows are missing in a configured month.")
        mature = eligible.label_known_date.le(cutoff) & eligible.rank_known_date.le(cutoff)
        verified = eligible.loc[mature & np.isfinite(eligible.forward_return)]
        if not (verified.target_rank.between(0, 1).all()
                and verified.label_known_date.ge(verified.exit_date).all()
                and verified.rank_known_date.ge(verified.label_known_date).all()):
            raise ValueError(f"{window}: inconsistent label maturity or missing rank target.")
        eligible["forward_return"] = eligible.forward_return.where(mature)
        eligible["holding_return"] = eligible.holding_return.mask(eligible.label_known_date.gt(cutoff))
        scored[window] = eligible
        audit.append({
            "window": window, "first_signal_date": dates.min(), "last_signal_date": dates.max(),
            "label_cutoff": cutoff, "months": len(dates), "member_rows": len(candidates),
            "eligible_rows": len(eligible), "rank_ic_rows": len(verified),
            "max_label_known_date": verified.label_known_date.max(),
            "max_rank_known_date": verified.rank_known_date.max(),
            "rank_ic_sample_sha256": _sample_fingerprint(verified),
            "eligible_sample_sha256": _sample_fingerprint(eligible),
        })
    return windows, calendars, scored, pd.DataFrame(audit)


def check_tuning_samples(audit, fit_audit):
    train, validation = (audit.set_index("window").loc[name] for name in ("train", "validation"))
    expected = {
        "training_rows": train.rank_ic_rows,
        "training_months": train.months,
        "sample_sha256": train.rank_ic_sample_sha256,
        "validation_scoring_rows": validation.rank_ic_rows,
        "validation_prediction_rows": validation.eligible_rows,
        "validation_months": validation.months,
        "validation_sample_sha256": validation.rank_ic_sample_sha256,
        "validation_prediction_sample_sha256": validation.eligible_sample_sha256,
    }
    if (set(fit_audit.model_id) != set(RAW_IDS) or len(fit_audit) != len(RAW_IDS)
            or not fit_audit.phase.eq("initial").all()
            or any(not fit_audit[column].eq(value).all() for column, value in expected.items())):
        raise ValueError("Factor diagnostics must match the Raw models' train, validation and forecast samples.")


def factor_scores(panel, representation):
    columns = REPRESENTATIONS[representation]
    scores = panel[[*FORECAST_KEYS, *columns]].rename(columns=columns)
    scores = scores.melt(FORECAST_KEYS, var_name="model_id", value_name="prediction")
    return scores.assign(training_scheme="fixed")


def top_n_months(scores, panel, rf, top_n):
    """Compare signed high-score Top N to all-eligible EW on resolved months."""
    cash = rf.set_index("signal_date").rf_return
    realized = panel[[*FORECAST_KEYS, "holding_return", "entry_executable"]].copy()
    failed = realized.entry_executable.eq(False).fillna(False)
    realized.loc[failed, "holding_return"] = realized.loc[failed, "signal_date"].map(cash)
    equal_weight = realized.groupby("signal_date").holding_return.agg(["mean", "size", "count"])
    equal_weight["equal_weight_gross"] = equal_weight["mean"].where(equal_weight["size"].eq(equal_weight["count"]))

    ranked = scores.merge(realized, on=FORECAST_KEYS, validate="m:1")
    keys = ["model_id", "signal_date"]
    selected = ranked.sort_values([*keys, "prediction", "permno"], ascending=[True, True, False, True])
    top = selected.groupby(keys, sort=False).head(top_n)
    results = top.groupby(keys).holding_return.agg(["mean", "size", "count"])
    results["top_n_gross"] = results["mean"].where(results["size"].eq(top_n) & results["count"].eq(top_n))
    results = results.join(equal_weight["equal_weight_gross"], on="signal_date")
    results["top_n_minus_ew"] = results.top_n_gross - results.equal_weight_gross
    return results.drop(columns=["mean", "size", "count"]).reset_index()


def evaluate_scores(scores, panel, rf, window, representation, config):
    monthly, _ = prediction_metrics(
        scores, panel, rf_monthly=rf, hac_lags=config.hac_lags, date_grid=rf.signal_date,
    )
    tails = top_n_months(scores, panel, rf, config.top_n)
    return (
        monthly.merge(tails, on=["signal_date", "model_id"], validate="1:1")
        .rename(columns={"model_id": "signal"})
        .drop(columns="training_scheme")
        .assign(window=window, representation=representation)
    )


def summarize_months(monthly, group_keys, config):
    rows = []
    for keys, group in monthly.groupby(group_keys, sort=False):
        spread = group.decile_spread
        active = group.top_n_minus_ew
        values = group.rank_ic
        ic = hac_mean(values, group.signal_date, lags=config.hac_lags)
        ic_std = values.std()
        rows.append({
            **dict(zip(group_keys, keys, strict=True)), "months": len(group),
            "scoring_rows": int(group.rank_ic_observations.sum()), "rank_ic_months": ic["observations"],
            "mean_rank_ic": ic["mean"], "rank_ic_hac_se": ic["hac_se"], "rank_ic_hac_t": ic["t_stat"],
            "rank_ic_ir": ic["mean"] / ic_std if ic_std > 0 else np.nan,
            "positive_rank_ic_share": values.dropna().gt(0).mean(),
            "mean_decile_spread": spread.mean(), "decile_months": int(spread.count()),
            "mean_top_n_gross": group.top_n_gross.mean(), "top_n_gross_months": int(group.top_n_gross.count()),
            "mean_top_n_minus_ew": active.mean(), "top_n_minus_ew_months": int(active.count()),
        })
    return pd.DataFrame(rows)


def add_holm_pvalues(summary):
    summary["rank_ic_hac_p_unadjusted"] = 2 * norm.sf(summary.rank_ic_hac_t.abs())
    summary["rank_ic_hac_p_holm_13"] = np.nan
    primary = summary.loc[summary.representation.eq("model_ready")]
    for _, group in primary.groupby("window"):
        pvalues = group.rank_ic_hac_p_unadjusted.dropna().sort_values()
        multipliers = len(group) - np.arange(len(pvalues))
        summary.loc[pvalues.index, "rank_ic_hac_p_holm_13"] = (pvalues * multipliers).cummax().clip(upper=1)


def rank_partial_months(panel, window):
    """Partial Spearman IC, controlling contemporaneous ranks of the other factors."""
    rows = []
    columns = [*FEATURES, "forward_return"]
    for date, group in panel.dropna(subset=["forward_return"]).groupby("signal_date"):
        ranks = group[columns].rank().to_numpy()
        centered = ranks - ranks.mean(axis=0)
        cov = centered.T @ centered
        collinear = np.linalg.matrix_rank(cov) != len(columns)
        partial = np.full(len(FEATURES), np.nan)
        if not collinear:
            precision = np.linalg.inv(cov)
            partial = -precision[:-1, -1] / np.sqrt(precision.diagonal()[:-1] * precision[-1, -1])
        rows.extend((window, date, feature, value, len(group), collinear)
                    for feature, value in zip(FEATURES, partial, strict=True))
    return pd.DataFrame(rows, columns=["window", "signal_date", "signal", "partial_rank_ic", "rows", "singular"])


def paired_diagnostics(monthly, partial, config):
    factor_monthly = monthly.loc[monthly.representation.isin(REPRESENTATIONS)]
    paired = factor_monthly.pivot(index=["window", "signal", "signal_date"], columns="representation", values="rank_ic")
    paired = paired.reset_index().merge(partial, on=["window", "signal", "signal_date"], how="left", validate="1:1")
    rows = []
    for (window, signal), group in paired.groupby(["window", "signal"]):
        clipping = hac_mean(group.model_ready - group.raw, group.signal_date, lags=config.hac_lags)
        conditional = hac_mean(group.partial_rank_ic, group.signal_date, lags=config.hac_lags)
        rows.append({
            "window": window, "signal": signal, "matched_representation_months": clipping["observations"],
            "mean_model_ready_minus_raw_ic": clipping["mean"], "difference_hac_t": clipping["t_stat"],
            "mean_partial_rank_ic": conditional["mean"], "partial_rank_ic_hac_t": conditional["t_stat"],
            "partial_rank_ic_months": conditional["observations"], "singular_months": int(group.singular.sum()),
        })
    return paired, pd.DataFrame(rows)


def common_economic_months(monthly):
    primary = monthly.loc[monthly.representation.isin(["model_ready", "existing_model"])]
    rows = []
    for window, group in primary.groupby("window"):
        for metric in ("decile_spread", "top_n_minus_ew"):
            common = group.pivot(index="signal_date", columns="signal", values=metric).dropna()
            for signal, values in common.items():
                rows.append({"window": window, "metric": metric, "signal": signal, "mean": values.mean(),
                             "common_months": len(values), "compared_signals": len(common.columns)})
    return pd.DataFrame(rows)


def collect_tables(panel, schedule, benchmark, predictions, fit_audit, config):
    from .factor_structure import factor_structure_tables

    windows, calendars, scored, audit = select_windows(panel, schedule, config)
    check_tuning_samples(audit, fit_audit)
    _aligned_inputs(predictions, windows["validation"], calendars["validation"], config)
    factor_months, partial = [], []
    for window, eligible in scored.items():
        rf = monthly_risk_free(calendars[window], benchmark)
        for representation in REPRESENTATIONS:
            scores = factor_scores(eligible, representation)
            factor_months.append(evaluate_scores(scores, eligible, rf, window, representation, config))
        if window == "validation":
            factor_months.append(evaluate_scores(predictions, eligible, rf, window, "existing_model", config))
        partial.append(rank_partial_months(eligible, window))
    monthly = pd.concat(factor_months, ignore_index=True)
    keys = ["window", "representation", "signal"]
    summary = summarize_months(monthly, keys, config)
    add_holm_pvalues(summary)
    paired, comparison = paired_diagnostics(monthly, pd.concat(partial, ignore_index=True), config)
    annual = summarize_months(monthly.assign(year=monthly.signal_date.dt.year), [*keys, "year"], config)
    return {
        "sample_audit": audit, "factor_signal_monthly": monthly, "factor_signal_summary": summary,
        "factor_signal_annual": annual, "factor_signal_paired_monthly": paired,
        "factor_signal_paired_summary": comparison, "factor_common_economic_months": common_economic_months(monthly),
        **factor_structure_tables(windows, FEATURES, config.hac_lags),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="Override the handoff directory while retaining its hash.")
    parser.add_argument("--plots", action="store_true", help="Generate figures using the optional plots dependencies.")
    args = parser.parse_args(argv)

    prepared_file, tuned_file = args.prepared / "manifest.json", args.tuned / "manifest.json"
    prepared, tuned = read_json(prepared_file), read_json(tuned_file)
    prepared_hash = file_sha256(prepared_file)
    if (prepared["stage"] != "prepare" or tuned["stage"] != "tune"
            or tuned["prepared_manifest_sha256"] != prepared_hash):
        raise ValueError("Expected Raw tuning results for this prepared panel.")
    panel_file, schedule_file = "panel_full.csv", "schedule.csv"
    verify_artifacts(args.prepared, {name: prepared["artifact_sha256"][name] for name in (panel_file, schedule_file)})
    predictions_file = args.tuned / "predictions.csv"
    if file_sha256(predictions_file) != tuned["predictions_sha256"]:
        raise ValueError("Saved validation predictions have changed since tuning.")
    benchmark_file = identify_tables(args.data_dir or Path(prepared["input_dir"]))["benchmark_daily"]
    benchmark_hash = file_sha256(benchmark_file)
    if benchmark_hash != prepared["input_sha256"]["benchmark_daily"]:
        raise ValueError("The benchmark has changed since data preparation.")

    config = StudyConfig.from_dict(prepared["config"])
    panel = read_frame(args.prepared / panel_file)
    panel = panel.loc[panel.signal_date.dt.to_period("M").le(pd.Period(config.validation_end, "M"))]
    schedule = read_frame(args.prepared / schedule_file)
    benchmark = _load_table("benchmark_daily", benchmark_file)
    tables = collect_tables(
        panel, schedule, benchmark, read_frame(predictions_file), read_frame(args.tuned / "fit_audit.csv"), config,
    )
    with output_directory(args.out) as out:
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        if args.plots:
            from .factor_diagnostic_plots import plot_factor_diagnostics

            plot_factor_diagnostics(out)
        write_json(out / "manifest.json", {
            "stage": "factor_diagnostics", "prepared_manifest_sha256": prepared_hash,
            "tuning_manifest_sha256": file_sha256(tuned_file), "benchmark_sha256": benchmark_hash,
            "source_sha256": file_sha256(Path(__file__)), "features": FEATURES, "hac_lags": config.hac_lags,
            "top_n": config.top_n, "test_months_in_diagnostics": 0,
            "artifact_sha256": {path.relative_to(out).as_posix(): file_sha256(path)
                                for path in sorted(out.rglob("*")) if path.is_file()},
        })
    print(f"Wrote factor diagnostics to {args.out}")


if __name__ == "__main__":
    main()
