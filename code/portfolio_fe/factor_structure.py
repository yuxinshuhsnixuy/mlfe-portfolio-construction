"""Signal-date feature coverage, preprocessing, and cross-sectional overlap."""

from itertools import combinations

import numpy as np
import pandas as pd

from .metrics import hac_mean


def _monthly_structure(windows, features):
    coverage_rows, preprocessing_rows, correlation_rows = [], [], []
    raw_features = [f"raw_{feature}" for feature in features]
    pairs = list(combinations(features, 2))
    for window, panel in windows.items():
        for date, cohort in panel.groupby("signal_date", sort=True):
            raw = cohort[raw_features].set_axis(features, axis="columns")
            raw = raw.where(np.isfinite(raw))
            eligible = cohort["eligible"]
            ready = cohort.loc[eligible, features]
            ready = ready.where(np.isfinite(ready))
            eligible_raw = raw.loc[eligible]
            ready_counts = ready.count()
            raw_counts = raw.count()
            eligible_raw_counts = eligible_raw.count()
            raw_distinct = eligible_raw.nunique()
            ready_distinct = ready.nunique()
            raw_medians = eligible_raw.median()
            raw_iqrs = eligible_raw.quantile(0.75) - eligible_raw.quantile(0.25)
            ready_means = ready.mean()
            ready_stds = ready.std(ddof=0)
            for feature in features:
                coverage_rows.append({
                    "window": window,
                    "signal_date": date,
                    "feature": feature,
                    "member_rows": len(cohort),
                    "raw_available_rows": int(raw_counts[feature]),
                    "raw_missing_rows": len(cohort) - int(raw_counts[feature]),
                    "eligible_rows": len(ready),
                    "eligible_raw_available_rows": int(eligible_raw_counts[feature]),
                    "eligible_model_ready_available_rows": int(ready_counts[feature]),
                    "raw_member_coverage": raw_counts[feature] / len(cohort),
                })
                preprocessing_rows.append({
                    "window": window,
                    "signal_date": date,
                    "feature": feature,
                    "eligible_rows": len(ready),
                    "raw_median": raw_medians[feature],
                    "raw_iqr": raw_iqrs[feature],
                    "model_ready_mean": ready_means[feature],
                    "model_ready_population_sd": ready_stds[feature],
                    "raw_distinct_values": int(raw_distinct[feature]),
                    "model_ready_distinct_values": int(ready_distinct[feature]),
                    "distinct_values_lost": int(raw_distinct[feature] - ready_distinct[feature]),
                    "model_ready_constant": ready_distinct[feature] == 1,
                })

            pearson = ready.corr(method="pearson")
            spearman = ready.corr(method="spearman")
            for feature_a, feature_b in pairs:
                correlation_rows.append({
                    "window": window,
                    "signal_date": date,
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "eligible_rows": len(ready),
                    "pearson": pearson.at[feature_a, feature_b],
                    "spearman": spearman.at[feature_a, feature_b],
                })

    return (pd.DataFrame(coverage_rows), pd.DataFrame(preprocessing_rows),
            pd.DataFrame(correlation_rows, columns=[
                "window", "signal_date", "feature_a", "feature_b", "eligible_rows", "pearson", "spearman",
            ]))


def _coverage_summary(monthly):
    summary = monthly.groupby(["window", "feature"], sort=False).agg(
        signal_months=("signal_date", "size"),
        member_rows=("member_rows", "sum"),
        raw_available_rows=("raw_available_rows", "sum"),
        raw_missing_rows=("raw_missing_rows", "sum"),
        eligible_rows=("eligible_rows", "sum"),
        eligible_raw_available_rows=("eligible_raw_available_rows", "sum"),
        eligible_model_ready_available_rows=("eligible_model_ready_available_rows", "sum"),
        mean_monthly_raw_member_coverage=("raw_member_coverage", "mean"),
        min_monthly_raw_member_coverage=("raw_member_coverage", "min"),
    ).reset_index()
    summary["raw_member_coverage"] = summary.raw_available_rows / summary.member_rows
    summary["model_ready_eligible_coverage"] = (
        summary.eligible_model_ready_available_rows / summary.eligible_rows
    )
    return summary


def _preprocessing_summary(monthly):
    return monthly.assign(
        model_ready_abs_mean=monthly.model_ready_mean.abs(),
        model_ready_population_sd_error=(monthly.model_ready_population_sd - 1).abs().where(
            ~monthly.model_ready_constant
        ),
    ).groupby(["window", "feature"], sort=False).agg(
        signal_months=("signal_date", "size"),
        median_monthly_raw_median=("raw_median", "median"),
        median_monthly_raw_iqr=("raw_iqr", "median"),
        max_abs_model_ready_mean=("model_ready_abs_mean", "max"),
        max_nonconstant_model_ready_population_sd_error=("model_ready_population_sd_error", "max"),
        mean_monthly_raw_distinct_values=("raw_distinct_values", "mean"),
        mean_monthly_model_ready_distinct_values=("model_ready_distinct_values", "mean"),
        mean_monthly_distinct_values_lost=("distinct_values_lost", "mean"),
        model_ready_constant_months=("model_ready_constant", "sum"),
    ).reset_index()


def _missing_structure(windows, features):
    pattern_rows, overlap_rows = [], []
    raw_features = [f"raw_{feature}" for feature in features]
    for window, panel in windows.items():
        raw = panel[raw_features].set_axis(features, axis="columns")
        missing = ~np.isfinite(raw)
        counts = missing.sum(axis=1)
        patterns = pd.DataFrame({
            "eligible": panel["eligible"],
            "exclusion_reason": panel["exclusion_reason"].fillna("") if "exclusion_reason" in panel else "",
            "missing_feature_count": counts,
            "missing_features": [
                ",".join(feature for feature, flag in zip(features, row) if flag)
                for row in missing.to_numpy()
            ],
        })
        pattern_counts = patterns.value_counts(sort=True).rename("member_rows").reset_index()
        pattern_counts.insert(0, "window", window)
        pattern_rows.append(pattern_counts)
        joint = missing.astype("int64")
        joint_counts = joint.T @ joint
        for feature_a, feature_b in combinations(features, 2):
            missing_a = joint_counts.at[feature_a, feature_a]
            missing_b = joint_counts.at[feature_b, feature_b]
            jointly_missing = joint_counts.at[feature_a, feature_b]
            either_missing = missing_a + missing_b - jointly_missing
            overlap_rows.append({
                "window": window,
                "feature_a": feature_a,
                "feature_b": feature_b,
                "member_rows": len(panel),
                "feature_a_missing_rows": missing_a,
                "feature_b_missing_rows": missing_b,
                "joint_missing_rows": jointly_missing,
                "either_missing_rows": either_missing,
                "joint_fraction_of_either_missing": jointly_missing / either_missing if either_missing else np.nan,
            })
    return pd.concat(pattern_rows, ignore_index=True), pd.DataFrame(overlap_rows)


def _correlation_summary(monthly, hac_lags):
    rows = []
    for (window, feature_a, feature_b), pair in monthly.groupby(
        ["window", "feature_a", "feature_b"], sort=False
    ):
        pearson = hac_mean(pair.pearson, pair.signal_date, lags=hac_lags)
        spearman = hac_mean(pair.spearman, pair.signal_date, lags=hac_lags)
        rows.append({
            "feature_a": feature_a,
            "feature_b": feature_b,
            "window": window,
            "mean_pearson": pearson["mean"],
            "mean_spearman": spearman["mean"],
            "signal_months": len(pair),
            "pearson_months": pearson["observations"],
            "spearman_months": spearman["observations"],
            "pearson_monthly_sd": pair.pearson.std(ddof=1),
            "spearman_monthly_sd": pair.spearman.std(ddof=1),
            "pearson_mean_hac_se": pearson["hac_se"],
            "spearman_mean_hac_se": spearman["hac_se"],
        })
    return pd.DataFrame(rows, columns=[
        "feature_a", "feature_b", "window", "mean_pearson", "mean_spearman", "signal_months",
        "pearson_months", "spearman_months", "pearson_monthly_sd", "spearman_monthly_sd",
        "pearson_mean_hac_se", "spearman_mean_hac_se",
    ])


def factor_structure_tables(windows, features, hac_lags):
    """Summarize all-member availability and eligible, model-ready factor relationships.

    Per-pair means give each defined signal month the same weight. Correlations
    are cross-sectional and use the signal-date eligible pool before label checks.
    """
    names = list(features)
    coverage, preprocessing, correlations = _monthly_structure(windows, names)
    patterns, overlap = _missing_structure(windows, names)
    return {
        "factor_coverage": _coverage_summary(coverage),
        "factor_coverage_monthly": coverage,
        "factor_missing_patterns": patterns,
        "factor_missing_overlap": overlap,
        "factor_preprocessing": _preprocessing_summary(preprocessing),
        "factor_preprocessing_monthly": preprocessing,
        "factor_correlations": _correlation_summary(correlations, hac_lags),
        "factor_correlations_monthly": correlations,
    }
