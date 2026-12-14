"""Exploratory preprocessing, composites and interpretation of archived Raw models."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .features import FEATURES
from .metrics import FORECAST_KEYS, hac_mean


FAMILIES = {
    "momentum": ("mom_3m", "mom_6m", "mom_12_1"),
    "trend": ("ma20_60", "ma50_200"),
    "volatility": ("vol_21d", "vol_63d", "vol_252d"),
    "liquidity": ("avg_dollar_volume_21d", "relative_volume"),
    "market_risk": ("beta_252d", "idio_vol_252d"),
    "industry": ("sector_relative_6m",),
}
PERMUTATION_REPEATS = 32


def _correlations(predictors, outcome):
    if len(outcome) < 2:
        return np.full(predictors.shape[1], np.nan)
    predictors = predictors - predictors.mean(axis=0)
    outcome = outcome - outcome.mean()
    scale = np.linalg.norm(predictors, axis=0) * np.linalg.norm(outcome)
    products = np.einsum("i,ij->j", outcome, predictors)
    return np.divide(products, scale, out=np.full_like(scale, np.nan), where=scale > 0)


def _monthly_transforms(group, winsor_limits):
    raw = group[[f"raw_{feature}" for feature in FEATURES]].to_numpy(dtype=float)
    official = group[list(FEATURES)].to_numpy(dtype=float)
    low, high = np.quantile(raw, winsor_limits, axis=0)
    winsorized = np.clip(raw, low, high)
    raw_sd = raw.std(axis=0)
    z_score = np.divide(raw - raw.mean(axis=0), raw_sd, out=np.zeros_like(raw), where=raw_sd > 0)
    percentile = (rankdata(raw, axis=0) - 0.5) / len(raw)
    return {
        "raw": raw, "winsorized": winsorized, "raw_z_score": z_score,
        "model_ready": official, "percentile_rank": percentile, "rank_gaussian": norm.ppf(percentile),
    }


def _ic_tables(monthly, keys, config):
    rows = []
    for group_keys, group in monthly.groupby(keys, sort=False):
        for metric in ("rank_ic", "pearson_ic"):
            data = group[metric]
            statistics = hac_mean(data, group.signal_date, lags=config.hac_lags)
            sd = data.std(ddof=1)
            rows.append({
                **dict(zip(keys, group_keys, strict=True)), "metric": metric,
                "mean_ic": statistics["mean"], "hac_t": statistics["t_stat"],
                "hac_se": statistics["hac_se"], "valid_months": statistics["observations"],
                "icir": statistics["mean"] / sd if sd > 0 else np.nan,
                "positive_share": data[data.notna()].gt(0).mean(),
            })
    return pd.DataFrame(rows)


def _preprocessing(scored, config):
    rows = []
    for window, panel in scored.items():
        for date, group in panel.groupby("signal_date", sort=True):
            outcome = group.forward_return.to_numpy(dtype=float)
            verified = np.isfinite(outcome)
            horizon = outcome[verified]
            horizon_rank = rankdata(horizon)
            transforms = _monthly_transforms(group, config.winsor_limits)
            for transform, values in transforms.items():
                values = values[verified]
                raw_ic = _correlations(values, horizon)
                rank_ic = _correlations(rankdata(values, axis=0), horizon_rank)
                rows.extend((window, date, transform, feature, int(verified.sum()), rank, pearson)
                            for feature, rank, pearson in zip(FEATURES, rank_ic, raw_ic, strict=True))
    monthly = pd.DataFrame(rows, columns=["window", "signal_date", "transform", "factor",
                                         "verified_rows", "rank_ic", "pearson_ic"])
    keys = ["window", "metric", "factor"]
    summary = _ic_tables(monthly, ["window", "transform", "factor"], config)
    baseline_mean = summary.loc[summary["transform"].eq("raw"), [*keys, "mean_ic"]]
    baseline_mean = baseline_mean.rename(columns={"mean_ic": "raw_mean_ic"})
    summary = summary.merge(baseline_mean, on=keys, validate="m:1")
    summary["mean_ic_difference_vs_raw"] = summary.mean_ic - summary.raw_mean_ic

    rank = monthly.pivot(index=["window", "signal_date", "factor"], columns="transform", values="rank_ic")
    invariance = rank.sub(rank["raw"], axis=0).abs().groupby("window").agg(["max", "mean"])
    invariance = invariance.stack(level=0, future_stack=True).rename_axis(["window", "transform"]).reset_index()
    invariance = invariance.rename(columns={"max": "max_abs_monthly_rank_ic_difference_vs_raw",
                                          "mean": "mean_abs_monthly_rank_ic_difference_vs_raw"})
    return monthly, summary, invariance


def _composites(scored, preprocessing_summary, config):
    initial = preprocessing_summary.loc[
        preprocessing_summary.window.eq("train") & preprocessing_summary["transform"].eq("model_ready")
        & preprocessing_summary.metric.eq("rank_ic"), ["factor", "mean_ic"],
    ].set_index("factor").reindex(FEATURES)
    initial["direction"] = np.sign(initial.mean_ic).fillna(0.0)
    initial = initial.rename(columns={"mean_ic": "training_mean_rank_ic"})
    assignments = {feature: family for family, features in FAMILIES.items() for feature in features}
    initial["family"] = initial.index.map(assignments)
    initial["equal_factors_signed_weight"] = initial.direction / len(FEATURES)
    initial["equal_families_signed_weight"] = initial.direction / (
        len(FAMILIES) * initial.family.map({family: len(group) for family, group in FAMILIES.items()})
    )
    rows = []
    weighting = {
        "equal_factors": initial.equal_factors_signed_weight.to_numpy(),
        "equal_families": initial.equal_families_signed_weight.to_numpy(),
    }
    for window, panel in scored.items():
        for date, group in panel.groupby("signal_date", sort=True):
            model_ready = group[list(FEATURES)].to_numpy(dtype=float)
            centered_ranks = (rankdata(model_ready, axis=0) - 0.5) / len(group) - 0.5
            outcome = group.forward_return.to_numpy(dtype=float)
            verified = np.isfinite(outcome)
            horizon = outcome[verified]
            month_scores = np.column_stack([centered_ranks @ weights for weights in weighting.values()])[verified]
            rank_ic = _correlations(rankdata(month_scores, axis=0), rankdata(horizon))
            pearson_ic = _correlations(month_scores, horizon)
            rows.extend((window, date, signal, int(verified.sum()), rank, pearson)
                        for signal, rank, pearson in zip(weighting, rank_ic, pearson_ic, strict=True))
    monthly = pd.DataFrame(rows, columns=["window", "signal_date", "signal", "verified_rows", "rank_ic", "pearson_ic"])
    return initial.reset_index(), monthly, _ic_tables(monthly, ["window", "signal"], config)


def _selected_artifacts(tuned_dir):
    def selected(filename):
        table = pd.read_csv(tuned_dir / filename)
        return table.loc[table.selected.eq(True)].copy()

    ridge = selected("ridge_coefficients.csv")
    tree = selected("tree_feature_importance.csv")
    scores = selected("validation_scores.csv")
    if (set(ridge.model_id) != {"M1"} or len(ridge) != len(FEATURES)
            or set(ridge.feature) != set(FEATURES) or ridge.intercept.nunique() != 1
            or scores.model_id.duplicated().any() or set(scores.model_id) != {"M1", "M2", "M5"}):
        raise ValueError("Archived selected parameter rows are incomplete or ambiguous.")
    group_keys = ["model_id", "importance_type"]
    expected_tree_sets = {("M2", "gain"), ("M2", "split"), ("M5", "mdi")}
    if (set(tree.groupby(group_keys).groups) != expected_tree_sets or tree.duplicated([*group_keys, "feature"]).any()
            or any(set(group.feature) != set(FEATURES) for _, group in tree.groupby(group_keys))):
        raise ValueError("Archived selected importance does not cover each factor and model metric.")
    selected_candidates = scores.set_index("model_id").candidate
    for archive in (ridge, tree):
        if not archive.candidate.eq(archive.model_id.map(selected_candidates)).all():
            raise ValueError("Archived feature results do not match selected candidates.")

    ridge["absolute_coefficient"] = ridge.coefficient.abs()
    ridge["absolute_rank"] = ridge.absolute_coefficient.rank(ascending=False, method="min").astype(int)
    totals = tree.groupby(group_keys).importance.transform("sum")
    tree["within_metric_share"] = tree.importance / totals.where(totals.gt(0))
    tree["within_metric_rank"] = tree.groupby(group_keys).importance.rank(ascending=False, method="min").astype(int)
    gap = scores[["model_id", "candidate", "training_mean_rank_ic", "mean_rank_ic", "training_scoring_months",
                  "scoring_months"]].rename(columns={"mean_rank_ic": "validation_mean_rank_ic",
                                                     "scoring_months": "validation_scoring_months"})
    gap["validation_minus_training_rank_ic"] = gap.validation_mean_rank_ic - gap.training_mean_rank_ic
    return ridge, tree, gap


def _ridge_permutation(validation, ridge, tuned_dir, config):
    coefficients = ridge.set_index("feature").reindex(FEATURES).coefficient.to_numpy()
    intercept = float(ridge.intercept.iloc[0])
    archived = pd.read_csv(tuned_dir / "predictions.csv", parse_dates=["signal_date"])
    archived = archived.loc[archived.model_id.eq("M1"), [*FORECAST_KEYS, "prediction"]]
    validation = validation.merge(archived, on=FORECAST_KEYS, how="left", validate="1:1")
    recomputed = validation[list(FEATURES)].to_numpy() @ coefficients + intercept
    if (len(validation) != len(archived) or not np.isfinite(recomputed).all()
            or not np.isfinite(validation.prediction).all()
            or not np.allclose(recomputed, validation.prediction, rtol=0, atol=1e-12)):
        raise ValueError("Selected Ridge coefficients could not reproduce every saved validation prediction.")
    max_error = float(np.max(np.abs(recomputed - validation.prediction)))

    group_indices = {feature: [index] for index, feature in enumerate(FEATURES)}
    group_indices.update({f"family:{family}": [FEATURES.index(feature) for feature in features]
                          for family, features in FAMILIES.items()})
    rng = np.random.default_rng(config.seed)
    rows = []
    for date, group in validation.groupby("signal_date", sort=True):
        group = group.sort_values("permno")
        values = group[list(FEATURES)].to_numpy(dtype=float)
        prediction = group.prediction.to_numpy(dtype=float)
        outcome = group.forward_return.to_numpy(dtype=float)
        maturity = np.isfinite(outcome)
        rank_outcome = rankdata(outcome[maturity])
        baseline = _correlations(rankdata(prediction[maturity])[:, None], rank_outcome)[0]
        for signal, indices in group_indices.items():
            contribution = values[:, indices] @ coefficients[indices]
            draws = rng.permuted(np.repeat(contribution[None, :], PERMUTATION_REPEATS, axis=0), axis=1).T
            shuffled = prediction[:, None] - contribution[:, None] + draws
            correlations = _correlations(rankdata(shuffled[maturity], axis=0), rank_outcome)
            rows.extend((date, signal, repeat, baseline, perturbed, baseline - perturbed)
                        for repeat, perturbed in enumerate(correlations, 1))
    monthly = pd.DataFrame(rows, columns=["signal_date", "signal", "repeat", "baseline_rank_ic",
                                         "permuted_rank_ic", "rank_ic_decrement"])
    rows = []
    for signal, group in monthly.groupby("signal", sort=False):
        over_draws = group.groupby("signal_date").rank_ic_decrement.mean()
        time_stats = hac_mean(over_draws.to_numpy(), over_draws.index, lags=config.hac_lags)
        over_months = group.groupby("repeat").rank_ic_decrement.mean()
        rows.append({
            "model_id": "M1", "signal": signal, "mean_rank_ic_decrement": time_stats["mean"],
            "hac_se_monthly_decrement": time_stats["hac_se"], "hac_t_monthly_decrement": time_stats["t_stat"],
            "valid_months": time_stats["observations"], "perturbation_draws": PERMUTATION_REPEATS,
            "draw_mean_rank_ic_decrement_p05": over_months.quantile(0.05),
            "draw_mean_rank_ic_decrement_p95": over_months.quantile(0.95),
        })
    coverage = pd.DataFrame([
        ("M1", "complete", len(validation), max_error, "Exact verified linear reconstruction from coefficients and intercept"),
        ("M2", "unavailable", 0, np.nan, "No saved fitted estimator or split thresholds and terminal values"),
        ("M5", "unavailable", 0, np.nan, "No saved fitted trees or complete split structures"),
    ], columns=["model_id", "validation_permutation", "reconstructed_predictions",
                "max_absolute_reconstruction_error", "reason"])
    return monthly, pd.DataFrame(rows), coverage


def _plot_importance(ridge, tree, out):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    figure.suptitle("Archived model feature importance", x=0.06, ha="left", fontsize=16, fontweight="bold")
    panels = [(ridge, "coefficient", "Ridge standardized coefficient", "Coefficient in target-rank units")]
    for model, metric, title in (("M2", "gain", "LightGBM split gain"), ("M2", "split", "LightGBM split count"),
                                 ("M5", "mdi", "Random Forest impurity reduction")):
        data = tree.loc[tree.model_id.eq(model) & tree.importance_type.eq(metric)]
        panels.append((data, "within_metric_share", title, "Share of metric total"))
    for axis, (data, column, title, xlabel) in zip(axes.ravel(), panels, strict=True):
        ordered = data.assign(size=data[column].abs()).sort_values("size")
        colors = np.where(ordered[column] < 0, "#bb5744", "#2b637b")
        axis.barh(ordered.feature, ordered[column], color=colors)
        axis.set(title=title, xlabel=xlabel)
        axis.tick_params(axis="y", labelsize=8)
        axis.grid(axis="x", alpha=0.18)
        axis.set_axisbelow(True)
    figure.savefig(out / "extensions_archived_model_importance.png", dpi=300)
    plt.close(figure)


def run_extensions(scored, tuned_dir, out, config):
    """Run optional controls without refitting a model or using the reserved test period."""
    out = Path(out)
    table_dir, figure_dir, diagnostic_dir = (out / directory for directory in ("tables", "figures", "diagnostics"))
    for directory in (table_dir, figure_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    preprocessing_months, preprocessing_summary, invariance = _preprocessing(scored, config)
    weights, composite_months, composite_summary = _composites(scored, preprocessing_summary, config)
    ridge, tree, gap = _selected_artifacts(Path(tuned_dir))
    perturbations, permutation, coverage = _ridge_permutation(scored["validation"], ridge, Path(tuned_dir), config)
    tables = {
        "preprocessing_monthly": preprocessing_months, "preprocessing_summary": preprocessing_summary,
        "preprocessing_rank_invariance": invariance, "composite_weights": weights,
        "composite_monthly": composite_months, "composite_summary": composite_summary,
        "selected_ridge_coefficients": ridge, "selected_tree_importance": tree, "selected_model_ic_gap": gap,
        "ridge_permutation_summary": permutation,
    }
    for name, table in tables.items():
        table.to_csv(table_dir / f"extensions_{name}.csv", index=False, date_format="%Y-%m-%d")
    perturbations.to_csv(diagnostic_dir / "extensions_ridge_permutation_draws.csv", index=False, date_format="%Y-%m-%d")
    coverage.to_csv(diagnostic_dir / "extensions_permutation_availability.csv", index=False)
    _plot_importance(ridge, tree, figure_dir)
