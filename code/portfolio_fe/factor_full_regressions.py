"""Exploratory conditional relationships on mature, verified return labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .features import FEATURES
from .metrics import hac_mean


FAMILIES = {
    "Momentum": ("mom_3m", "mom_6m", "mom_12_1"),
    "Trend": ("ma20_60", "ma50_200"),
    "Volatility": ("vol_21d", "vol_63d", "vol_252d"),
    "Trading activity": ("avg_dollar_volume_21d", "relative_volume"),
    "Market risk": ("beta_252d", "idio_vol_252d"),
    "Industry relative": ("sector_relative_6m",),
}
REPRESENTATIVE = (
    "mom_12_1", "ma50_200", "vol_63d", "avg_dollar_volume_21d", "relative_volume", "beta_252d",
)
RESIDUAL_CONTROLS = {
    "mom_3m": ("mom_6m", "mom_12_1"),
    "mom_6m": ("mom_3m", "mom_12_1"),
    "mom_12_1": ("mom_3m", "mom_6m"),
    "ma20_60": ("mom_3m",),
    "ma50_200": ("mom_6m",),
    "vol_21d": ("vol_63d", "vol_252d"),
    "vol_63d": ("vol_21d", "vol_252d"),
    "vol_252d": ("vol_21d", "vol_63d"),
    "idio_vol_252d": ("vol_252d",),
    "sector_relative_6m": ("mom_6m",),
}
MOMENTUM = "mom_6m"
MODERATORS = ("vol_63d", "avg_dollar_volume_21d", "beta_252d", "sector_relative_6m")


def _correlation(left, right):
    if len(left) < 3 or min(np.std(left), np.std(right)) <= 1e-12:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def _spearman(left, right):
    return _correlation(rankdata(left), rankdata(right))


def _infer(values, dates, lags):
    stats = hac_mean(values, dates, lags=lags)
    mean, se = stats["mean"], stats["hac_se"]
    observed = values.dropna()
    return {
        **stats,
        "p_value_two_sided_normal": 2 * norm.sf(abs(stats["t_stat"])),
        "ci95_low": mean - 1.96 * se,
        "ci95_high": mean + 1.96 * se,
        "positive_share": observed.gt(0).mean(),
        "sign_consistency_with_mean": (np.sign(observed) == np.sign(mean)).mean(),
    }


def _fit(y, x):
    """OLS with an intercept. Report missing coefficients for unidentified fits."""
    design = np.column_stack((np.ones(len(y)), x))
    dof = len(y) - design.shape[1]
    if dof <= 0:
        return np.full(design.shape[1], np.nan), np.nan, np.nan, np.nan
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, y, rcond=None)
    total = np.sum((y - y.mean()) ** 2)
    if rank < design.shape[1] or total <= 1e-24:
        return np.full(design.shape[1], np.nan), np.nan, np.nan, np.nan
    rss = np.sum((y - design @ coefficients) ** 2)
    r2 = 1 - rss / total
    adjusted = 1 - (1 - r2) * (len(y) - 1) / dof
    return coefficients, r2, adjusted, float(singular_values[0] / singular_values[-1])


def _monthly_fits(sample, context):
    x = sample[list(FEATURES)]
    returns = sample.forward_return.to_numpy()
    fits = []

    def record(response, y, model, name, regressors):
        terms = tuple(regressors)
        coefficients, r2, adjusted, condition = _fit(y, np.column_stack(tuple(regressors.values())))
        fits.extend({
            **context, "response": response, "model": model, "regression": name, "term": term,
            "coefficient": value, "observations": len(y), "r2": r2, "adjusted_r2": adjusted,
            "condition_number_design": condition,
        } for term, value in zip(("intercept", *terms), coefficients, strict=True))

    for feature in FEATURES:
        with_linear_term = {feature: x[feature]}
        record("forward_return", returns, "single", feature, with_linear_term)
        record("forward_return", returns, "quadratic", feature,
               {**with_linear_term, f"square:{feature}": x[feature].pow(2)})
    for name, columns in (("all_factors", FEATURES), ("representatives", REPRESENTATIVE)):
        record("forward_return", returns, "joint", name, {term: x[term] for term in columns})
    record("target_rank", sample.target_rank.to_numpy(), "joint", "all_factors",
           {term: x[term] for term in FEATURES})
    for moderator in MODERATORS:
        record("forward_return", returns, "interaction", moderator, {
            MOMENTUM: x[MOMENTUM], moderator: x[moderator],
            f"{MOMENTUM}*{moderator}": x[MOMENTUM] * x[moderator],
        })
    return fits


def _within_category_ranks(sample, context):
    ranks = pd.DataFrame(rankdata(sample[[*FEATURES, "forward_return"]], axis=0),
                         columns=[*FEATURES, "forward_return"])
    y = ranks.forward_return.to_numpy()
    rows = []
    for feature, controls in RESIDUAL_CONTROLS.items():
        control_matrix = np.column_stack((np.ones(len(ranks)), ranks[list(controls)]))
        pair = ranks[[feature, "forward_return"]].to_numpy()
        slopes = np.linalg.lstsq(control_matrix, pair, rcond=None)[0]
        residual = pair - control_matrix @ slopes
        rows.append({
            **context, "factor": feature, "controls": "+".join(controls), "observations": len(ranks),
            "rank_ic": _correlation(pair[:, 0], y),
            "partial_rank_ic": _correlation(residual[:, 0], residual[:, 1]),
        })
    return rows


def _industry_neutral(cohort, context):
    # Exposures are ranked on each entire eligible FF12 group before labels are assessed.
    columns = list(FEATURES)
    groups = cohort.groupby("ff12", sort=False)
    eligible_group_size = groups.ff12.transform("size")
    within_exposure = (groups[columns].rank() - 0.5).div(eligible_group_size, axis=0) - 0.5
    valid = cohort.loc[cohort.forward_return.notna() & eligible_group_size.ge(3)]
    outcome_groups = valid.groupby("ff12", sort=False).forward_return
    label_group_size = outcome_groups.transform("size")
    within_outcome = ((outcome_groups.rank() - 0.5) / label_group_size - 0.5).loc[label_group_size.ge(3)]
    matched = cohort.loc[within_outcome.index]
    return [{
        **context, "factor": feature, "observations": len(matched), "eligible_observations": len(cohort),
        "industry_groups": matched.ff12.nunique(),
        "matched_global_rank_ic": _spearman(matched[feature], matched.forward_return),
        "industry_neutral_rank_ic": _correlation(within_exposure.loc[matched.index, feature], within_outcome),
    } for feature in FEATURES]


def _family_scores(cohort, sample, context):
    centered = (cohort[list(FEATURES)].rank() - 0.5) / len(cohort) - 0.5
    rows = []
    for family, members in FAMILIES.items():
        composite = centered[list(members)].mean(axis=1).loc[sample.index]
        rows.append({
            **context, "family": family, "factors": "+".join(members), "factors_in_family": len(members),
            "observations": len(sample), "rank_ic": _spearman(composite, sample.forward_return),
        })
    return rows


def _terciles(values, permnos):
    by_value = np.lexsort((permnos, values))
    bucket = np.empty(len(values), dtype=np.int8)
    if len(values):
        bucket[by_value] = 1 + np.arange(len(values)) * 3 // len(values)
    return bucket


def _conditional_cells(cohort, context):
    # All cell assignments use the complete eligible signal-date cross-section.
    label = cohort.forward_return.to_numpy()
    permnos = cohort.permno.to_numpy()
    momentum = cohort[MOMENTUM].to_numpy()
    ew = np.nanmean(label) if np.isfinite(label).any() else np.nan
    rows = []
    for moderator in MODERATORS:
        moderator_bucket = _terciles(cohort[moderator].to_numpy(), permnos)
        for condition in (1, 2, 3):
            in_condition = moderator_bucket == condition
            exposures = _terciles(momentum[in_condition], permnos[in_condition])
            conditional_labels = label[in_condition]
            for momentum_tercile in (1, 2, 3):
                returns = conditional_labels[exposures == momentum_tercile]
                count = int(np.isfinite(returns).sum())
                mean = float(np.nanmean(returns)) if count else np.nan
                rows.append({
                    **context, "momentum_factor": MOMENTUM, "moderator": moderator,
                    "moderator_tercile": condition, "momentum_tercile": momentum_tercile,
                    "eligible_rows_in_cell": len(returns), "verified_label_rows_in_cell": count,
                    "mean_forward_return": mean, "mean_forward_return_minus_verified_pool_ew": mean - ew,
                })
    return rows


def _group_summaries(monthly, keys, columns, config):
    summary = []
    for group_key, rows in monthly.groupby(keys, sort=False):
        record = dict(zip(keys, group_key, strict=True))
        for column in columns:
            stats = _infer(rows[column], rows.signal_date, config.hac_lags)
            record.update({f"{column}_{stat}": value for stat, value in stats.items()})
        summary.append(record)
    return pd.DataFrame(summary)


def _fmb_tables(monthly, config):
    keys = ["window", "response", "model", "regression"]
    summary = _group_summaries(monthly, [*keys, "term"], ["coefficient"], config)
    fit_quality = monthly.loc[monthly.term.eq("intercept")]
    fit_summary = fit_quality.groupby(keys, sort=False).agg(
        valid_months=("r2", "count"), average_rows=("observations", "mean"),
        mean_cross_sectional_r2=("r2", "mean"), mean_cross_sectional_adjusted_r2=("adjusted_r2", "mean"),
        median_condition_number_design=("condition_number_design", "median"),
        max_condition_number_design=("condition_number_design", "max"),
    ).reset_index()

    matched_ols = fit_quality.loc[fit_quality.model.isin(["single", "quadratic"])].pivot(
        index=["window", "signal_date", "regression"], columns="model", values=["r2", "adjusted_r2"],
    )
    quadratic = matched_ols["r2"].rename(columns=lambda name: f"r2_{name}")
    quadratic = quadratic.join(matched_ols["adjusted_r2"].rename(columns=lambda name: f"adj_r2_{name}"))
    quadratic["r2_increase"] = quadratic.r2_quadratic - quadratic.r2_single
    quadratic["adj_r2_increase"] = quadratic.adj_r2_quadratic - quadratic.adj_r2_single
    quadratic_summary = _group_summaries(quadratic.reset_index(), ["window", "regression"],
                                         ["r2_increase", "adj_r2_increase"], config)
    quadratic_summary = quadratic_summary.merge(
        summary.loc[summary.term.str.startswith("square:"),
                    ["window", "regression", "coefficient_mean", "coefficient_t_stat", "coefficient_observations"]],
        on=["window", "regression"], how="left", validate="1:1",
    )

    compare = monthly.loc[monthly.response.eq("forward_return") & monthly.model.eq("joint")
                          & monthly.term.isin(REPRESENTATIVE)]
    wide = compare.pivot(index=["window", "signal_date", "term"], columns="regression", values="coefficient")
    wide["all_minus_representatives"] = wide.all_factors - wide.representatives
    sensitivity = _group_summaries(wide.reset_index(), ["window", "term"],
                                   ["all_factors", "representatives", "all_minus_representatives"], config)
    return summary, fit_summary, quadratic_summary, sensitivity


def _cell_summaries(monthly, config):
    cell_keys = ["window", "moderator", "moderator_tercile", "momentum_tercile"]
    cell = _group_summaries(monthly, cell_keys,
                            ["mean_forward_return", "mean_forward_return_minus_verified_pool_ew"], config)
    cover = monthly.groupby(cell_keys, sort=False)[["eligible_rows_in_cell", "verified_label_rows_in_cell"]].sum()
    cell = cell.merge(cover.reset_index(), on=cell_keys, validate="1:1")

    wide = monthly.pivot(index=["window", "signal_date", "moderator", "moderator_tercile"],
                         columns="momentum_tercile", values="mean_forward_return")
    spread = (wide[3] - wide[1]).rename("momentum_tercile_3_minus_1").reset_index()
    interactions = spread.pivot(index=["window", "signal_date", "moderator"], columns="moderator_tercile",
                                values="momentum_tercile_3_minus_1")
    interactions = interactions.rename(columns={1: "low_moderator_spread", 2: "middle_moderator_spread",
                                                 3: "high_moderator_spread"})
    interactions["high_minus_low_moderator_spread"] = interactions.high_moderator_spread - interactions.low_moderator_spread
    differences = _group_summaries(interactions.reset_index(), ["window", "moderator"], list(interactions), config)
    return cell, differences, interactions.reset_index()


def _write_charts(tables, destination):
    import matplotlib as mpl
    from matplotlib.ticker import FuncFormatter

    from .validation_plots import FEATURE_LABELS, STYLE, _figure, _grid

    cell = tables["interaction_cells_summary"]
    cell_plot_column = "mean_forward_return_minus_verified_pool_ew_mean"
    limit = float(cell[cell_plot_column].abs().max())
    if not np.isfinite(limit) or limit <= 0:
        limit = 0.01
    with mpl.rc_context(STYLE):
        for window, group in cell.groupby("window", sort=False):
            fig = _figure(8.7, 6.0)
            axes = fig.subplots(2, 2, sharex=True, sharey=True)
            for moderator, axis in zip(MODERATORS, axes.flat, strict=True):
                matrix = group.loc[group.moderator.eq(moderator)].pivot(
                    index="moderator_tercile", columns="momentum_tercile", values=cell_plot_column,
                ).to_numpy()
                image = axis.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
                axis.set_title(FEATURE_LABELS[moderator], loc="left")
                axis.set_xticks(range(3), ("Low", "Mid", "High"))
                axis.set_yticks(range(3), ("Low", "Mid", "High"))
                axis.tick_params(length=0)
                for row, col in np.ndindex(matrix.shape):
                    value = matrix[row, col]
                    if np.isfinite(value):
                        color = "white" if abs(value) > 0.6 * limit else "#172D42"
                        axis.text(col, row, f"{value * 1e4:+.0f}", color=color, ha="center", va="center")
            fig.suptitle(f"Conditional momentum sorts | {window.title()}")
            fig.supxlabel("Six-month momentum within moderator tercile")
            fig.supylabel("Moderator tercile")
            colorbar = fig.colorbar(image, ax=axes, shrink=0.87,
                                    format=FuncFormatter(lambda value, _: f"{value * 1e4:+.0f}"))
            colorbar.set_label("Mean return relative to verified-label pool (bps)")
            fig.savefig(destination / f"regress_interaction_cells_{window}.png", dpi=300)
            fig.savefig(destination / f"regress_interaction_cells_{window}.pdf")

        partial = tables["category_partial_rank_summary"]
        fig = _figure(10.2, 5.0)
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        for window, axis in zip(("train", "validation"), axes, strict=True):
            subset = partial.loc[partial.window.eq(window)].set_index("factor").loc[list(RESIDUAL_CONTROLS)]
            positions = np.arange(len(subset))
            axis.scatter(subset.rank_ic_mean, positions - 0.12, label="Uncontrolled", color="#225A92")
            axis.scatter(subset.partial_rank_ic_mean, positions + 0.12, label="Category controls", color="#A9472C")
            axis.axvline(0, color="#8B9CAA", linewidth=0.9)
            axis.set_title(window.title(), loc="left")
            axis.set_yticks(positions, [FEATURE_LABELS[feature] for feature in subset.index])
            axis.set_xlabel("Mean monthly Rank IC")
            _grid(axis, "x")
        axes[0].invert_yaxis()
        axes[-1].legend(loc="lower right", fontsize=8)
        fig.suptitle("Factor Rank IC after controlling for related factors")
        fig.savefig(destination / "regress_category_partial_rank.png", dpi=300)
        fig.savefig(destination / "regress_category_partial_rank.pdf")


def run_regressions(scored, out: Path, config):
    """Write exploratory regressions and fixed conditional sorts for both windows."""
    tables_dir, figures, diagnostics = (Path(out) / folder for folder in ("tables", "figures", "diagnostics"))
    for directory in (tables_dir, figures, diagnostics):
        directory.mkdir(parents=True, exist_ok=True)
    fits, partials, industry, family, cells = [], [], [], [], []
    for window, panel in scored.items():
        for date, cohort in panel.groupby("signal_date", sort=True):
            context = {"window": window, "signal_date": date}
            sample = cohort.loc[np.isfinite(cohort.forward_return)]
            fits.extend(_monthly_fits(sample, context))
            partials.extend(_within_category_ranks(sample, context))
            industry.extend(_industry_neutral(cohort, context))
            family.extend(_family_scores(cohort, sample, context))
            cells.extend(_conditional_cells(cohort, context))

    fmb, partial, neutral, families, cell_monthly = map(pd.DataFrame, (fits, partials, industry, family, cells))
    partial["partial_minus_raw_rank_ic"] = partial.partial_rank_ic - partial.rank_ic
    neutral["industry_neutral_minus_global_ic"] = neutral.industry_neutral_rank_ic - neutral.matched_global_rank_ic
    fmb_coefficients, fmb_fit, quadratic, sensitivity = _fmb_tables(fmb, config)
    cell_summary, cell_spreads, cell_spreads_monthly = _cell_summaries(cell_monthly, config)
    outputs = {
        "fmb_coefficients": fmb_coefficients,
        "fmb_fit": fmb_fit,
        "quadratic_comparison": quadratic,
        "multicollinearity_sensitivity": sensitivity,
        "category_partial_rank_summary": _group_summaries(
            partial, ["window", "factor", "controls"], ["rank_ic", "partial_rank_ic", "partial_minus_raw_rank_ic"], config,
        ),
        "industry_neutral_summary": _group_summaries(
            neutral, ["window", "factor"],
            ["matched_global_rank_ic", "industry_neutral_rank_ic", "industry_neutral_minus_global_ic"], config,
        ),
        "family_rank_ic_summary": _group_summaries(families, ["window", "family", "factors"], ["rank_ic"], config),
        "interaction_cells_summary": cell_summary,
        "interaction_spreads_summary": cell_spreads,
    }
    monthly = {
        "fmb_monthly": fmb, "category_partial_rank_monthly": partial, "industry_neutral_monthly": neutral,
        "family_rank_ic_monthly": families, "interaction_cells_monthly": cell_monthly,
        "interaction_spreads_monthly": cell_spreads_monthly,
    }
    for directory, frames in ((tables_dir, outputs), (diagnostics, monthly)):
        for name, frame in frames.items():
            frame.to_csv(directory / f"regress_{name}.csv", index=False, date_format="%Y-%m-%d")
    _write_charts(outputs, figures)
