"""Coverage and development diagnostics for the five frozen fundamental factors."""

from itertools import combinations

import numpy as np
import pandas as pd

from .factor_engineering_metrics import _ic_family_summary, _rank_pair
from .factor_full_regressions import _correlation, _fit
from .factor_full_sorts import _curve_stats, _decile_labels
from .factor_full_structure import _eigenvalues, _vif
from .features import standardize_cross_section
from .metrics import hac_mean
from .models import _sample_fingerprint


KEY = ["signal_date", "permno"]
FACTORS = ("bm", "ep", "roe", "gross_profitability", "revenue_growth")
FACTOR_LABELS = {"bm": "B/M", "ep": "E/P", "roe": "ROE", "gross_profitability": "Gross profitability",
                 "revenue_growth": "Revenue growth"}
FF12 = {1: "Consumer nondurables", 2: "Consumer durables", 3: "Manufacturing", 4: "Energy", 5: "Chemicals",
        6: "Business equipment", 7: "Telecom", 8: "Utilities", 9: "Shops", 10: "Health", 11: "Finance", 12: "Other"}


def _coverage_by(frame, keys):
    coverage = frame.groupby(keys, observed=True, dropna=False)[list(FACTORS)].agg(["count", "size"]).stack(
        level=0, future_stack=True,
    ).rename_axis([*keys, "feature"]).reset_index()
    coverage = coverage.rename(columns={"count": "finite_rows", "size": "pool_rows"})
    coverage["coverage"] = coverage.finite_rows / coverage.pool_rows
    return coverage


def coverage_tables(frame):
    work = frame.assign(year=frame.signal_date.dt.year, pool=np.where(frame.eligible, "eligible", "ineligible"))
    work["industry"] = work.ff12.map(FF12).fillna("Unknown")
    work = pd.concat((work, work.assign(pool="all_r1")), ignore_index=True)
    output = {
        "factor_coverage": _coverage_by(work, ["split", "pool"]),
        "factor_coverage_monthly": _coverage_by(work, ["split", "pool", "signal_date"]),
        "factor_coverage_annual": _coverage_by(work, ["split", "pool", "year"]),
        "factor_coverage_industry": _coverage_by(work, ["split", "pool", "industry"]),
        "factor_coverage_annual_industry": _coverage_by(work, ["split", "pool", "year", "industry"]),
    }
    missing, ages = [], []
    for feature in FACTORS:
        subset = work.loc[work[feature].isna()]
        status = subset.get(f"{feature}_status", pd.Series(pd.NA, index=subset.index, dtype="string"))
        reasons = subset.assign(status=status.fillna("missing_status"), feature=feature)
        missing.append(reasons.groupby(["split", "pool", "feature", "status"], observed=True).size().rename(
            "missing_rows",
        ).reset_index())
        age_column = f"{feature}_age_days" if f"{feature}_age_days" in work else "fiscal_age_days"
        if age_column in work:
            age_rows = work.loc[work[feature].notna(), ["split", "pool", age_column]]
            ages.append(age_rows.groupby(["split", "pool"], observed=True)[age_column].describe(
                percentiles=(0.1, 0.5, 0.9, 0.99),
            ).reset_index().assign(feature=feature, age_column=age_column))
    output["factor_missing_reasons"] = pd.concat(missing, ignore_index=True)
    if ages:
        output["factor_fiscal_age_days"] = pd.concat(ages, ignore_index=True)
    return output


def matched_samples(work, raw, engineered, window):
    by_set = {
        "A Raw 13": raw,
        "B Engineered 8": engineered,
        "C Fundamental 5": FACTORS,
        "D Raw 13 + Fundamental 5": (*raw, *FACTORS),
        "E Engineered 8 + Fundamental 5": (*engineered, *FACTORS),
    }
    engine_match = work.engineered_eligible.eq(True) & work[list(engineered)].notna().all(axis=1)
    raw_match = work[list(raw)].notna().all(axis=1)
    valuation = work[["bm", "ep"]].notna().all(axis=1)
    fundamental = work[list(FACTORS)].notna().all(axis=1)
    sample_masks = {
        "r1_eligible": pd.Series(True, index=work.index),
        "Snapshot BM + EP matched Raw (exploratory)": valuation & raw_match,
        "Raw + Fundamental 5 matched Raw": fundamental & raw_match,
        "Engineered + Fundamental 5 matched Engineered": fundamental & engine_match,
        "A–E common complete stock-months": fundamental & raw_match & engine_match,
    }
    mature_total = int(work.forward_return.notna().sum())
    rows = []
    for label, mask in sample_masks.items():
        subset = work.loc[mask].sort_values(KEY)
        mature = subset.loc[subset.forward_return.notna()]
        rows.append({"window": window, "sample": label, "eligible_rows": len(subset), "eligible_months":
                     subset.signal_date.nunique(), "mature_label_rows": len(mature), "mature_label_months":
                     mature.signal_date.nunique(), "lost_mature_labels": mature_total - len(mature),
                     "mature_label_coverage": len(mature) / mature_total, "eligible_key_sha256":
                     _sample_fingerprint(subset), "mature_key_sha256": _sample_fingerprint(mature)})
    return (by_set, sample_masks["A–E common complete stock-months"]), rows


def _pairs(frame):
    pearson, spearman = (frame.corr(method=method, min_periods=3) for method in ["pearson", "spearman"])
    return [(left, right, pearson.at[left, right], spearman.at[left, right], len(frame))
            for left, right in combinations(frame.columns, 2)]


def structure_tables(work, sample, window, config):
    by_set, complete = sample
    universe = work.loc[complete].sort_values(KEY)
    names = list(dict.fromkeys(name for columns in by_set.values() for name in columns))
    standardized, _ = standardize_cross_section(universe[names], universe.signal_date, config.winsor_limits)
    pooled, monthly, geometry, spectrum, vifs = [], [], [], [], []
    fingerprint = _sample_fingerprint(universe)
    pair_columns = ["feature_a", "feature_b", "pearson", "spearman", "pair_rows"]
    for label, columns in by_set.items():
        values = standardized[list(columns)]
        pooled.extend((window, label, *pair) for pair in _pairs(values))
        for date, month in values.groupby(universe.signal_date, sort=True):
            monthly.extend((window, label, date, *pair) for pair in _pairs(month))
        shares = np.full(len(columns), np.nan)
        rank, effective, condition = 0, np.nan, np.nan
        vif = [(name, np.nan, "no_complete_stock_months") for name in columns]
        if len(values):
            eigen, tolerance = _eigenvalues(values)
            eigen = np.where(eigen > tolerance, eigen, 0.0)
            rank = int((eigen > 0).sum())
            if rank:
                shares = eigen / eigen.sum()
                positive = shares[:rank]
                effective = float(np.exp(-(positive * np.log(positive)).sum()))
                condition = float(np.sqrt(eigen[0] / eigen[-1])) if rank == len(columns) else np.inf
            vif = _vif(values)
        cumulative = np.cumsum(shares)
        dimensions = {f"components_{threshold}": int(np.searchsorted(cumulative, threshold / 100) + 1)
                      if rank else np.nan for threshold in (80, 90, 95)}
        geometry.append({"window": window, "feature_set": label, "features": len(columns), "common_rows": len(universe),
                         "common_months": universe.signal_date.nunique(), "sample_key_sha256": fingerprint,
                         "numerical_rank": rank, "effective_rank_entropy": effective, "condition_number_design": condition,
                         "max_vif": max((v for _, v, _ in vif if not np.isnan(v)), default=np.nan), **dimensions})
        spectrum.extend((window, label, component, variance, total)
                        for component, (variance, total) in enumerate(zip(shares, cumulative, strict=True), start=1))
        vifs.extend((window, label, *record) for record in vif)
    keys = ["window", "feature_set"]
    monthly = pd.DataFrame(monthly, columns=[*keys, "signal_date", *pair_columns])
    monthly_summary = monthly.groupby([*keys, "feature_a", "feature_b"], as_index=False).agg(
        mean_monthly_pearson=("pearson", "mean"), mean_monthly_spearman=("spearman", "mean"),
        mean_abs_monthly_spearman=("spearman", lambda x: x.abs().mean()), valid_months=("spearman", "count"),
        mean_pair_rows=("pair_rows", "mean"),
    )
    return {"structure_geometry": pd.DataFrame(geometry), "structure_correlation_pooled":
            pd.DataFrame(pooled, columns=[*keys, *pair_columns]), "structure_correlation_monthly": monthly,
            "structure_correlation_monthly_mean": monthly_summary, "structure_pca_variance":
            pd.DataFrame(spectrum, columns=[*keys, "component", "variance_share", "cumulative_variance_share"]),
            "structure_vif": pd.DataFrame(vifs, columns=[*keys, "feature", "vif", "status"])}


def _rank_residuals(pair, feature, controls, *, include_industry=False):
    if len(pair) <= len(controls) + 2:
        return np.nan, np.nan, np.nan
    targets = pair[[feature, "forward_return"]].rank().to_numpy(dtype=float)
    targets -= targets.mean(axis=0)
    regressors = pair[list(controls)].rank().to_numpy(dtype=float)
    if include_industry:
        dummies = pd.get_dummies(pair.ff12, drop_first=True, dtype=float).to_numpy()
        regressors = np.column_stack((regressors, dummies))
    regressors -= regressors.mean(axis=0)
    if len(pair) <= regressors.shape[1] + 2:
        return np.nan, np.nan, np.nan
    residual = targets - regressors @ np.linalg.lstsq(regressors, targets, rcond=None)[0]
    return _correlation(*targets.T), _correlation(*residual.T), _correlation(residual[:, 0], targets[:, 1])


def _industry_ic(month, feature, minimum_peers):
    eligible = month.dropna(subset=[feature, "ff12"])
    grouped = eligible.groupby("ff12", sort=True, observed=True)[feature]
    exposure_ranks = ((grouped.rank() - 0.5) / grouped.transform("size")).where(
        grouped.transform("size").ge(minimum_peers),
    )
    matched = eligible.loc[exposure_ranks.notna()].dropna(subset=["forward_return"])
    outcomes = matched.groupby("ff12", observed=True).forward_return
    label_n = outcomes.transform("size")
    outcome_ranks = ((outcomes.rank() - 0.5) / label_n).loc[label_n.ge(minimum_peers)]
    matched = matched.loc[outcome_ranks.index]
    by_group = [(int(group), len(sample), _rank_pair(sample[feature], sample.forward_return))
                for group, sample in matched.groupby("ff12", sort=True, observed=True)]
    return (len(matched), _rank_pair(matched[feature], matched.forward_return),
            _correlation(exposure_ranks.loc[matched.index], outcome_ranks), by_group)


def _regression_rows(month, standardized_controls, window, date, feature, raw, engineered):
    specs = {
        "univariate": [feature], "raw_size": [feature, *raw, "company_size"],
        "engineered": [feature, *engineered],
    }
    for name, columns in specs.items():
        sample = month.dropna(subset=["forward_return", *columns])
        if name != "univariate":
            sample = sample.dropna(subset=["ff12"])
        x = np.column_stack([sample[feature], standardized_controls.loc[sample.index, columns[1:]]])
        if name != "univariate":
            industry = pd.get_dummies(sample.ff12, drop_first=True, dtype=float).to_numpy()
            x = np.column_stack([x, industry])
        response = sample.forward_return.to_numpy(dtype=float)
        coef, _, adjusted, condition = _fit(response, x)
        yield (window, date, feature, name, coef[1], len(sample), adjusted, condition)


def incremental_tables(work, raw, engineered, window, config):
    columns = ["window", "signal_date", "feature", "measure", "verified_rows", "ic", "matched_unadjusted_rank_ic"]
    regression_columns = ["window", "signal_date", "feature", "form", "coefficient", "observations",
                          "adjusted_r2", "condition_number"]
    rows, industries, regressions = [], [], []
    company_size = np.log(work.market_equity_usd_m.where(work.market_equity_usd_m.gt(0)))
    work = work.assign(company_size=company_size.astype(float))
    controls = {
        "partial_raw": raw, "partial_size": ("company_size",), "partial_raw_size_ff12": (*raw, "company_size"),
        "partial_engineered_ff12": engineered,
    }
    standardized_controls, _ = standardize_cross_section(
        work[[*raw, *engineered, "company_size"]], work.signal_date, config.winsor_limits,
    )
    for date, month in work.groupby("signal_date", sort=True):
        for feature in FACTORS:
            value = tuple(name for name in ("bm", "ep") if name != feature)
            controlled = {**controls, "partial_raw_size_value_ff12": (*raw, "company_size", *value)}
            for name, predictors in controlled.items():
                industry = name.endswith("ff12")
                required = [feature, "forward_return", *predictors] + (["ff12"] if industry else [])
                sample = month.dropna(subset=required)
                base, partial, residual_ic = _rank_residuals(sample, feature, predictors, include_industry=industry)
                rows.append((window, date, feature, name, len(sample), partial, base))
                if name == "partial_raw_size_ff12":
                    rows.append((window, date, feature, "residual_exposure_raw_size_ff12", len(sample), residual_ic, base))
            count, base, neutral, by_group = _industry_ic(month, feature, config.minimum_peers)
            rows.append((window, date, feature, "within_ff12", count, neutral, base))
            industries.extend((window, date, feature, group, len_group, ic) for group, len_group, ic in by_group)
            regressions.extend(_regression_rows(month, standardized_controls, window, date, feature, raw, engineered))
    monthly = pd.DataFrame(rows, columns=columns)
    key = ["window", "feature", "measure"]
    summaries = _ic_family_summary(monthly, key, config.hac_lags)
    matched = monthly.loc[monthly.ic.notna() & monthly.matched_unadjusted_rank_ic.notna()]
    baseline = matched.groupby(key, as_index=False).matched_unadjusted_rank_ic.mean()
    summaries = summaries.merge(baseline, on=key, how="left", validate="1:1")
    summaries["mean_ic_minus_matched_baseline"] = summaries.mean_ic - summaries.matched_unadjusted_rank_ic
    industries = pd.DataFrame(industries, columns=["window", "signal_date", "feature", "ff12", "verified_rows", "ic"])
    regression_monthly = pd.DataFrame(regressions, columns=regression_columns)
    regression = regression_monthly.rename(columns={"form": "measure", "coefficient": "ic", "observations": "verified_rows"})
    coefficient_summary = _ic_family_summary(regression, key, config.hac_lags).drop(columns=["icir", "annualized_icir"])
    coefficient_summary = coefficient_summary.rename(columns={"measure": "form", "mean_ic": "mean_coefficient",
                                                               "median_ic": "median_coefficient", "sd_ic": "sd_coefficient",
                                                               "verified_rows": "stock_month_rows"})
    return {"incremental_ic_monthly": monthly, "incremental_ic_summary": summaries, "within_ff12_monthly": industries,
            "fama_macbeth_monthly": regression_monthly, "fama_macbeth_summary": coefficient_summary}


def _selection_economics(signal, feature, scores, original, rf, top_n):
    eligible = scores.loc[scores[feature].notna()].sort_values([feature, "permno"], ascending=[False, True])
    entered = eligible.holding_return.where(eligible.entry_executable.eq(True))
    eligible = eligible.assign(holding_return=entered.where(eligible.entry_executable.ne(False), rf))
    values = eligible.holding_return.to_numpy(dtype=float)
    count = len(eligible)
    deciles = []
    if count >= 10:
        buckets = _decile_labels(count)
        for decile in range(1, 11):
            part = values[buckets == decile]
            settled = int(np.isfinite(part).sum())
            deciles.append((signal, feature, decile, len(part), settled, part.mean() if settled == len(part) else np.nan))
    top = eligible.permno.head(top_n)
    top_returns = values[:top_n]
    top_complete = len(top_returns) == top_n and np.isfinite(top_returns).all()
    scaled = eligible.set_index("permno")[feature]
    current = original.set_index("permno")[feature].dropna()
    return deciles, scaled, current, set(top), (float(top_returns.mean()) if top_complete else np.nan)


def _adjacent_stability(date, scaled, current, hits, prior):
    if prior is None or prior[0].to_period("M") + 1 != date.to_period("M"):
        return 0, np.nan, np.nan, np.nan
    _, prior_scaled, prior_raw, previous_holdings = prior
    ranks = pd.concat([scaled.rename("current"), prior_scaled.rename("previous")], axis=1).dropna()
    raw = pd.concat([current.rename("current"), prior_raw.rename("previous")], axis=1).dropna()
    count = max(len(hits), len(previous_holdings))
    turnover = 1.0 - len(hits & previous_holdings) / count if count else np.nan
    changed = (~np.isclose(raw.current, raw.previous, rtol=1e-10, atol=1e-12)).mean() if len(raw) else np.nan
    return len(ranks), _rank_pair(ranks.current, ranks.previous), turnover, changed


def economics_tables(raw, scaled, window, cash, config):
    decile_rows, stability, economics, history = [], [], [], {}
    key = ["window", "signal_date", "feature"]
    raw_months = dict(iter(raw.groupby("signal_date", sort=True)))
    for date, month in scaled.groupby("signal_date", sort=True):
        for feature in FACTORS:
            rows, ranks, values, hits, top = _selection_economics(date, feature, month, raw_months[date],
                                                                  cash.get(date, np.nan), config.top_n)
            decile_rows.extend((window, *row) for row in rows)
            common, persistence, turnover, changed = _adjacent_stability(date, ranks, values, hits, history.get(feature))
            bound = values.quantile(list(config.winsor_limits))
            clipped_share = values.lt(bound.iloc[0]).add(values.gt(bound.iloc[1])).mean()
            stability.append((window, date, feature, len(values), common, persistence, turnover, changed,
                              clipped_share, ranks.abs().gt(3).mean()))
            decile_values = np.array([row[-1] for row in rows]) if rows else np.full(10, np.nan)
            rho, up, down, _, _, shape = _curve_stats(decile_values)
            economics.append((window, date, feature, len(values), len(hits), top, decile_values[-1] - decile_values[0],
                              int(np.isfinite(decile_values).sum()), rho, up, down, shape))
            history[feature] = (date, ranks, values, hits)
    deciles = pd.DataFrame(decile_rows, columns=[*key, "decile", "target_rows", "settled_rows", "mean_settled_return"])
    stability = pd.DataFrame(stability, columns=[*key, "available_factor_rows", "adjacent_common_rows", "rank_persistence",
                                                 "top_n_target_turnover", "monthly_raw_value_change_share",
                                                 "winsor_clipped_share", "abs_standardized_gt_3_share"])
    econ = pd.DataFrame(economics, columns=[*key, "eligible_rows", "top_n_rows", "top_n_settled_return", "d10_minus_d1",
                                           "complete_deciles", "decile_spearman", "adjacent_up", "adjacent_down", "shape"])
    groups = ["window", "feature"]
    summary = []
    for identities, part in econ.groupby(groups, sort=False):
        for measure in ("top_n_settled_return", "d10_minus_d1"):
            returns = part[measure].dropna()
            exclusion = returns.abs().nlargest(3).index
            inference = hac_mean(part[measure], part.signal_date, lags=config.hac_lags)
            summary.append((*identities, measure, len(part), inference["observations"], inference["mean"],
                            inference["t_stat"], returns.gt(0).mean(), returns[returns.gt(0)].mean(),
                            returns[returns.lt(0)].mean(), returns.drop(index=exclusion).mean()))
    means = stability.groupby(groups, as_index=False).agg(
        mean_rank_persistence=("rank_persistence", "mean"), mean_top_n_target_turnover=("top_n_target_turnover", "mean"),
        mean_monthly_raw_value_change_share=("monthly_raw_value_change_share", "mean"),
        mean_winsor_clipped_share=("winsor_clipped_share", "mean"),
        mean_abs_standardized_gt_3_share=("abs_standardized_gt_3_share", "mean"),
    )
    return {"deciles_monthly": deciles, "selection_returns_monthly": econ, "selection_returns_summary": pd.DataFrame(
        summary, columns=[*groups, "measure", "months", "settled_months", "mean_return", "hac_t", "positive_month_share",
                          "mean_positive_month", "mean_negative_month", "mean_excluding_3_largest_absolute_months"],
    ), "factor_stability_monthly": stability, "factor_stability_summary": means}
