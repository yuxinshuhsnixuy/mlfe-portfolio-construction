"""Source-matched incremental information and exposure neutralization diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .factor_engineering_metrics import _economics_tables
from .factor_full_ic import _bh_adjusted
from .factor_full_regressions import _fit, _infer
from .metrics import FORECAST_KEYS


ARMS = ("A", "B", "C", "D")
VALUATION_COUNT = {"A": 2, "B": 2, "C": 5, "D": 5}
SOURCES = {"A": "ordinary", "B": "ordinary", "C": "snapshot", "D": "snapshot"}
RESPONSES = ("forward_return", "target_rank")
OUTCOME_FIELDS = [*RESPONSES, "holding_return", "entry_executable"]
MIN_PEERS = 3


def _arm_frame(frame, features):
    required = [*FORECAST_KEYS, *dict.fromkeys([*features, *OUTCOME_FIELDS, "log_market_cap", "ff12"])]
    panel = frame.loc[:, required].copy()
    panel["signal_date"] = pd.to_datetime(panel.signal_date)
    if panel[FORECAST_KEYS].isna().any().any() or panel.duplicated(FORECAST_KEYS).any():
        raise ValueError("Incremental diagnostics require unique nonmissing stock-month keys.")
    if "eligible" in frame and not frame.eligible.eq(True).fillna(False).all():
        raise ValueError("Pass the signal-date eligible cohort, with unscorable holdings still present.")
    numeric = [name for name in required if name not in {*FORECAST_KEYS, "entry_executable"}]
    values = panel[numeric].apply(pd.to_numeric, errors="coerce").astype(float)
    panel[numeric] = values.where(np.isfinite(values))
    panel["ff12"] = panel.ff12.where(panel.ff12.between(1, 12) & panel.ff12.mod(1).eq(0))
    return panel.sort_values(FORECAST_KEYS, ignore_index=True)


def _residualize(values, regressors):
    """Project one or more columns onto controls with an intercept via centering."""
    centered = values - values.mean(axis=0)
    if not regressors.shape[1]:
        return centered
    controls = regressors - regressors.mean(axis=0)
    return centered - controls @ np.linalg.lstsq(controls, centered, rcond=None)[0]


def _pearson(left, right):
    if len(left) < 3:
        return np.nan
    centered_left, centered_right = left - left.mean(), right - right.mean()
    scale = np.linalg.norm(centered_left) * np.linalg.norm(centered_right)
    return float(np.clip((centered_left @ centered_right) / scale, -1, 1)) if scale > 0 else np.nan


def _rank_ic(exposure, outcome):
    return _pearson(rankdata(exposure), rankdata(outcome))


def _industry_controls(groups):
    return pd.get_dummies(groups, drop_first=True, dtype=float).to_numpy(dtype=float)


def _control_design(sample, controls, industry, *, ranking):
    x = sample.loc[:, list(controls)].to_numpy(dtype=float)
    if ranking and controls:
        x = rankdata(x, method="average", axis=0)
    return np.column_stack([x, _industry_controls(sample.ff12)]) if industry else x


def _partial(month, feature, controls, industry):
    columns = [feature, "forward_return", *controls, *(["ff12"] if industry else [])]
    sample = month.loc[:, columns].dropna()
    pairs = rankdata(sample.loc[:, [feature, "forward_return"]].to_numpy(dtype=float), axis=0)
    direct = _pearson(pairs[:, 0], pairs[:, 1])
    design = _control_design(sample, controls, industry, ranking=True)
    if len(sample) <= design.shape[1] + 2:
        return len(sample), direct, np.nan
    identified = pairs - pairs.mean(axis=0)
    residual = _residualize(pairs, design)
    remaining = np.linalg.norm(residual, axis=0)
    original = np.linalg.norm(identified, axis=0)
    if (remaining <= 1e-10 * original).any():
        return len(sample), direct, np.nan
    return len(sample), direct, _pearson(residual[:, 0], residual[:, 1])


def _append_size(controls, feature):
    if any(name.endswith("log_market_cap") for name in (*controls, feature)):
        return tuple(controls)
    return (*controls, "log_market_cap")


def _partial_specs(feature, features, market, fundamentals):
    all_others = tuple(name for name in features if name != feature)
    base = [("all_other_factors", all_others, False),
            ("industry_size", _append_size((), feature), True),
            ("all_other_industry_size", _append_size(all_others, feature), True)]
    if feature in fundamentals:
        base.extend((("market_base", market, False),
                     ("market_industry_size", _append_size(market, feature), True)))
    if feature in fundamentals[2:]:
        base.extend((("bm_ep", fundamentals[:2], False),
                     ("bm_ep_industry_size", _append_size(fundamentals[:2], feature), True)))
    return base


def _monthly_partials(panel, context, features, market, fundamentals):
    designs = {feature: _partial_specs(feature, features, market, fundamentals) for feature in features}
    rows = []
    for date, month in panel.groupby("signal_date", sort=True):
        for feature, specs in designs.items():
            for spec, controls, industry in specs:
                count, raw, partial = _partial(month, feature, controls, industry)
                used = "|".join([*controls, *(["FF12"] if industry else [])])
                rows.append({**context, "signal_date": date, "feature": feature, "control_spec": spec,
                             "controls": used, "observations": count, "unadjusted_ic": raw,
                             "partial_ic": partial, "ic_change": partial - raw})
    return pd.DataFrame(rows)


def _rolling_ic(monthly, keys, value):
    pieces = []
    for _, group in monthly.groupby(keys, sort=False):
        part = group.sort_values("signal_date").copy()
        months = pd.PeriodIndex(part.signal_date, freq="M")
        calendar = pd.period_range(months.min(), months.max(), freq="M")
        full = pd.Series(part[value].to_numpy(), index=months).reindex(calendar)
        for count in (12, 24):
            part[f"rolling_{count}m_ic"] = full.rolling(count, min_periods=count).mean().reindex(months).to_numpy()
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def _bh(summary, groups, p_value="p_value"):
    family = summary.groupby(groups, sort=False)[p_value]
    summary["p_value_bh_fdr"] = family.transform(_bh_adjusted)
    summary["bh_tests"] = family.transform("count")
    return summary


def _ic_statistics(group, column, lags):
    estimate = _infer(group[column], group.signal_date, lags)
    mean = estimate["mean"]
    standard = group[column].std(ddof=1)
    return {"mean_ic": mean, "icir": mean / standard if standard > 0 else np.nan,
            "hac_se": estimate["hac_se"], "hac_t": estimate["t_stat"], "p_value": estimate["p_value_two_sided_normal"],
            "ci95_low": estimate["ci95_low"], "ci95_high": estimate["ci95_high"],
            "valid_months": estimate["observations"], "positive_share": estimate["positive_share"],
            "sign_stability": estimate["sign_consistency_with_mean"]}


def _partial_summary(monthly, keys, lags):
    rows = []
    for values, group in monthly.groupby(keys, sort=False):
        matched = group.dropna(subset=["partial_ic", "unadjusted_ic"])
        difference = _infer(group.ic_change, group.signal_date, lags)
        rows.append({**dict(zip(keys, values, strict=True)), **_ic_statistics(group, "partial_ic", lags),
                     "unadjusted_mean_ic": matched.unadjusted_ic.mean(), "mean_partial_ic": matched.partial_ic.mean(),
                     "paired_mean_ic_change": difference["mean"], "paired_hac_t": difference["t_stat"],
                     "matched_observations": int(matched.observations.sum())})
    summary = pd.DataFrame(rows)
    families = [name for name in ["pool", "window", "control_spec", "year"] if name in keys]
    return _bh(summary, families)


def _regression_specs(market, fundamentals, pool):
    market_label = "Raw13" if pool in ("A", "C") else "Engineered8"
    source = SOURCES[pool]
    specs = {market_label: market, f"{source}_BM_EP": fundamentals[:2],
             f"{market_label}+{source}_BM_EP": (*market, *fundamentals[:2])}
    if source == "snapshot":
        specs["snapshot_5"] = fundamentals
        specs[f"{market_label}+snapshot_5"] = (*market, *fundamentals)
    return specs, market_label


def _monthly_fmb(panel, context, specs, features):
    rows, fits = [], []
    for date, month in panel.groupby("signal_date", sort=True):
        for response in RESPONSES:
            # All competing specs for this source, month and response share complete rows.
            sample = month.loc[:, [response, *features]].dropna()
            y = sample[response].to_numpy(dtype=float)
            for name, regressors in specs.items():
                x = sample.loc[:, list(regressors)].to_numpy(dtype=float)
                coefficients, r2, adjusted, condition = _fit(y, x)
                ranking = rankdata(-np.abs(coefficients[1:]), method="average")
                shared = {**context, "signal_date": date, "response": response, "spec": name,
                          "observations": len(sample), "factors": len(regressors)}
                for term, coefficient, rank in zip(("intercept", *regressors), coefficients, [np.nan, *ranking], strict=True):
                    rows.append({**shared, "term": term, "coefficient": coefficient, "absolute_coefficient_rank": rank})
                fits.append({**shared, "r2": r2, "adjusted_r2": adjusted, "design_condition": condition})
    return pd.DataFrame(rows), pd.DataFrame(fits)


def _fmb_summaries(monthly, fits, base_spec, lags):
    keys = ["pool", "source", "window", "response", "spec", "term"]
    coefficients = []
    for values, group in monthly.groupby(keys, sort=False):
        inference = _infer(group.coefficient, group.signal_date, lags)
        rank = group.absolute_coefficient_rank.dropna()
        coefficients.append({**dict(zip(keys, values, strict=True)), "mean_coefficient": inference["mean"],
                             "hac_se": inference["hac_se"], "hac_t": inference["t_stat"],
                             "p_value": inference["p_value_two_sided_normal"],
                             "ci95_low": inference["ci95_low"], "ci95_high": inference["ci95_high"],
                             "valid_months": inference["observations"], "positive_share": inference["positive_share"],
                             "sign_stability": inference["sign_consistency_with_mean"], "mean_absolute_rank": rank.mean(),
                             "sd_absolute_rank": rank.std(ddof=1), "share_ranked_top_three": rank.le(3).mean()})
    summary = pd.DataFrame(coefficients)
    intercepts = summary.term.eq("intercept")
    ranking_summary = _bh(summary.loc[~intercepts].copy(), keys[:-1])
    summary = summary.join(ranking_summary[["p_value_bh_fdr", "bh_tests"]])
    fit_summary = fits.groupby(keys[:-1], as_index=False, sort=False).agg(
        valid_months=("r2", "count"), mean_observations=("observations", "mean"), mean_r2=("r2", "mean"),
        mean_adjusted_r2=("adjusted_r2", "mean"), median_condition=("design_condition", "median"),
    )
    comparisons = []
    for values, group in fits.groupby(keys[:-2], sort=False):
        matrix = group.pivot(index="signal_date", columns="spec", values="adjusted_r2")
        for name in matrix.columns:
            if name == base_spec:
                continue
            difference = matrix[name] - matrix[base_spec]
            stats = _infer(difference, pd.Series(matrix.index), lags)
            paired = matrix[[name, base_spec]].dropna()
            comparisons.append({**dict(zip(keys[:-2], values, strict=True)), "spec": name, "base_spec": base_spec,
                                "valid_months": stats["observations"], "mean_adjusted_r2": paired[name].mean(),
                                "mean_base_adjusted_r2": paired[base_spec].mean(), "mean_adjusted_r2_delta": stats["mean"],
                                "delta_hac_t": stats["t_stat"], "delta_hac_se": stats["hac_se"]})
    return summary, fit_summary, pd.DataFrame(comparisons)


def _sequential_specs(market, fundamentals):
    bm, ep = fundamentals[:2]
    definitions = [(bm, market), (ep, (*market, bm))]
    if len(fundamentals) == 5:
        roe, gp, growth = fundamentals[2:]
        momentum = tuple(name for name in market if name.startswith(("mom_", "eng_mom_")))
        if not momentum:
            raise ValueError("The growth residual requires registered momentum exposures.")
        definitions += [(roe, (bm, ep)), (gp, (roe, bm, ep)), (growth, (*momentum, bm, ep))]
    return dict(definitions)


def _exposure_residual(month, feature, controls, industry=False):
    columns = [feature, *controls, *(["ff12"] if industry else [])]
    sample = month.loc[:, columns].dropna()
    result = pd.Series(np.nan, index=month.index, dtype=float)
    if len(sample) < 3:
        return result
    if industry:
        counts = sample.groupby("ff12").ff12.transform("count")
        sample = sample.loc[counts.ge(MIN_PEERS)]
    x = _control_design(sample, controls, industry, ranking=False)
    if len(sample) <= x.shape[1] + 1:
        return result
    y = sample[feature].to_numpy(dtype=float)
    residual = _residualize(y, x)
    if np.linalg.norm(residual) <= 1e-10 * np.linalg.norm(y - y.mean()):
        residual = np.zeros_like(residual)
    result.loc[sample.index] = residual
    return result


def _variants(month, feature, sequential):
    exposure = month[feature]
    groups = exposure.groupby(month.ff12, sort=False)
    count = groups.transform("count")
    sufficient = count.ge(MIN_PEERS)
    variants = {
        "raw": (exposure, ""),
        "sector_percentile": (((groups.rank(method="average") - 0.5) / count).where(sufficient), "FF12"),
        "industry_demean": ((exposure - groups.transform("mean")).where(sufficient), "FF12"),
    }
    if not feature.endswith("log_market_cap"):
        for name, industry in (("size_neutral", False), ("industry_size_neutral", True)):
            residual = _exposure_residual(month, feature, ("log_market_cap",), industry=industry)
            variants[name] = (residual, "log_market_cap|FF12" if industry else "log_market_cap")
    if feature in sequential:
        parents = sequential[feature]
        variants["sequential_residual"] = (_exposure_residual(month, feature, parents), "|".join(parents))
    return variants


def _monthly_residuals(panel, context, features, fundamentals, sequential):
    rows, scores = [], []
    for date, month in panel.groupby("signal_date", sort=True):
        economic = {}
        for feature in features:
            raw = month[feature]
            exposures = _variants(month, feature, sequential)
            economic_sample = pd.concat([item[0] for item in exposures.values()], axis=1).notna().all(axis=1)
            for variant, (values, controls) in exposures.items():
                observed = values.notna() & raw.notna()
                mature = observed & month.forward_return.notna()
                base_var = raw.loc[observed].var(ddof=0)
                fraction = values.loc[observed].var(ddof=0) / base_var if base_var > 0 else np.nan
                base_ic = _rank_ic(raw.loc[mature].to_numpy(), month.loc[mature, "forward_return"].to_numpy())
                ic = _rank_ic(values.loc[mature].to_numpy(), month.loc[mature, "forward_return"].to_numpy())
                rows.append({**context, "signal_date": date, "feature": feature, "variant": variant, "controls": controls,
                             "signal_pool_rows": len(month), "exposure_rows": int(observed.sum()),
                             "observations": int(mature.sum()), "rank_ic": ic, "unadjusted_ic": base_ic,
                             "ic_change": ic - base_ic, "exposure_variance_fraction": fraction,
                             "variance_fraction": fraction if variant != "sector_percentile" else np.nan})
                if feature in fundamentals:
                    economic[f"{variant}::{feature}"] = values.where(economic_sample)
        scores.append(month[[*FORECAST_KEYS, *OUTCOME_FIELDS]].join(pd.DataFrame(economic, index=month.index)))
    return pd.DataFrame(rows), pd.concat(scores, ignore_index=True)


def _residual_summary(monthly, keys, lags):
    rows = []
    for values, group in monthly.groupby(keys, sort=False):
        paired = group.dropna(subset=["rank_ic", "unadjusted_ic"])
        difference = _infer(group.ic_change, group.signal_date, lags)
        rows.append({**dict(zip(keys, values, strict=True)), **_ic_statistics(group, "rank_ic", lags),
                     "unadjusted_mean_ic": paired.unadjusted_ic.mean(), "paired_mean_ic_change": difference["mean"],
                     "paired_hac_t": difference["t_stat"], "mean_variance_fraction": group.variance_fraction.mean(),
                     "total_observations": int(group.observations.sum()), "mean_exposure_rows": group.exposure_rows.mean(),
                     "coverage": group.exposure_rows.sum() / group.signal_pool_rows.sum()})
    families = [name for name in ["pool", "window", "variant", "year"] if name in keys]
    return _bh(pd.DataFrame(rows), families)


def _economic_variants(scores, context, rf, lags):
    names = [name for name in scores if "::" in name]
    return _economics_tables(scores, names, context["window"], rf, lags, 50)


def _split_variant(table, context):
    labels = table.feature.str.split("::", n=1, expand=True).reindex(columns=[0, 1])
    return table.assign(variant=labels[0], feature=labels[1], pool=context["pool"], source=context["source"])


def incremental_tables(pools, features_by_arm, *, window, rf, lags=3):
    """Diagnose the frozen arms without reading outcomes or changing eligibility upstream.

    A/B share ordinary-valuation keys. C/D share audited Snapshot-valuation keys.
    Provide time-maturity-masked labels and the entire signal-time eligible panel for
    each arm. Two or five trailing feature names identify the registered fundamentals.
    """
    if set(pools) != set(ARMS) or set(features_by_arm) != set(ARMS) or window not in {"train", "validation"}:
        raise ValueError("Supply four pretest A/B/C/D arms and their feature definitions.")
    if isinstance(rf, pd.DataFrame):
        rf = rf.set_index("signal_date", verify_integrity=True).rf_return
    cash = pd.Series(rf, dtype=float)
    cash.index = pd.DatetimeIndex(pd.to_datetime(cash.index))
    if not cash.index.is_unique:
        raise ValueError("The risk-free series contains duplicate signal dates.")
    panels, feature_specs = {}, {}
    for pool in ARMS:
        features = tuple(features_by_arm[pool])
        total = VALUATION_COUNT[pool]
        if len(features) <= total or len(features) != len(set(features)):
            raise ValueError(f"Invalid market and fundamental feature list for {pool}.")
        feature_specs[pool] = (features, features[:-total], features[-total:])
        panels[pool] = _arm_frame(pools[pool], features)
    fields = [*FORECAST_KEYS, *OUTCOME_FIELDS]
    for left, right in (("A", "B"), ("C", "D")):
        pd.testing.assert_frame_equal(panels[left].loc[:, fields], panels[right].loc[:, fields], check_dtype=False)

    results = {}
    for pool in ARMS:
        context = {"pool": pool, "source": SOURCES[pool], "window": window}
        panel = panels[pool]
        features, market, fundamentals = feature_specs[pool]
        partial_monthly = _monthly_partials(panel, context, features, market, fundamentals)
        partial_keys = [*context, "feature", "control_spec", "controls"]
        specs, base = _regression_specs(market, fundamentals, pool)
        coefficients, fits = _monthly_fmb(panel, context, specs, features)
        summary, fit_summary, comparison = _fmb_summaries(coefficients, fits, base, lags)
        sequential = _sequential_specs(market, fundamentals)
        residual_monthly, scores = _monthly_residuals(panel, context, features, fundamentals, sequential)
        residual_keys = [*context, "feature", "variant", "controls"]
        economics = _economic_variants(scores, context, cash, lags)
        tables = {
            "partial_ic_monthly": _rolling_ic(partial_monthly, partial_keys, "partial_ic"),
            "partial_ic_summary": _partial_summary(partial_monthly, partial_keys, lags),
            "partial_ic_annual": _partial_summary(partial_monthly.assign(year=partial_monthly.signal_date.dt.year),
                                                  [*partial_keys, "year"], lags),
            "fmb_coefficient_monthly": coefficients,
            "fmb_coefficient_summary": summary,
            "fmb_fit_monthly": fits,
            "fmb_fit_summary": fit_summary,
            "fmb_fit_comparison": comparison,
            "residual_ic_monthly": _rolling_ic(residual_monthly, residual_keys, "rank_ic"),
            "residual_ic_summary": _residual_summary(residual_monthly, residual_keys, lags),
            "residual_ic_annual": _residual_summary(residual_monthly.assign(year=residual_monthly.signal_date.dt.year),
                                                  [*residual_keys, "year"], lags),
            "residual_economics": _split_variant(economics["decile_spreads"], context),
            "residual_decile_curves": _split_variant(economics["decile_curve_summary"], context),
            "residual_decile_monotonicity": _split_variant(economics["decile_monotonicity"], context),
            "residual_turnover": _split_variant(economics["turnover"], context),
            "residual_persistence": _split_variant(economics["persistence"], context),
        }
        for name, table in tables.items():
            results.setdefault(name, []).append(table)
    return {name: pd.concat(tables, ignore_index=True) for name, tables in results.items()}
