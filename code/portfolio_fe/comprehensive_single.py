"""Single-factor diagnostics on an authorized, fixed signal-date pool."""

import numpy as np
import pandas as pd

from .factor_engineering_metrics import (
    _coverage_tables,
    _indexed_months,
    _prepare_frame,
    _rank_pair,
    diagnose_factors,
)
from .metrics import FORECAST_KEYS, hac_mean


def _distributions(frame, features, base, representation):
    scores = frame.loc[:, features]
    by_month = scores.groupby(frame.signal_date)
    counts = pd.DataFrame({
        "finite_rows": scores.count(),
        "missing_rows": scores.isna().sum(),
        "zero_rows": scores.eq(0).sum(),
        "within_month_duplicate_rows": (by_month.count() - by_month.nunique()).sum(),
    })
    result = base.merge(counts.rename_axis("feature").reset_index(), on="feature", validate="1:1")
    result.insert(1, "representation", representation)
    result["pool_rows"] = len(frame)
    result["coverage"] = result.finite_rows / len(frame) if len(frame) else np.nan
    result["zero_rate_among_finite"] = result.zero_rows / result.finite_rows.replace(0, np.nan)
    result["duplicate_rate_among_finite"] = (
        result.within_month_duplicate_rows / result.finite_rows.replace(0, np.nan)
    )
    return result


def _coverage_stability(tables):
    rank = tables["ic_monthly"].loc[lambda rows: rows.measure.eq("rank_ic")]
    fields = ["window", "feature", "signal_date"]
    coverage = tables["coverage_monthly"].merge(
        rank[[*fields, "eligible_rows", "verified_rows", "ic"]], on=fields, validate="1:1",
    ).rename(columns={"eligible_rows": "ic_pool_rows", "verified_rows": "ic_pair_rows"})
    annual = coverage.assign(year=coverage.signal_date.dt.year).groupby(
        ["window", "feature", "year"], sort=False, as_index=False,
    ).agg(calendar_months=("signal_date", "size"), finite_rows=("finite_rows", "sum"),
          pool_rows=("pool_rows", "sum"), mean_monthly_coverage=("coverage", "mean"),
          min_monthly_coverage=("coverage", "min"), valid_rank_ic_months=("ic", "count"),
          ic_pair_rows=("ic_pair_rows", "sum"), ic_pool_rows=("ic_pool_rows", "sum"))
    annual["feature_coverage"] = annual.finite_rows / annual.pool_rows.replace(0, np.nan)
    annual["ic_pair_coverage"] = annual.ic_pair_rows / annual.ic_pool_rows.replace(0, np.nan)

    rolling = []
    for _, group in coverage.groupby(["window", "feature"], sort=False):
        months = pd.PeriodIndex(group.signal_date, freq="M")
        data = group.set_index(months).reindex(pd.period_range(months.min(), months.max(), freq="M"))
        result = group.copy()
        for length in (12, 24):
            feature_rows = data.finite_rows.fillna(0).rolling(length, min_periods=length).sum()
            pool_rows = data.pool_rows.fillna(0).rolling(length, min_periods=length).sum()
            verified_rows = data.ic_pair_rows.fillna(0).rolling(length, min_periods=length).sum()
            ic_pool_rows = data.ic_pool_rows.fillna(0).rolling(length, min_periods=length).sum()
            valid = data.ic.notna().rolling(length, min_periods=length).sum()
            with_pool = data.pool_rows.gt(0).rolling(length, min_periods=length).sum()
            result[f"rolling_{length}m_feature_coverage"] = (
                feature_rows.div(pool_rows.replace(0, np.nan)).reindex(months).to_numpy()
            )
            result[f"rolling_{length}m_ic_pair_coverage"] = (
                verified_rows.div(ic_pool_rows.replace(0, np.nan)).reindex(months).to_numpy()
            )
            result[f"rolling_{length}m_valid_rank_ic_months"] = valid.reindex(months).to_numpy()
            result[f"rolling_{length}m_months_with_pool"] = with_pool.reindex(months).to_numpy()
        rolling.append(result.drop(columns="ic"))
    return annual, pd.concat(rolling, ignore_index=True)


def _leave_year(ic, lags):
    rows = []
    keys = ["window", "feature", "measure"]
    for (window, feature, measure), group in ic.groupby(keys, sort=False):
        years = group.signal_date.dt.year
        full_mean = group.ic.mean()
        for year in sorted(years.unique()):
            excluded = years.eq(year)
            remaining = group.loc[~excluded]
            stats = hac_mean(remaining.ic, remaining.signal_date, lags=lags)
            rows.append((window, feature, measure, int(year), int(excluded.sum()),
                         int(group.loc[excluded, "ic"].count()), stats["observations"], full_mean,
                         stats["mean"], stats["mean"] - full_mean, stats["t_stat"]))
    return pd.DataFrame(rows, columns=[*keys, "excluded_year", "calendar_months_excluded",
                                      "valid_months_excluded", "remaining_valid_months", "full_mean_ic",
                                      "mean_ic_without_year", "change_vs_full_mean_ic", "remaining_hac_t"])


def _cash_series(rf):
    if rf is None:
        return pd.Series(dtype=float)
    result = rf.set_index("signal_date", verify_integrity=True).rf_return if isinstance(rf, pd.DataFrame) else rf.copy()
    result.index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if not result.index.is_unique or result.index.hasnans:
        raise ValueError("Cash returns require unique, complete signal dates.")
    result = pd.to_numeric(result)
    return result.where(np.isfinite(result))


def _complete_return(values):
    observed = int(values.count())
    return observed, float(values.mean()) if observed and observed == len(values) else np.nan


def _quintile_labels(size):
    if size < 5:
        return np.empty(0, dtype=int)
    edge = size // 5
    middle = size - 2 * edge
    counts = np.full(3, middle // 3)
    counts[:middle % 3] += 1
    return np.repeat(np.arange(5, 0, -1), np.r_[edge, counts, edge])


def _monthly_additions(frame, features, window, dates, cash, benchmark, top_n):
    top_rows, quintile_rows, tail_rows = [], [], []
    grouped = dict(iter(frame.groupby("signal_date", sort=False)))
    for date in dates:
        month = grouped.get(date, frame.iloc[:0])
        cash_return = cash.get(date, np.nan)
        by_stock = month.set_index("permno")
        failed_entry = by_stock.entry_executable.eq(False).fillna(False)
        settled = by_stock.holding_return.mask(failed_entry, cash_return)
        ew_observed, mean_ew = _complete_return(settled)
        ew_return = mean_ew if benchmark is None else benchmark.get(date, np.nan)
        outcome_bounds = by_stock.forward_return.quantile([0.01, 0.99])
        winsorized = by_stock.forward_return.clip(*outcome_bounds)
        trimmed = by_stock.forward_return.where(by_stock.forward_return.between(*outcome_bounds))
        for feature in features:
            ranks = month.loc[month[feature].notna(), ["permno", feature]]
            ranks = ranks.sort_values([feature, "permno"], ascending=[False, True]).set_index("permno")[feature]
            outcomes = settled.reindex(ranks.index)
            _, covered_ew = _complete_return(outcomes)
            top_outcomes = outcomes.head(top_n)
            observed, top_average = _complete_return(top_outcomes)
            vacant = top_n - len(top_outcomes)
            top_return = top_average
            if vacant:
                top_return = (top_average * len(top_outcomes) + cash_return * vacant) / top_n
            top_rows.append((window, feature, date, len(month), len(ranks), ranks.nunique(), top_n, len(top_outcomes), observed,
                             vacant, ew_observed, top_return, ew_return, covered_ew))

            labels = _quintile_labels(len(ranks))
            for quintile in range(1, 6):
                bucket = outcomes.loc[labels == quintile] if len(labels) else outcomes.iloc[:0]
                count, mean = _complete_return(bucket)
                quintile_rows.append((window, feature, date, quintile, len(bucket), count, mean, ew_return))

            paired = ranks.to_frame("score").join(by_stock.forward_return).dropna()
            pair_winsorized = winsorized.reindex(paired.index)
            pair_trimmed = trimmed.reindex(paired.index).dropna()
            tail_rows.append((window, feature, date, len(paired), int(paired.forward_return.ne(pair_winsorized).sum()),
                              len(pair_trimmed), _rank_pair(paired.score, paired.forward_return),
                              _rank_pair(paired.score, pair_winsorized),
                              _rank_pair(paired.score.reindex(pair_trimmed.index), pair_trimmed)))

    keys = ["window", "feature", "signal_date"]
    top = pd.DataFrame(top_rows, columns=[*keys, "pool_rows", "score_rows", "distinct_scores", "target_slots", "target_stock_rows",
                                         "observed_target_stock_rows", "vacant_cash_slots", "observed_pool_rows",
                                         "top_n_return", "ew_return", "score_covered_ew_return"])
    top["ew_return_source"] = "settled_fixed_pool" if benchmark is None else "supplied_fixed_pool"
    top["top_n_minus_ew"] = top.top_n_return - top.ew_return
    top["top_n_minus_score_covered_ew"] = top.top_n_return - top.score_covered_ew_return
    quintiles = pd.DataFrame(quintile_rows, columns=[*keys, "quintile", "target_rows", "observed_rows",
                                                    "mean_return", "ew_return"])
    tails = pd.DataFrame(tail_rows, columns=[*keys, "verified_rows", "winsorized_rows", "trimmed_rows",
                                            "rank_ic", "winsorized_rank_ic", "trimmed_rank_ic"])
    return top, quintiles, tails


def _tail_sensitivity(monthly, lags):
    rows = []
    for (window, feature), group in monthly.groupby(["window", "feature"], sort=False):
        observed = group.dropna(subset="rank_ic")
        absolute = observed.rank_ic.abs()
        biggest = absolute.nlargest(3).index
        total = absolute.sum()
        common = observed.dropna(subset="winsorized_rank_ic")
        delta = hac_mean(common.winsorized_rank_ic - common.rank_ic, common.signal_date, lags=lags)
        trimmed = observed.dropna(subset="trimmed_rank_ic")
        rows.append({
            "window": window, "feature": feature, "valid_rank_ic_months": len(observed),
            "winsorized_common_months": len(common), "trimmed_common_months": len(trimmed),
            "common_rank_ic": common.rank_ic.mean(), "common_winsorized_rank_ic": common.winsorized_rank_ic.mean(),
            "winsorized_minus_base_rank_ic": delta["mean"], "winsorized_difference_hac_t": delta["t_stat"],
            "common_rank_ic_for_trimmed": trimmed.rank_ic.mean(), "common_trimmed_rank_ic": trimmed.trimmed_rank_ic.mean(),
            "top_1_share_of_absolute_ic": absolute.max() / total if total else np.nan,
            "top_3_share_of_absolute_ic": absolute.loc[biggest].sum() / total if total else np.nan,
            "absolute_top_1_month": observed.loc[biggest[0], "signal_date"] if len(biggest) else pd.NaT,
            "mean_ic_without_largest_absolute_month": observed.drop(index=biggest[:1]).rank_ic.mean(),
            "mean_ic_without_three_largest_absolute_months": observed.drop(index=biggest).rank_ic.mean(),
        })
    return pd.DataFrame(rows)


def _economic_summary(monthly, lags):
    rows = []
    keys = ["window", "feature", "metric"]
    for (window, feature, metric), group in monthly.groupby(keys, sort=False):
        inference = hac_mean(group.value, group.signal_date, lags=lags)
        observed = group.value.dropna()
        rows.append((window, feature, metric, len(group), inference["observations"], inference["mean"],
                     observed.std(ddof=1), inference["hac_se"], inference["t_stat"], observed.gt(0).mean()))
    return pd.DataFrame(rows, columns=[*keys, "calendar_months", "valid_months", "mean_monthly", "std_monthly",
                                      "hac_se", "hac_t", "positive_month_share"])


def _economic_additions(tables, top, quintiles, features, lags):
    keys = ["window", "feature", "signal_date"]
    top_long = top.melt(id_vars=keys, value_vars=["top_n_return", "top_n_minus_ew", "top_n_minus_score_covered_ew"],
                        var_name="metric", value_name="value")
    curves = quintiles.pivot(index=keys, columns="quintile", values="mean_return").reset_index()
    quintile = curves.merge(quintiles.loc[quintiles.quintile.eq(1), [*keys, "ew_return"]], on=keys, validate="1:1")
    quintile["q5_minus_q1"] = quintile[5] - quintile[1]
    quintile["q5_minus_ew"] = quintile[5] - quintile.ew_return
    quintile["q1_minus_ew"] = quintile[1] - quintile.ew_return
    complete = quintile[list(range(1, 6))].notna().all(axis=1)
    quintile_curve = quintile.loc[:, keys + list(range(1, 6))].melt(
        id_vars=keys, var_name="quintile", value_name="mean_return",
    )
    quintile_curve = quintile_curve.merge(
        quintile[keys].assign(complete_curve=complete), on=keys, validate="m:1",
    )
    quintile_curve["complete_return"] = quintile_curve.mean_return.where(quintile_curve.complete_curve)
    quintile_summary = quintile_curve.groupby(["window", "feature", "quintile"], as_index=False).agg(
        available_months=("mean_return", "count"), mean_available=("mean_return", "mean"),
        complete_curve_months=("complete_return", "count"), mean_complete_curve_months=("complete_return", "mean"),
    )
    quintile.rename(columns={number: f"q{number}" for number in range(1, 6)}, inplace=True)
    quintile_long = quintile.melt(id_vars=keys, value_vars=["q5_minus_q1", "q5_minus_ew", "q1_minus_ew"],
                                  var_name="metric", value_name="value")

    settled = tables["decile_tails_monthly"].loc[lambda group: group.basis.eq("settled"), [*keys, "d1", "d10"]]
    decile = top[[*keys, "ew_return"]].merge(settled, on=keys, how="left", validate="1:1")
    decile["d10_minus_d1"] = decile.d10 - decile.d1
    decile["d10_minus_ew"] = decile.d10 - decile.ew_return
    decile["d1_minus_ew"] = decile.d1 - decile.ew_return
    decile_long = decile.melt(id_vars=keys, value_vars=["d10_minus_d1", "d10_minus_ew", "d1_minus_ew"],
                              var_name="metric", value_name="value")
    economic = pd.concat([top_long, quintile_long, decile_long], ignore_index=True)
    common = []
    for (window, metric), group in economic.groupby(["window", "metric"], sort=False):
        wide = group.pivot(index="signal_date", columns="feature", values="value").reindex(columns=features)
        common.append(pd.DataFrame({"window": window, "metric": metric, "signal_date": wide.index,
                                    "available_factors": wide.notna().sum(axis=1).to_numpy(),
                                    "factors_required": len(features)}))
    common_months = pd.concat(common, ignore_index=True)
    common_months["common_month"] = common_months.available_factors.eq(common_months.factors_required)
    common_economics = economic.merge(common_months, on=["window", "signal_date", "metric"], validate="m:1")
    common_economics["value"] = common_economics.value.where(common_economics.common_month)
    return {
        "top_n_summary": _economic_summary(top_long, lags),
        "quintile_tails_monthly": quintile,
        "quintile_curve_summary": quintile_summary,
        "quintile_spreads": _economic_summary(quintile_long, lags),
        "common_economic_months": common_months,
        "common_economic_summary": _economic_summary(common_economics, lags),
    }


def single_factor_tables(frame, features, *, window, rf=None, date_grid=None, benchmark_returns=None,
                         coverage_frame=None, raw_frame=None, hac_lags=3, top_n=50):
    """Evaluate factor scores whose signs and point-in-time keys are already fixed.

    `frame` is the fixed signal-date pool with outcomes masked to the appropriate
    maturity cutoff. `coverage_frame`, when supplied, defines which keys count
    for descriptives. `raw_frame` uses those same stock-month keys and names.
    `benchmark_returns` optionally supplies verified same-pool equal-weight returns.
    Sorts are gross holding-period diagnostics; unresolved holdings invalidate the
    selected leg and confirmed failed entries receive the supplied cash return.
    """
    features = list(features)
    tables = diagnose_factors(
        frame, features, window=window, rf=rf, date_grid=date_grid, coverage_frame=coverage_frame,
        hac_lags=hac_lags, top_n=top_n,
    )
    work = _prepare_frame(frame, [*features, "forward_return", "holding_return", "entry_executable"])
    descriptive = work if coverage_frame is None else _prepare_frame(coverage_frame, features)
    dates = _indexed_months(descriptive, date_grid)
    cash = _cash_series(rf)
    benchmark = _cash_series(benchmark_returns) if benchmark_returns is not None else None
    distributions = [_distributions(descriptive, features, tables["distributions"], "standardized")]
    if raw_frame is not None:
        raw = _prepare_frame(raw_frame, features)
        if not raw[FORECAST_KEYS].equals(descriptive[FORECAST_KEYS]):
            raise ValueError("Raw and standardized descriptives require identical stock-month keys.")
        raw_detail = _coverage_tables(raw, features, window, dates)["distributions"]
        distributions.append(_distributions(raw, features, raw_detail, "raw"))

    annual, rolling = _coverage_stability(tables)
    top, quintiles, tails = _monthly_additions(work, features, window, dates, cash, benchmark, top_n)
    top["month"] = top.signal_date.dt.to_period("M")
    churn = tables["turnover_monthly"][["window", "feature", "month", "overlap", "turnover"]].rename(
        columns={"overlap": "top_n_target_overlap", "turnover": "top_n_target_churn"}
    )
    top = top.merge(churn, on=["window", "feature", "month"], how="left", validate="1:1").drop(columns="month")
    tables.update({
        "factor_distributions": pd.concat(distributions, ignore_index=True),
        "coverage_annual": annual,
        "rolling_coverage": rolling,
        "ic_leave_one_year": _leave_year(tables["ic_monthly"], hac_lags),
        "ic_tail_monthly": tails,
        "ic_tail_sensitivity": _tail_sensitivity(tails, hac_lags),
        "quintiles_monthly": quintiles,
        "top_n_monthly": top,
        **_economic_additions(tables, top, quintiles, features, hac_lags),
    })
    return tables
