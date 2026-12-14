"""Aligned factor diagnostics for a fixed exploration window and feature list."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd

from .factor_full_ic import _bh_adjusted, _calendar_curves, _summarize
from .factor_full_sorts import _curves_and_tails, _rank_persistence, _return_rows
from .factor_full_structure import _eigenvalues, _vif
from .metrics import FORECAST_KEYS, hac_mean


def _indexed_months(frame, date_grid):
    dates = pd.DatetimeIndex(frame.signal_date.unique() if date_grid is None else date_grid).sort_values()
    if dates.empty or dates.hasnans or dates.to_period("M").has_duplicates:
        raise ValueError("Supply a nonempty calendar with no duplicate signal months.")
    if not frame.signal_date.isin(dates).all():
        raise ValueError("The signal calendar must include all factor rows.")
    return dates


def _prepare_frame(frame, columns):
    required = [*FORECAST_KEYS, *columns]
    work = frame.loc[:, required].copy()
    work["signal_date"] = pd.to_datetime(work.signal_date)
    if work[FORECAST_KEYS].isna().any().any() or work.duplicated(FORECAST_KEYS).any():
        raise ValueError("Factor diagnostics require one row per observed stock-month key.")
    numeric = [name for name in columns if name != "entry_executable"]
    values = work[numeric].astype(float)
    work[numeric] = values.where(np.isfinite(values))
    return work.sort_values(FORECAST_KEYS, ignore_index=True)


def _rank_pair(left, right):
    if len(left) < 3 or left.nunique() < 2 or right.nunique() < 2:
        return np.nan
    return float(left.rank(method="average").corr(right.rank(method="average")))


def _partial_rank_ic(pairs, feature, controls):
    if len(pairs) <= len(controls) + 2:
        return np.nan, np.nan
    ranks = pairs[[feature, "forward_return", *controls]].rank(method="average")
    y = ranks[[feature, "forward_return"]].to_numpy(dtype=float, copy=True)
    y -= y.mean(axis=0)
    x = ranks[list(controls)].to_numpy(dtype=float, copy=True)
    x -= x.mean(axis=0)
    residues = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    baseline_scale = np.linalg.norm(y, axis=0)
    residual_scale = np.linalg.norm(residues, axis=0)
    finite = (baseline_scale > 0).all()
    unadjusted = float(y[:, 0] @ y[:, 1] / np.prod(baseline_scale)) if finite else np.nan
    if not finite or (residual_scale <= 1e-10 * baseline_scale).any():
        return np.nan, unadjusted
    correlation = np.clip(residues[:, 0] @ residues[:, 1] / np.prod(residual_scale), -1.0, 1.0)
    return float(correlation), unadjusted


def _ic_months(frame, features, window, dates, parents):
    by_date = dict(iter(frame.groupby("signal_date", sort=False)))
    rows = []
    empty = frame.iloc[0:0]
    for date in dates:
        month = by_date.get(date, empty)
        for feature in features:
            pairs = month[[feature, "forward_return"]].dropna()
            varying = len(pairs) >= 3 and pairs[feature].nunique() > 1 and pairs.forward_return.nunique() > 1
            measures = [
                ("rank_ic", _rank_pair(pairs[feature], pairs.forward_return), len(pairs), (), np.nan),
                ("pearson_ic", pairs[feature].corr(pairs.forward_return) if varying else np.nan,
                 len(pairs), (), np.nan),
            ]
            controls = parents.get(feature, ())
            if controls:
                matched = month[[feature, "forward_return", *controls]].dropna()
                partial, matched_ic = _partial_rank_ic(matched, feature, controls)
                measures.append(("partial_rank_ic", partial, len(matched), controls, matched_ic))
            rows.extend((window, "supplied", feature, measure, date, value, len(month), observed,
                         "|".join(controls), matched_ic)
                        for measure, value, observed, controls, matched_ic in measures)
    names = ["window", "representation", "feature", "measure", "signal_date", "ic", "eligible_rows",
             "verified_rows", "controls", "matched_unadjusted_rank_ic"]
    return _calendar_curves(pd.DataFrame(rows, columns=names))


def _ic_family_summary(monthly, group_keys, hac_lags):
    values = _summarize(monthly, group_keys, hac_lags)
    family_keys = [key for key in group_keys if key not in {"feature", "controls"}]
    family = values.groupby(family_keys, sort=False).p_value_2sided
    values["p_value_bh_fdr"] = family.transform(_bh_adjusted)
    values["fdr_family_tests"] = family.transform("count")
    return values


def _ic_tables(frame, features, window, date_grid, parents, blocks, hac_lags):
    monthly = _ic_months(frame, features, window, date_grid, parents)
    keys = ["window", "feature", "measure", "controls"]
    observed_blocks = []
    calendar_month = monthly.signal_date.dt.to_period("M")
    for name, start, end in blocks:
        if pd.Period(start, "M") > pd.Period(end, "M"):
            raise ValueError(f"The factor stability block {name!r} ends before it starts.")
        subset = monthly.loc[calendar_month.between(pd.Period(start, "M"), pd.Period(end, "M"))]
        if len(subset):
            observed_blocks.append(_ic_family_summary(subset.assign(block=name), [*keys, "block"], hac_lags))
    summary = _ic_family_summary(monthly, keys, hac_lags)
    annual = _ic_family_summary(monthly.assign(year=monthly.signal_date.dt.year), [*keys, "year"], hac_lags)
    effects = []
    partial = monthly.loc[monthly.measure.eq("partial_rank_ic")]
    for (name, controls), group in partial.groupby(["feature", "controls"], sort=False):
        matched = group.dropna(subset=["ic", "matched_unadjusted_rank_ic"])
        change = hac_mean(matched.ic - matched.matched_unadjusted_rank_ic, matched.signal_date, lags=hac_lags)
        effects.append((window, name, controls, len(matched), matched.matched_unadjusted_rank_ic.mean(),
                        matched.ic.mean(), change["mean"], change["t_stat"]))
    effects_columns = ["window", "feature", "controls", "matched_months", "unadjusted_mean_rank_ic",
                       "partial_mean_rank_ic", "mean_partial_minus_unadjusted", "difference_hac_t"]
    return {
        "ic_monthly": monthly,
        "ic_summary": summary,
        "ic_annual": annual,
        "partial_ic_summary": pd.DataFrame(effects, columns=effects_columns),
        "ic_blocks": (pd.concat(observed_blocks, ignore_index=True) if observed_blocks
                      else pd.DataFrame(columns=[*summary.columns, "block"])),
    }


def _coverage_tables(frame, features, window, dates):
    values = frame.loc[:, features]
    group = values.groupby(frame.signal_date, sort=True)
    counts = group.count().reindex(dates, fill_value=0)
    rows = group.size().reindex(dates, fill_value=0)
    monthly = counts.rename_axis("signal_date").stack(future_stack=True).rename("finite_rows").reset_index()
    monthly.columns = ["signal_date", "feature", "finite_rows"]
    monthly["pool_rows"] = monthly.signal_date.map(rows)
    monthly["coverage"] = monthly.finite_rows / monthly.pool_rows.replace(0, np.nan)
    monthly["window"] = window
    summary = monthly.groupby(["window", "feature"], as_index=False).agg(
        finite_rows=("finite_rows", "sum"), pool_rows=("pool_rows", "sum"),
        mean_monthly_coverage=("coverage", "mean"), min_monthly_coverage=("coverage", "min"),
    )
    summary["coverage"] = summary.finite_rows / summary.pool_rows.replace(0, np.nan)
    summary["missing_rate"] = 1.0 - summary.coverage
    distributions = values.describe(percentiles=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)).T.rename_axis("feature")
    distributions["skew"] = values.skew()
    distributions["excess_kurtosis"] = values.kurtosis()
    distributions["distinct_values"] = values.nunique()
    distributions["constant_months"] = (group.nunique() == 1).sum()
    distributions["window"] = window
    return {"coverage_summary": summary, "coverage_monthly": monthly,
            "distributions": distributions.reset_index()}


def _dependence_tables(frame, features, window):
    pairs = list(combinations(features, 2))
    rows = []
    for date, month in frame.groupby("signal_date", sort=True):
        scores = month.loc[:, features]
        pearson = scores.corr(method="pearson", min_periods=3)
        spearman = scores.corr(method="spearman", min_periods=3)
        covered = scores.notna().astype(int)
        pair_counts = covered.T @ covered
        rows.extend((window, date, left, right, pearson.loc[left, right], spearman.loc[left, right],
                     int(pair_counts.loc[left, right])) for left, right in pairs)
    columns = ["window", "signal_date", "feature_a", "feature_b", "pearson", "spearman", "pair_rows"]
    monthly = pd.DataFrame(rows, columns=columns)
    correlations = monthly.assign(abs_spearman=monthly.spearman.abs()).groupby(
        ["window", "feature_a", "feature_b"], as_index=False,
    ).agg(mean_pearson=("pearson", "mean"), mean_spearman=("spearman", "mean"),
          sd_pearson=("pearson", "std"), sd_spearman=("spearman", "std"),
          mean_abs_monthly_spearman=("abs_spearman", "mean"),
          valid_pearson_months=("pearson", "count"), valid_spearman_months=("spearman", "count"),
          mean_pair_rows=("pair_rows", "mean"))

    complete = frame.loc[:, features].dropna()
    if len(complete):
        eigenvalues, tolerance = _eigenvalues(complete)
        positive = eigenvalues[eigenvalues > tolerance]
        rank = len(positive)
        shares = positive / positive.sum() if rank else np.array([])
        effective = float(np.exp(-(shares * np.log(shares)).sum())) if rank else 0.0
        condition = float(np.sqrt(positive[0] / positive[-1])) if rank == len(features) else np.inf
        vif = pd.DataFrame(_vif(complete), columns=["feature", "vif", "status"])
    else:
        rank, effective, condition = np.nan, np.nan, np.nan
        vif = pd.DataFrame({"feature": features, "vif": np.nan, "status": "no_complete_stock_months"})
    vif["window"] = window
    vif["complete_rows"] = len(complete)
    finite_vif = vif.vif[np.isfinite(vif.vif)]
    key_hashes = pd.util.hash_pandas_object(frame[FORECAST_KEYS], index=False).to_numpy(dtype="<u8")
    geometry = pd.DataFrame([{
        "window": window, "features": len(features), "pool_rows": len(frame), "complete_rows": len(complete),
        "sample_key_sha256": sha256(key_hashes.tobytes()).hexdigest(),
        "numerical_rank": rank, "effective_rank": effective, "effective_rank_fraction": effective / len(features),
        "condition_number": condition, "mean_abs_pearson": correlations.mean_pearson.abs().mean(),
        "max_abs_pearson": correlations.mean_pearson.abs().max(),
        "mean_abs_spearman": correlations.mean_spearman.abs().mean(),
        "max_abs_spearman": correlations.mean_spearman.abs().max(),
        "median_finite_vif": finite_vif.median(), "max_vif": vif.vif.max(),
        "infinite_vif_features": int(np.isinf(vif.vif).sum()),
    }])
    return {"correlations_monthly": monthly, "correlations": correlations, "geometry": geometry, "vif": vif}


def _turnover_and_persistence(window, feature, month, ordered, history, top_n):
    holdings = set(ordered.permno.head(top_n))
    previous = history.get((month - 1, feature))
    turnover = []
    if previous is not None:
        former = previous[1]
        common = len(former & holdings)
        denominator = max(len(former), len(holdings))
        turnover.append((window, feature, month, len(former), len(holdings), common,
                         1 - common / denominator if denominator else np.nan))
    ranks = ordered[["permno", "score"]]
    persistence = []
    for lag in (1, 3, 6):
        earlier = history.get((month - lag, feature))
        if earlier is not None:
            matched, correlation = _rank_persistence(ranks, earlier[0])
            persistence.append((window, feature, month, lag, matched, correlation))
    history[month, feature] = (ranks, holdings)
    return turnover, persistence


def _economics_tables(frame, features, window, cash, lags, top_n):
    deciles, ic, turnover, persistence, history = [], [], [], [], {}
    for date, month_frame in frame.groupby("signal_date", sort=True):
        month = date.to_period("M")
        for feature in features:
            columns = ["permno", feature, "forward_return", "holding_return", "entry_executable"]
            ordered = month_frame.loc[month_frame[feature].notna(), columns].rename(columns={feature: "score"})
            ordered = ordered.sort_values(["score", "permno"], ascending=[False, True])
            paired = ordered[["score", "forward_return"]].dropna()
            ic.append((window, date, feature, _rank_pair(paired.score, paired.forward_return)))
            if len(ordered) >= 10:
                outcomes, _ = _return_rows(window, date, feature, ordered, cash.get(date, np.nan))
                deciles.extend(outcomes)
            target_turnover, rank_persistence = _turnover_and_persistence(window, feature, month, ordered, history, top_n)
            turnover.extend(target_turnover)
            persistence.extend(rank_persistence)
    decile_columns = ["window", "signal_date", "signal", "basis", "decile", "target_rows", "observed_rows", "mean_return"]
    decile_table = pd.DataFrame(deciles, columns=decile_columns)
    ic_table = pd.DataFrame(ic, columns=["window", "signal_date", "signal", "rank_ic"])
    if len(decile_table):
        tails, curve, monthly_shapes, shapes, spreads = _curves_and_tails(decile_table, ic_table, lags)
    else:
        tail_key = ["window", "signal", "basis", "signal_date"]
        tails = pd.DataFrame(columns=[*tail_key, "ew", "d1", "d10", "spread", "d10_minus_ew", "d1_minus_ew", "rank_ic"])
        curve = pd.DataFrame(columns=["window", "signal", "basis", "decile", "mean_available", "available_months",
                                      "mean_complete_curve_months", "complete_curve_months"])
        shape_columns = ["spearman", "adjacent_up", "adjacent_down", "tail_minus_middle", "high_minus_low_tail", "shape"]
        monthly_shapes = pd.DataFrame(columns=[*tail_key, *shape_columns])
        shapes = pd.DataFrame(columns=["window", "signal", "basis", "complete_curve_months", *shape_columns])
        spreads = pd.DataFrame(columns=["window", "signal", "basis", "metric", "valid_months", "mean_monthly",
                                        "std_monthly", "annualized_arithmetic_mean", "hac_se", "hac_t",
                                        "positive_month_share"])
    for table in (decile_table, tails, curve, monthly_shapes, shapes, spreads):
        table.rename(columns={"signal": "feature"}, inplace=True)
    turnover_monthly = pd.DataFrame(turnover, columns=["window", "feature", "month", "previous_rows", "current_rows",
                                                       "overlap", "turnover"])
    persistence_monthly = pd.DataFrame(persistence, columns=["window", "feature", "month", "lag_months", "common_rows",
                                                             "rank_spearman"])
    turnover_summary = turnover_monthly.groupby(["window", "feature"], as_index=False).agg(
        mean_top_n_turnover=("turnover", "mean"), valid_turnover_months=("turnover", "count"),
        mean_top_n_overlap=("overlap", "mean"),
    )
    persistence_summary = persistence_monthly.groupby(["window", "feature", "lag_months"], as_index=False).agg(
        mean_rank_spearman=("rank_spearman", "mean"), valid_persistence_months=("rank_spearman", "count"),
        mean_common_rows=("common_rows", "mean"),
    )
    return {"deciles_monthly": decile_table, "decile_tails_monthly": tails, "decile_curve_summary": curve,
            "decile_monotonicity_monthly": monthly_shapes, "decile_monotonicity": shapes, "decile_spreads": spreads,
            "turnover_monthly": turnover_monthly, "turnover": turnover_summary,
            "persistence_monthly": persistence_monthly, "persistence": persistence_summary}


def diagnose_factors(frame, features, *, window, rf=None, blocks=(), parent_map=None, hac_lags=3,
                     coverage_frame=None, date_grid=None, include_economics=True, top_n=50):
    """Evaluate one preregistered window without storing security-level outcomes.

    The caller provides a signal-date candidate pool, point-in-time factor exposures,
    and returns already masked to the applicable label maturity cutoff. Candidate IC
    uses available matched return/feature pairs. Dependence uses pairwise available
    exposures and pooled geometry uses complete exposures. For matched comparisons,
    pass the same stock-month keys to the Raw and Engineered calls.
    """
    features = tuple(features)
    if window not in {"train", "validation"} or not features or len(set(features)) != len(features):
        raise ValueError("Supply unique features and an authorized training or validation window.")
    if top_n < 1:
        raise ValueError("The Top N turnover target must be positive.")
    parents = {feature: tuple(controls) for feature, controls in (parent_map or {}).items() if feature in features}
    if any(feature in controls or len(controls) != len(set(controls)) for feature, controls in parents.items()):
        raise ValueError("Partial Rank IC controls must be unique and exclude the factor itself.")
    controls = tuple(dict.fromkeys(name for group in parents.values() for name in group if name not in features))
    outcome_columns = ["forward_return", "holding_return", "entry_executable"] if include_economics else ["forward_return"]
    work = _prepare_frame(frame, [*features, *controls, *outcome_columns])
    coverage = work if coverage_frame is None else _prepare_frame(coverage_frame, features)
    dates = _indexed_months(coverage, date_grid)
    if not work.signal_date.isin(dates).all():
        raise ValueError("Coverage and diagnostic results must use the same signal calendar.")

    tables = {**_coverage_tables(coverage, list(features), window, dates),
              **_dependence_tables(work, list(features), window),
              **_ic_tables(work, features, window, dates, parents, blocks, hac_lags)}
    if include_economics:
        if rf is None:
            cash = pd.Series(dtype=float)
        elif isinstance(rf, pd.DataFrame):
            cash = rf.set_index("signal_date", verify_integrity=True).rf_return
        else:
            cash = rf.copy()
        cash.index = pd.DatetimeIndex(pd.to_datetime(cash.index))
        if not cash.index.is_unique:
            raise ValueError("Cash returns require unique signal dates.")
        tables.update(_economics_tables(work, features, window, cash, hac_lags, top_n))
    return tables


def compare_diagnostics(raw_tables, engineered_tables, *, window):
    """Describe set-level changes on the matched rows supplied to both calls."""
    results = []
    for label, tables in (("Raw", raw_tables), ("Engineered", engineered_tables)):
        geometry = tables["geometry"].iloc[0].to_dict()
        if geometry.pop("window") != window:
            raise ValueError("Both factor summaries must belong to the comparison window.")
        ic = tables["ic_summary"].loc[lambda frame: frame.measure.eq("rank_ic")]
        coverage = tables["coverage_summary"]
        turnover = tables.get("turnover", pd.DataFrame(columns=["mean_top_n_turnover"]))
        results.append({
            "window": window, "feature_set": label, **geometry,
            "mean_abs_factor_rank_ic": ic.mean_ic.abs().mean(), "best_signed_factor_rank_ic": ic.mean_ic.max(),
            "median_abs_factor_rank_ic": ic.mean_ic.abs().median(), "mean_feature_coverage": coverage.coverage.mean(),
            "min_feature_coverage": coverage.coverage.min(), "mean_top_n_turnover": turnover.mean_top_n_turnover.mean(),
        })
    if results[0]["sample_key_sha256"] != results[1]["sample_key_sha256"]:
        raise ValueError("Raw and Engineered comparisons require identical stock-month keys.")
    return pd.DataFrame(results)
