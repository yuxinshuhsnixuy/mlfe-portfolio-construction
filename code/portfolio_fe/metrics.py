"""Aligned portfolio and forecast evaluation for the monthly study."""

from collections.abc import Mapping
from itertools import combinations
from math import sqrt

import numpy as np
import pandas as pd


HOLDING_KEYS = ["signal_date", "entry_date", "exit_date"]
FORECAST_KEYS = ["signal_date", "permno"]


def _finite(values):
    return np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))


def _unique_index(frame, keys):
    indexed = frame.set_index(keys)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate evaluation keys: {keys}.")
    return indexed


def hac_mean(values, dates=None, lags=3):
    """Estimate a mean and its Bartlett/Newey-West standard error.

    Monthly gaps count as gaps in lagged pairs. The residual contribution
    at a missing month is zero rather than shrinking the calendar axis.
    """
    if lags < 0:
        raise ValueError("HAC lags must be nonnegative.")
    series = pd.Series(np.asarray(values, dtype=float))
    if dates is not None and len(series):
        months = pd.PeriodIndex(pd.to_datetime(dates), freq="M")
        if len(months) != len(series) or months.has_duplicates or months.hasnans:
            raise ValueError("HAC requires one dated observation per calendar month.")
        series.index = months
        series = series.reindex(pd.period_range(months.min(), months.max(), freq="M"))
    observed = series.where(np.isfinite(series))
    count = int(observed.count())
    mean = float(observed.mean()) if count else np.nan
    se = np.nan
    if count >= 2:
        score = (observed - mean).fillna(0.0).to_numpy()
        variance_sum = float(score @ score)
        for lag in range(1, min(lags, len(score) - 1) + 1):
            bartlett_weight = 1 - lag / (lags + 1)
            variance_sum += 2 * bartlett_weight * float(score[lag:] @ score[:-lag])
        se = sqrt(max(variance_sum, 0.0)) / count
    return {
        "mean": mean,
        "hac_se": se,
        "t_stat": mean / se if se > 0 else np.nan,
        "observations": count,
        "hac_lags": lags,
    }


def monthly_rank_ic(scored, date_grid=None):
    """Compute one Spearman correlation per signal month on verified pairs."""
    groups = {date: group for date, group in scored.groupby("signal_date", sort=False)}
    dates = pd.DatetimeIndex(list(groups) if date_grid is None else date_grid)
    if dates.has_duplicates or dates.hasnans or not pd.Index(groups).isin(dates).all():
        raise ValueError("Rank IC date grid must be unique and include all scored dates.")
    records = []
    for date in dates.sort_values():
        group = groups.get(date)
        score = np.nan
        count = prediction_rows = 0
        status = "no_predictions"
        if group is not None:
            prediction_valid = _finite(group["prediction"])
            prediction_rows = int(prediction_valid.sum())
            pairs = group.loc[prediction_valid & _finite(group["forward_return"])]
            count = len(pairs)
            if prediction_rows:
                status = "insufficient_pairs"
                if count >= 2:
                    if pairs["forward_return"].nunique() == 1:
                        status = "constant_return"
                    elif pairs["prediction"].nunique() == 1:
                        status = "constant_prediction"
                    else:
                        ranks = pairs[["prediction", "forward_return"]].rank(method="average")
                        score = float(ranks["prediction"].corr(ranks["forward_return"]))
                        status = "ok"
        records.append((date, score, status, prediction_rows, count))
    columns = ["signal_date", "rank_ic", "status", "prediction_rows", "rank_ic_observations"]
    return pd.DataFrame.from_records(records, columns=columns)


def _monthly_deciles(scored, rf):
    rows = []
    for date, group in scored.groupby("signal_date", sort=True):
        size = len(group) // 10
        spread = np.nan
        observed = 0
        status = "too_few_eligible"
        if size:
            status = "missing_predictions"
            if _finite(group["prediction"]).all():
                ordered = group.sort_values(["prediction", "permno"], ascending=[False, True])
                buckets = pd.concat([ordered.head(size), ordered.tail(size)])
                holding_return = buckets["holding_return"].copy()
                failed_entry = buckets["entry_executable"].eq(False).fillna(False)
                holding_return.loc[failed_entry] = rf.get(date, np.nan)
                observed = int(_finite(holding_return).sum())
                status = "unverified_outcomes"
                if observed == 2 * size:
                    spread = float(holding_return.iloc[:size].mean() - holding_return.iloc[size:].mean())
                    status = "ok"
        rows.append(
            (date, len(group), int(_finite(group["forward_return"]).sum()), spread, 2 * size, observed, status)
        )
    columns = [
        "signal_date", "eligible_rows", "label_rows", "decile_spread",
        "decile_target_rows", "decile_observed_rows", "decile_status",
    ]
    return pd.DataFrame.from_records(rows, columns=columns)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def _return_volatility_ratio(returns):
    """Treat dispersion from unit-NAV arithmetic roundoff as zero."""
    deviation = returns.std(ddof=1)
    scale = max(1.0, returns.abs().max())
    floor = 8 * np.finfo(float).eps * scale
    return _ratio(returns.mean(), deviation) if np.isfinite(deviation) and deviation > floor else np.nan


def summarize_prediction_months(monthly, *, hac_lags=3):
    """Aggregate monthly forecast diagnostics, retaining coverage denominators."""
    ic_hac = hac_mean(monthly["rank_ic"], monthly["signal_date"], lags=hac_lags)
    eligible = int(monthly["eligible_rows"].sum())
    predicted = int(monthly["prediction_rows"].sum())
    labeled = int(monthly["label_rows"].sum())
    rank_ic_rows = int(monthly["rank_ic_observations"].sum())
    selected_decile_rows = int(monthly["decile_target_rows"].sum())
    return {
        "months": len(monthly),
        "eligible_rows": eligible,
        "prediction_rows": predicted,
        "prediction_coverage": _ratio(predicted, eligible),
        "label_rows": labeled,
        "label_coverage": _ratio(labeled, eligible),
        "rank_ic_observations": rank_ic_rows,
        "rank_ic_coverage": _ratio(rank_ic_rows, eligible),
        "rank_ic_mean": ic_hac["mean"],
        "rank_ic_hac_se": ic_hac["hac_se"],
        "rank_ic_t": ic_hac["t_stat"],
        "rank_ic_months": ic_hac["observations"],
        "rank_ic_ir": _ratio(ic_hac["mean"], monthly["rank_ic"].std(ddof=1)),
        "constant_prediction_months": int(monthly["status"].eq("constant_prediction").sum()),
        "decile_spread_mean": float(monthly["decile_spread"].mean()),
        "decile_spread_months": int(monthly["decile_spread"].count()),
        "decile_coverage": _ratio(int(monthly["decile_observed_rows"].sum()), selected_decile_rows),
        "decile_target_rows": selected_decile_rows,
        "hac_lags": hac_lags,
    }


def prediction_metrics(predictions, panel, *, rf_monthly=None, hac_lags=3, date_grid=None):
    """Evaluate fixed or annual scores on the corresponding eligible panel.

    D10 and D1 are formed before outcome checks. A failed entry earns cash RF.
    A decile spread is unavailable if a selected holding remains unverified.
    """
    dates = pd.DatetimeIndex(predictions["signal_date"].unique() if date_grid is None else date_grid)
    fields = FORECAST_KEYS + ["forward_return", "holding_return", "entry_executable"]
    eligible = panel.loc[panel["eligible"] & panel["signal_date"].isin(dates), fields]
    grouping = ["model_id", "training_scheme"]
    all_months, summaries = [], []
    rf = pd.Series(dtype=float) if rf_monthly is None else _unique_index(rf_monthly, "signal_date")["rf_return"]
    eligible_keys = pd.MultiIndex.from_frame(eligible[FORECAST_KEYS])
    for (model_id, training_scheme), scores in predictions.groupby(grouping, sort=False):
        indexed_scores = _unique_index(scores, FORECAST_KEYS)
        if not indexed_scores.index.isin(eligible_keys).all():
            raise ValueError("A forecast lacks a matching eligible row in this experiment.")
        scored = eligible.merge(scores[FORECAST_KEYS + ["prediction"]], on=FORECAST_KEYS, how="left", validate="1:1")
        rank_ic = monthly_rank_ic(scored, dates)
        deciles = _monthly_deciles(scored, rf)
        monthly = rank_ic.merge(deciles, on="signal_date", how="left", validate="1:1")
        counts = ["eligible_rows", "label_rows", "decile_target_rows", "decile_observed_rows"]
        monthly[counts] = monthly[counts].fillna(0).astype(int)
        monthly["decile_status"] = monthly["decile_status"].fillna("no_eligible")
        monthly = monthly.assign(model_id=model_id, training_scheme=training_scheme)
        all_months.append(monthly)
        summaries.append({"model_id": model_id, "training_scheme": training_scheme,
                          **summarize_prediction_months(monthly, hac_lags=hac_lags)})
    return (pd.concat(all_months, ignore_index=True) if all_months else pd.DataFrame(),
            pd.DataFrame.from_records(summaries))


def _daily_order(daily):
    frame = daily.sort_values("date").reset_index(drop=True)
    if frame.empty or frame["date"].isna().any() or frame["date"].duplicated().any():
        raise ValueError("Daily performance requires a nonempty unique date grid.")
    return frame


def _benchmark_returns(daily, date_grid):
    daily = _daily_order(daily)
    if not daily["date"].equals(date_grid):
        raise ValueError("Benchmark and strategy daily performance dates differ.")
    return daily["net_return"].where(daily["nav_valid"])


def _return_path(returns, days):
    path = (1 + returns).cumprod()
    terminal = float(path.iloc[-1])
    cagr = terminal ** (365.25 / days) - 1
    # Start at 1 before first-entry costs, so opening fees contribute to drawdown.
    running_peak = path.cummax().clip(lower=1.0)
    return cagr, terminal - 1, float((path / running_peak - 1).min())


def performance_metrics(daily, monthly, benchmarks: Mapping | None = None, *, gross_daily=None, annual_days=252):
    """Evaluate a fee scenario with an explicitly aligned opening NAV and calendar."""
    daily = _daily_order(daily)
    if monthly.empty:
        raise ValueError("Performance requires at least one holding period.")
    dates = daily["date"]
    entry, exit_ = dates.iloc[0], dates.iloc[-1]
    if entry != monthly["entry_date"].min() or exit_ != monthly["exit_date"].max():
        raise ValueError("Daily performance endpoints must match the holding periods.")
    days = (exit_ - entry).days
    if days <= 0 or annual_days <= 0:
        raise ValueError("Performance requires positive elapsed time and annualization.")
    net = daily["net_return"].where(daily["nav_valid"])
    rfs = daily["rf_ret"]
    aligned_benchmarks = {"sp500": daily["sp500_total_ret"]}
    for name, frame in (benchmarks or {}).items():
        aligned_benchmarks[name.lower()] = _benchmark_returns(frame, dates)
    valid_daily = int(_finite(net).sum())
    complete = valid_daily == len(net)
    verified_rebalances = monthly.loc[monthly.entry_nav.notna()] if "entry_nav" in monthly else monthly
    metrics = {
        "first_entry_date": entry,
        "last_exit_date": exit_,
        "daily_observations": len(net) - 1,
        "eligible_daily_marks": len(net),
        "valid_daily_marks": valid_daily,
        "valid_months": int(_finite(monthly["net_return"]).sum()),
        "months": len(monthly),
        "net_cagr": np.nan,
        "gross_cagr": np.nan,
        "gross_minus_net_cagr": np.nan,
        "net_cumulative_return": np.nan,
        "gross_cumulative_return": np.nan,
        "gross_minus_net_cumulative_return": np.nan,
        "annualized_volatility": np.nan,
        "sharpe": np.nan,
        "max_drawdown": np.nan,
        "verified_rebalances": len(verified_rebalances),
        "mean_monthly_turnover_half": float(verified_rebalances["turnover_half"].mean()),
        "transaction_cost": float(verified_rebalances["cost"].sum(min_count=1)),
    }
    for name in aligned_benchmarks:
        metrics[f"ir_{name}"] = np.nan
        metrics[f"valid_daily_marks_{name}"] = int(_finite(aligned_benchmarks[name]).sum())
    if complete:
        cagr, cumulative, drawdown = _return_path(net, days)
        # Move the opening cash-to-portfolio fee onto the first held return
        # for daily risk moments while leaving the opening drawdown intact.
        held_net = net.iloc[1:].copy()
        held_net.iloc[0] = (1 + net.iloc[0]) * (1 + held_net.iloc[0]) - 1
        metrics.update(net_cagr=cagr, net_cumulative_return=cumulative, max_drawdown=drawdown,
                       annualized_volatility=float(held_net.std(ddof=1) * sqrt(annual_days)))
        if _finite(rfs).all():
            excess = held_net - rfs.iloc[1:]
            metrics["sharpe"] = _return_volatility_ratio(excess) * sqrt(annual_days)
        for name, benchmark in aligned_benchmarks.items():
            if _finite(benchmark).all():
                held_benchmark = benchmark.iloc[1:].copy()
                held_benchmark.iloc[0] = (1 + benchmark.iloc[0]) * (1 + held_benchmark.iloc[0]) - 1
                active = held_net - held_benchmark
                metrics[f"ir_{name}"] = _return_volatility_ratio(active) * sqrt(annual_days)
    if gross_daily is not None:
        gross = _benchmark_returns(gross_daily, dates)
        if _finite(gross).all():
            gross_cagr, gross_cumulative, _ = _return_path(gross, days)
            metrics.update(gross_cagr=gross_cagr, gross_cumulative_return=gross_cumulative,
                           gross_minus_net_cagr=gross_cagr - metrics["net_cagr"],
                           gross_minus_net_cumulative_return=gross_cumulative - metrics["net_cumulative_return"])
    return metrics


def slice_performance_window(daily, monthly, *, first_signal=None, last_signal=None):
    """Extract intact months and assign starting/ending close fees to the correct window."""
    monthly = monthly.sort_values("signal_date")
    if first_signal is not None:
        monthly = monthly.loc[monthly["signal_date"].ge(pd.Timestamp(first_signal))]
    if last_signal is not None:
        monthly = monthly.loc[monthly["signal_date"].le(pd.Timestamp(last_signal))]
    if monthly.empty:
        raise ValueError("The performance window contains no scheduled holding periods.")
    first, last = monthly["entry_date"].iloc[0], monthly["exit_date"].iloc[-1]
    frame = _daily_order(daily.loc[daily["date"].between(first, last)])
    if len(frame) < 2 or frame["date"].iloc[0] != first or frame["date"].iloc[-1] != last:
        raise ValueError("The daily path does not span the complete performance window.")
    initial = float(frame.at[0, "pre_trade_nav"])
    frame.at[0, "net_return"] = _ratio(float(frame.at[0, "nav"]), initial) - 1
    frame.loc[0, ["rf_ret", "sp500_total_ret"]] = 0
    end_row = len(frame) - 1
    terminal = float(frame.at[end_row, "pre_trade_nav"])
    frame.at[end_row, "net_return"] = _ratio(terminal, float(frame.at[end_row - 1, "nav"])) - 1
    frame.at[end_row, "nav"] = terminal
    frame.loc[end_row, ["turnover_half", "traded_notional", "cost"]] = 0
    return frame, monthly.reset_index(drop=True)


def performance_deltas(candidate, baseline, *, candidate_ic=None, baseline_ic=None):
    """Compute comparison-table differences as candidate minus baseline."""
    keys = ["net_cagr", "sharpe", "max_drawdown", "mean_monthly_turnover_half", "gross_minus_net_cagr"]
    result = {f"delta_{key}": candidate[key] - baseline[key] for key in keys}
    if candidate_ic is not None and baseline_ic is not None:
        result["delta_rank_ic"] = candidate_ic - baseline_ic
    return result


def paired_comparisons(strategies, ew_by_pool, *, lags=3, date_grid=None):
    """Compute the predeclared fixed/equal, 5 bps paired comparisons.

    Each input frame represents a single already selected fee scenario.
    """
    comparisons = []
    for pool, cohort in [
        ("full", ("M1", "M5", "M2")),
        ("full", ("M3", "M6", "M4")),
        ("valuation", ("V1", "V2", "V3")),
        ("valuation", ("V4", "V5", "V6")),
    ]:
        comparisons.extend((candidate, baseline, pool, "model") for baseline, candidate in combinations(cohort, 2))
    comparisons.extend((a, b, "full", "pca") for a, b in [("M3", "M1"), ("M6", "M5"), ("M4", "M2")])
    comparisons.extend((a, b, "valuation", "valuation") for a, b in [("V4", "V1"), ("V5", "V2"), ("V6", "V3")])
    rows = []
    for candidate, baseline, pool, comparison in comparisons:
        if candidate not in strategies or baseline not in strategies:
            continue
        series = {}
        for label, frame in [("candidate", strategies[candidate]), ("baseline", strategies[baseline]),
                             ("ew", ew_by_pool[pool])]:
            indexed = _unique_index(frame, HOLDING_KEYS)
            net = indexed["net_return"]
            series[label] = net.where(indexed["nav_valid"]) if "nav_valid" in indexed else net
        aligned = pd.DataFrame(series).sort_index()
        all_rows = aligned.reset_index()
        if all_rows["signal_date"].duplicated().any():
            raise ValueError("A paired comparison uses different execution windows for the same signal date.")
        verified = aligned.where(np.isfinite(aligned)).dropna()
        diff = (verified["candidate"] - verified["ew"]) - (verified["baseline"] - verified["ew"])
        stats = hac_mean(diff, verified.index.get_level_values("signal_date"), lags=lags)
        scheduled = pd.DatetimeIndex(
            aligned.index.get_level_values("signal_date") if date_grid is None else date_grid
        )
        if scheduled.has_duplicates or scheduled.hasnans:
            raise ValueError("Paired comparisons require an unambiguous signal date grid.")
        if not aligned.index.get_level_values("signal_date").isin(scheduled).all():
            raise ValueError("Paired returns occur outside the expected signal date grid.")
        missing = scheduled.difference(verified.index.get_level_values("signal_date"))
        rows.append({
            "comparison": comparison,
            "candidate": candidate,
            "baseline": baseline,
            "ew_pool": pool,
            "expected_months": len(scheduled),
            "missing_months": ",".join(missing.strftime("%Y-%m")),
            **stats,
        })
    return pd.DataFrame.from_records(rows)
