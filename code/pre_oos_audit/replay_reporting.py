"""Reports built from independently bound and verified path ledgers."""

from itertools import combinations

import numpy as np
import pandas as pd

from portfolio_fe.backtest import BacktestResult
from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.metrics import slice_performance_window
from portfolio_fe.oos_evaluation import (
    compare_monthly, formal_decile_metrics, formal_pair_evaluation, formal_performance_metrics, hac_t, verified_months,
)
from portfolio_fe.rank_weight import rank_weight_concentration, rank_weight_evaluation
from portfolio_fe.pipeline import read_frame
from pre_oos_audit.authorization import fixed_models
from pre_oos_audit.replay import HOLD, passive_result


COMMON_FILES = {
    "verified_prefix_performance.csv", "matched_comparisons.csv", "SP500_TR_RF_daily.csv",
    "SP500_TR_RF_monthly.csv", "annual_performance.csv", "holding_overlap.csv", "concentration.csv",
    "portfolio_exposure.csv", "industry_exposure.csv", "settlement_exposure.csv",
}


def summary_files(weighting):
    if weighting == "equal":
        return COMMON_FILES | {"paired_monthly.csv", "paired_summary.csv", "settlement_verified_deciles.csv"}
    return COMMON_FILES | {"rank_weight_comparisons.csv", "rank_weight_paired_monthly.csv"}


def _load(folder):
    daily = pd.read_csv(folder / "daily.csv", parse_dates=["date", "signal_date"])
    monthly = pd.read_csv(folder / "monthly.csv", parse_dates=HOLD)
    holdings = pd.read_csv(folder / "holdings.csv", parse_dates=["date", "signal_date"])
    ledger = pd.read_csv(folder / "trades_and_events.csv", parse_dates=["date", "signal_date"])
    return BacktestResult(daily, monthly, ledger, holdings), read_frame(folder / "targets.csv")


def _continuous_prefix(monthly):
    audited = verified_months(monthly)
    return monthly.iloc[:int(monthly.signal_date.isin(audited.signal_date).cummin().sum())]


def _performance(path, monthly, config, *, gross=None, benchmark=None):
    if monthly.empty:
        return {}
    daily, months = slice_performance_window(path.daily, monthly)
    gross_daily = None
    if gross is not None and monthly.signal_date.isin(verified_months(gross.monthly).signal_date).all():
        gross_daily = slice_performance_window(gross.daily, monthly)[0]
    aligned = {"matched": slice_performance_window(benchmark.daily, monthly)[0]} if benchmark else None
    return formal_performance_metrics(daily, months, aligned, gross_daily=gross_daily, annual_days=config.annual_days)


def _benchmark_row(candidate, benchmark, schedule, cfg):
    comparison = compare_monthly(candidate.monthly, benchmark.monthly, schedule=schedule)
    sample = comparison.loc[comparison.common_month]
    inference = hac_t(sample.difference, sample.signal_date, lags=3)
    prefix_count = int(comparison.common_month.cummin().sum())
    stats = _performance(candidate, candidate.monthly.iloc[:prefix_count], cfg, benchmark=benchmark)
    relative_cagr = np.nan
    if prefix_count:
        baseline = _performance(benchmark, benchmark.monthly.iloc[:prefix_count], cfg)
        if baseline["net_cagr"] > -1:
            relative_cagr = (1 + stats["net_cagr"]) / (1 + baseline["net_cagr"]) - 1
    return {"scheduled_months": len(schedule), "continuous_months": prefix_count, **inference,
            "first_entry_date": stats.get("first_entry_date"), "last_exit_date": stats.get("last_exit_date"),
            "relative_compound_annualized": relative_cagr,
            "ir_common_daily": stats.get("ir_matched"), "tracking_error": stats.get("tracking_error_matched"),
            "annualized_excess_return": stats.get("annualized_excess_return_matched")}


def _exposures(holdings, covariates):
    live = holdings.loc[holdings.weight_verified.eq(True) & holdings.holding_value.gt(0)].copy()
    joined = live.merge(covariates, on=["signal_date", "permno"], how="left", validate="one_to_one")
    weight = joined.post_trade_weight
    joined["known_beta_weight"] = weight.where(np.isfinite(joined.raw_beta_252d), 0)
    joined["beta_contribution"] = joined.raw_beta_252d.where(joined.known_beta_weight.gt(0), 0) * joined.known_beta_weight
    log_size = np.log(joined.signal_market_cap_usd.where(joined.signal_market_cap_usd.gt(0)))
    joined["known_size_weight"] = weight.where(log_size.notna(), 0)
    joined["size_contribution"] = log_size.fillna(0) * joined.known_size_weight
    data = joined.groupby("signal_date")[["post_trade_weight", "known_beta_weight", "beta_contribution",
                                           "known_size_weight", "size_contribution"]].sum()
    data["beta_known_security_weighted"] = data.beta_contribution / data.known_beta_weight.replace(0, np.nan)
    data["geometric_market_cap_usd"] = np.exp(data.size_contribution / data.known_size_weight.replace(0, np.nan))
    industry = (joined.assign(ff12=joined.ff12.astype("string").fillna("unknown")).groupby(["signal_date", "ff12"], as_index=False)
                .post_trade_weight.sum().rename(columns={"post_trade_weight": "weight_of_nav"}))
    return data.reset_index(), industry


def _overlap(loaded, weighting, scenario):
    holdings = {}
    for (model, fee, case, weight), (path, _) in loaded.items():
        if model in EXPERIMENTS and fee == 5 and case == scenario:
            live = path.holdings.loc[path.holdings.weight_verified.eq(True) & path.holdings.holding_value.gt(0)]
            dates = path.daily.loc[path.daily.nav_valid.eq(True) & path.daily.signal_date.notna(), "signal_date"]
            groups = live.groupby("signal_date").permno.agg(set).to_dict()
            holdings[model, weight] = {date: groups.get(date, set()) for date in dates}
    rows = []
    for (model_a, weight_a), (model_b, weight_b) in combinations(holdings, 2):
        if weight_a != weighting and weight_b != weighting:
            continue
        a, b = holdings[model_a, weight_a], holdings[model_b, weight_b]
        for date in sorted(a.keys() & b.keys()):
            union = a[date] | b[date]
            shared = a[date] & b[date]
            rows.append((model_a, weight_a, model_b, weight_b, date, len(a[date]), len(b[date]),
                         len(shared), len(shared) / len(union) if union else np.nan))
    return pd.DataFrame(rows, columns=["model_a", "weight_a", "model_b", "weight_b", "signal_date",
                                       "held_a", "held_b", "common_positions", "jaccard"])


def write_formal_summary(out, records, passive_daily, passive_monthly, config, *, mode, weighting,
                         forecasts, rank_ic, engine, equal_records, covariates, model_scope="full"):
    base = "strict" if mode == "strict_v1" else "base"
    schedule = passive_monthly[HOLD]
    loaded = {(model, fee, case, weight): _load(folder) for weight, collection in
              ((weighting, records), ("equal", equal_records)) for model, fee, case, folder, _ in collection}
    index = BacktestResult(*passive_result(passive_daily, passive_monthly, "sp500_total_ret", "sp500_return"),
                           pd.DataFrame(), pd.DataFrame())
    rf = BacktestResult(*passive_result(passive_daily, passive_monthly, "rf_ret", "rf_return"),
                        pd.DataFrame(), pd.DataFrame())
    metrics, annual, comparisons = [], [], []
    concentration, exposures, industry, event_rows = [], [], [], []
    for model, fee, case, _, audit in records:
        path, targets = loaded[model, fee, case, weighting]
        context = {"model_id": model, "cost_bps": fee, "scenario": case, "settlement_mode": mode,
                   "model_scope": model_scope, "weighting_scheme": weighting, "pool": EXPERIMENTS[model].pool if model in EXPERIMENTS
                   else ("valuation" if model == "EW_VALUE" else "full")}
        prefix = _continuous_prefix(path.monthly)
        gross = loaded.get((model, 0, case, weighting), (None, None))[0]
        metrics.append({**context, **audit, "scheduled_months": len(schedule), **_performance(path, prefix, config, gross=gross)})
        for year, group in prefix.groupby(prefix.signal_date.dt.year):
            annual.append({**context, "signal_year": year, "verified_months": len(group),
                           "scheduled_months": int(schedule.signal_date.dt.year.eq(year).sum()),
                           **_performance(path, group, config, gross=gross)})
        estimate = path.ledger.loc[path.ledger.kind.isin(["estimated_delisting", "unresolved_delisting"])].copy()
        event_rows.append(estimate.assign(**context))
        if case != base:
            continue
        comparisons.append({**context, "benchmark": "SP500_TR", **_benchmark_row(path, index, schedule, config)})
        if model in EXPERIMENTS:
            baseline = "EW_VALUE" if context["pool"] == "valuation" else "EW"
            ew = loaded[baseline, fee, base, "equal"][0]
            comparisons.append({**context, "benchmark": baseline, **_benchmark_row(path, ew, schedule, config)})
        if fee == 5:
            concentration.append(rank_weight_concentration(targets, path.holdings, path.daily).assign(**context))
            numeric, sectors = _exposures(path.holdings, covariates)
            exposures.append(numeric.assign(**context))
            industry.append(sectors.assign(**context))
    for benchmark, path in (("SP500_TR", index), ("RF", rf)):
        metrics.append({"model_id": benchmark, "cost_bps": 0, "scenario": "observed_passive", "settlement_mode": mode,
                        "weighting_scheme": "passive", "scheduled_months": len(schedule), "verified_months": len(schedule),
                        **_performance(path, path.monthly, config, gross=path)})
    tables = {
        "verified_prefix_performance.csv": pd.DataFrame(metrics), "annual_performance.csv": pd.DataFrame(annual),
        "matched_comparisons.csv": pd.DataFrame(comparisons), "SP500_TR_RF_daily.csv": passive_daily,
        "SP500_TR_RF_monthly.csv": passive_monthly, "holding_overlap.csv": _overlap(loaded, weighting, base),
        "concentration.csv": pd.concat(concentration, ignore_index=True),
        "portfolio_exposure.csv": pd.concat(exposures, ignore_index=True),
        "industry_exposure.csv": pd.concat(industry, ignore_index=True),
        "settlement_exposure.csv": pd.concat(event_rows, ignore_index=True),
    }
    if weighting == "equal":
        benchmarks = {"full": loaded["EW", 5, base, "equal"][0].monthly}
        if model_scope == "full":
            benchmarks["valuation"] = loaded["EW_VALUE", 5, base, "equal"][0].monthly
        monthly, summary = formal_pair_evaluation(
            schedule, rank_ic=rank_ic, net_by_model={m: loaded[m, 5, base, "equal"][0].monthly for m in fixed_models(model_scope)},
            ew_by_pool=benchmarks, model_scope=model_scope,
        )
        tables.update({"paired_monthly.csv": monthly, "paired_summary.csv": summary,
                       "settlement_verified_deciles.csv": formal_decile_metrics(forecasts, schedule, engine,
                                                                               fallback_delret=config.fallback_delret)})
    else:
        paths = {(mode, case, model, "fixed", weight, fee): path for (model, fee, case, weight), (path, _) in loaded.items()
                 if case == base and model in {"M1", "M2", "M5", "EW"}}
        summary, monthly = rank_weight_evaluation(paths, annual_days=config.annual_days)
        tables.update({"rank_weight_comparisons.csv": summary, "rank_weight_paired_monthly.csv": monthly})
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False)
