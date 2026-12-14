"""Preregistered Phase 14 evaluation of sealed forecasts and certified NAV paths."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .backtest import run_backtest
from .config import EXPERIMENTS
from .metrics import (
    FORECAST_KEYS, HOLDING_KEYS, _benchmark_returns, _daily_order, hac_mean, monthly_rank_ic,
    performance_metrics, summarize_prediction_months,
)


PRIMARY_FAMILIES = {
    "H1": (("M2", "M1"), ("M5", "M1")),
    "H2": (("M3", "M1"), ("M4", "M2"), ("M6", "M5")),
    "H3": (("V4", "V1"), ("V5", "V2"), ("V6", "V3")),
}
_FAMILY_BY_PAIR = {pair: family for family, pairs in PRIMARY_FAMILIES.items() for pair in pairs}
_PAIR_GROUPS = (("M1", "M5", "M2"), ("M3", "M6", "M4"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
FORMAL_PAIRS = tuple((candidate, base) for group in _PAIR_GROUPS for base, candidate in combinations(group, 2))
FORMAL_PAIRS += PRIMARY_FAMILIES["H2"] + PRIMARY_FAMILIES["H3"]
MAIN_ENDPOINTS = ("rank_ic", "net_return_5bps")
IC_FINGERPRINTS = ["eligible_key_sha256", "mature_sample_sha256"]
FIXED_MODEL_SCOPES = {
    "full": frozenset(EXPERIMENTS),
    "core_only": frozenset(model for model, spec in EXPERIMENTS.items() if spec.pool == "full"),
}


def hac_t(values, dates, *, lags=3):
    """Use calendar-lag residual products and a two-sided t(T-1) approximation."""
    result = hac_mean(values, dates, lags=lags)
    n = result["observations"]
    se = result["hac_se"]
    observed = np.asarray(values, dtype=float)
    if n >= 2 and len(np.unique(observed[np.isfinite(observed)])) == 1:
        result["hac_se"] = se = 0.0
    infer = n > lags + 1 and np.isfinite(se) and se > 0
    stat = result["t_stat"] if infer else np.nan
    df = n - 1 if infer else np.nan
    width = student_t.ppf(0.975, df) * se if infer else np.nan
    return {
        **result,
        "t_stat": stat,
        "df": df,
        "ci95_lower": result["mean"] - width,
        "ci95_upper": result["mean"] + width,
        "p_value": float(2 * student_t.sf(abs(stat), df)) if infer else np.nan,
        "inference_status": "ok" if infer else ("insufficient_months" if n <= lags + 1 else "nonpositive_se"),
    }


def _holm(values):
    """Reserve missing hypotheses as p=1, returning an empty result for them."""
    values = np.asarray(values, dtype=float)
    complete = np.where(np.isfinite(values), values, 1.0)
    order = np.argsort(complete, kind="stable")
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(complete[order] * np.arange(len(order), 0, -1)))
    adjusted[~np.isfinite(values)] = np.nan
    return adjusted


def _holding_grid(schedule):
    grid = schedule[HOLDING_KEYS].copy()
    if grid.empty or grid.isna().any().any() or grid.signal_date.dt.to_period("M").duplicated().any():
        raise ValueError("An evaluation schedule requires one complete window per signal month.")
    if not (grid.signal_date.lt(grid.entry_date) & grid.entry_date.lt(grid.exit_date)).all():
        raise ValueError("Evaluation dates must follow signal, entry, and exit order.")
    return grid.sort_values("signal_date", ignore_index=True)


def _net_status(monthly, value):
    finite = np.isfinite(monthly[value].astype(float))
    entry = monthly["entry_nav"].astype(float)
    exit_ = monthly["exit_nav"].astype(float)
    nav = monthly["nav_valid"]
    if not nav.dropna().isin([True, False]).all():
        raise ValueError("Certified NAV status must be boolean.")
    reconciles = np.isclose(monthly[value].astype(float), exit_.div(entry.where(entry.gt(0))) - 1,
                            rtol=1e-11, atol=1e-12)
    status = np.select(
        [~nav.eq(True).fillna(False), ~np.isfinite(entry) | entry.le(0),
         ~np.isfinite(exit_) | exit_.lt(0), ~finite, ~reconciles],
        ["unverified_nav", "nonpositive_or_missing_entry_nav", "invalid_exit_nav", "invalid_return",
         "return_does_not_reconcile"],
        default="ok",
    )
    return pd.Series(status, index=monthly.index)


def verified_months(monthly):
    """Use only completed finite returns with certified NAV and positive opening capital."""
    return monthly.loc[_net_status(monthly, "net_return").eq("ok")].copy()


def _arm(frame, value, name, grid):
    if frame[HOLDING_KEYS].isna().any().any() or frame.signal_date.duplicated().any():
        raise ValueError(f"Missing or duplicate evaluation keys for {name}.")
    if not pd.MultiIndex.from_frame(frame[HOLDING_KEYS]).isin(pd.MultiIndex.from_frame(grid)).all():
        raise ValueError(f"Unexpected holding window for {name}.")
    arm = frame[HOLDING_KEYS + [value]].rename(columns={value: name})
    if {"nav_valid", "entry_nav", "exit_nav"} <= set(frame):
        status = _net_status(frame, value)
    elif value == "net_return":
        raise ValueError("A net return comparison requires certified entry and exit NAV.")
    elif value == "rank_ic":
        status = frame["status"].fillna("missing_rank_ic_status")
        status = status.where(np.isfinite(frame[value].astype(float)) | ~status.eq("ok"), "invalid_rank_ic")
        if not set(IC_FINGERPRINTS) <= set(frame) or frame[IC_FINGERPRINTS].isna().any().any():
            raise ValueError("Rank IC comparisons require eligible and mature sample fingerprints.")
        for field in IC_FINGERPRINTS:
            arm[f"{name}_{field}"] = frame[field]
    else:
        status = pd.Series(np.where(np.isfinite(frame[value].astype(float)), "ok", "invalid_return"), index=frame.index)
    arm[f"{name}_status"] = status
    return arm


def compare_monthly(
    candidate, baseline, *, schedule, candidate_value="net_return", baseline_value="net_return",
    benchmark=None, benchmark_value="net_return",
):
    """Match exact execution windows with explicit observation status for every arm."""
    grid = _holding_grid(schedule)
    arms = [(candidate, candidate_value, "candidate"), (baseline, baseline_value, "baseline")]
    if benchmark is not None:
        arms.append((benchmark, benchmark_value, "benchmark"))
    joined = grid
    valid = np.ones(len(grid), dtype=bool)
    for frame, value, name in arms:
        joined = joined.merge(_arm(frame, value, name, grid), on=HOLDING_KEYS, how="left", validate="one_to_one")
        column = f"{name}_status"
        joined[column] = joined[column].fillna("missing_month")
        joined[name] = joined[name].where(joined[column].eq("ok"))
        valid &= joined[column].eq("ok")
    if candidate_value == baseline_value == "rank_ic":
        for field in IC_FINGERPRINTS:
            mismatch = (
                joined["candidate_status"].ne("missing_month") & joined["baseline_status"].ne("missing_month")
                & joined[f"candidate_{field}"].ne(joined[f"baseline_{field}"])
            )
            if mismatch.any():
                raise ValueError(f"Rank IC sample differs for matched arms: {field}.")
    joined["difference"] = (joined["candidate"] - joined["baseline"]).where(valid)
    joined["common_month"] = valid
    if benchmark is not None:
        joined["candidate_active"] = (joined["candidate"] - joined["benchmark"]).where(valid)
        joined["baseline_active"] = (joined["baseline"] - joined["benchmark"]).where(valid)
    return joined


def _pair_group(schedule, frames, endpoint, lags, benchmarks=None):
    monthly, summary = [], []
    value = "rank_ic" if endpoint == "rank_ic" else "net_return"
    for candidate, baseline in FORMAL_PAIRS:
        family = _FAMILY_BY_PAIR.get((candidate, baseline), "descriptive")
        pool = EXPERIMENTS[candidate].pool
        deferred = candidate not in frames
        if deferred:
            candidate_frame = baseline_frame = next(iter(frames.values())).iloc[:0]
            benchmark = None if benchmarks is None else next(iter(benchmarks.values())).iloc[:0]
        else:
            candidate_frame, baseline_frame = frames[candidate], frames[baseline]
            benchmark = None if benchmarks is None else benchmarks[pool]
        matched = compare_monthly(
            candidate_frame, baseline_frame, schedule=schedule,
            candidate_value=value, baseline_value=value, benchmark=benchmark,
        )
        if deferred:
            for arm in ("candidate", "baseline", "benchmark"):
                if f"{arm}_status" in matched:
                    matched[f"{arm}_status"] = "deferred_model_cohort"
        stats = hac_t(matched.difference, matched.signal_date, lags=lags)
        dates = matched.loc[matched.common_month]
        meta = {
            "endpoint": "ew_active_difference_5bps" if benchmarks is not None else endpoint,
            "candidate_id": candidate, "baseline_id": baseline, "pool": pool,
            "family": family if benchmarks is None else "descriptive",
            "availability_status": "deferred_model_cohort" if deferred else "in_scope",
        }
        if meta["family"] == "descriptive":
            for column in ("hac_se", "t_stat", "df", "ci95_lower", "ci95_upper", "p_value"):
                stats[column] = np.nan
            stats["inference_status"] = "descriptive_by_design"
        if deferred:
            stats["inference_status"] = "deferred_model_cohort"
        if endpoint == "net_return_5bps":
            matched["difference_bps"] = matched.difference * 10_000
            for column in ("mean", "hac_se", "ci95_lower", "ci95_upper"):
                stats[f"{column}_bps"] = stats[column] * 10_000
        monthly.append(matched.assign(**meta))
        summary.append({
            **meta, **stats, "scheduled_months": len(matched),
            "common_first_entry": dates.entry_date.min(), "common_last_exit": dates.exit_date.max(),
            "missing_months": len(matched) - len(dates),
        })
    return monthly, summary


def _require_fixed_equal(frames):
    for frame in frames:
        for column, value in (("training_scheme", "fixed"), ("weighting_scheme", "equal")):
            if column in frame and not frame[column].eq(value).fillna(False).all():
                raise ValueError("The preregistered pair evaluation requires fixed, Equal Weight paths.")


def formal_pair_evaluation(schedule, *, rank_ic=None, net_by_model=None, ew_by_pool=None, lags=3,
                           model_scope="full"):
    """Evaluate the registered contrasts, making a deferred valuation cohort explicit."""
    if lags != 3:
        raise ValueError("Phase 14 preregisters exactly three HAC lags.")
    if model_scope not in FIXED_MODEL_SCOPES:
        raise ValueError("Unknown model scope for the preregistered pair evaluation.")
    model_ids = FIXED_MODEL_SCOPES[model_scope]
    groups = []
    if rank_ic is not None:
        if rank_ic["model_id"].isna().any():
            raise ValueError("Every Rank IC row needs a model ID in the specified scope.")
        groups.append(({model: frame for model, frame in rank_ic.groupby("model_id")}, "rank_ic", None))
    if ew_by_pool is not None and net_by_model is None:
        raise ValueError("A same-pool EW comparison requires model return paths.")
    if net_by_model is not None:
        groups.append((net_by_model, "net_return_5bps", None))
        if ew_by_pool is not None:
            if set(ew_by_pool) != {EXPERIMENTS[model].pool for model in model_ids}:
                raise ValueError("Explicit same-pool EW paths must match the model scope.")
            groups.append((net_by_model, "net_return_5bps", ew_by_pool))
    if not groups:
        raise ValueError("At least one preregistered endpoint is required.")
    episodes, rows = [], []
    for frames, endpoint, benchmarks in groups:
        if set(frames) != model_ids:
            raise ValueError("Formal contrasts require all model paths in the specified scope exactly once.")
        _require_fixed_equal(frames.values())
        if benchmarks is not None:
            _require_fixed_equal(benchmarks.values())
        monthly, summary = _pair_group(schedule, frames, endpoint, lags, benchmarks)
        episodes.extend(monthly)
        rows.extend(summary)
    evidence = pd.DataFrame.from_records(rows)
    evidence[["holm_family_p", "holm_pooled_p"]] = np.nan
    evidence["model_scope"] = model_scope
    evidence["holm_pooled_status"] = "outside_primary_family"
    primary = evidence[evidence.family.ne("descriptive")]
    for _, group in primary.groupby(["family", "endpoint"], sort=False):
        evidence.loc[group.index, "holm_family_p"] = _holm(group.p_value)
    if model_scope == "core_only":
        evidence.loc[primary.index, "holm_pooled_status"] = "pending_full_model_scope"
    elif set(primary.endpoint) == set(MAIN_ENDPOINTS):
        if len(primary) != 16:
            raise AssertionError("The pooled family must contain all sixteen registered hypotheses.")
        evidence.loc[primary.index, "holm_pooled_p"] = _holm(primary.p_value)
        evidence.loc[primary.index, "holm_pooled_status"] = np.where(
            primary.p_value.notna(), "computed", "unestimable_reserved",
        )
    else:
        evidence.loc[primary.index, "holm_pooled_status"] = "pending_other_endpoint"
    return pd.concat(episodes, ignore_index=True).assign(model_scope=model_scope), evidence


def _sample_digest(frame, fields):
    content = frame.sort_values("permno")[fields].to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g")
    return sha256(content.encode("utf-8")).hexdigest()


def formal_rank_ic(predictions, pool, schedule, *, lags=3):
    """Score mature labels, preserving settlement diagnostics for verified replay."""
    grid = _holding_grid(schedule)
    fields = FORECAST_KEYS + ["forward_return", "target_rank", "label_known_date", "rank_known_date"]
    eligible = pool.loc[pool.eligible & pool.signal_date.isin(grid.signal_date), fields + HOLDING_KEYS[1:]]
    windows = eligible[HOLDING_KEYS].drop_duplicates()
    if not pd.MultiIndex.from_frame(windows).isin(pd.MultiIndex.from_frame(grid)).all():
        raise ValueError("Score outcomes do not use the registered holding windows.")
    if eligible.duplicated(FORECAST_KEYS).any():
        raise ValueError("Duplicate eligible model outcome key.")
    fingerprint = []
    for signal, group in eligible.groupby("signal_date", sort=False):
        mature = group.loc[np.isfinite(group.forward_return.astype(float))]
        fingerprint.append({
            "signal_date": signal, "eligible_rows": len(group), "label_rows": len(mature),
            "eligible_key_sha256": _sample_digest(group, ["permno"]),
            "mature_sample_sha256": _sample_digest(mature, fields[1:]),
            "decile_target_rows": 2 * (len(group) // 10), "decile_observed_rows": 0,
            "decile_spread": np.nan, "decile_status": "requires_policy_replay",
        })
    monthly, summaries = [], []
    for (model, scheme), forecast in predictions.groupby(["model_id", "training_scheme"], sort=False):
        scored = eligible.merge(forecast[FORECAST_KEYS + ["prediction"]], on=FORECAST_KEYS,
                                how="outer", validate="one_to_one", indicator=True)
        if not scored.pop("_merge").eq("both").all():
            raise ValueError(f"Forecast and eligible outcome keys differ for {model}.")
        scores = monthly_rank_ic(scored, grid.signal_date).merge(grid, on="signal_date", validate="one_to_one")
        scores = scores.merge(pd.DataFrame.from_records(fingerprint), on="signal_date", how="left",
                              validate="one_to_one")
        if scores[IC_FINGERPRINTS].isna().any().any():
            raise ValueError("Formal eligible sample does not span the registered schedule.")
        monthly.append(scores.assign(model_id=model, training_scheme=scheme))
        result = summarize_prediction_months(scores, hac_lags=lags)
        stats = hac_t(scores.rank_ic, scores.signal_date, lags=lags)
        summaries.append({
            "model_id": model, "training_scheme": scheme, **result, "rank_ic_hac_se": stats["hac_se"],
            "rank_ic_t": stats["t_stat"], "rank_ic_ci95_lower": stats["ci95_lower"],
            "rank_ic_ci95_upper": stats["ci95_upper"], "rank_ic_p_value": stats["p_value"],
        })
    return pd.concat(monthly, ignore_index=True), pd.DataFrame.from_records(summaries)


def _one_period_return(period, basket, engine, fallback_delret):
    targets = basket[FORECAST_KEYS].sort_values("permno").copy()
    targets["target_weight"] = 1 / len(targets)
    result = run_backtest(targets, period, engine, cost_bps=0, fallback_delret=fallback_delret)
    complete = verified_months(result.monthly)
    if not complete.empty:
        return float(complete.net_return.iloc[0]), "ok"
    return np.nan, _net_status(result.monthly, "net_return").iloc[0]


def formal_decile_metrics(forecasts, schedule, engine, *, fallback_delret=-0.30):
    """Replay selected deciles and same-pool EW independently for each signal, gross of trading costs."""
    grid = _holding_grid(schedule).set_index("signal_date", drop=False)
    gross_ew, rows = {}, []
    for (model, signal), group in forecasts.groupby(["model_id", "signal_date"], sort=True):
        period = grid.loc[[signal]].reset_index(drop=True)
        size = len(group) // 10
        values = {
            "top_decile_gross": np.nan, "bottom_decile_gross": np.nan, "same_pool_ew_gross": np.nan,
            "top_decile_status": "too_few_eligible", "bottom_decile_status": "too_few_eligible",
            "same_pool_ew_status": "too_few_eligible",
        }
        if group.permno.duplicated().any() or not np.isfinite(group.prediction.astype(float)).all():
            raise ValueError(f"Invalid frozen prediction ranks for {model} at {signal}.")
        if size:
            ordered = group.sort_values(["prediction", "permno"], ascending=[False, True])
            for field, basket in (("top_decile", ordered.head(size)), ("bottom_decile", ordered.tail(size))):
                values[f"{field}_gross"], values[f"{field}_status"] = _one_period_return(
                    period, basket, engine, fallback_delret,
                )
            digest = _sample_digest(group, ["permno"])
            key = (signal, digest)
            if key not in gross_ew:
                gross_ew[key] = _one_period_return(period, group, engine, fallback_delret)
            values["same_pool_ew_gross"], values["same_pool_ew_status"] = gross_ew[key]
        rows.append({
            **period.iloc[0].to_dict(), "model_id": model, "eligible_rows": len(group), "decile_size": size,
            **values,
            "decile_spread": values["top_decile_gross"] - values["bottom_decile_gross"],
            "top_decile_minus_ew": values["top_decile_gross"] - values["same_pool_ew_gross"],
        })
    return pd.DataFrame.from_records(rows)


def _held_returns(values):
    observed = values.iloc[1:].copy()
    observed.iloc[0] = (1 + values.iloc[0]) * (1 + observed.iloc[0]) - 1
    return observed


def formal_performance_metrics(daily, monthly, benchmarks=None, *, gross_daily=None, annual_days=252):
    """Extend frozen performance definitions for the certified formal reporting window."""
    result = performance_metrics(
        daily, monthly, benchmarks, gross_daily=gross_daily, annual_days=annual_days,
    )
    accepted = verified_months(monthly)
    drawdown = abs(result["max_drawdown"])
    result.update(
        calmar=result["net_cagr"] / drawdown if drawdown > 0 else np.nan,
        sortino=np.nan,
        monthly_win_rate=float(accepted.net_return.gt(0).mean()),
        annualized_turnover_half=12 * result["mean_monthly_turnover_half"],
    )
    daily = _daily_order(daily)
    strategy = daily.net_return.where(daily.nav_valid)
    complete = len(accepted) == len(monthly) and np.isfinite(strategy).all()
    if complete:
        held = _held_returns(strategy)
        excess = held - daily.rf_ret.iloc[1:]
        downside = np.sqrt(excess.clip(upper=0).pow(2).mean())
        if np.isfinite(excess).all() and downside > 0:
            result["sortino"] = float(excess.mean() / downside * np.sqrt(annual_days))
    benchmark_returns = {"sp500": daily.sp500_total_ret}
    for name, frame in (benchmarks or {}).items():
        benchmark_returns[name.lower()] = _benchmark_returns(frame, daily.date)
    for name, benchmark in benchmark_returns.items():
        active = held - _held_returns(benchmark) if complete and np.isfinite(benchmark).all() else None
        result[f"tracking_error_{name}"] = np.nan if active is None else float(active.std(ddof=1) * np.sqrt(annual_days))
        result[f"annualized_excess_return_{name}"] = np.nan if active is None else float(active.mean() * annual_days)
    return result
