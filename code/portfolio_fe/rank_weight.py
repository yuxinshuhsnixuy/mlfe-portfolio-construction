"""Frozen Top 50 weights and descriptive comparisons of independent replays."""

from itertools import product
from math import sqrt

import numpy as np
import pandas as pd

from .backtest import BacktestResult, build_targets
from .config import EXPERIMENTS, RAW_IDS
from .metrics import HOLDING_KEYS, performance_metrics, slice_performance_window


TOP_N = 50
KEYS = ["signal_date", "permno"]
COMPARISON_METRICS = (
    "net_cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown", "calmar",
    "net_cumulative_return", "mean_monthly_turnover_half", "annualized_turnover_half",
    "transaction_cost", "monthly_win_rate", "ir_sp500", "ir_peer",
)


def formal_model_targets(scores, *, model_id, training_scheme="fixed", weighting_scheme="equal"):
    """Build a complete, deterministic official Top 50 using the shared target builder."""
    if model_id not in EXPERIMENTS or training_scheme not in {"fixed", "annual"}:
        raise ValueError("Unrecognized model or training scheme for formal targets.")
    if weighting_scheme not in {"equal", "rank"}:
        raise ValueError("Unrecognized formal target weighting scheme.")
    if weighting_scheme == "rank" and (model_id not in RAW_IDS or training_scheme != "fixed"):
        raise ValueError("Rank weights are approved only for fixed M1, M2, and M5.")
    if scores.empty or not set(KEYS + ["prediction"]).issubset(scores.columns):
        raise ValueError("Formal targets require dated securities and predictions.")
    for column, expected in (("model_id", model_id), ("training_scheme", training_scheme)):
        if column in scores and not scores[column].eq(expected).fillna(False).all():
            raise ValueError(f"Predictions contain inconsistent {column} values.")
    pool = scores[KEYS + ["prediction"]].copy()
    permnos = pd.to_numeric(pool["permno"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(permnos) & (permnos == np.floor(permnos)) & (permnos > 0)
            & (permnos < np.iinfo(np.int64).max)).all():
        raise ValueError("Formal targets require positive integer security identifiers.")
    pool["permno"] = permnos.astype(np.int64)
    targets = build_targets(pool, top_n=TOP_N, weighting=weighting_scheme)
    if not targets.groupby("signal_date").size().eq(TOP_N).all():
        raise ValueError("Every formal strategy signal requires exactly 50 selected securities.")
    return targets


def rank_weight_concentration(targets, holdings, daily=None):
    """Report target HHI and verified rebalance-close security-book HHI.

    Positive valued positions are normalized by their own sum. Cash and value
    outside the holdings ledger are excluded and shown as fractions of verified NAV.
    """
    if targets.duplicated(KEYS).any() or targets[KEYS].isna().any().any():
        raise ValueError("Concentration requires unique and complete target keys.")
    weights = targets["target_weight"].to_numpy(dtype=float)
    if not (np.isfinite(weights) & (weights > 0)).all():
        raise ValueError("Target weights must be finite and positive.")
    target_groups = targets.groupby("signal_date")["target_weight"]
    if not np.allclose(target_groups.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Each target book must sum to one for concentration reporting.")
    result = target_groups.agg(target_count="size", target_hhi=lambda w: w.pow(2).sum())
    result["target_effective_count"] = 1 / result["target_hhi"]
    if holdings.duplicated(KEYS).any():
        raise ValueError("Concentration requires unique rebalance holdings.")
    holding_groups = {date: group for date, group in holdings.groupby("signal_date")}
    columns = ["actual_count", "actual_hhi", "actual_effective_count", "securities_share_of_nav",
               "cash_share_of_nav", "other_share_of_nav", "actual_weight_verified"]
    result = result.assign(**{col: np.nan for col in columns[:-1]}, actual_weight_verified=False)
    if daily is not None:
        daily.set_index("date", verify_integrity=True)
        rebalance = (daily.loc[daily["signal_date"].notna()].sort_values("date")
                     .drop_duplicates("signal_date").set_index("signal_date"))
    for date in result.index:
        group = holding_groups.get(date, holdings.iloc[0:0])
        if not group["weight_verified"].eq(True).fillna(False).all():
            continue
        mark = None
        if daily is not None:
            if date not in rebalance.index:
                continue
            mark = rebalance.loc[date]
            if not group["date"].eq(mark["date"]).all():
                raise ValueError("Holdings and daily rebalance-close dates differ.")
            if (pd.isna(mark["nav_valid"]) or not bool(mark["nav_valid"])
                    or not np.isfinite(mark["nav"]) or mark["nav"] <= 0):
                continue
        elif group.empty:
            continue
        values = group["holding_value"].to_numpy(dtype=float)
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError("Verified long-only holdings require finite, nonnegative values.")
        count = (values > 0).sum()
        total = values.sum()
        result.at[date, "actual_count"] = count
        result.at[date, "actual_weight_verified"] = True
        if count:
            hhi = np.square(values / total).sum()
            result.loc[date, ["actual_hhi", "actual_effective_count"]] = [hhi, 1 / hhi]
        if mark is not None:
            share = total / mark["nav"]
            cash_share = mark["cash"] / mark["nav"]
            result.loc[date, columns[3:6]] = [share, cash_share, 1 - share - cash_share]
    return result.reset_index()


def _passive_sp500(path):
    daily = path.daily.assign(net_return=path.daily["sp500_total_ret"])
    daily["nav_valid"] = np.isfinite(daily["net_return"])
    daily["nav"] = (1 + daily["net_return"]).cumprod(skipna=False)
    daily["pre_trade_nav"] = daily["nav"]
    daily[["turnover_half", "cost", "traded_notional"]] = 0.0
    monthly = path.monthly.assign(net_return=path.monthly["sp500_return"], turnover_half=0.0, cost=0.0)
    monthly["nav_valid"] = np.isfinite(monthly["net_return"])
    return BacktestResult(daily, monthly, pd.DataFrame(), pd.DataFrame())


def _aligned_returns(left, right):
    frames = []
    for path in (left, right):
        monthly = path.monthly.set_index(HOLDING_KEYS, verify_integrity=True).sort_index()
        if monthly.index.get_level_values("signal_date").has_duplicates:
            raise ValueError("A signal has more than one holding period in a rank comparison.")
        returns = monthly["net_return"]
        if "nav_valid" in monthly:
            returns = returns.where(monthly["nav_valid"].eq(True).fillna(False))
        frames.append(returns.where(np.isfinite(returns)))
    if not frames[0].index.equals(frames[1].index):
        raise ValueError("Ranking comparisons require the same signal and execution dates.")
    return pd.concat(frames, axis=1, keys=["candidate_net_return", "baseline_net_return"])


def _path_summary(daily, monthly, peer, annual_days):
    summary = performance_metrics(daily, monthly, {"peer": peer}, annual_days=annual_days)
    net = daily["net_return"].where(daily["nav_valid"])
    held = net.iloc[1:].copy()
    held.iloc[0] = (1 + net.iloc[0]) * (1 + held.iloc[0]) - 1
    excess = held - daily["rf_ret"].iloc[1:]
    downside = sqrt(excess.clip(upper=0).pow(2).mean())
    drawdown = summary["max_drawdown"]
    summary.update(
        sortino=float(excess.mean() * sqrt(annual_days) / downside) if excess.notna().all() and downside > 0 else np.nan,
        calmar=summary["net_cagr"] / abs(drawdown) if drawdown < 0 else np.nan,
        annualized_turnover_half=12 * summary["mean_monthly_turnover_half"],
        monthly_win_rate=float(monthly["net_return"].gt(0).mean()),
    )
    return {key: summary[key] for key in COMPARISON_METRICS}


def rank_weight_evaluation(paths, *, annual_days=252):
    """Compare fixed Rank Weight paths using complete common monthly returns.

    Keys are ``(policy, scenario, model_id, training_scheme, weighting_scheme, fee_bps)``.
    The same-pool benchmark key uses model ``EW`` and weighting ``equal``.
    Returns comparison summaries and the underlying monthly paired returns.
    Risk and wealth statistics use only the opening contiguous verified window.
    """
    summaries, observations = [], []
    groups = sorted({(policy, scenario, fee) for policy, scenario, _, _, _, fee in paths})
    for policy, scenario, fee in groups:
        pairs = [(model, "rank", model, "equal", "rank_minus_equal") for model in RAW_IDS]
        pairs += [(model, "rank", "M1", "rank", "rank_tree_minus_rank_ridge") for model in ("M2", "M5")]
        pairs += [(model, weight, benchmark, "equal" if benchmark == "EW" else "passive", "benchmark")
                  for model, weight, benchmark in product(RAW_IDS, ("equal", "rank"), ("EW", "SP500_TR"))]
        for model, weight, baseline, baseline_weight, comparison in pairs:
            source = paths.get((policy, scenario, model, "fixed", weight, fee))
            if source is None:
                continue
            other = (_passive_sp500(source) if baseline == "SP500_TR" else
                     paths.get((policy, scenario, baseline, "fixed", baseline_weight, fee)))
            if other is None:
                continue
            identity = dict(policy=policy, scenario=scenario, cost_bps=fee, model_id=model,
                            weighting_scheme=weight, baseline_model_id=baseline,
                            baseline_weighting_scheme=baseline_weight, comparison=comparison)
            aligned = _aligned_returns(source, other)
            aligned["common_verified"] = aligned.notna().all(axis=1)
            aligned["monthly_net_return_difference"] = aligned["candidate_net_return"] - aligned["baseline_net_return"]
            prefix = aligned["common_verified"].cummin()
            aligned["in_contiguous_window"] = prefix
            observations.append(aligned.reset_index().assign(**identity))
            row = dict(**identity, expected_months=len(aligned), common_months=int(aligned["common_verified"].sum()),
                       continuous_months=int(prefix.sum()), first_signal=pd.NaT, last_signal=pd.NaT,
                       mean_monthly_net_difference=float(aligned["monthly_net_return_difference"].mean()))
            for key in COMPARISON_METRICS:
                row.update({f"candidate_{key}": np.nan, f"baseline_{key}": np.nan, f"delta_{key}": np.nan})
            if prefix.any():
                dates = aligned.index.get_level_values("signal_date")[prefix]
                window = {"first_signal": dates[0], "last_signal": dates[-1]}
                candidate_daily, candidate_monthly = slice_performance_window(source.daily, source.monthly, **window)
                baseline_daily, baseline_monthly = slice_performance_window(other.daily, other.monthly, **window)
                candidate = _path_summary(candidate_daily, candidate_monthly, baseline_daily, annual_days)
                reference = _path_summary(baseline_daily, baseline_monthly, candidate_daily, annual_days)
                row.update(window)
                for key in COMPARISON_METRICS:
                    row.update({f"candidate_{key}": candidate[key], f"baseline_{key}": reference[key],
                                f"delta_{key}": candidate[key] - reference[key]})
            summaries.append(row)
    monthly = pd.concat(observations, ignore_index=True) if observations else pd.DataFrame()
    return pd.DataFrame.from_records(summaries), monthly
