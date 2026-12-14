"""Build the registered daily feature candidates on the benchmark calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import _compound


KEYS = ("signal_date", "permno")
DAILY_COLUMNS = (
    "permno", "date", "ret_total", "price_usd", "price_flag", "trading_status",
    "volume_shares", "shares_out_thousands", "cum_price_factor",
)
BENCHMARK_COLUMNS = ("date", "rf_ret", "mkt_excess_ret")
DAILY_CANDIDATES = (
    "rev_21d",
    "mom_3_1",
    "mom_6_1",
    "risk_adj_mom_6_1",
    "residual_mom_6_1",
    "amihud_21d",
    "share_turnover_21d",
    "abnormal_turnover",
    "downside_vol_63d",
    "high52w_distance",
)

RECENT_SESSIONS = 21
MOMENTUM_3M_SESSIONS = 63 - RECENT_SESSIONS
MOMENTUM_6M_SESSIONS = 126 - RECENT_SESSIONS
MARKET_FIT_SESSIONS = 252
MAX_LOOKBACK = RECENT_SESSIONS + MOMENTUM_6M_SESSIONS + MARKET_FIT_SESSIONS


def _finite(series: pd.Series) -> pd.Series:
    return series.where(np.isfinite(series))


def _positive(series: pd.Series) -> pd.Series:
    return _finite(series).where(series.gt(0))


def _residual_momentum(
    returns: pd.Series,
    market: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Compound daily excess-return innovations from pre-formation coefficients."""
    stock_excess = _finite(returns - market["rf_ret"])
    market_excess = _finite(market["mkt_excess_ret"])
    stock_excess = stock_excess.where(market_excess.notna())
    market_excess = market_excess.where(stock_excess.notna())
    stock_fit = stock_excess.rolling(MARKET_FIT_SESSIONS)
    market_fit = market_excess.rolling(MARKET_FIT_SESSIONS)
    market_variance = market_fit.var()
    market_moved = market_fit.max().gt(market_fit.min())
    beta = stock_fit.cov(market_excess) / market_variance.where(
        market_variance.gt(0) & market_moved
    )
    intercept = stock_fit.mean() - beta * market_fit.mean()
    beta_values = beta.to_numpy(dtype=float)
    intercept_values = intercept.to_numpy(dtype=float)
    stock_values = stock_excess.to_numpy(dtype=float)
    market_values = market_excess.to_numpy(dtype=float)

    result = np.full(len(signal_dates), np.nan)
    for signal_index, position in enumerate(returns.index.get_indexer(signal_dates)):
        # Fit lags 126..377, then score lags 21..125 using that frozen fit.
        fit_end = position - RECENT_SESSIONS - MOMENTUM_6M_SESSIONS
        if fit_end < MARKET_FIT_SESSIONS - 1:
            continue
        beta_at_fit = beta_values[fit_end]
        intercept_at_fit = intercept_values[fit_end]
        if not np.isfinite(beta_at_fit) or not np.isfinite(intercept_at_fit):
            continue
        formation = slice(fit_end + 1, position - RECENT_SESSIONS + 1)
        innovations = stock_values[formation] - (
            intercept_at_fit + beta_at_fit * market_values[formation]
        )
        if np.isfinite(innovations).all() and (innovations >= -1).all():
            result[signal_index] = np.prod(1 + innovations) - 1
    return pd.Series(result, index=signal_dates)


def _stock_candidates(
    stock: pd.DataFrame, market: pd.DataFrame, signal_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Construct trailing, complete-window exposures for one aligned security."""
    returns = _finite(stock["ret_total"]).where(stock["ret_total"].ge(-1))
    skipped_returns = returns.shift(RECENT_SESSIONS)
    medium_momentum = _compound(skipped_returns, MOMENTUM_6M_SESSIONS)
    formation = skipped_returns.rolling(MOMENTUM_6M_SESSIONS)
    medium_risk = formation.std() * np.sqrt(MOMENTUM_6M_SESSIONS)
    medium_risk = medium_risk.where(formation.max().gt(formation.min()))

    price = _positive(stock["price_usd"])
    volume = _finite(stock["volume_shares"]).where(stock["volume_shares"].ge(0))
    active = stock["trading_status"].eq("A").fillna(False)
    actual_trade = active & stock["price_flag"].eq("TR").fillna(False)
    dollar_volume_million = (price * volume / 1_000_000).where(actual_trade)
    turnover = volume.where(active) / (1_000 * _positive(stock["shares_out_thousands"]))
    recent_turnover = turnover.rolling(RECENT_SESSIONS).mean()
    baseline_turnover = turnover.shift(RECENT_SESSIONS).rolling(63).mean()
    accepted_price = price.where(stock["price_flag"].isin(["TR", "BA"]))
    adjusted_price = accepted_price / _positive(stock["cum_price_factor"])

    features = pd.DataFrame({
        "rev_21d": -_compound(returns, RECENT_SESSIONS),
        "mom_3_1": _compound(skipped_returns, MOMENTUM_3M_SESSIONS),
        "mom_6_1": medium_momentum,
        "risk_adj_mom_6_1": medium_momentum / medium_risk.where(medium_risk.gt(0)),
        "amihud_21d": (returns.abs() / _positive(dollar_volume_million)).rolling(21).mean(),
        "share_turnover_21d": recent_turnover,
        "abnormal_turnover": recent_turnover / baseline_turnover.where(baseline_turnover.gt(0)),
        "downside_vol_63d": np.sqrt(returns.clip(upper=0).pow(2).rolling(63).mean()),
        "high52w_distance": adjusted_price / adjusted_price.rolling(252).max() - 1,
    }).reindex(signal_dates)
    features["residual_mom_6_1"] = _residual_momentum(returns, market, signal_dates)
    return features.loc[:, list(DAILY_CANDIDATES)].replace([np.inf, -np.inf], np.nan)


def build_daily_candidates(
    daily_market: pd.DataFrame,
    benchmark_daily: pd.DataFrame,
    signal_keys: pd.DataFrame,
) -> pd.DataFrame:
    """Return one label-free row per requested key, in the original key order.

    The two market inputs use the existing normalized handoff schema with date
    columns parsed to timestamps. An absent stock session stays missing on the
    benchmark calendar. Input history after a signal is never used for that
    signal. Cross-sectional exposures are constructed separately.
    """
    result = signal_keys.loc[:, list(KEYS)].copy().reset_index(drop=True)
    if result.isna().any().any() or result.duplicated().any():
        raise ValueError("Signal keys must be complete and unique.")
    market = benchmark_daily.loc[:, list(BENCHMARK_COLUMNS)].set_index("date").sort_index()
    if market.index.hasnans or not market.index.is_unique:
        raise ValueError("The benchmark calendar must have complete and unique dates.")
    if not result["signal_date"].isin(market.index).all():
        raise ValueError("Every signal date must be on the benchmark calendar.")
    daily = daily_market.loc[:, list(DAILY_COLUMNS)]
    if daily[["permno", "date"]].isna().any().any() or daily.duplicated(["permno", "date"]).any():
        raise ValueError("Daily market keys must be complete and unique.")
    grouped_daily = daily.groupby("permno", sort=False).indices
    result[list(DAILY_CANDIDATES)] = np.nan

    for permno, keys in result.groupby("permno", sort=False):
        daily_rows = grouped_daily.get(permno)
        if daily_rows is None:
            continue
        dates = pd.DatetimeIndex(keys["signal_date"])
        first = max(0, market.index.get_loc(dates.min()) - MAX_LOOKBACK + 1)
        last = market.index.get_loc(dates.max()) + 1
        window = market.iloc[first:last]
        aligned = daily.iloc[daily_rows].set_index("date").reindex(window.index)
        values = _stock_candidates(aligned, window, dates)
        result.loc[keys.index, list(DAILY_CANDIDATES)] = values.to_numpy()
    return result
