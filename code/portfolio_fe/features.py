"""Point-in-time market features and signal-date cross-sectional scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURES = (
    "mom_3m",
    "mom_6m",
    "mom_12_1",
    "ma20_60",
    "ma50_200",
    "vol_21d",
    "vol_63d",
    "vol_252d",
    "avg_dollar_volume_21d",
    "relative_volume",
    "beta_252d",
    "idio_vol_252d",
    "sector_relative_6m",
)

_DAILY_FIELDS = [
    "permno",
    "price_usd",
    "price_flag",
    "ret_total",
    "volume_shares",
    "shares_out_thousands",
    "cum_price_factor",
    "cum_share_factor",
]


def _compound(returns: pd.Series, window: int) -> pd.Series:
    """Return a complete rolling compound, including valid total losses."""
    gross = 1.0 + returns
    total_loss = gross.eq(0)
    log_gross = np.log(gross.mask(total_loss, 1.0))
    compound = np.expm1(log_gross.rolling(window).sum())
    return compound.mask(compound.notna() & total_loss.rolling(window).sum().gt(0), -1.0)


def _daily_features(stock: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Compute trailing features on an already aligned market calendar."""
    returns = stock["ret_total"].where(
        np.isfinite(stock["ret_total"]) & stock["ret_total"].ge(-1.0)
    )
    traded_or_quoted = stock["price_flag"].isin(["TR", "BA"])
    price = stock["price_usd"].where(
        np.isfinite(stock["price_usd"]) & stock["price_usd"].gt(0) & traded_or_quoted
    )
    volume = stock["volume_shares"].where(
        np.isfinite(stock["volume_shares"]) & stock["volume_shares"].ge(0)
    )
    price_factor = stock["cum_price_factor"].where(
        np.isfinite(stock["cum_price_factor"]) & stock["cum_price_factor"].gt(0)
    )
    share_factor = stock["cum_share_factor"].where(
        np.isfinite(stock["cum_share_factor"]) & stock["cum_share_factor"].gt(0)
    )
    # Rebasing prices and volumes to the signal date multiplies each window
    # by a common constant, which cancels in these two types of ratios.
    adjusted_price = price / price_factor
    adjusted_volume = volume * share_factor
    volume_baseline = adjusted_volume.shift(21).rolling(63).mean()

    stock_excess = returns - market["rf_ret"]
    market_excess = market["mkt_excess_ret"].where(np.isfinite(stock_excess))
    market_variance = market_excess.rolling(252).var(ddof=1)
    stock_variance = stock_excess.rolling(252).var(ddof=1)
    covariance = stock_excess.rolling(252).cov(market_excess, ddof=1)
    market_moved = market_excess.rolling(252).max().gt(market_excess.rolling(252).min())
    beta = covariance / market_variance.where(market_variance.gt(0) & market_moved)
    residual_variance = stock_variance - beta * covariance

    features = pd.DataFrame(index=stock.index)
    features["mom_3m"] = _compound(returns, 63)
    features["mom_6m"] = _compound(returns, 126)
    features["mom_12_1"] = _compound(returns.shift(21), 252 - 21)
    features["ma20_60"] = adjusted_price.rolling(20).mean() / adjusted_price.rolling(60).mean() - 1
    features["ma50_200"] = adjusted_price.rolling(50).mean() / adjusted_price.rolling(200).mean() - 1
    for window in (21, 63, 252):
        features[f"vol_{window}d"] = returns.rolling(window).std(ddof=1)
    features["avg_dollar_volume_21d"] = np.log1p((price * volume).rolling(21).mean())
    features["relative_volume"] = adjusted_volume.rolling(21).mean() / volume_baseline.where(
        volume_baseline.gt(0)
    )
    features["beta_252d"] = beta
    # This is the sample standard deviation of fitted residuals, using N-1.
    # Values within roundoff of a perfect fit are treated as exactly zero.
    roundoff = 32 * np.finfo(float).eps * stock_variance
    features["idio_vol_252d"] = np.sqrt(residual_variance.mask(residual_variance.abs().le(roundoff), 0))
    shares = stock["shares_out_thousands"].where(stock["shares_out_thousands"].gt(0))
    features["signal_market_cap_usd"] = price * shares * 1_000
    return features.replace([np.inf, -np.inf], np.nan)


def standardize_cross_section(
    values: pd.DataFrame, signal_dates: pd.Series, winsor_limits: tuple[float, float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Winsorize then use population z-scores independently on each signal date.

    Inputs contain the desired signal-date pool, without any label filtering.
    The second output records each date and constant feature set to zero.
    """
    standardized = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    constants = []
    for signal_date, cross_section in values.groupby(signal_dates, sort=True):
        bounds = cross_section.quantile(list(winsor_limits))
        clipped = cross_section.clip(bounds.iloc[0], bounds.iloc[1], axis=1)
        constant = clipped.max().eq(clipped.min())
        z_score = (clipped - clipped.mean()) / clipped.std(ddof=0).mask(constant)
        z_score.loc[:, constant] = clipped.loc[:, constant].where(
            clipped.loc[:, constant].isna(), 0.0
        )
        standardized.loc[cross_section.index] = z_score
        constants.extend(
            {"signal_date": signal_date, "feature": name} for name in constant.index[constant]
        )
    return standardized, pd.DataFrame(constants, columns=["signal_date", "feature"])


def build_features(data, config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the original membership keys with raw/scaled features and monthly coverage."""
    panel = data.universe.copy().sort_values(["signal_date", "permno"]).reset_index(drop=True)
    market = data.benchmark.set_index("date")[["rf_ret", "mkt_excess_ret"]].sort_index()
    daily = data.daily.set_index("date")[_DAILY_FIELDS]
    daily_groups = daily.groupby("permno", sort=False).indices
    fields = [*FEATURES[:-1], "signal_market_cap_usd"]
    panel[fields] = np.nan

    for permno, membership in panel.groupby("permno", sort=False):
        daily_rows = daily_groups.get(permno)
        if daily_rows is None:
            continue
        stock = daily.iloc[daily_rows]
        first = max(0, market.index.searchsorted(membership["signal_date"].min()) - 251)
        last = market.index.searchsorted(membership["signal_date"].max(), side="right")
        window = market.iloc[first:last]
        aligned = stock.reindex(window.index)
        values = _daily_features(aligned, window).reindex(membership["signal_date"])
        panel.loc[membership.index, fields] = values.to_numpy()

    # The real handoff derives this alias from the signal day's DlyDelFlg=Y.
    confirmed_delisting = panel["signal_status"].astype("string").str.strip().str.lower().isin(
        {"delisting_only_confirmed", "delisting_return_row"}
    )
    if "signal_delisting_known" in panel:
        confirmed_delisting |= panel["signal_delisting_known"].eq(True).fillna(False)
    peers = panel["mom_6m"].where(~confirmed_delisting)
    by_industry = peers.groupby([panel["signal_date"], panel["ff12"]], sort=False)
    count = by_industry.transform("count") - 1
    sector_momentum = (by_industry.transform("sum") - peers) / count.where(
        count.ge(config.minimum_peers)
    )
    panel["sector_relative_6m"] = peers - sector_momentum

    features = list(FEATURES)
    raw = panel[features].copy()
    panel = panel.rename(columns={name: f"raw_{name}" for name in features})
    panel["eligible"] = raw.notna().all(axis=1) & ~confirmed_delisting
    panel["exclusion_reason"] = ""
    ineligible = panel.index[~panel["eligible"]]
    panel.loc[ineligible, "exclusion_reason"] = raw.loc[ineligible].isna().apply(
        lambda missing: "missing:" + ",".join(missing.index[missing]), axis=1
    )
    panel.loc[confirmed_delisting, "exclusion_reason"] = "delisting_only_confirmed"
    standardized, constants = standardize_cross_section(
        raw.loc[panel["eligible"]], panel["signal_date"], config.winsor_limits
    )
    panel = panel.join(standardized)

    counts = raw.notna().groupby(panel["signal_date"], sort=True).sum().add_prefix("available_")
    monthly = panel.groupby("signal_date", sort=True).agg(
        member_count=("permno", "size"), eligible_count=("eligible", "sum")
    )
    monthly["eligible_fraction"] = monthly["eligible_count"] / monthly["member_count"]
    monthly["zero_variance_features"] = constants.groupby("signal_date")["feature"].agg(",".join)
    monthly["zero_variance_features"] = monthly["zero_variance_features"].astype("string").fillna("")
    monthly["confirmed_delisting_count"] = confirmed_delisting.groupby(panel["signal_date"]).sum()
    return panel, monthly.join(counts).reset_index()
