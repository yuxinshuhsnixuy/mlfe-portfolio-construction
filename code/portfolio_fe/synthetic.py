"""Generate a small, deterministic handoff without licensed data."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import SCHEMAS


def demo_config() -> StudyConfig:
    return StudyConfig(
        train_start="2018-01",
        initial_train_end="2019-02",
        validation_start="2019-04",
        validation_end="2019-11",
        test_start="2020-01",
        test_end="2021-03",
        initial_fit_date="2019-04-30",
        final_fit_date="2020-01-31",
    )


def write_synthetic_handoff(directory: Path, seed: int = 42):
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2016-10-03", "2021-05-31")
    assets = np.arange(10001, 10081)
    n_days, n_assets = len(calendar), len(assets)
    market = rng.normal(0.0002, 0.007, n_days)
    rf = np.full(n_days, 0.00004)
    alpha = np.linspace(-0.0012, 0.0012, n_assets)
    beta = rng.uniform(0.4, 1.4, n_assets)
    noise = rng.normal(0, 0.008, (n_days, n_assets))
    ret = np.clip(market[:, None] * beta + alpha + noise, -0.2, 0.2)
    price = 50 * (1 + ret).cumprod(axis=0)
    volume = rng.integers(100_000, 1_000_000, size=ret.shape)
    daily = pd.DataFrame({
        "date": calendar.repeat(n_assets), "permno": np.tile(assets, n_days),
        "price_usd": price.ravel(), "close_usd": price.ravel(), "price_flag": "TR",
        "ret_total": ret.ravel(), "ret_ex_div": ret.ravel(), "ret_missing_flag": "NA",
        "volume_shares": volume.ravel(), "shares_out_thousands": 50_000,
        "cum_price_factor": 1.0, "cum_share_factor": 1.0, "trading_status": "A",
        "delist_flag": "N",
    })
    # An unavailable execution close leaves the target allocation in cash.
    unavailable = daily.date.eq("2020-02-03") & daily.permno.eq(assets[-1])
    daily.loc[unavailable, ["price_flag", "trading_status"]] = ["BA", "H"]
    daily.loc[unavailable, "close_usd"] = np.nan
    delisting_date = pd.Timestamp("2020-07-15")
    delisted_asset = assets[6]
    delisted = daily.permno.eq(delisted_asset)
    event_row = delisted & daily.date.eq(delisting_date)
    daily.loc[event_row, ["price_flag", "trading_status", "delist_flag"]] = ["DP", "D", "Y"]
    daily.loc[event_row, ["close_usd", "ret_total", "ret_ex_div"]] = np.nan
    daily = daily.loc[~(delisted & daily.date.gt(delisting_date))]
    signal = calendar.to_series().groupby(calendar.to_period("M")).max()
    universe = pd.DataFrame({
        "signal_date": signal.array.repeat(n_assets), "permno": np.tile(assets, len(signal)),
        "ff12": np.tile(np.repeat([1, 2, 3, 4], n_assets // 4), len(signal)),
        "siccd": "0100", "industry_status": "matched", "signal_status": "active",
    })
    universe = universe.loc[~(universe.permno.eq(delisted_asset) & universe.signal_date.ge(delisting_date))].copy()
    universe["month"] = universe.signal_date.dt.strftime("%Y-%m")
    event_columns = list(dict.fromkeys(
        column for fields in SCHEMAS["delisting_events"].values() for column in fields
    ))
    events = pd.DataFrame([{
        "permno": delisted_asset, "delistingdt": delisting_date, "deldlydt": delisting_date,
        "delactiontype": "DELIST", "reconciliation_status": "estimate_eligible",
        "review_note": "Synthetic event with confirmed date and unavailable proceeds",
    }], columns=event_columns)
    benchmark = pd.DataFrame({
        "date": calendar, "sp500_total_ret": market + rf, "mkt_excess_ret": market,
        "rf_ret": rf, "mkt_total_ret": market + rf,
    })
    valuation = universe[["signal_date", "permno"]].copy()
    public_index = calendar.searchsorted(valuation.signal_date) - 4
    valuation["public_date"] = calendar[public_index]
    valuation["available_date"] = calendar[public_index + 1]
    valuation["fiscal_period_end"] = valuation.public_date - pd.Timedelta(days=60)
    valuation["gvkey"] = valuation.permno.map(lambda permno: f"{permno:06}")
    valuation["bm"] = rng.uniform(-0.2, 1.2, len(valuation))
    valuation["ep"] = rng.uniform(-0.05, 0.1, len(valuation))
    valuation["valuation_status"] = "available"
    missing = valuation.permno.mod(7).eq(0)
    valuation.loc[missing, ["bm", "ep"]] = np.nan
    valuation.loc[missing, "valuation_status"] = "missing"
    directory.mkdir(parents=True, exist_ok=False)
    for name, frame in zip(SCHEMAS, (universe, daily, events, benchmark, valuation)):
        frame.to_csv(directory / f"{name}.csv", index=False)
