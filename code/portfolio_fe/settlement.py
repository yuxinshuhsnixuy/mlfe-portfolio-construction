"""Read independent, sourced settlement evidence without changing the handoff."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SettlementInstruction:
    cash_fraction: float
    successor: int | None
    cash_available_date: pd.Timestamp | None
    stock_available_date: pd.Timestamp | None
    source: str


def _complete_sources(frame):
    if frame["source"].fillna("").str.strip().eq("").any():
        raise ValueError("Every supplemental record must identify its evidence source.")


def _trusted_dates(values):
    return pd.to_datetime(values, format="%Y-%m-%d", errors="raise")


def read_settlements(path: Path, events: pd.DataFrame) -> dict:
    """Link reviewed cash/stock terms to a single original, dated event."""
    frame = pd.read_csv(path, dtype={"settlement_type": "string", "source": "string"})
    for col in ("deldlydt", "cash_available_date", "stock_available_date"):
        frame[col] = _trusted_dates(frame[col])
    frame["permno"] = frame["permno"].astype("int64")
    frame["successor_permno"] = frame["successor_permno"].astype("Int64")
    _complete_sources(frame)
    keys = ["permno", "deldlydt"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Settlement supplements need unique original event keys.")
    index = pd.MultiIndex.from_frame(events[keys])
    if not index.is_unique or not pd.MultiIndex.from_frame(frame[keys]).isin(index).all():
        raise ValueError("A supplemental settlement cannot be uniquely matched to an original event.")
    result = {}
    for row in frame.itertuples(index=False):
        cash_share = row.cash_fraction
        has_cash = pd.notna(row.cash_available_date)
        has_stock_date = pd.notna(row.stock_available_date)
        has_successor = pd.notna(row.successor_permno) and row.successor_permno > 0
        same_security = has_successor and row.successor_permno == row.permno
        if same_security or not np.isfinite(cash_share):
            raise ValueError("Invalid successor or cash fraction in the settlement supplement.")
        if not (
            (row.settlement_type == "cash" and cash_share == 1 and has_cash and not has_stock_date and not has_successor)
            or (row.settlement_type == "stock" and cash_share == 0 and has_stock_date and not has_cash and has_successor)
            or (row.settlement_type == "mixed" and 0 < cash_share < 1 and has_cash and has_stock_date and has_successor)
        ):
            raise ValueError("Settlement type, legs, and availability dates do not agree.")
        result[(row.permno, row.deldlydt)] = SettlementInstruction(
            cash_share, int(row.successor_permno) if has_successor else None,
            row.cash_available_date if has_cash else None,
            row.stock_available_date if has_stock_date else None, str(row.source),
        )
    return result


def add_successor_history(market, path: Path):
    """Add sourced observations for previously absent security-day keys only."""
    daily = pd.read_csv(path, dtype={"source": "string"}, keep_default_na=False, na_values=[""])
    _complete_sources(daily)
    allowed = ("permno", "date", "price_usd", "close_usd", "ret_total", "price_flag", "trading_status", "delist_flag")
    daily = daily[list(allowed)].copy()
    daily["date"] = _trusted_dates(daily["date"])
    daily["permno"] = daily["permno"].astype("int64")
    keys = ["permno", "date"]
    if daily[keys].isna().any().any() or daily.duplicated(keys).any():
        raise ValueError("Supplemental observations need unique security-day keys.")
    original_keys = pd.MultiIndex.from_frame(market.daily.loc[market.daily.permno.isin(daily.permno), keys])
    if pd.MultiIndex.from_frame(daily[keys]).isin(original_keys).any():
        raise ValueError("A market supplement cannot overwrite the original daily archive.")
    if (not daily.permno.gt(0).all() or not daily.date.isin(market.benchmark.date).all()
            or not np.isfinite(daily.ret_total).all() or not daily.ret_total.ge(-1).all()
            or not daily.price_usd.gt(0).all()):
        raise ValueError("A supplemental return or price is invalid or outside the trading calendar.")
    return replace(market, daily=pd.concat((market.daily, daily), ignore_index=True))
