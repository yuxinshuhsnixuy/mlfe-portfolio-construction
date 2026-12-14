"""Load and validate the normalized Team 2-T1 handoff tables."""

import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def ordered_panel_rows(source, *, last_signal_month=None):
    """Check every signal date in a panel CSV and count the requested prefix."""
    records = csv.reader(source, strict=True)
    header = next(records, [])
    if header.count("signal_date") != 1:
        raise ValueError("Expected exactly one signal_date column in the input panel.")
    if last_signal_month is not None and header[:2] != ["permno", "signal_date"]:
        raise ValueError("Expected a canonical panel beginning with permno,signal_date.")
    date_column = header.index("signal_date")
    previous = None
    selected_rows = 0
    for row in records:
        try:
            text = row[date_column]
            signal = date.fromisoformat(text)
            if signal.isoformat() != text:
                raise ValueError("Noncanonical signal date")
        except (IndexError, ValueError) as error:
            raise ValueError(f"Invalid signal date on CSV line {records.line_num}.") from error
        if previous is not None and signal < previous:
            raise ValueError(f"The dated input panel is no longer ordered by signal date on CSV line {records.line_num}.")
        previous = signal
        if last_signal_month is None or text[:7] <= last_signal_month:
            selected_rows += 1
    return selected_rows


KEY = ["permno", "signal_date"]
SCHEMAS = {
    "universe_monthly": {
        "key": KEY,
        "date": ["signal_date"],
        "int": ["permno", "ff12"],
        "text": ["month", "siccd", "industry_status", "signal_status"],
    },
    "daily_market": {
        "key": ["permno", "date"],
        "date": ["date"],
        "int": ["permno"],
        "float": [
            "price_usd", "close_usd", "ret_total", "ret_ex_div", "volume_shares",
            "shares_out_thousands", "cum_price_factor", "cum_share_factor",
        ],
        "text": ["price_flag", "ret_missing_flag", "trading_status", "delist_flag"],
    },
    "delisting_events": {
        "key": ["permno", "delistingdt"],
        "date": ["delistingdt", "deldlydt"],
        "int": ["permno", "delpermno"],
        "float": ["delret", "daily_event_ret"],
        "text": [
            "delretmisstype", "delactiontype", "delpaymenttype",
            "reconciliation_status", "review_note",
        ],
    },
    "benchmark_daily": {
        "key": ["date"],
        "date": ["date"],
        "float": ["sp500_total_ret", "mkt_excess_ret", "rf_ret", "mkt_total_ret"],
    },
    "valuation_monthly": {
        "key": KEY,
        "date": ["signal_date", "fiscal_period_end", "public_date", "available_date"],
        "int": ["permno"],
        "float": ["bm", "ep"],
        "text": ["gvkey", "valuation_status"],
    },
}
REQUIRED_TABLES = tuple(name for name in SCHEMAS if name != "valuation_monthly")
SUFFIXES = (".parquet", ".csv", ".csv.gz")


@dataclass
class MarketData:
    universe: pd.DataFrame
    daily: pd.DataFrame
    events: pd.DataFrame
    benchmark: pd.DataFrame
    valuation: pd.DataFrame | None
    paths: dict[str, Path]


def file_sha256(path):
    with path.open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identify_tables(directory):
    paths = {}
    for name in SCHEMAS:
        matches = [directory / f"{name}{suffix}" for suffix in SUFFIXES]
        matches = [path for path in matches if path.is_file()]
        if len(matches) > 1:
            raise ValueError(f"Multiple handoff files for {name}: {matches}")
        if matches:
            paths[name] = matches[0]
    missing = set(REQUIRED_TABLES) - set(paths)
    if missing:
        raise FileNotFoundError(f"{directory}: missing handoff tables {', '.join(sorted(missing))}")
    return paths


def _boolean(series):
    codes = series.astype("string").str.strip().str.lower()
    normalized = codes.map({"true": True, "false": False, "1": True, "0": False})
    if (normalized.isna() & codes.notna()).any():
        raise ValueError(f"Invalid boolean code in {series.name}.")
    return normalized.astype("boolean")


def _load_table(name, path):
    schema = SCHEMAS[name]
    text_fields = schema.get("text", [])
    if path.suffix == ".parquet":
        try:
            frame = pd.read_parquet(path)
        except ImportError as exc:
            raise RuntimeError("For Parquet, install the project's parquet extra or supply CSV.") from exc
    else:
        csv_types = {column: "string" for column in text_fields}
        frame = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype=csv_types)
    required_columns = set().union(*(set(columns) for columns in schema.values()))
    if missing := required_columns.difference(frame.columns):
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    date_fields = list(schema.get("date", []))
    if name == "delisting_events":
        date_fields.extend(column for column in ("delnextdt", "label_value_known_date") if column in frame)
    for column in date_fields:
        frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="raise")
        if frame[column].dt.tz is not None or (frame[column].dropna() != frame[column].dropna().dt.normalize()).any():
            raise ValueError(f"{name}.{column} must contain dates without times or time zones.")
    for column in text_fields:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    for column in schema.get("float", []):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        if np.isinf(frame[column]).any():
            raise ValueError(f"{name}.{column} has infinite values.")
    for column in schema.get("int", []):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("Int64")
    if "signal_delisting_known" in frame:
        frame["signal_delisting_known"] = _boolean(frame["signal_delisting_known"])
    if name == "delisting_events" and "cash_fraction" in frame:
        frame["cash_fraction"] = pd.to_numeric(frame["cash_fraction"], errors="raise").astype("float64")
        if not frame["cash_fraction"].dropna().between(0, 1, inclusive="neither").all():
            raise ValueError("delisting_events.cash_fraction must be strictly between zero and one.")
    keys = schema["key"]
    if frame[keys].isna().any().any():
        raise ValueError(f"{name}: missing primary key.")
    if duplicated := int(frame.duplicated(keys).sum()):
        raise ValueError(f"{name}: {duplicated} duplicate primary keys {keys}.")
    if "permno" in keys:
        if not frame["permno"].gt(0).all():
            raise ValueError(f"{name}: PERMNO must be positive.")
        frame["permno"] = frame["permno"].astype("int64")
    return frame.sort_values(keys, ignore_index=True)


def load_market(directory: Path) -> MarketData:
    paths = identify_tables(directory)
    frames = {name: _load_table(name, path) for name, path in paths.items()}
    market = MarketData(
        frames["universe_monthly"], frames["daily_market"], frames["delisting_events"],
        frames["benchmark_daily"], frames.get("valuation_monthly"), paths,
    )
    benchmark = market.benchmark
    returns = SCHEMAS["benchmark_daily"]["float"]
    if benchmark.empty or benchmark[returns].isna().any().any():
        raise ValueError("Benchmark calendar or benchmark returns are missing.")
    if not np.allclose(benchmark.mkt_excess_ret + benchmark.rf_ret, benchmark.mkt_total_ret, atol=1e-10, rtol=0):
        raise ValueError("Benchmark mkt_total_ret must equal mkt_excess_ret plus rf_ret.")
    for name, frame, columns in (
        ("daily_market", market.daily, ["ret_total", "ret_ex_div"]),
        ("delisting_events", market.events, ["delret", "daily_event_ret"]),
        ("benchmark_daily", benchmark, returns),
    ):
        if frame[columns].lt(-1).any().any():
            raise ValueError(f"{name}: a return is below -100%. Check units or sentinel values.")
    if market.daily[["volume_shares", "shares_out_thousands"]].lt(0).any().any():
        raise ValueError("daily_market: negative shares or share volume.")
    if not market.daily.date.isin(benchmark.date).all():
        raise ValueError("daily_market contains days outside the benchmark trading calendar.")
    month_end = benchmark.groupby(benchmark.date.dt.to_period("M")).date.max()
    if market.universe.empty or not market.universe.signal_date.isin(month_end).all():
        raise ValueError("Universe signal dates must be actual market month ends.")
    if not market.universe.month.eq(market.universe.signal_date.dt.strftime("%Y-%m")).fillna(False).all():
        raise ValueError("Universe month differs from signal date.")
    if not market.universe.ff12.dropna().between(1, 12).all():
        raise ValueError("FF12 must contain a historical industry number 1–12 or a missing value.")
    if market.valuation is not None:
        universe_keys = pd.MultiIndex.from_frame(market.universe[KEY])
        valuation_keys = pd.MultiIndex.from_frame(market.valuation[KEY])
        if not universe_keys.equals(valuation_keys):
            raise ValueError("Valuation table must have exactly the universe keys, including missing values.")
    return market


def data_quality(market: MarketData) -> dict:
    report = {"tables": {}}
    for name, frame in (
        ("universe_monthly", market.universe), ("daily_market", market.daily),
        ("delisting_events", market.events), ("benchmark_daily", market.benchmark),
        ("valuation_monthly", market.valuation),
    ):
        if frame is None:
            continue
        date_column = SCHEMAS[name]["date"][0]
        report["tables"][name] = {
            "file": market.paths[name].name,
            "sha256": file_sha256(market.paths[name]),
            "rows": len(frame),
            "date_min": frame[date_column].min(),
            "date_max": frame[date_column].max(),
            "missing": frame.isna().sum().to_dict(),
        }
    universe = market.universe
    reference_pool = universe.signal_date.dt.to_period("M").between("2006-01", "2025-10")
    report["reference_counts"] = {
        "calendar_days": len(market.benchmark),
        "universe_months": int(universe.signal_date.nunique()),
        "universe_permnos": int(universe.permno.nunique()),
        "universe_rows": len(universe),
        "frozen_signal_months": int(universe.loc[reference_pool, "signal_date"].nunique()),
        "frozen_signal_rows": int(reference_pool.sum()),
    }
    report["reference_expected"] = dict(zip(report["reference_counts"], (5535, 264, 975, 132557, 238, 119551)))
    report["status_counts"] = {
        "signal": universe.signal_status.value_counts().to_dict(),
        "industry": universe.industry_status.value_counts().to_dict(),
        "reconciliation": market.events.reconciliation_status.value_counts().to_dict(),
    }
    if "delnextdt" in market.events:
        events = market.events
        later = events.deldlydt.notna() & events.delnextdt.gt(events.deldlydt)
        report["later_delisting_price_dates"] = {
            "count": int(later.sum()), "with_reported_delret": int((later & events.delret.notna()).sum()),
        }
    return report
