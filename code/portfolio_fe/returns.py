"""Market calendar, verified corporate actions, and executable-horizon labels."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .trade_calendar import validate_exchange_window


@dataclass(frozen=True)
class DailyOutcome:
    return_: float | None
    terminal: bool = False
    estimated: bool = False
    reason: str = "ordinary"
    cash: bool = False
    successor: int | None = None
    cash_fraction: float = 0.0
    cash_available_date: pd.Timestamp | None = None


@dataclass(frozen=True)
class Delisting:
    effective: int
    effective_date: pd.Timestamp
    booked: int | None
    outcome: DailyOutcome
    estimate_eligible: bool = False
    label_value_known_date: pd.Timestamp | None = None
    requires_reference_date: bool = False


@dataclass(frozen=True)
class SecurityHistory:
    start: int
    returns: np.ndarray
    tradable: np.ndarray
    delist_rows: np.ndarray
    sourced_closes: np.ndarray

    def observations(self, day: int) -> tuple[float, bool, bool]:
        position = day - self.start
        if 0 <= position < len(self.returns):
            return (
                self.returns[position],
                bool(self.tradable[position]),
                bool(self.delist_rows[position]),
            )
        return np.nan, False, False

    def interval(self, entry: int, exit_: int) -> np.ndarray:
        start, stop = entry + 1 - self.start, exit_ + 1 - self.start
        if start < 0 or stop > len(self.returns):
            return np.array([np.nan])
        return self.returns[start:stop]

    def observed_close(self, day: int) -> float | None:
        position = day - self.start
        if 0 <= position < len(self.sourced_closes):
            price = self.sourced_closes[position]
            if np.isfinite(price):
                return float(price)
        return None


def build_schedule(
    benchmark: pd.DataFrame, first_month, last_month, *, require_exchange_sessions=False,
) -> pd.DataFrame:
    """Return complete month-end signals and next-trading-day close endpoints."""
    calendar = pd.DatetimeIndex(benchmark["date"])
    if not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("The benchmark calendar must be ordered and unique.")
    first = pd.Period(first_month, "M")
    last = pd.Period(last_month, "M")
    if first > last:
        raise ValueError("The first signal month must precede or equal the last.")
    if require_exchange_sessions:
        validate_exchange_window(calendar, first, last)
    month_ends = pd.Series(calendar, index=calendar.to_period("M")).groupby(level=0).last()
    rows = []
    for month in pd.period_range(first, last, freq="M"):
        if any(candidate not in month_ends for candidate in (month, month + 1, month + 2)):
            raise ValueError(f"The benchmark calendar cannot establish a full holding period for {month}.")
        signal, next_signal = month_ends[month], month_ends[month + 1]
        entry = calendar[calendar.searchsorted(signal, side="right")]
        exit_ = calendar[calendar.searchsorted(next_signal, side="right")]
        rows.append((signal, entry, exit_))
    return pd.DataFrame(rows, columns=["signal_date", "entry_date", "exit_date"])


def _number(value) -> float | None:
    if pd.isna(value):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _return(value) -> float | None:
    result = _number(value)
    return result if result is not None and result >= -1 else None


def _code(value) -> str:
    return "" if pd.isna(value) else str(value).strip().lower()


class MarketEngine:
    """Index compact security histories once and share them between all paths."""

    def __init__(self, data, return_tolerance: float = 0.00005, *,
                 settlement_instructions=None, require_verified_settlements=False):
        self.benchmark = data.benchmark.set_index("date", verify_integrity=True).sort_index()
        self.calendar = pd.DatetimeIndex(self.benchmark.index)
        self._days = {date: i for i, date in enumerate(self.calendar)}
        self._rf = self.benchmark["rf_ret"].to_numpy(dtype=float)
        self._return_tolerance = return_tolerance
        self._settlement_instructions = settlement_instructions or {}
        self._require_verified_settlements = require_verified_settlements
        self._history = self._build_histories(data.daily)
        self._events = self._build_events(data.events)

    def _build_histories(self, daily: pd.DataFrame) -> dict[int, SecurityHistory]:
        history = {}
        for permno, records in daily.groupby("permno", sort=False):
            days = self.calendar.get_indexer(records["date"])
            if (days < 0).any() or len(np.unique(days)) != len(days):
                raise ValueError(f"{permno} has daily rows outside the calendar or duplicate dates.")
            first, last = int(days.min()), int(days.max())
            delist = records["delist_flag"].eq("Y").fillna(False).to_numpy(dtype=bool)
            sourced_close = (
                records["price_flag"].eq("TR")
                & records["close_usd"].gt(0)
            ).fillna(False).to_numpy(dtype=bool)
            prices = records["close_usd"].to_numpy(dtype=float, na_value=np.nan, copy=True)
            sourced_close &= np.isfinite(prices) & ~delist
            active = records["trading_status"].eq("A").fillna(False).to_numpy(dtype=bool)
            # A current CRSP bid/ask mark can value a holding with a dated
            # return. It is never an executable close or a delisting row.
            quote = np.zeros(len(records), dtype=bool)
            if "price_usd" in records:
                quotes = records["price_usd"].to_numpy(dtype=float, na_value=np.nan)
                quote = (records["price_flag"].eq("BA").fillna(False).to_numpy(dtype=bool)
                         & active & ~delist & np.isfinite(quotes) & (quotes > 0))
                prices[quote] = quotes[quote]
            marked = sourced_close | quote
            observed = records["ret_total"].to_numpy(dtype=float, na_value=np.nan, copy=True)
            observed[~np.isfinite(observed) | (observed < -1)] = np.nan
            result = SecurityHistory(
                first,
                np.full(last - first + 1, np.nan),
                np.zeros(last - first + 1, dtype=bool),
                np.zeros(last - first + 1, dtype=bool),
                np.full(last - first + 1, np.nan),
            )
            positions = days - first
            result.returns[positions] = observed
            result.tradable[positions] = sourced_close & active
            result.delist_rows[positions] = delist
            result.sourced_closes[positions[marked]] = prices[marked]
            history[int(permno)] = result
        return history

    def _build_events(self, events: pd.DataFrame) -> dict[int, list[Delisting]]:
        plans: dict[int, list[Delisting]] = {}
        by_booking = {}
        for event in events.itertuples(index=False):
            permno = int(event.permno)
            booked_day = self._days.get(event.deldlydt)
            if pd.isna(event.delistingdt):
                # Missing effective dates cannot establish a late accrued label.
                effective_day = booked_day if booked_day is not None else 0
                plan = Delisting(
                    effective_day, self.calendar[effective_day], None,
                    DailyOutcome(None, True, reason="missing_event_date"),
                )
            else:
                effective_day = int(self.calendar.searchsorted(event.delistingdt, side="right")) - 1
                plan = self._reconcile(event, permno, effective_day, booked_day)
            value_date = getattr(event, "label_value_known_date", pd.NaT)
            price_reference = _code(event.delpaymenttype) == "prcf"
            if pd.isna(value_date) and price_reference:
                # A price-reference delisting return may use a later dated observation.
                value_date = getattr(event, "delnextdt", pd.NaT)
            if pd.notna(value_date):
                value_date = pd.Timestamp(value_date)
                if value_date.tz is not None or value_date != value_date.normalize():
                    raise ValueError("Label value availability requires a date without time or time zone.")
                plan = replace(plan, label_value_known_date=value_date, requires_reference_date=price_reference)
            elif price_reference:
                plan = replace(plan, requires_reference_date=True)
            if booked_day is None:
                plans.setdefault(permno, []).append(plan)
                continue
            # The handoff's legal-date key can admit two source rows for one
            # economic booking. Compare the terms, not merely the selected
            # return, since reconciliation may have masked a conflicting row.
            fields = ("delistingdt", "delret", "daily_event_ret", "delpaymenttype", "delpermno",
                      "settlement_type", "cash_fraction", "delnextdt")
            facts = tuple(None if pd.isna(value) else value for value in
                          (getattr(event, name, None) for name in fields))
            by_booking.setdefault((permno, booked_day), []).append((plan, facts))
        for (permno, booked), rows in by_booking.items():
            plan, facts = rows[0]
            if any(row != (plan, facts) for row in rows[1:]):
                earliest = min((row[0] for row in rows), key=lambda item: item.effective_date)
                plan = Delisting(earliest.effective, earliest.effective_date, booked,
                                  DailyOutcome(None, True, reason="conflicting_same_booking_event"))
            plans.setdefault(permno, []).append(plan)
        for security_events in plans.values():
            security_events.sort(key=lambda event: event.effective)
        return plans

    def _reconcile(self, event, permno: int, effective: int, booked: int | None) -> Delisting:
        status = _code(event.reconciliation_status)
        effective_date = event.delistingdt
        if booked is None or self.calendar[booked] < effective_date:
            return Delisting(
                effective, effective_date, None, DailyOutcome(None, True, reason="unverified_event_date"),
            )

        daily_ret, _, dedicated = self._observations(permno, booked)
        event_ret = _return(event.delret)
        daily_ret = _return(daily_ret)
        handoff_daily = _return(getattr(event, "daily_event_ret", None))
        source, verified_return = "unverified_delisting_value", None
        if status == "verified_no_consideration":
            source, verified_return = "verified_no_consideration", -1.0
        elif status == "verified_override" and event_ret is not None:
            source, verified_return = "verified_override", event_ret
        elif dedicated and daily_ret is not None and event_ret is not None:
            if abs(daily_ret - event_ret) <= self._return_tolerance:
                source, verified_return = "verified_daily_delisting", daily_ret
            else:
                source = "conflicting_delisting_returns"
        elif status == "verified_daily" and daily_ret is not None and dedicated:
            if handoff_daily is None or abs(daily_ret - handoff_daily) <= self._return_tolerance:
                source, verified_return = "verified_daily_delisting", daily_ret
        elif status == "verified_supplement" and event_ret is not None:
            source, verified_return = "verified_supplement", event_ret

        reviewed = {
            "verified_supplement", "verified_override", "verified_no_consideration",
            "estimate_eligible", "amount_unrecoverable",
        }
        if not dedicated and status not in reviewed:
            return Delisting(
                effective, effective_date, None, DailyOutcome(None, True, reason="unverified_event_date"),
            )
        if verified_return is not None:
            if not dedicated and daily_ret is not None:
                verified_return = (1 + daily_ret) * (1 + verified_return) - 1
            return Delisting(
                effective, effective_date, booked, self._settlement(event, permno, verified_return, source),
            )
        may_estimate = (
            status in {"estimate_eligible", "amount_unrecoverable"}
            and event_ret is None
            and (not dedicated or daily_ret is None)
        )
        return Delisting(
            effective, effective_date, booked, DailyOutcome(None, True, reason=source), may_estimate,
        )

    def _settlement(self, event, permno: int, value: float, source: str) -> DailyOutcome:
        if value == -1:
            return DailyOutcome(value, True, reason=source, cash=True, cash_fraction=1.0)
        instruction = self._settlement_instructions.get((permno, event.deldlydt))
        if instruction is not None:
            if (instruction.stock_available_date is not None
                    and instruction.stock_available_date > event.deldlydt):
                return DailyOutcome(value, True, reason=f"{source}:delayed_stock_delivery_unverified")
            return DailyOutcome(
                value, True, reason=f"{source}:reviewed_settlement",
                cash=instruction.cash_fraction == 1.0, successor=instruction.successor,
                cash_fraction=instruction.cash_fraction, cash_available_date=instruction.cash_available_date,
            )
        if self._require_verified_settlements:
            return DailyOutcome(value, True, reason=f"{source}:settlement_evidence_missing")

        settlement = _code(getattr(event, "settlement_type", None))
        payment = _code(event.delpaymenttype)
        successor_value = _number(getattr(event, "delpermno", None))
        successor = int(successor_value) if successor_value is not None else 0
        successor = successor if successor > 0 and successor != permno else None
        fraction = _number(getattr(event, "cash_fraction", None))
        if settlement == "cash" or (not settlement and payment == "cash"):
            return DailyOutcome(value, True, reason=source, cash=True, cash_fraction=1.0)
        if successor is not None and (settlement == "stock" or (not settlement and payment == "stk")):
            return DailyOutcome(value, True, reason=f"{source}:stock", successor=successor)
        if successor is not None and settlement == "mixed" and fraction is not None and 0 < fraction < 1:
            return DailyOutcome(
                value, True, reason=f"{source}:mixed", successor=successor, cash_fraction=fraction,
            )
        return DailyOutcome(value, True, reason=f"{source}:unresolved_settlement")

    def _observations(self, permno: int, day: int) -> tuple[float, bool, bool]:
        security = self._history.get(permno)
        return security.observations(day) if security is not None else (np.nan, False, False)

    def _can_trade(self, permno: int, day: int) -> bool:
        _, trade, _ = self._observations(permno, day)
        if not trade:
            return False
        return not any(
            event.booked == day or (event.effective < day and (event.booked is None or day < event.booked))
            for event in self._events.get(permno, ())
        )

    def can_trade(self, permno: int, date: pd.Timestamp) -> bool:
        return self._can_trade(int(permno), self._days[date])

    def observed_close(self, permno: int, date: pd.Timestamp) -> float | None:
        """A dated positive market mark, independent of execution status."""
        security = self._history.get(int(permno))
        day = self._days.get(date)
        return security.observed_close(day) if security is not None and day is not None else None

    def observed_mark_return(self, permno: int, date: pd.Timestamp) -> float | None:
        """Return for a sourced current close, with no future-price or zero fill."""
        if self.observed_close(permno, date) is None:
            return None
        observed, _, _ = self._observations(int(permno), self._days[date])
        return float(observed) if np.isfinite(observed) else None

    def _realized(self, permno: int, day: int, estimate: float | None) -> DailyOutcome:
        daily_ret, _, dedicated = self._observations(permno, day)
        for event in reversed(self._events.get(permno, ())):
            if event.booked == day:
                if event.estimate_eligible and estimate is not None:
                    result = (1 + daily_ret) * (1 + estimate) - 1 if np.isfinite(daily_ret) else estimate
                    return DailyOutcome(result, True, True, "estimated_delisting", True, cash_fraction=1.0)
                return event.outcome
            if event.effective < day:
                if event.booked is None:
                    return DailyOutcome(None, reason="unverified_event_date")
                if day < event.booked and not np.isfinite(daily_ret):
                    return DailyOutcome(0.0, reason="delisting_pending")
                if day > event.booked and not np.isfinite(daily_ret):
                    return DailyOutcome(None, reason="unresolved_delisting_claim")
                break
        if dedicated:
            return DailyOutcome(None, True, reason="unmatched_delisting_row")
        if np.isfinite(daily_ret):
            return DailyOutcome(float(daily_ret))
        return DailyOutcome(None, reason="missing_daily_return")

    def realized(self, permno: int, date: pd.Timestamp, estimate: float | None = -0.30) -> DailyOutcome:
        if estimate is not None and not -1.0 <= estimate <= 0.0:
            raise ValueError("A delisting loss assumption must be between -100% and 0%.")
        return self._realized(int(permno), self._days[date], estimate)

    def _holding_return(self, permno: int, entry: int, exit_: int) -> float:
        positions, cash = {permno: 1.0}, 0.0
        receivables = []
        for day in range(entry + 1, exit_ + 1):
            cash *= 1 + self._rf[day]
            date = self.calendar[day]
            cash += sum(value for due, value in receivables if due <= date)
            receivables = [(due, value) for due, value in receivables if due > date]
            next_positions: dict[int, float] = {}
            for security, amount in positions.items():
                outcome = self._realized(security, day, estimate=None)
                if outcome.return_ is None:
                    return np.nan
                value = amount * (1 + outcome.return_)
                if outcome.terminal:
                    if value == 0.0:
                        continue
                    if not outcome.cash and outcome.successor is None:
                        return np.nan
                    proceeds = value if outcome.cash else value * outcome.cash_fraction
                    due = outcome.cash_available_date
                    if proceeds and due is not None and due > date:
                        receivables.append((due, proceeds))
                    else:
                        cash += proceeds
                    if outcome.cash:
                        continue
                    value *= 1 - outcome.cash_fraction
                    security = outcome.successor
                next_positions[security] = next_positions.get(security, 0.0) + value
            positions = next_positions
        return cash + sum(positions.values()) + sum(value for _, value in receivables) - 1

    def label(self, permno: int, entry_date: pd.Timestamp, exit_date: pd.Timestamp) -> tuple:
        """Return stock return, exact-horizon holding return, maturity and diagnostic status."""
        entry, exit_ = self._days[entry_date], self._days[exit_date]
        if entry >= exit_:
            raise ValueError("The holding-period exit must follow its entry.")
        if not self._can_trade(permno, entry):
            return np.nan, np.nan, pd.NaT, "entry_unexecutable"
        history = self._history[permno]
        relevant_events = any(
            event.effective_date <= exit_date and (event.booked is None or event.booked >= entry)
            for event in self._events.get(permno, ())
        )
        if not relevant_events:
            holding_returns = history.interval(entry, exit_)
            start = entry + 1 - history.start
            stop = exit_ + 1 - history.start
            if not np.isfinite(holding_returns).all() or history.delist_rows[start:stop].any():
                return np.nan, np.nan, pd.NaT, "missing_or_unreconciled_daily_return"
            gain = float(np.prod(1 + holding_returns) - 1)
            return gain, gain, exit_date, "verified"

        gross, maturity = 1.0, exit_date
        events = self._events[permno]
        invested = True
        for day in range(entry + 1, exit_ + 1):
            outcome = self._realized(permno, day, estimate=None)
            if outcome.return_ is None:
                return np.nan, np.nan, pd.NaT, outcome.reason
            gross *= 1 + outcome.return_
            if outcome.terminal:
                event = next(event for event in reversed(events) if event.booked == day)
                if event.label_value_known_date is not None:
                    maturity = max(maturity, event.label_value_known_date)
                invested = False
                break
        if invested:
            for event in events:
                if event.effective_date > exit_date or self._can_trade(permno, exit_):
                    continue
                if event.booked is None:
                    return np.nan, np.nan, pd.NaT, event.outcome.reason
                if event.booked > exit_:
                    if event.outcome.return_ is None:
                        return np.nan, np.nan, pd.NaT, event.outcome.reason
                    gross *= 1 + event.outcome.return_
                    maturity = self.calendar[event.booked]
                    if event.label_value_known_date is not None:
                        maturity = max(maturity, event.label_value_known_date)
                    break
        return (
            gross - 1,
            self._holding_return(permno, entry, exit_),
            maturity,
            "verified" if maturity == exit_date else "verified_late_delisting",
        )


def rank_labels(frame: pd.DataFrame, eligible_column: str = "eligible") -> pd.DataFrame:
    """Re-rank verified security returns within a predeclared point-in-time sample."""
    ranked = frame.copy()
    ranked["target_rank"] = np.nan
    ranked["rank_known_date"] = pd.NaT
    valid = ranked[eligible_column].fillna(False) & ranked["forward_return"].notna()
    if ranked.loc[valid, "label_known_date"].isna().any():
        raise ValueError("A verified forward return is missing its known date.")
    sample = ranked.loc[valid]
    groups = sample.groupby("signal_date", sort=False)
    counts = groups["forward_return"].transform("size")
    ranks = groups["forward_return"].rank(method="average")
    ranked.loc[sample.index, "target_rank"] = (ranks - 1) / (counts - 1).where(counts >= 2)
    rankable = counts >= 2
    ranked.loc[sample.index[rankable], "rank_known_date"] = groups["label_known_date"].transform("max").loc[rankable]
    return ranked


def attach_labels(panel: pd.DataFrame, schedule: pd.DataFrame, engine: MarketEngine) -> pd.DataFrame:
    """Preserve signal-time eligibility and attach realized outcomes separately."""
    frame = panel.merge(schedule, how="left", on="signal_date", validate="many_to_one")
    available = frame["eligible"].fillna(False) & frame["entry_date"].notna()
    diagnostics = []
    for row in frame.loc[available, ["permno", "entry_date", "exit_date"]].itertuples():
        permno = int(row.permno)
        gain, holding, maturity, status = engine.label(permno, row.entry_date, row.exit_date)
        diagnostics.append((
            row.Index, gain, holding, maturity, status,
            status != "entry_unexecutable", engine.can_trade(permno, row.exit_date),
        ))
    outcomes = pd.DataFrame.from_records(diagnostics, columns=[
        "row", "forward_return", "holding_return", "label_known_date", "label_status",
        "entry_executable", "exit_executable",
    ]).set_index("row")
    outcomes["label_known_date"] = pd.to_datetime(outcomes["label_known_date"])
    frame = frame.join(outcomes)
    frame["label_status"] = frame["label_status"].fillna(
        pd.Series(np.where(frame["eligible"], "outside_schedule", "ineligible"), index=frame.index),
    )
    for column in ["entry_executable", "exit_executable"]:
        frame[column] = frame[column].eq(True).fillna(False)
    return rank_labels(frame)
