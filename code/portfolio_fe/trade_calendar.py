"""Date-only controls for the frozen US equity research calendar."""

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


HOLDING_DATES = ["signal_date", "entry_date", "exit_date"]


class ResearchExchangeHolidays(AbstractHolidayCalendar):
    # The NYSE opens on Dec 31 when New Year's Day falls on Saturday.
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday, start_date="2022-01-01"),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


# One-off NYSE full closures during the study's calendar coverage. Early closes are sessions.
# Sources: exchange_calendars XNYS holiday history and ICE's January 9, 2025 announcement.
FULL_CLOSURES = pd.DatetimeIndex([
    "2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09",
])


def exchange_sessions(start, end) -> pd.DatetimeIndex:
    """Independent reference for the study's frozen 2004–2025 NYSE sessions."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if not pd.Timestamp("2004-01-01") <= start <= end <= pd.Timestamp("2025-12-31"):
        raise ValueError("NYSE reference is verified only for 2004–2025.")
    holidays = ResearchExchangeHolidays().holidays(start, end).union(FULL_CLOSURES)
    return pd.bdate_range(start, end).difference(holidays)


def validate_exchange_window(observed: pd.DatetimeIndex, first: pd.Period, last: pd.Period) -> None:
    # Compare the complete session sequence through the scheduled final exit.
    exit_month = (last + 2).start_time
    reference = exchange_sessions(first.start_time, exit_month + pd.Timedelta(days=6))
    final_exit = reference[reference >= exit_month][0]
    reference = reference[reference <= final_exit]
    actual = observed[(observed >= first.start_time) & (observed <= final_exit)]
    if not actual.equals(reference):
        missing = reference.difference(actual).strftime("%Y-%m-%d").tolist()
        unexpected = actual.difference(reference).strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Benchmark calendar differs from NYSE sessions: missing={missing}, unexpected={unexpected}.")


def validate_holding_intervals(rows: pd.DataFrame, schedule: pd.DataFrame | None = None) -> None:
    """Require causal dates and, when supplied, exact agreement with the approved schedule."""
    if rows[HOLDING_DATES].isna().any().any() or not (
        rows.signal_date.lt(rows.entry_date) & rows.entry_date.lt(rows.exit_date)
    ).all():
        raise ValueError("Holding dates must satisfy signal_date < entry_date < exit_date.")
    if schedule is not None:
        if schedule.signal_date.duplicated().any():
            raise ValueError("The holding schedule has duplicate signal dates.")
        reference = schedule.set_index("signal_date")
        for field in HOLDING_DATES[1:]:
            if not rows[field].eq(rows.signal_date.map(reference[field])).all():
                raise ValueError(f"Model rows disagree with the scheduled {field}.")
