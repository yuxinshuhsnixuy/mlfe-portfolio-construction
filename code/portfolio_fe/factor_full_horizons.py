"""Exploratory holding-horizon IC using the verified project label engine."""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .data import _load_table
from .features import FEATURES
from .metrics import FORECAST_KEYS, hac_mean
from .returns import MarketEngine, attach_labels


LOG = logging.getLogger(__name__)
HORIZONS = (1, 3, 6)


def horizon_calendars(calendars, benchmark, config):
    """Use the same entry for all horizons and the next-month trading close for each exit."""
    daily = benchmark["date"].sort_values()
    first_trading_day = daily.groupby(daily.dt.to_period("M")).min()
    pretest_end = pd.Period(config.test_start, "M").start_time - pd.Timedelta(days=1)
    cutoffs = {
        "train": min(pd.Timestamp(config.initial_fit_date), pretest_end),
        "validation": min(pd.Timestamp(config.final_fit_date), pretest_end),
    }
    schedules = {}
    for window, calendar in calendars.items():
        schedule = calendar[["signal_date", "entry_date"]].copy()
        months = schedule.signal_date.dt.to_period("M")
        for horizon in HORIZONS:
            schedule[f"exit_{horizon}m"] = (months + horizon + 1).map(first_trading_day)
        aligned = schedule.loc[schedule.exit_6m.le(cutoffs[window])].copy()
        if aligned.empty:
            raise ValueError(f"{window}: no common signal dates with a fully pretest six-month horizon.")
        if not calendar.set_index("signal_date").exit_date.reindex(aligned.signal_date).reset_index(drop=True).equals(
            aligned.exit_1m.reset_index(drop=True)
        ):
            raise ValueError(f"{window}: the new one-month exit must match the project calendar.")
        schedules[window] = aligned
    return schedules, cutoffs


def _window_outcomes(panel, schedule, cutoff, engine):
    features = panel.loc[panel.signal_date.isin(schedule.signal_date), [*FORECAST_KEYS, *FEATURES, "eligible"]]
    eligible_keys = features.set_index(FORECAST_KEYS)
    diagnostics = []
    for horizon in HORIZONS:
        exit_col = f"exit_{horizon}m"
        dates = schedule[["signal_date", "entry_date", exit_col]].rename(columns={exit_col: "exit_date"})
        ret = attach_labels(features[FORECAST_KEYS + ["eligible"]], dates, engine).set_index(FORECAST_KEYS)
        mature = ret.label_known_date.le(cutoff) & ret.rank_known_date.le(cutoff)
        eligible_keys[f"forward_{horizon}m"] = ret.forward_return.where(mature)
        eligible_keys[f"holding_{horizon}m"] = ret.holding_return.where(
            ret.label_known_date.le(cutoff) & np.isfinite(ret.holding_return)
        )
        ret = ret.assign(
            scoreable=mature & np.isfinite(ret.forward_return),
            holding_verified=ret.label_known_date.le(cutoff) & np.isfinite(ret.holding_return),
        )
        counts = ret.reset_index().groupby(["signal_date", "label_status"], as_index=False).agg(
            stock_months=("permno", "size"), scoreable=("scoreable", "sum"),
            holding_verified=("holding_verified", "sum"),
        )
        diagnostics.append(counts.assign(horizon_months=horizon))
    one_month = panel.set_index(FORECAST_KEYS).reindex(eligible_keys.index)
    expected = one_month.forward_return.where(
        one_month.label_known_date.le(cutoff) & one_month.rank_known_date.le(cutoff)
    )
    if not np.allclose(eligible_keys.forward_1m, expected, rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError("The horizon engine did not reproduce the restricted one-month r1 comparison sample.")
    return eligible_keys.reset_index(), pd.concat(diagnostics, ignore_index=True)


def _matched_months(matched, window):
    returns = [f"forward_{h}m" for h in HORIZONS]
    rows = []
    for date, group in matched.groupby("signal_date", sort=True):
        pairs = group.dropna(subset=returns)
        correlations = pairs[[*FEATURES, *returns]].rank(method="average").corr()
        rows.extend((window, date, h, feature, correlations.at[feature, f"forward_{h}m"], len(pairs), len(group))
                    for h in HORIZONS for feature in FEATURES)
    return pd.DataFrame(rows, columns=[
        "window", "signal_date", "horizon_months", "feature", "rank_ic", "common_stock_months", "eligible_stock_months",
    ])


def run_horizons(scored, calendars, benchmark, handoff, out, config):
    """Measure horizons on common dates and stocks, preserving the signal-date eligibility rule."""
    schedules, cutoffs = horizon_calendars(calendars, benchmark, config)
    last_day = max(cutoffs.values())
    daily = _load_table("daily_market", handoff["daily_market"])
    events = _load_table("delisting_events", handoff["delisting_events"])
    engine = MarketEngine(SimpleNamespace(
        daily=daily.loc[daily.date.le(last_day)],
        events=events.loc[events.delistingdt.le(last_day)],
        benchmark=benchmark.loc[benchmark.date.le(last_day)],
    ))
    del daily, events
    monthly, labels = [], []
    for window, schedule in schedules.items():
        LOG.info("Computing matched 1/3/6-month labels for %s on %d common signal dates", window, len(schedule))
        matched, statuses = _window_outcomes(scored[window], schedule, cutoffs[window], engine)
        monthly.append(_matched_months(matched, window))
        labels.append(statuses.assign(window=window, label_cutoff=cutoffs[window]))
    monthly = pd.concat(monthly, ignore_index=True)
    summary = []
    for (window, horizon, feature), group in monthly.groupby(["window", "horizon_months", "feature"], sort=False):
        # Use the longest overlap across all horizons for a comparable set of HAC estimates.
        stats = hac_mean(group.rank_ic, group.signal_date, lags=max(config.hac_lags, max(HORIZONS) - 1))
        summary.append({"window": window, "horizon_months": horizon, "feature": feature,
                        "first_signal_date": group.signal_date.min(), "last_signal_date": group.signal_date.max(),
                        "common_stock_months": int(group.common_stock_months.sum()),
                        "eligible_stock_months": int(group.eligible_stock_months.sum()), **stats})
    schedules_table = pd.concat([schedule.assign(window=window, maturity_cutoff=cutoffs[window])
                                 for window, schedule in schedules.items()], ignore_index=True)
    for name, frame in {
        "horizons_summary": pd.DataFrame(summary), "horizons_monthly": monthly,
        "horizons_calendars": schedules_table, "horizons_label_audit": pd.concat(labels, ignore_index=True),
    }.items():
        frame.to_csv(out / "tables" / f"{name}.csv", index=False, date_format="%Y-%m-%d")
