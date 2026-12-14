"""Quarter-sequence and factor definitions for the independent valuation study."""

import tomllib
from dataclasses import dataclass

import numpy as np
import pandas as pd


FACTORS = ("bm", "ep", "roe", "gross_profitability", "revenue_growth")
AMOUNTS = ("ceqq", "niq", "saleq", "revtq", "cogsq", "atq")
KEY = ["permno", "signal_date"]
ANCHOR = ["gvkey", "fiscal_period_end", "public_date", "available_date"]
VALUATION = [*KEY, *ANCHOR, "bm", "ep", "valuation_status"]
TRACE = [
    *KEY, "gvkey", "datadate", "used_by", "quarter_offset", "source_version",
    "fyr", "fyearq", "fqtr", "curcdq", "cik", "accession", "filing_form",
    "sec_period_end", "sec_match_type", "filing_date", "acceptance_date",
    "public_date", "available_date",
    "pointdate", "snapshot_available_date", "version_evidence_date",
    "fdateq", "pdateq", "rdq", "updq", "coifnd_id", *AMOUNTS,
    "market_equity_usd_m", "revenue_field",
]


def next_session(values, sessions):
    """First exchange date strictly after the observation date, or NaT."""
    position = sessions.searchsorted(values, side="right")
    result = np.full(len(values), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = values.notna().to_numpy() & (position < len(sessions))
    result[valid] = sessions.to_numpy()[position[valid]]
    return pd.Series(result, index=values.index)


@dataclass(frozen=True)
class Settings:
    age_days: int
    gap_min: int
    gap_max: int
    sec_tolerance_days: int
    annual_forms: tuple
    quarterly_forms: tuple
    currency: str
    cap_divisor: int
    min_equity: float
    equity_assets_floor: float
    min_assets: float
    min_revenue: float
    financial_ff12: int
    directions: dict

    @classmethod
    def read(cls, path):
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        timing, ratios = data["timing"], data["ratios"]
        if timing["snapshot_lag"] != "next_session_after_calendar_month_end":
            raise ValueError("Unexpected snapshot timing convention.")
        if ratios["revenue_growth_definition"] != "quarterly_year_over_year":
            raise ValueError("Unexpected revenue definition.")
        if data["directions"] != dict.fromkeys(FACTORS, 1):
            raise ValueError("Unexpected predeclared factor directions.")
        return cls(
            timing["valuation_max_age_days"], timing["quarter_gap_min_days"],
            timing["quarter_gap_max_days"], timing["sec_calendarized_tolerance_days"],
            tuple(timing["sec_forms_annual"]),
            tuple(timing["sec_forms_quarterly"]), ratios["statement_currency"],
            ratios["market_cap_thousands_per_million"],
            ratios["minimum_common_equity_usd_m"], ratios["minimum_equity_assets_fraction"],
            ratios["minimum_assets_usd_m"], ratios["minimum_revenue_usd_m"],
            ratios["financial_ff12"], data["directions"],
        )


def continuous(quarters, length, rules):
    if len(quarters) < length:
        return False
    selected = quarters[:length]
    if any(q.conflict or pd.isna(q.fyr) or pd.isna(q.fyearq) or pd.isna(q.fqtr)
           for q in selected):
        return False
    for recent, old in zip(selected, selected[1:]):
        gap = (recent.datadate - old.datadate).days
        delta = (recent.fyearq - old.fyearq) * 4 + recent.fqtr - old.fqtr
        if recent.fyr != old.fyr or delta != 1 or not rules.gap_min <= gap <= rules.gap_max:
            return False
    return True


def paired_revenue_field(recent, earlier):
    """Keep the same Compustat item on both sides of growth."""
    return next((name for name in ("saleq", "revtq")
                 if np.isfinite([getattr(q, name) for q in (*recent, *earlier)]).all()), "")


def grow(current, lagged, rules):
    if current < 0 or lagged < rules.min_revenue:
        return np.nan
    return (current - lagged) / lagged


def factor_values(quarters, cap_usd_m, cap_status, ff12, rules, *, ttm_growth_check=False):
    """Use one fixed anchor; older values never replace an anchor's missing item."""
    values = dict.fromkeys(FACTORS, np.nan)
    statuses = dict.fromkeys(FACTORS, "no_current_quarter")
    used = {}
    revenue_field, alt = "", np.nan
    if not quarters:
        return values, statuses, used, revenue_field, alt
    today = quarters[0]
    if today.conflict:
        return values, dict.fromkeys(FACTORS, "conflicting_latest_version"), used, revenue_field, alt

    def assign(name, value, offsets):
        if np.isfinite(value):
            values[name], statuses[name], used[name] = float(value), "available", offsets
        else:
            statuses[name] = "invalid_ratio"

    if cap_status != "available":
        statuses["bm"] = statuses["ep"] = cap_status
    elif np.isfinite(today.ceqq):
        assign("bm", today.ceqq / cap_usd_m, (0,))
    else:
        statuses["bm"] = "missing_common_equity"

    four = continuous(quarters, 4, rules)
    five = continuous(quarters, 5, rules)
    ni = [q.niq for q in quarters[:4]]
    ttm_ni = np.sum(ni) if four and np.isfinite(ni).all() else np.nan
    if cap_status == "available":
        if np.isfinite(ttm_ni):
            assign("ep", ttm_ni / cap_usd_m, range(4))
        else:
            statuses["ep"] = "missing_quarterly_income" if four else "four_quarters_not_continuous"

    if not five:
        statuses["roe"] = "five_quarters_not_continuous"
    elif not np.isfinite(ttm_ni):
        statuses["roe"] = "missing_quarterly_income"
    else:
        year_ago = quarters[4]
        endpoints = [today.ceqq, year_ago.ceqq]
        avg = np.mean(endpoints)
        min_equity = rules.min_equity
        if np.isfinite(today.atq) and today.atq > 0:
            min_equity = max(min_equity, rules.equity_assets_floor * today.atq)
        if not np.isfinite(endpoints).all():
            statuses["roe"] = "missing_common_equity"
        elif min(endpoints) <= 0 or avg < min_equity:
            statuses["roe"] = "nonpositive_or_small_equity"
        else:
            assign("roe", ttm_ni / avg, range(5))

    if pd.isna(ff12):
        statuses["gross_profitability"] = "industry_missing"
    elif ff12 == rules.financial_ff12:
        statuses["gross_profitability"] = "financial_industry_excluded"
    elif not four:
        statuses["gross_profitability"] = "four_quarters_not_continuous"
    elif not np.isfinite(today.atq) or today.atq < rules.min_assets:
        statuses["gross_profitability"] = "missing_or_small_assets"
    else:
        sales, cost = [q.saleq for q in quarters[:4]], [q.cogsq for q in quarters[:4]]
        if not np.isfinite([sales, cost]).all():
            statuses["gross_profitability"] = "missing_sales_or_cogs"
        else:
            assign("gross_profitability", (np.sum(sales) - np.sum(cost)) / today.atq, range(4))

    if not five:
        statuses["revenue_growth"] = "five_quarters_not_continuous"
    else:
        year_ago = quarters[4]
        revenue_field = paired_revenue_field([today], [year_ago])
        if not revenue_field:
            statuses["revenue_growth"] = "missing_comparable_revenue"
        else:
            result = grow(getattr(today, revenue_field), getattr(year_ago, revenue_field), rules)
            if np.isfinite(result):
                assign("revenue_growth", result, range(5))
            else:
                statuses["revenue_growth"] = "negative_current_or_small_prior_revenue"
    if ttm_growth_check and continuous(quarters, 8, rules):
        field = paired_revenue_field(quarters[:4], quarters[4:8])
        if field:
            current, earlier = [[getattr(q, field) for q in window]
                                for window in (quarters[:4], quarters[4:8])]
            if min(current + earlier) >= 0:
                alt = grow(sum(current), sum(earlier), rules)
    return values, statuses, used, revenue_field, alt


def ex_post_values(quarters, comparison, values, used, cap, revenue_field, rules):
    """Recompute with today's numbers using only the historical quarter choices."""
    result = dict.fromkeys(FACTORS, np.nan)
    for factor in ("bm", "ep", "roe", "revenue_growth"):
        if not np.isfinite(values[factor]):
            continue
        pair = [comparison.get(quarters[i].datadate) for i in used[factor]]
        original = [quarters[i] for i in used[factor]]
        if any(not q or q.conflict or
               (q.fyearq, q.fqtr, q.fyr, q.curcdq) != (old.fyearq, old.fqtr, old.fyr, old.curcdq)
               for q, old in zip(pair, original)):
            continue
        if factor == "bm" and np.isfinite(pair[0].ceqq):
            result[factor] = pair[0].ceqq / cap
        elif factor == "ep" and np.isfinite([q.niq for q in pair]).all():
            result[factor] = sum(q.niq for q in pair) / cap
        elif factor == "roe":
            today, earlier = pair[0], pair[4]
            eq = [today.ceqq, earlier.ceqq]
            income = [q.niq for q in pair[:4]]
            floor = rules.min_equity
            if np.isfinite(today.atq) and today.atq > 0:
                floor = max(floor, rules.equity_assets_floor * today.atq)
            if np.isfinite(eq + income).all() and min(eq) > 0 and np.mean(eq) >= floor:
                result[factor] = sum(income) / np.mean(eq)
        elif factor == "revenue_growth" and revenue_field == "saleq":
            recent, earlier = pair[0].saleq, pair[4].saleq
            if np.isfinite([recent, earlier]).all():
                result[factor] = grow(recent, earlier, rules)
    return result
