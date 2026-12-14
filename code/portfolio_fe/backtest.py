"""Monthly target formation and a self-financing close-to-close portfolio replay."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq


TARGET_COLUMNS = ["signal_date", "permno", "target_weight"]
LEDGER_COLUMNS = [
    "signal_date", "date", "permno", "kind", "reason", "value_before",
    "value_after", "amount", "cost", "return_", "weight_before", "successor",
    "cash_flow", "successor_value", "receivable_created", "cash_available_date", "weight_verified",
]
HOLDING_COLUMNS = [
    "signal_date", "date", "permno", "target_weight", "pre_trade_value",
    "holding_value", "post_trade_weight", "tradable", "weight_verified",
]


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    monthly: pd.DataFrame
    ledger: pd.DataFrame
    holdings: pd.DataFrame
    decisions: pd.DataFrame | None = None
    settlement: pd.DataFrame | None = None


def _validated_pool(predictions, *, ranked):
    keys = ["signal_date", "permno"]
    scores = predictions.reset_index(drop=True).copy()
    scores["signal_date"] = pd.to_datetime(scores["signal_date"])
    if scores[keys].isna().any().any() or scores.duplicated(keys).any():
        raise ValueError("Prediction keys must be unique and complete")
    if not ranked:
        return scores
    scores["prediction"] = pd.to_numeric(scores["prediction"])
    if not np.isfinite(scores["prediction"].to_numpy(dtype=float)).all():
        raise ValueError("Targets require finite predictions throughout the eligible pool")
    return scores.sort_values(["signal_date", "prediction", "permno"],
                              ascending=[True, False, True])


def build_targets(
    predictions: pd.DataFrame,
    top_n: int | None = 50,
    weighting: str = "equal",
) -> pd.DataFrame:
    """Build Top-N targets or EW targets from all rows in the eligible pool."""
    if weighting not in {"equal", "rank"}:
        raise ValueError("weighting must be 'equal' or 'rank'")
    if top_n is not None and (not isinstance(top_n, int) or top_n < 1):
        raise ValueError("top_n must be a positive integer")
    if top_n is None and weighting != "equal":
        raise ValueError("The full-pool benchmark uses equal weights")
    keys = ["signal_date", "permno"]
    scores = _validated_pool(predictions, ranked=top_n is not None)
    if top_n is None:
        counts = scores.groupby("signal_date")["permno"].transform("size")
        scores["target_weight"] = 1 / counts
        return scores.sort_values(keys)[TARGET_COLUMNS].reset_index(drop=True)

    rank = scores.groupby("signal_date").cumcount() + 1
    selected = scores.loc[rank <= top_n, keys].copy()
    if weighting == "equal":
        selected["target_weight"] = 1 / top_n
    else:
        selected["target_weight"] = (top_n + 1 - rank.loc[selected.index]) / (
            top_n * (top_n + 1) / 2
        )
    return selected[TARGET_COLUMNS].reset_index(drop=True)


def buffer_selection(ranked_permnos, held_permnos, top_n, buffer_limit):
    """Retain eligible incumbents through rank K, then fill from the top N."""
    if (type(top_n) is not int or type(buffer_limit) is not int
            or not 1 <= top_n <= buffer_limit):
        raise ValueError("Require integer buffer_limit >= top_n >= 1")
    ranked = list(ranked_permnos)
    if len(set(ranked)) != len(ranked):
        raise ValueError("Each ranked PERMNO must be unique")
    held = set(held_permnos)
    retained = [p for p in ranked[:buffer_limit] if p in held][:top_n]
    entrants = [p for p in ranked[:top_n] if p not in held][:top_n - len(retained)]
    selected = set(retained + entrants)
    return [p for p in ranked[:buffer_limit] if p in selected]


def _buffer_weights(signal, ranked, positions, top_n, buffer_limit, decisions, *, verified):
    held = {p for p, value in positions.items() if value > 0}
    picks = buffer_selection(ranked, held, top_n, buffer_limit)
    weights = dict.fromkeys(picks, 1 / top_n)
    for rank, p in enumerate(ranked, start=1):
        decisions.append((signal, p, rank, p in held, p in weights, weights.get(p, 0.0),
                          positions.get(p, 0.0), verified))
    for p in sorted(held.difference(ranked)):
        decisions.append((signal, p, None, True, False, 0.0, positions[p], verified))
    return weights


def _record(
    ledger, signal, date, permno, kind, reason, before, after, amount,
    *, nav, cost=0.0, return_=np.nan, successor=None, cash_flow=0.0,
    successor_value=0.0, receivable_created=0.0, cash_available_date=None,
    other_claim_created=0.0,
):
    ledger.append({
        "signal_date": signal, "date": date, "permno": permno, "kind": kind,
        "reason": reason, "value_before": before, "value_after": after,
        "amount": amount, "cost": cost, "return_": return_,
        "weight_before": before / nav if nav > 0 else np.nan,
        "successor": successor, "cash_flow": cash_flow, "successor_value": successor_value,
        "receivable_created": receivable_created, "cash_available_date": cash_available_date,
        "other_claim_created": other_claim_created,
    })


def _trade_plan(old, weights, tradable, cash, fee, nav, reserved_weight):
    """Size to fee-adjusted equity, retaining blocked orders as cash if funded."""
    def orders(after_cost):
        intended = after_cost * weights - old
        sells = np.where(tradable, np.maximum(-intended, 0), 0)
        buys = np.where(tradable, np.maximum(intended, 0), 0)
        reserve = after_cost * reserved_weight + np.maximum(intended[~tradable], 0).sum()
        available = cash + sells.sum() * (1 - fee)
        funded = max(available - reserve, 0.0) / (1 + fee)
        buy_total = buys.sum()
        if buy_total > funded:
            buys *= funded / buy_total
        return intended, sells, buys

    def fee_balance(after_cost):
        _, sells, buys = orders(after_cost)
        return after_cost + fee * (sells.sum() + buys.sum()) - nav

    after_cost = brentq(fee_balance, 0.0, nav) if fee and nav > 0 else nav
    intended, sells, buys = orders(after_cost)
    return intended, sells, buys


def _rebalance(
    engine, positions, cash, uncertain_positions, uncertain_cash, weights,
    fee, signal, date, ledger, holdings, *, receivable_value=0.0, nav_valid=True,
    close_cash_credit=0.0,
):
    identifiers = sorted(set(positions) | set(weights))
    old = np.array([positions.get(key, 0.0) for key in identifiers])
    targets = np.array([weights.get(key, 0.0) for key in identifiers])
    tradable = np.array([
        key not in uncertain_positions and engine.can_trade(key, date)
        for key in identifiers
    ], dtype=bool)
    nav = cash + uncertain_cash + receivable_value + old.sum()
    reserved_weight = max(0.0, 1 - targets.sum())
    intended, sells, buys = _trade_plan(
        old, targets, tradable, max(cash - close_cash_credit, 0.0), fee, nav, reserved_weight,
    )
    notional = float(sells.sum() + buys.sum())
    cost = fee * notional
    cash = float(cash + sells.sum() - buys.sum() - cost)
    tolerance = 1e-12 * max(nav, 1.0)
    if cash < -tolerance:
        raise ArithmeticError("Rebalance spent more cash than the portfolio owned")
    cash = max(0.0, cash)
    net_values = old - sells + buys
    post_nav = cash + uncertain_cash + receivable_value + net_values.sum()
    if not math.isclose(post_nav, nav - cost, rel_tol=1e-12, abs_tol=1e-12):
        raise ArithmeticError("Trades do not reconcile to fee-adjusted NAV")

    for index, key in enumerate(identifiers):
        before, after = float(old[index]), float(net_values[index])
        traded = float(buys[index] - sells[index])
        requested = float(intended[index])
        if traded:
            kind = "buy" if traded > 0 else "sell"
            _record(ledger, signal, date, key, kind, "target_rebalance", before, after,
                    abs(traded), nav=nav, cost=abs(traded) * fee)
        unfilled = requested - traded
        if abs(unfilled) > tolerance:
            kind = "unfilled_buy" if unfilled > 0 else "unfilled_sell"
            if key in uncertain_positions:
                reason = "unresolved_position_value"
            else:
                reason = "cash_constrained" if tradable[index] else "no_executable_close"
            _record(ledger, signal, date, key, kind, reason, before, after,
                    abs(unfilled), nav=nav)
        holdings.append({
            "signal_date": signal, "date": date, "permno": key,
            "target_weight": targets[index], "pre_trade_value": before,
            "holding_value": after, "post_trade_weight": after / post_nav if post_nav else np.nan,
            "tradable": bool(tradable[index]), "weight_verified": nav_valid,
        })
    positions = {key: float(value) for key, value in zip(identifiers, net_values) if value > 0}
    turnover = notional / (2 * nav) if nav > 0 else np.nan
    return positions, cash, notional, cost, turnover


def _mark_holdings(
    engine, positions, cash, uncertain_cash, uncertain_positions, date, signal,
    estimate, ledger, receivables, *, claim_book=None, nav_valid=True,
):
    starting_nav = cash + uncertain_cash + sum(positions.values()) + sum(p[2] for p in receivables)
    if claim_book is not None:
        starting_nav += claim_book.cash_receivable + claim_book.locked_value
    close_cash_credit = 0.0
    pending = []
    for due, permno, value, uncertain in receivables:
        if date < due:
            pending.append((due, permno, value, uncertain))
            continue
        if uncertain:
            uncertain_cash += value
        else:
            cash += value
            if claim_book is not None:
                close_cash_credit += value
        _record(ledger, signal, date, permno, "settlement_cash", "dated_payment_received", 0, value,
                value, nav=starting_nav, cash_flow=value, cash_available_date=due)
    updated = {}
    deliveries = []
    valid = True
    if claim_book is not None:
        cash_rows, stock, valid = claim_book.advance(date, signal, starting_nav, nav_valid)
        deliveries.extend(stock)
        cash, uncertain_cash, credited = _release_claim_cash(
            cash_rows, cash, uncertain_cash, ledger, signal, date, starting_nav,
        )
        close_cash_credit += credited
    for key, before in positions.items():
        event = None
        if claim_book is None:
            result = engine.realized(key, date, estimate=estimate)
        else:
            result, event = claim_book.resolve(key, date)
        if event is not None:
            after = before * (1 + event.value_return)
            cash_due = sum(after * leg.fraction for leg in event.legs if leg.kind == "cash")
            successors = [leg for leg in event.legs if leg.is_security]
            successor_value = sum(after * leg.fraction for leg in successors)
            other_value = sum(after * leg.fraction for leg in event.legs
                              if not leg.is_security and leg.kind in {"cvr", "dap", "right"})
            if not math.isclose(after, cash_due + successor_value + other_value,
                                rel_tol=1e-10, abs_tol=1e-12):
                raise ArithmeticError("Terminal value does not reconcile to its settlement legs")
            estimated = any(leg.assumption for leg in event.legs)
            kind = "estimated_delisting" if estimated else "delisting"
            _record(ledger, signal, date, key, kind, event.source, before, after, after,
                    nav=starting_nav, return_=event.value_return,
                    successor=successors[0].successor if len(successors) == 1 else None,
                    successor_value=successor_value, receivable_created=cash_due,
                    other_claim_created=other_value)
            claim_book.book(event, before, date, signal, starting_nav,
                            key in uncertain_positions or not nav_valid or not valid)
            continue
        unsupported_delivery = (
            result.terminal and not result.cash and result.successor is None
            and result.return_ != -1.0
        )
        if result.return_ is None or unsupported_delivery:
            uncertain_positions.add(key)
            marked = before if result.return_ is None else before * (1 + result.return_)
            updated[key] = marked
            valid = False
            kind = "unresolved_delisting" if result.terminal else "unresolved_return"
            _record(ledger, signal, date, key, kind, result.reason, before, marked, 0.0,
                    nav=starting_nav, return_=result.return_)
            continue

        after = before * (1 + result.return_)
        if not result.terminal:
            if after > 0:
                updated[key] = after
            continue
        cash_proceeds = after if result.cash else after * result.cash_fraction
        successor_value = after - cash_proceeds
        due = getattr(result, "cash_available_date", None)
        deferred = cash_proceeds if due is not None and due > date else 0.0
        cash_flow = cash_proceeds - deferred
        kind = "estimated_delisting" if result.estimated else "delisting"
        _record(ledger, signal, date, key, kind, result.reason, before, after, after,
                nav=starting_nav, return_=result.return_, successor=result.successor,
                cash_flow=cash_flow, successor_value=successor_value,
                receivable_created=deferred, cash_available_date=due)
        if deferred:
            pending.append((due, key, deferred, key in uncertain_positions))
        if cash_flow:
            if key in uncertain_positions:
                uncertain_cash += cash_flow
            else:
                cash += cash_flow
                if claim_book is not None:
                    close_cash_credit += cash_flow
        if successor_value:
            deliveries.append((result.successor, successor_value, key in uncertain_positions))

    if claim_book is not None:
        cash_rows, stock, valid_new = claim_book.advance(date, signal, starting_nav, nav_valid and valid, new=True)
        valid = valid and valid_new
        deliveries.extend(stock)
        cash, uncertain_cash, credited = _release_claim_cash(
            cash_rows, cash, uncertain_cash, ledger, signal, date, starting_nav,
        )
        close_cash_credit += credited
    # Transferred shares earn their first successor return on the next session.
    for successor, value, uncertain in deliveries:
        updated[successor] = updated.get(successor, 0.0) + value
        if uncertain:
            uncertain_positions.add(successor)
    return updated, cash, uncertain_cash, valid, pending, close_cash_credit


def _release_claim_cash(rows, cash, uncertain_cash, ledger, signal, date, nav):
    credited = 0.0
    for permno, value, uncertain, available, reason in rows:
        if uncertain:
            uncertain_cash += value
        else:
            cash += value
            credited += value
        _record(ledger, signal, date, permno, "settlement_cash", reason, 0, value,
                value, nav=nav, cash_flow=value, cash_available_date=available)
    return cash, uncertain_cash, credited


def _aligned_periods(schedule, engine):
    periods = schedule[["signal_date", "entry_date", "exit_date"]].copy()
    for key in periods:
        periods[key] = pd.to_datetime(periods[key])
    periods = periods.sort_values("signal_date").reset_index(drop=True)
    if periods.empty or periods.isna().any().any() or periods["signal_date"].duplicated().any():
        raise ValueError("Schedule must contain unique, complete holding periods")
    if not ((periods.signal_date < periods.entry_date) & (periods.entry_date < periods.exit_date)).all():
        raise ValueError("Holding periods must satisfy signal_date < entry_date < exit_date")
    if not np.array_equal(periods.entry_date.iloc[1:], periods.exit_date.iloc[:-1]):
        raise ValueError("Rebalances must cover a contiguous sequence of holding periods")
    if not periods.entry_date.isin(engine.calendar).all() or not periods.exit_date.isin(
        engine.calendar
    ).all():
        raise ValueError("Execution dates must be on the market calendar")
    return periods


def _aligned_weights(periods, targets):
    weights = targets[TARGET_COLUMNS].copy()
    weights["signal_date"] = pd.to_datetime(weights["signal_date"])
    if not weights["signal_date"].isin(periods.signal_date).all():
        raise ValueError("Targets contain signals outside the backtest schedule")
    if weights[["signal_date", "permno"]].isna().any().any() or weights.duplicated(
        ["signal_date", "permno"]
    ).any():
        raise ValueError("Target keys must be unique and complete")
    weights["target_weight"] = pd.to_numeric(weights["target_weight"])
    values = weights["target_weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Targets must be long-only finite weights")
    if (weights.groupby("signal_date")["target_weight"].sum() > 1 + 1e-12).any():
        raise ValueError("Target weights exceed available equity")
    pools = {
        signal: dict(zip(group["permno"], group["target_weight"]))
        for signal, group in weights.groupby("signal_date")
    }
    return pools


def _monthly_result(periods, daily, *, formal=False):
    daily = daily.set_index("date")
    rows = []
    for period in periods.itertuples(index=False):
        entry = daily.loc[period.entry_date]
        exit_ = daily.loc[period.exit_date]
        holding_days = daily.loc[period.entry_date:period.exit_date].iloc[1:]
        valid = bool(entry.nav_valid and exit_.nav_valid)
        entry_nav, exit_nav = entry.pre_trade_nav, exit_.pre_trade_nav
        if formal:
            valid = valid and entry_nav > 0
        rows.append({
            "signal_date": period.signal_date, "entry_date": period.entry_date,
            "exit_date": period.exit_date,
            "net_return": exit_nav / entry_nav - 1 if valid and entry_nav > 0 else np.nan,
            "rf_return": float((1 + holding_days["rf_ret"]).prod() - 1),
            "sp500_return": float((1 + holding_days["sp500_total_ret"]).prod() - 1),
            "turnover_half": entry.turnover_half,
            "turnover_two_sided": entry.turnover_two_sided,
            "traded_notional": entry.traded_notional,
            "cost": entry.cost, "nav_valid": valid, "entry_nav": entry_nav, "exit_nav": exit_nav,
        })
    return pd.DataFrame(rows)


def run_backtest(
    targets: pd.DataFrame,
    schedule: pd.DataFrame,
    engine,
    *,
    cost_bps: float = 5,
    fallback_delret: float = -0.30,
    buffer_limit: int | None = None,
    top_n: int = 50,
) -> BacktestResult:
    """Replay targets using executable closes, drift, and one-sided fees.

    Exits at blocked closes remain positions and are retried at later scheduled
    rebalances. Unknown holding returns invalidate measured NAV from that date;
    provisional positions remain traceable and unavailable to finance orders.
    With buffer_limit set, pass the full eligible prediction table as targets.
    Freeze weights at each signal close using that path's actual positions.
    """
    if not math.isfinite(cost_bps) or not 0 <= cost_bps < 10_000:
        raise ValueError("cost_bps must range from 0 to less than 10,000")
    if not math.isfinite(fallback_delret) or not -1 <= fallback_delret <= 0:
        raise ValueError("fallback_delret must lie in [-1, 0]")
    fee = cost_bps / 10_000
    periods = _aligned_periods(schedule, engine)
    entries = dict(zip(periods["entry_date"], periods["signal_date"]))
    first, last = periods.entry_date.iloc[0], periods.exit_date.iloc[-1]
    decisions = []
    if buffer_limit is None:
        pools = _aligned_weights(periods, targets)
    else:
        ranked = _validated_pool(targets, ranked=True)
        rankings = ranked.groupby("signal_date")["permno"].agg(list).to_dict()
        if set(rankings) != set(periods.signal_date):
            raise ValueError("Prediction dates must match the buffer schedule")
        later = periods.signal_date.iloc[1:]
        if not later.isin(engine.calendar).all() or later.lt(first).any():
            raise ValueError("Each subsequent signal requires a simulated market close")
        initial = periods.signal_date.iloc[0]
        pools = {initial: _buffer_weights(initial, rankings[initial], {}, top_n, buffer_limit, decisions, verified=True)}
    dates = engine.calendar[(engine.calendar >= first) & (engine.calendar <= last)]
    benchmarks = engine.benchmark.reindex(dates)[["rf_ret", "sp500_total_ret"]].copy()
    benchmarks.iloc[0] = 0.0
    if not np.isfinite(benchmarks.to_numpy(dtype=float)).all():
        raise ValueError("Every holding day requires RF and S&P 500 total returns")

    positions = {}
    cash, uncertain_cash, previous_nav = 1.0, 0.0, 1.0
    uncertain_positions = set()
    nav_valid = True
    signal = None
    daily_rows, ledger, holdings = [], [], []
    receivables = []
    claim_book = engine.new_claim_book() if hasattr(engine, "new_claim_book") else None
    for date, rf, sp500 in benchmarks.itertuples():
        cash *= 1 + rf
        uncertain_cash *= 1 + rf
        ledger_start = len(ledger)
        positions, cash, uncertain_cash, valid_today, receivables, close_cash_credit = _mark_holdings(
            engine, positions, cash, uncertain_cash, uncertain_positions,
            date, signal, fallback_delret, ledger, receivables,
            claim_book=claim_book, nav_valid=nav_valid,
        )
        for row in ledger[ledger_start:]:
            row["weight_verified"] = nav_valid
        nav_valid = nav_valid and valid_today
        receivable_value = sum(p[2] for p in receivables)
        locked_claim_value = 0.0
        if claim_book is not None:
            receivable_value += claim_book.cash_receivable
            locked_claim_value = claim_book.locked_value
        pending_value = locked_claim_value + receivable_value
        pre_trade_nav = cash + uncertain_cash + sum(positions.values()) + pending_value
        notional, cost, turnover = 0.0, 0.0, 0.0
        if date in entries and (claim_book is None or nav_valid):
            signal = entries[date]
            ledger_start = len(ledger)
            positions, cash, notional, cost, turnover = _rebalance(
                engine, positions, cash, uncertain_positions, uncertain_cash,
                pools.get(signal, {}), fee, signal, date, ledger, holdings,
                receivable_value=pending_value, nav_valid=nav_valid,
                # These receipts are known by this close. Fund purchases only
                # at a later rebalance, when they are already in opening cash.
                close_cash_credit=close_cash_credit,
            )
            for row in ledger[ledger_start:]:
                row["weight_verified"] = nav_valid
        # Snapshot after the close, including any same-day deliveries and trades.
        # Events between this signal and its execution cannot change the target.
        if buffer_limit is not None and date in rankings:
            pools[date] = _buffer_weights(date, rankings[date], positions, top_n, buffer_limit, decisions,
                                          verified=nav_valid)
        stock_value = sum(positions.values())
        nav = cash + uncertain_cash + stock_value + pending_value
        daily_rows.append({
            "date": date, "signal_date": signal, "nav": nav if nav_valid else np.nan,
            "nav_valid": nav_valid, "provisional_nav": nav,
            "net_return": nav / previous_nav - 1 if nav_valid and previous_nav > 0 else np.nan,
            "rf_ret": rf, "sp500_total_ret": sp500, "turnover_half": turnover,
            "turnover_two_sided": 2 * turnover,
            "traded_notional": notional, "cost": cost, "cash": cash, "stock_value": stock_value,
            "unresolved_cash": uncertain_cash,
            "cash_receivable": receivable_value,
            "pre_trade_nav": pre_trade_nav if nav_valid else np.nan,
        })
        if claim_book is not None:
            daily_rows[-1]["locked_claim_value"] = locked_claim_value
            daily_rows[-1]["close_settlement_cash_credit"] = close_cash_credit
        previous_nav = nav

    daily = pd.DataFrame(daily_rows)
    decision_frame = None
    if buffer_limit is not None:
        decision_frame = pd.DataFrame(
            decisions, columns=["signal_date", "permno", "rank", "held", "selected", "target_weight",
                                "holding_value", "weight_verified"]
        ).astype({"rank": "Int64"})
    ledger_columns = LEDGER_COLUMNS
    settlement = None
    if claim_book is not None:
        from .settlement_v2 import EVENT_LEDGER_COLUMNS

        ledger_columns = [*LEDGER_COLUMNS, "other_claim_created"]
        settlement = pd.DataFrame(claim_book.ledger, columns=EVENT_LEDGER_COLUMNS)
    return BacktestResult(
        daily, _monthly_result(periods, daily, formal=claim_book is not None),
        pd.DataFrame(ledger, columns=ledger_columns),
        pd.DataFrame(holdings, columns=HOLDING_COLUMNS),
        decision_frame,
        settlement,
    )
