"""Synthetic ledger tests for scheduled portfolio rebalances."""

from dataclasses import dataclass
from unittest import TestCase

import pandas as pd

from portfolio_fe.backtest import build_targets, run_backtest


DATES = pd.to_datetime([
    "2020-01-31", "2020-02-03", "2020-02-04", "2020-02-28",
    "2020-03-02", "2020-03-03", "2020-03-31", "2020-04-01",
    "2020-04-02", "2020-04-30", "2020-05-01",
])
PERIODS = pd.DataFrame({
    "signal_date": DATES[[0, 3, 6]],
    "entry_date": DATES[[1, 4, 7]],
    "exit_date": DATES[[4, 7, 10]],
})


@dataclass(frozen=True)
class Quote:
    return_: float | None = 0.0
    terminal: bool = False
    estimated: bool = False
    reason: str = "ordinary"
    cash: bool = False
    successor: int | None = None
    cash_fraction: float = 0.0


class SyntheticEngine:
    calendar = DATES

    def __init__(self, *, changes=None, blocked=None, rf=None, sp500=None):
        self.changes = changes or {}
        self.blocked = set(blocked or ())
        self.benchmark = pd.DataFrame(
            {"rf_ret": 0.0, "sp500_total_ret": 0.0}, index=self.calendar,
        )
        for day, value in (rf or {}).items():
            self.benchmark.loc[DATES[day], "rf_ret"] = value
        for day, value in (sp500 or {}).items():
            self.benchmark.loc[DATES[day], "sp500_total_ret"] = value

    def can_trade(self, permno, date):
        return (permno, date) not in self.blocked

    def realized(self, permno, date, estimate=-0.30):
        quote = self.changes.get((permno, date), Quote())
        if quote.estimated:
            return Quote(estimate, terminal=True, estimated=True, cash=True,
                         reason="verified_booking_date")
        return quote


def targets(*pools, top_n=1, weighting="equal"):
    rows = [
        (signal, permno, prediction)
        for signal, pool in zip(PERIODS.signal_date, pools)
        for permno, prediction in pool
    ]
    return build_targets(pd.DataFrame(rows, columns=["signal_date", "permno", "prediction"]),
                         top_n=top_n, weighting=weighting)


class BacktestTests(TestCase):
    def test_top50_weights_tie_break_and_ew_universe(self):
        pool = [(index, 0.5) for index in range(55, 0, -1)]
        equal = targets(pool, top_n=50)
        ranked = targets(pool, top_n=50, weighting="rank")
        ew = targets(pool, top_n=None)
        self.assertListEqual(equal.permno.tolist(), list(range(1, 51)))
        self.assertListEqual(ranked.permno.tolist(), equal.permno.tolist())
        self.assertAlmostEqual(equal.target_weight.iloc[0], 0.02)
        self.assertAlmostEqual(ranked.target_weight.iloc[0], 50 / 1275)
        self.assertAlmostEqual(ranked.target_weight.iloc[-1], 1 / 1275)
        self.assertAlmostEqual(ranked.target_weight.sum(), 1)
        self.assertAlmostEqual(ew.target_weight.iloc[0], 1 / 55)
        self.assertAlmostEqual(ew.target_weight.sum(), 1)

    def test_fee_only_once_per_trade_and_no_terminal_liquidation(self):
        fee = 25 / 10_000
        result = run_backtest(targets([(1, 1)], [(2, 1)]), PERIODS.iloc[:2],
                              SyntheticEngine(), cost_bps=25)
        first_mark = 1 / (1 + fee)
        second_mark = first_mark * (1 - fee) / (1 + fee)
        self.assertAlmostEqual(result.daily.nav.iloc[0], first_mark)
        self.assertAlmostEqual(result.daily.nav.iloc[-1], second_mark)
        self.assertAlmostEqual(result.monthly.net_return.iloc[0], first_mark - 1)
        self.assertAlmostEqual(result.monthly.net_return.iloc[1], second_mark / first_mark - 1)
        self.assertAlmostEqual(result.monthly.turnover_half.iloc[0], first_mark / 2)
        self.assertAlmostEqual(result.monthly.turnover_half.iloc[1],
                               (first_mark + second_mark) / (2 * first_mark))
        self.assertAlmostEqual(result.ledger.cost.sum(), fee * result.ledger.amount.sum())
        self.assertAlmostEqual(result.daily.net_return.add(1).prod(),
                               result.monthly.net_return.add(1).prod())
        self.assertEqual(result.ledger.kind.tolist(), ["buy", "sell", "buy"])
        self.assertNotIn(DATES[7], result.ledger.date.tolist())

    def test_monthly_drift_turnover_and_benchmarks_use_same_holding_days(self):
        market = SyntheticEngine(changes={(1, DATES[2]): Quote(0.20)},
                                 rf={1: 0.30, 2: 0.01, 4: 0.02, 5: 0.03, 7: 0.04},
                                 sp500={1: 0.50, 2: 0.05, 4: 0.03, 7: 0.02})
        selected = [(1, 2), (2, 1)]
        result = run_backtest(targets(selected, selected, top_n=2), PERIODS.iloc[:2],
                              market, cost_bps=0)
        self.assertAlmostEqual(result.monthly.net_return.iloc[0], 0.10)
        self.assertAlmostEqual(result.monthly.turnover_half.iloc[1], 0.10 / (2 * 1.10))
        self.assertAlmostEqual(result.monthly.rf_return.iloc[0], 1.01 * 1.02 - 1)
        self.assertAlmostEqual(result.monthly.rf_return.iloc[1], 1.03 * 1.04 - 1)
        self.assertAlmostEqual(result.monthly.sp500_return.iloc[0], 1.05 * 1.03 - 1)
        self.assertAlmostEqual(result.monthly.sp500_return.iloc[1], 0.02)
        snapshot = result.holdings[result.holdings.date == DATES[4]].set_index("permno")
        self.assertAlmostEqual(snapshot.loc[1, "pre_trade_value"], 0.60)
        self.assertAlmostEqual(snapshot.loc[2, "pre_trade_value"], 0.50)
        self.assertAlmostEqual(snapshot.loc[1, "post_trade_weight"], 0.50)

    def test_failed_buy_keeps_cash_and_does_not_promote_next_score(self):
        market = SyntheticEngine(blocked={(2, DATES[1])},
                                 changes={(1, DATES[2]): Quote(0.10)},
                                 rf={2: 0.01})
        result = run_backtest(targets([(1, 3), (2, 2), (3, 1)], top_n=2),
                              PERIODS.iloc[:1], market, cost_bps=0)
        self.assertAlmostEqual(result.daily.cash.iloc[0], 0.50)
        self.assertAlmostEqual(result.daily.cash.iloc[-1], 0.505)
        self.assertAlmostEqual(result.monthly.net_return.iloc[0], 0.055)
        self.assertEqual(result.ledger.kind.tolist(), ["buy", "unfilled_buy"])
        self.assertEqual(result.ledger.permno.tolist(), [1, 2])
        self.assertAlmostEqual(result.monthly.turnover_half.iloc[0], 0.25)

    def test_on_shared_exit_and_entry_day_only_old_holdings_earn_that_days_return(self):
        market = SyntheticEngine(changes={
            (1, DATES[1]): Quote(2.0),
            (1, DATES[4]): Quote(0.20),
            (2, DATES[4]): Quote(0.50),
            (2, DATES[7]): Quote(0.10),
        })
        result = run_backtest(targets([(1, 1)], [(2, 1)]), PERIODS.iloc[:2],
                              market, cost_bps=0)
        self.assertAlmostEqual(result.monthly.net_return.iloc[0], 0.20)
        self.assertAlmostEqual(result.monthly.net_return.iloc[1], 0.10)
        self.assertAlmostEqual(result.daily.nav.iloc[-1], 1.20 * 1.10)

    def test_blocked_old_position_keeps_risk_and_retries_at_next_rebalance(self):
        market = SyntheticEngine(changes={(1, DATES[5]): Quote(-0.25)},
                                 blocked={(1, DATES[4])})
        result = run_backtest(targets([(1, 1)], [(2, 1)], [(2, 1)]),
                              PERIODS, market, cost_bps=0)
        self.assertAlmostEqual(result.monthly.net_return.iloc[1], -0.25)
        self.assertAlmostEqual(result.monthly.turnover_half.iloc[1], 0)
        second_trades = result.ledger[result.ledger.date == DATES[4]]
        self.assertEqual(second_trades.kind.tolist(), ["unfilled_sell", "unfilled_buy"])
        self.assertEqual(second_trades.reason.tolist(),
                         ["no_executable_close", "cash_constrained"])
        third_trades = result.ledger[result.ledger.date == DATES[7]]
        self.assertEqual(third_trades.kind.tolist(), ["sell", "buy"])
        self.assertAlmostEqual(third_trades.amount.sum(), 1.50)

    def test_settled_event_not_trade_and_cash_earns_rf_from_following_day(self):
        market = SyntheticEngine(changes={
            (1, DATES[2]): Quote(0.20),
            (1, DATES[3]): Quote(-0.50, terminal=True, cash=True, reason="included_once"),
        }, rf={3: 0.70, 4: 0.10})
        result = run_backtest(targets([(1, 1)]), PERIODS.iloc[:1], market, cost_bps=0)
        self.assertAlmostEqual(result.daily.cash.iloc[-2], 0.60)
        self.assertAlmostEqual(result.daily.cash.iloc[-1], 0.66)
        self.assertAlmostEqual(result.monthly.net_return.iloc[0], -0.34)
        event = result.ledger[result.ledger.kind == "delisting"].iloc[0]
        self.assertAlmostEqual(event.cash_flow, 0.60)
        self.assertEqual(event.cost, 0)
        self.assertAlmostEqual(result.monthly.traded_notional.iloc[0], 1.0)
        self.assertTrue(result.daily.nav_valid.all())

    def test_mixed_delivery_tracks_successor_and_cash(self):
        market = SyntheticEngine(changes={
            (1, DATES[2]): Quote(0.20, terminal=True, successor=2, cash_fraction=0.25),
            (2, DATES[2]): Quote(0.40),
            (2, DATES[3]): Quote(0.20),
        }, rf={3: 0.10})
        result = run_backtest(targets([(1, 1)]), PERIODS.iloc[:1], market, cost_bps=0)
        self.assertAlmostEqual(result.daily.cash.iloc[-1], 0.33)
        self.assertAlmostEqual(result.daily.stock_value.iloc[-1], 1.08)
        self.assertAlmostEqual(result.daily.nav.iloc[-1], 1.41)
        event = result.ledger[result.ledger.kind == "delisting"].iloc[0]
        self.assertAlmostEqual(event.successor_value, 0.90)
        self.assertAlmostEqual(event.cash_flow, 0.30)

    def test_estimate_applies_to_remaining_mark_and_replays_sensitivity(self):
        market = SyntheticEngine(changes={
            (1, DATES[2]): Quote(0.20),
            (1, DATES[3]): Quote(terminal=True, estimated=True),
        })
        selected = targets([(1, 2), (2, 1)], top_n=2)
        for assumption in (-0.10, -0.30, -1.0):
            with self.subTest(assumption=assumption):
                result = run_backtest(selected, PERIODS.iloc[:1], market, cost_bps=0,
                                      fallback_delret=assumption)
                self.assertAlmostEqual(result.daily.nav.iloc[-1], 0.50 + 0.60 * (1 + assumption))
                event = result.ledger[result.ledger.kind == "estimated_delisting"].iloc[0]
                self.assertAlmostEqual(event.value_before, 0.60)
                self.assertAlmostEqual(event.weight_before, 0.60 / 1.10)

    def test_unresolved_loss_withholds_nav_and_does_not_turn_claim_into_cash(self):
        market = SyntheticEngine(changes={
            (1, DATES[2]): Quote(-0.40, terminal=True, reason="unknown_disposition"),
            (1, DATES[3]): Quote(None, reason="unresolved_delisting_claim"),
        })
        result = run_backtest(targets([(1, 1)], [(2, 1)]), PERIODS.iloc[:2],
                              market, cost_bps=0)
        self.assertAlmostEqual(result.daily.provisional_nav.iloc[-1], 0.60)
        self.assertEqual(result.daily.cash.iloc[-1], 0)
        self.assertTrue(result.daily.nav.iloc[1:].isna().all())
        self.assertTrue(result.monthly.net_return.isna().all())
        self.assertNotIn(2, result.ledger.loc[result.ledger.kind == "buy", "permno"].tolist())
        self.assertEqual(result.ledger.kind.iloc[1], "unresolved_delisting")
