"""Synthetic tests for signal-close retention and next-close execution."""

from unittest import TestCase

import pandas as pd

from portfolio_fe.backtest import buffer_selection, build_targets, run_backtest

if __package__:
    from .test_backtest import DATES, PERIODS, Quote, SyntheticEngine
else:  # unittest discover -s tests
    from test_backtest import DATES, PERIODS, Quote, SyntheticEngine


def scores(*pools):
    return pd.DataFrame(
        [(date, key, -rank) for date, pool in zip(PERIODS.signal_date, pools)
         for rank, key in enumerate(pool)],
        columns=["signal_date", "permno", "prediction"],
    )


def selected(result, month):
    rows = result.decisions
    return set(rows.loc[rows.signal_date.eq(PERIODS.signal_date.iloc[month]) & rows.selected, "permno"])


class BufferZoneTests(TestCase):
    def test_actual_cutoffs_and_excess_incumbents(self):
        ranked = list(range(1, 101))
        for k in (60, 80):
            with self.subTest(k=k):
                # At K retain the old position; at K+1 sell. New purchases stay in Top 50.
                self.assertEqual(buffer_selection(ranked, {k, k + 1}, 50, k),
                                 list(range(1, 50)) + [k])
                self.assertEqual(buffer_selection(ranked, set(range(2, k + 1)), 50, k),
                                 list(range(2, 52)))

    def test_fifty_fifty_reproduces_static_targets_with_ties_at_every_fee(self):
        pool = scores(range(56, 0, -1), range(7, 63), range(15, 75))
        pool["prediction"] = 0.5
        for fee in (0, 5, 10, 25):
            with self.subTest(fee=fee):
                engine = SyntheticEngine(changes={(1, DATES[2]): Quote(0.17)})
                baseline = run_backtest(build_targets(pool, 50), PERIODS, engine, cost_bps=fee)
                buffered = run_backtest(pool, PERIODS, engine, cost_bps=fee, top_n=50, buffer_limit=50)
                self.assertEqual(selected(buffered, 0), set(range(1, 51)))
                for table in ("holdings", "ledger", "daily", "monthly"):
                    pd.testing.assert_frame_equal(getattr(buffered, table), getattr(baseline, table),
                                                  check_exact=True)

    def test_fully_retained_book_still_rebalances_drift_and_charges_fees(self):
        pool = scores([1, 2, 3, 4], [3, 2, 1, 4], [4, 3, 2, 1])
        engine = SyntheticEngine(changes={(1, DATES[2]): Quote(0.20)})
        result = run_backtest(pool, PERIODS, engine, cost_bps=5, top_n=2, buffer_limit=3)
        self.assertEqual(selected(result, 1), {1, 2})
        self.assertEqual(selected(result, 2), {2, 4})
        trades = result.ledger.loc[result.ledger.date.eq(DATES[4])]
        self.assertEqual(set(trades.kind), {"buy", "sell"})
        self.assertGreater(trades.cost.sum(), 0)
        self.assertAlmostEqual(trades.cost.sum(), trades.amount.sum() * 0.0005)
        self.assertAlmostEqual(result.monthly.cost.iloc[1], trades.cost.sum())
        second = result.holdings.loc[result.holdings.date.eq(DATES[4])]
        self.assertTrue(second.post_trade_weight.sub(0.5).abs().lt(1e-12).all())

    def test_failed_buy_is_not_an_incumbent_and_ineligible_stock_leaves(self):
        pool = scores([1, 2, 3], [3, 1, 2], [2, 4, 1])
        engine = SyntheticEngine(blocked={(2, DATES[1])}, rf={2: 0.01})
        result = run_backtest(pool, PERIODS, engine, cost_bps=0, top_n=2, buffer_limit=3)
        self.assertEqual(selected(result, 0), {1, 2})
        self.assertAlmostEqual(result.daily.cash.iloc[1], 0.505)
        self.assertEqual(selected(result, 1), {1, 3})
        self.assertEqual(selected(result, 2), {1, 2})

    def test_failed_sale_keeps_actual_holding_eligible_next_month(self):
        pool = scores([1, 2], [3, 2, 4, 1], [3, 2, 1, 4])
        engine = SyntheticEngine(blocked={(1, DATES[4])})
        result = run_backtest(pool, PERIODS, engine, cost_bps=0, top_n=2, buffer_limit=3)
        self.assertEqual(selected(result, 1), {2, 3})
        self.assertIn("unfilled_sell", result.ledger.kind.tolist())
        self.assertEqual(selected(result, 2), {1, 2})

    def test_successor_on_signal_close_counts_but_next_close_cannot_change_selection(self):
        pool = scores([1, 2, 3, 4], [3, 2, 4, 1])
        for delivery, expected in ((DATES[3], {2, 4}), (DATES[4], {2, 3})):
            with self.subTest(delivery=delivery):
                event = Quote(0.1, terminal=True, successor=4, cash_fraction=0.2)
                engine = SyntheticEngine(changes={(1, delivery): event})
                result = run_backtest(pool, PERIODS.iloc[:2], engine, top_n=2, buffer_limit=3)
                self.assertEqual(selected(result, 1), expected)
                self.assertEqual(result.ledger.kind.eq("delisting").sum(), 1)

    def test_unresolved_retained_position_blocks_nav_without_replacing_it(self):
        pool = scores([1, 2, 3], [3, 2, 1])
        engine = SyntheticEngine(changes={(1, DATES[5]): Quote(None)})
        result = run_backtest(pool, PERIODS.iloc[:2], engine, top_n=2, buffer_limit=3)
        self.assertEqual(selected(result, 1), {1, 2})
        self.assertEqual(result.monthly.net_return.notna().tolist(), [True, False])
        self.assertTrue(result.daily.loc[result.daily.date.ge(DATES[5]), "nav"].isna().all())

    def test_invalid_limit_or_inconsistent_scores_fail_before_rebalance(self):
        pool = scores([1, 2, 3])
        for bad_pool, k in ((pool, 1), (pd.concat([pool, pool]), 3),
                            (pool.assign(prediction=float("nan")), 3)):
            with self.subTest(k=k, rows=len(bad_pool)), self.assertRaises(ValueError):
                run_backtest(bad_pool, PERIODS.iloc[:1], SyntheticEngine(), top_n=2, buffer_limit=k)
