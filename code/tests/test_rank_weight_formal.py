"""Verify ranked target construction and its historical-price replay semantics."""

from dataclasses import replace
from unittest import TestCase

import numpy as np
import pandas as pd

from portfolio_fe.backtest import run_backtest
from portfolio_fe.rank_weight import KEYS, formal_model_targets, rank_weight_concentration, rank_weight_evaluation
from test_backtest import DATES, PERIODS, Quote, SyntheticEngine


def scores_for(periods=PERIODS):
    return pd.DataFrame([(date, permno, 1.0) for date in periods.signal_date for permno in range(55, 0, -1)],
                        columns=[*KEYS, "prediction"])


def weights(scores, scheme):
    return formal_model_targets(scores, model_id="M1", weighting_scheme=scheme)


class FormalRankWeightTests(TestCase):
    def test_exact_rank_formula_targets_ties_and_row_order(self):
        scores = scores_for()
        original = scores.copy(deep=True)
        equal = weights(scores, "equal")
        rank = weights(scores, "rank")
        pd.testing.assert_frame_equal(rank[KEYS], equal[KEYS])
        pd.testing.assert_frame_equal(scores, original)
        shuffled = scores.assign(permno=scores.permno.astype(str)).sample(frac=1, random_state=42)
        pd.testing.assert_frame_equal(rank, weights(shuffled, "rank"))
        for _, group in rank.groupby("signal_date"):
            self.assertEqual(group.permno.tolist(), list(range(1, 51)))
            theoretical = np.arange(50, 0, -1) / 1275
            np.testing.assert_array_equal(group.target_weight, theoretical)
            self.assertTrue(group.target_weight.gt(0).all())
            self.assertTrue(group.target_weight.diff().dropna().lt(0).all())
            self.assertAlmostEqual(group.target_weight.sum(), 1)
            self.assertEqual(group.target_weight.iloc[24], 26 / 1275)
        self.assertTrue(equal.target_weight.eq(1 / 50).all())

    def test_frozen_scope_and_invalid_scores_are_rejected(self):
        scores = scores_for()
        for model, scheme in (("M3", "fixed"), ("V4", "fixed"), ("M1", "annual"), ("M1", "unknown")):
            with self.subTest(model=model, scheme=scheme), self.assertRaises(ValueError):
                formal_model_targets(scores, model_id=model, training_scheme=scheme, weighting_scheme="rank")
        self.assertEqual(len(formal_model_targets(scores, model_id="M3", weighting_scheme="equal")), 150)
        for broken in (scores.loc[scores.permno.lt(50)], scores.assign(permno=1.1), scores.assign(prediction=np.inf),
                       scores.assign(training_scheme="annual"), pd.concat([scores, scores.iloc[:1]]), scores.iloc[:0]):
            with self.subTest(rows=len(broken)), self.assertRaises(ValueError):
                weights(broken, "rank")

    def test_blocked_amount_stays_cash_without_replacement(self):
        scores = scores_for(PERIODS.iloc[:1])
        market = SyntheticEngine(blocked={(1, DATES[1])}, rf={2: 0.01})
        for scheme, expected_cash in (("equal", 1 / 50), ("rank", 50 / 1275)):
            with self.subTest(weighting=scheme):
                targets = weights(scores, scheme)
                path = run_backtest(targets, PERIODS.iloc[:1], market, cost_bps=0)
                self.assertAlmostEqual(path.daily.cash.iloc[0], expected_cash)
                self.assertAlmostEqual(path.daily.cash.iloc[-1], expected_cash * 1.01)
                pending = path.ledger.loc[path.ledger.kind.eq("unfilled_buy")]
                self.assertEqual(pending.permno.tolist(), [1])
                self.assertAlmostEqual(pending.amount.iloc[0], expected_cash)
                self.assertEqual(path.holdings.loc[path.holdings.holding_value.gt(0), "permno"].nunique(), 49)
                self.assertNotIn(51, path.ledger.permno.tolist())
                concentration = rank_weight_concentration(targets, path.holdings, path.daily).iloc[0]
                surviving = targets.loc[targets.permno.ne(1), "target_weight"]
                self.assertAlmostEqual(concentration.actual_hhi, ((surviving / surviving.sum()) ** 2).sum())
                self.assertAlmostEqual(concentration.cash_share_of_nav, expected_cash)
                self.assertEqual(concentration.actual_count, 49)

    def test_cash_fees_turnover_and_drift_recomputed_for_each_weight_book(self):
        periods = PERIODS.iloc[:2]
        market = SyntheticEngine(changes={(1, DATES[2]): Quote(0.25)})
        for fee in (0, 5, 10, 25):
            openings, total_turns, total_fees = [], [], []
            for scheme, first_weight in (("equal", 1 / 50), ("rank", 50 / 1275)):
                with self.subTest(weighting=scheme, fee_bps=fee):
                    result = run_backtest(weights(scores_for(periods), scheme), periods, market, cost_bps=fee)
                    first = result.holdings.loc[result.holdings.date.eq(DATES[1]) & result.holdings.permno.eq(1)].iloc[0]
                    second = result.holdings.loc[result.holdings.date.eq(DATES[4]) & result.holdings.permno.eq(1)].iloc[0]
                    self.assertAlmostEqual(first.post_trade_weight, first_weight)
                    self.assertAlmostEqual(second.pre_trade_value, first.holding_value * 1.25)
                    rebalance = result.ledger.loc[result.ledger.date.eq(DATES[4]) & result.ledger.kind.isin(["buy", "sell"])]
                    self.assertAlmostEqual(rebalance.cost.sum(), rebalance.amount.sum() * fee / 10_000)
                    self.assertAlmostEqual(result.monthly.turnover_half.iloc[1],
                                           rebalance.amount.sum() / (2 * result.monthly.entry_nav.iloc[1]))
                    openings.append(first.holding_value)
                    total_turns.append(result.monthly.turnover_half.sum())
                    total_fees.append(result.monthly.cost.sum())
            self.assertGreater(openings[1], openings[0])
            self.assertGreater(total_turns[1], total_turns[0])
            if fee:
                self.assertGreater(total_fees[1], total_fees[0])

    def test_delisting_cash_flow_and_nav_use_each_books_actual_value(self):
        periods = PERIODS.iloc[:1]
        market = SyntheticEngine(changes={(1, DATES[2]): Quote(-0.50, terminal=True, cash=True)})
        for scheme, first_weight in (("equal", 1 / 50), ("rank", 50 / 1275)):
            with self.subTest(weighting=scheme):
                result = run_backtest(weights(scores_for(periods), scheme), periods, market, cost_bps=5)
                event = result.ledger.loc[result.ledger.kind.eq("delisting")]
                self.assertEqual(len(event), 1)
                self.assertAlmostEqual(event.value_before.iloc[0], first_weight / 1.0005)
                self.assertAlmostEqual(event.cash_flow.iloc[0], 0.5 * event.value_before.iloc[0])
                self.assertEqual(event.cost.iloc[0], 0)
                self.assertAlmostEqual(result.daily.nav.iloc[-1], (1 - 0.5 * first_weight) / 1.0005)

    def test_descriptive_pairs_use_verified_common_calendar_and_no_pooled_policy(self):
        periods = PERIODS
        targets = scores_for(periods)
        market = SyntheticEngine(changes={(1, DATES[2]): Quote(0.03)}, sp500={2: 0.01, 5: -0.02, 8: 0.05})
        equal = run_backtest(weights(targets, "equal"), periods, market, cost_bps=0)
        ranked = run_backtest(weights(targets, "rank"), periods, market, cost_bps=0)
        blocked = equal.monthly.copy()
        blocked.loc[blocked.index[1], "nav_valid"] = False
        paths = {
            ("strict_v1", "base", "M1", "fixed", "equal", 0): equal,
            ("strict_v1", "base", "M1", "fixed", "rank", 0): ranked,
            ("strict_v1", "base", "EW", "fixed", "equal", 0): replace(equal, monthly=blocked),
            ("research_v2", "base", "M1", "fixed", "rank", 0): ranked,
        }
        summary, monthly = rank_weight_evaluation(paths)
        paired = summary.loc[summary.comparison.eq("rank_minus_equal")].iloc[0]
        self.assertEqual(int(summary.comparison.eq("rank_minus_equal").sum()), 1)
        self.assertEqual(paired.common_months, 3)
        self.assertAlmostEqual(paired.mean_monthly_net_difference, (ranked.monthly.net_return - equal.monthly.net_return).mean())
        ew = summary.loc[summary.baseline_model_id.eq("EW") & summary.weighting_scheme.eq("rank")].iloc[0]
        self.assertEqual(ew.common_months, 2)
        self.assertEqual(ew.continuous_months, 1)
        row = monthly.loc[monthly.policy.eq("strict_v1") & monthly.baseline_model_id.eq("EW")
                          & monthly.weighting_scheme.eq("rank") & monthly.signal_date.eq(periods.signal_date.iloc[1])].iloc[0]
        self.assertTrue(pd.isna(row.monthly_net_return_difference))

    def test_unverified_holdings_do_not_create_actual_concentration(self):
        targets = weights(scores_for(PERIODS.iloc[:1]), "rank")
        path = run_backtest(targets, PERIODS.iloc[:1], SyntheticEngine(), cost_bps=0)
        bad = path.holdings.assign(weight_verified=False)
        concentration = rank_weight_concentration(targets, bad, path.daily).iloc[0]
        self.assertFalse(concentration.actual_weight_verified)
        self.assertTrue(pd.isna(concentration.actual_hhi))
        self.assertAlmostEqual(concentration.target_hhi, 101 / 3825)
