from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from portfolio_fe.backtest import run_backtest
from portfolio_fe.returns import MarketEngine, attach_labels, build_schedule, rank_labels
from portfolio_fe.settlement import SettlementInstruction


EVENT_FIELDS = [
    "permno", "delistingdt", "deldlydt", "delret", "delpaymenttype", "delpermno",
    "daily_event_ret", "reconciliation_status", "settlement_type", "cash_fraction",
]


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2024-01-01", "2024-05-10")
        self.benchmark = pd.DataFrame({
            "date": self.calendar, "rf_ret": 0.001, "sp500_total_ret": 0.0,
        })
        self.schedule = build_schedule(self.benchmark, "2024-01", "2024-03")
        self.signal, self.entry, self.exit = self.schedule.iloc[0]
        self.prices = (
            pd.MultiIndex.from_product([[1, 2, 3, 4], self.calendar], names=["permno", "date"])
            .to_frame(index=False)
            .assign(ret_total=0.0, price_flag="TR", trading_status="A", close_usd=100.0, delist_flag="N")
        )
        self.events = []
        self.panel = pd.DataFrame({
            "permno": [1, 2, 3, 4], "signal_date": self.signal, "eligible": True,
        })

    def market(self, **options):
        return MarketEngine(SimpleNamespace(
            benchmark=self.benchmark,
            daily=self.prices,
            events=pd.DataFrame(self.events, columns=EVENT_FIELDS),
        ), **options)

    def quote(self, permno, date, **updates):
        row = self.prices["permno"].eq(permno) & self.prices["date"].eq(date)
        self.prices.loc[row, list(updates)] = list(updates.values())

    def event(self, permno, effective, booked, daily, **updates):
        if pd.notna(booked):
            self.quote(permno, booked, ret_total=daily, price_flag="DP", trading_status="D", delist_flag="Y")
        changes = {
            "permno": permno, "delistingdt": effective, "deldlydt": booked,
            "delret": daily, "delpaymenttype": "CASH", "daily_event_ret": daily,
            "reconciliation_status": "matched_daily",
        }
        changes.update(updates)
        self.events.append(changes)

    def test_trade_dates_and_price_source(self):
        self.assertEqual(self.signal, pd.Timestamp("2024-01-31"))
        self.assertEqual(self.entry, pd.Timestamp("2024-02-01"))
        self.assertEqual(self.exit, pd.Timestamp("2024-03-01"))
        self.assertEqual(self.exit, self.schedule.iloc[1]["entry_date"])
        with self.assertRaisesRegex(ValueError, "full holding period"):
            build_schedule(self.benchmark, "2024-04", "2024-04")

        self.quote(1, self.entry, ret_total=0.45)
        self.quote(1, self.exit, ret_total=0.10)
        self.quote(2, self.entry, price_flag="BA")
        self.quote(3, self.exit, ret_total=0.10, trading_status="H")
        result = attach_labels(self.panel, self.schedule, self.market()).set_index("permno")
        self.assertEqual(len(result), len(self.panel))
        self.assertTrue(result.loc[2, "eligible"])
        self.assertEqual(result.loc[2, "label_status"], "entry_unexecutable")
        self.assertFalse(result.loc[2, "entry_executable"])
        self.assertFalse(result.loc[3, "exit_executable"])
        self.assertAlmostEqual(result.loc[1, "forward_return"], 0.10)
        self.assertAlmostEqual(result.loc[1, "target_rank"], 0.75)
        self.assertAlmostEqual(result.loc[3, "target_rank"], 0.75)
        self.assertTrue(np.isnan(result.loc[2, "target_rank"]))

    def test_frozen_final_signal_matches_market_close_endpoints(self):
        benchmark = pd.DataFrame({"date": pd.to_datetime([
            "2025-10-30", "2025-10-31", "2025-11-03", "2025-11-04",
            "2025-11-26", "2025-11-28", "2025-12-01", "2025-12-31",
        ])})
        schedule = build_schedule(benchmark, "2025-10", "2025-10")
        self.assertEqual(schedule.iloc[0].tolist(), pd.to_datetime([
            "2025-10-31", "2025-11-03", "2025-12-01",
        ]).tolist())

    def test_reviewed_cash_receivable_is_unspendable_and_earns_no_interest_before_payment(self):
        booked = pd.Timestamp("2024-02-29")
        paid = pd.Timestamp("2024-03-05")
        self.event(1, booked, booked, 0.20)
        terms = {(1, booked): SettlementInstruction(1.0, None, paid, None, "issuer-filing")}
        engine = self.market(settlement_instructions=terms, require_verified_settlements=True)
        self.assertAlmostEqual(engine.label(1, self.entry, self.exit)[0], 0.20)
        self.assertAlmostEqual(engine.label(1, self.entry, self.exit)[1], 0.20)
        signals = self.schedule.signal_date.iloc[:2]
        targets = pd.DataFrame({"signal_date": signals, "permno": [1, 2], "target_weight": 1.0})
        result = run_backtest(targets, self.schedule.iloc[:2], engine, cost_bps=0)
        daily = result.daily.set_index("date")
        self.assertAlmostEqual(daily.loc[booked, "cash_receivable"], 1.20)
        self.assertAlmostEqual(daily.loc[self.exit, "cash"], 0.0)
        self.assertAlmostEqual(daily.loc[paid, "cash_receivable"], 0.0)
        self.assertAlmostEqual(daily.loc[paid, "cash"], 1.20)
        self.assertAlmostEqual(daily.loc[paid + pd.offsets.BDay(1), "cash"], 1.20 * 1.001)
        actions = result.ledger
        self.assertEqual(int(actions.kind.eq("unfilled_buy").sum()), 1)
        self.assertEqual(int(actions.kind.eq("delisting").sum()), 1)
        self.assertEqual(int(actions.kind.eq("settlement_cash").sum()), 1)
        self.assertAlmostEqual(actions.cash_flow.sum(), 1.20)
        self.assertTrue(daily.nav_valid.all())

    def test_unverified_payment_terms_preserve_forward_label_but_mask_holding_return(self):
        date = pd.Timestamp("2024-02-15")
        self.event(1, date, date, 0.10)
        engine = self.market(require_verified_settlements=True)
        forward, holding, known, _ = engine.label(1, self.entry, self.exit)
        self.assertAlmostEqual(forward, 0.10)
        self.assertEqual(known, self.exit)
        self.assertTrue(np.isnan(holding))

    def test_late_accrual_delays_every_rank_and_preserves_holding_cash_timing(self):
        booked = pd.Timestamp("2024-03-05")
        effective = pd.Timestamp("2024-02-29")
        self.quote(1, effective, ret_total=0.20)
        self.quote(1, self.exit, ret_total=np.nan, price_flag="NT", trading_status="X")
        self.event(1, effective, booked, -0.50)
        engine = self.market()
        self.assertEqual(engine.realized(1, self.exit).reason, "delisting_pending")
        self.assertAlmostEqual(engine.realized(1, booked).return_, -0.50)
        result = attach_labels(self.panel, self.schedule, engine).set_index("permno")
        self.assertAlmostEqual(result.loc[1, "forward_return"], -0.40)
        self.assertAlmostEqual(result.loc[1, "holding_return"], 0.20)
        self.assertEqual(result.loc[1, "label_known_date"], booked)
        self.assertEqual(result.loc[2, "label_known_date"], self.exit)
        self.assertTrue(result["rank_known_date"].eq(booked).all())

        result["valuation_eligible"] = result.index.isin([2, 3])
        paired = rank_labels(result, "valuation_eligible")
        self.assertTrue(paired.loc[[2, 3], "rank_known_date"].eq(self.exit).all())
        self.assertTrue(np.isnan(paired.loc[1, "target_rank"]))

    def test_late_payout_replay_carries_old_claim_and_unfilled_entry_cash(self):
        booked = pd.Timestamp("2024-03-05")
        effective = pd.Timestamp("2024-02-29")
        self.quote(1, effective, ret_total=0.20)
        self.quote(1, self.exit, ret_total=np.nan, price_flag="NT", trading_status="X")
        self.event(1, effective, booked, -0.50)
        self.quote(2, self.entry, price_flag="BA")
        engine = self.market()
        labels = attach_labels(self.panel, self.schedule, engine).set_index("permno")
        self.assertTrue(labels.loc[2, "eligible"])
        self.assertFalse(labels.loc[2, "entry_executable"])
        self.assertEqual(labels.loc[3, "rank_known_date"], booked)
        self.assertTrue(np.isnan(labels.loc[2, "target_rank"]))

        weights = pd.DataFrame({
            "signal_date": [self.signal, self.signal], "permno": [1, 2], "target_weight": 0.50,
        })
        result = run_backtest(weights, self.schedule.iloc[:2], engine, cost_bps=0)
        entry, first_exit, settlement = result.daily.set_index("date").loc[
            [self.entry, self.exit, booked]
        ].itertuples()
        self.assertAlmostEqual(entry.cash, 0.50)
        self.assertAlmostEqual(first_exit.stock_value, 0.60)
        self.assertAlmostEqual(settlement.stock_value, 0)
        rf_steps = self.calendar.get_loc(booked) - self.calendar.get_loc(self.entry)
        self.assertAlmostEqual(settlement.cash, 0.50 * 1.001 ** rf_steps + 0.30)
        self.assertEqual((result.ledger["kind"] == "unfilled_buy").sum(), 1)
        self.assertEqual((result.ledger["kind"] == "unfilled_sell").sum(), 1)
        payment = result.ledger.loc[result.ledger["kind"].eq("delisting")].iloc[0]
        self.assertEqual(payment.date, booked)
        self.assertAlmostEqual(payment.cash_flow, 0.30)

    def test_executable_exit_excludes_future_settlement_even_on_last_trade_day(self):
        self.quote(1, self.exit, ret_total=0.15)
        self.event(1, self.exit, pd.Timestamp("2024-03-04"), -0.50)
        forward, holding, known, _ = self.market().label(1, self.entry, self.exit)
        self.assertAlmostEqual(forward, 0.15)
        self.assertAlmostEqual(holding, 0.15)
        self.assertEqual(known, self.exit)

    def test_cash_settlement_once_and_interest_starts_the_subsequent_day(self):
        booked = pd.Timestamp("2024-02-26")
        effective = pd.Timestamp("2024-02-23")
        self.quote(1, effective, ret_total=0.10)
        self.event(1, effective, booked, -0.20)
        self.prices = self.prices.loc[
            ~(self.prices["permno"].eq(1) & self.prices["date"].gt(booked))
        ]
        engine = self.market()
        payout = engine.realized(1, booked)
        self.assertTrue(payout.terminal and payout.cash)
        self.assertFalse(payout.estimated)
        self.assertAlmostEqual(payout.return_, -0.20)
        security, holding, known, _ = engine.label(1, self.entry, self.exit)
        self.assertAlmostEqual(security, 1.10 * 0.80 - 1)
        self.assertAlmostEqual(holding, 1.10 * 0.80 * (1.001 ** 4) - 1)
        self.assertEqual(known, self.exit)

    def test_verified_supplement_compounds_once_with_same_day_ordinary_move(self):
        effective = pd.Timestamp("2024-02-23")
        booked = pd.Timestamp("2024-02-26")
        self.events.append({
            "permno": 1, "delistingdt": effective, "deldlydt": booked,
            "delret": -0.20, "delpaymenttype": "CASH", "reconciliation_status": "verified_supplement",
        })
        self.quote(1, booked, ret_total=0.10)
        outcome = self.market().realized(1, booked)
        self.assertAlmostEqual(outcome.return_, 1.10 * 0.80 - 1)
        self.assertEqual(outcome.reason, "verified_supplement")

    def test_estimate_requires_review_and_is_excluded_from_labels(self):
        effective = pd.Timestamp("2024-02-23")
        booked = pd.Timestamp("2024-02-26")
        self.event(1, effective, booked, np.nan, reconciliation_status="estimate_eligible")
        self.event(2, effective, booked, np.nan, reconciliation_status="missing")
        self.event(3, effective, pd.NaT, np.nan, reconciliation_status="estimate_eligible")
        self.event(4, effective, booked, -0.50, delret=-0.10)
        engine = self.market()
        self.assertEqual(engine.realized(1, booked).return_, -0.30)
        self.assertEqual(engine.realized(1, booked, -1).return_, -1)
        self.assertTrue(engine.realized(1, booked).estimated)
        self.assertIsNone(engine.realized(1, booked, None).return_)
        self.assertIsNone(engine.realized(2, booked).return_)
        self.assertIsNone(engine.realized(3, booked).return_)
        self.assertEqual(engine.realized(4, booked).reason, "conflicting_delisting_returns")
        result = attach_labels(self.panel, self.schedule, engine)
        self.assertTrue(result["forward_return"].isna().all())
        self.assertTrue(result["target_rank"].isna().all())

    def test_stock_and_mixed_settlement_carry_successor(self):
        effective = pd.Timestamp("2024-02-28")
        booked = pd.Timestamp("2024-02-29")
        self.event(1, effective, booked, -0.20, delpaymenttype="STK", delpermno=3)
        self.event(2, effective, booked, -0.20, delpaymenttype="CST", delpermno=3)
        self.event(
            4, effective, booked, -0.20, delpaymenttype="CST", delpermno=3,
            settlement_type="mixed", cash_fraction=0.25,
        )
        self.quote(3, booked, ret_total=0.80)
        self.quote(3, self.exit, ret_total=0.25)
        engine = self.market()
        self.assertEqual(engine.realized(1, booked).successor, 3)
        self.assertEqual(engine.realized(2, booked).reason, "verified_daily_delisting:unresolved_settlement")
        self.assertEqual(engine.realized(4, booked).cash_fraction, 0.25)
        self.assertAlmostEqual(engine.label(1, self.entry, self.exit)[0], -0.20)
        self.assertAlmostEqual(engine.label(1, self.entry, self.exit)[1], 0.80 * 1.25 - 1)
        self.assertTrue(np.isnan(engine.label(2, self.entry, self.exit)[1]))
        self.assertAlmostEqual(engine.label(4, self.entry, self.exit)[1], 0.80 * (0.75 * 1.25 + 0.25 * 1.001) - 1)

    def test_only_verified_zero_consideration_is_treated_as_total_loss(self):
        effective = pd.Timestamp("2024-02-28")
        booked = pd.Timestamp("2024-02-29")
        self.event(1, effective, booked, np.nan, reconciliation_status="verified_no_consideration")
        self.event(2, effective, booked, -0.60, delpaymenttype="PRCF")
        engine = self.market()
        self.assertEqual(engine.label(1, self.entry, self.exit)[:2], (-1.0, -1.0))
        self.assertFalse(engine.realized(1, booked).estimated)
        self.assertEqual(engine.realized(2, booked).return_, -0.60)
        self.assertFalse(engine.realized(2, booked).cash)
        self.assertTrue(np.isnan(engine.label(2, self.entry, self.exit)[1]))

    def test_weekend_legal_delisting_does_not_enter_prior_friday_label(self):
        effective = pd.Timestamp("2024-03-02")
        booked = pd.Timestamp("2024-03-04")
        self.quote(1, self.exit, ret_total=-0.04, price_flag="BA")
        self.event(1, effective, booked, -0.90)
        security, _, known, _ = self.market().label(1, self.entry, self.exit)
        self.assertAlmostEqual(security, -0.04)
        self.assertEqual(known, self.exit)


if __name__ == "__main__":
    unittest.main()
