"""Synthetic Phase 14B settlement cases. No formal period data are needed."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

from portfolio_fe.backtest import run_backtest
from portfolio_fe.settlement_evidence import EvidenceAdjudication
from portfolio_fe.settlement_v2 import VERSION, formal_engine, read_evidence


DAYS = pd.bdate_range("2019-08-29", periods=9)
SCHEDULE = pd.DataFrame({"signal_date": DAYS[[0, 5]], "entry_date": DAYS[[1, 6]],
                         "exit_date": DAYS[[6, 8]]})
POLICY = {"policy_version": VERSION, "research_scenarios": ["base", "banks_minus_30",
          "generic_minus_10", "generic_minus_100"], "event_controls": []}


def sample(*, terminal=-0.2, booked=2, effective=2, future_successor_missing=False,
           anchor_missing=False, status="verified_daily", event_permno=1,
           dedicated=True, mark_old=0, rf=0):
    rows = []
    for number, date in enumerate(DAYS):
        for permno in (event_permno, 2, 3, 4):
            if permno == event_permno and number > booked:
                continue
            if permno == 2 and ((anchor_missing and number == booked)
                                or (future_successor_missing and number == booked + 1)):
                continue
            terminal_row = permno == event_permno and number == booked
            observed = terminal if dedicated else mark_old
            if not terminal_row:
                observed = 0.5 if permno == 2 and number in (booked, booked + 1) else 0
            rows.append((permno, date, observed,
                         "Y" if terminal_row and dedicated else "N",
                         "DP" if terminal_row and dedicated else "TR", "A", 10.0))
    daily = pd.DataFrame(rows, columns=["permno", "date", "ret_total", "delist_flag", "price_flag",
                                        "trading_status", "close_usd"])
    events = pd.DataFrame([dict(permno=event_permno, delistingdt=DAYS[effective], deldlydt=DAYS[booked],
                                delret=terminal, reconciliation_status=status, daily_event_ret=terminal,
                                delpaymenttype="CST", delpermno=2)])
    bench = pd.DataFrame({"date": DAYS, "rf_ret": rf, "sp500_total_ret": 0.0})
    return SimpleNamespace(daily=daily, events=events, benchmark=bench)


def leg(name, kind, fraction, *, successor=None, known=2, due=None, trade=None,
        status="verified", embedded=True, nontransferable=False, permno=1,
        effective=2, booked=2, parent="", complete=True):
    return dict(permno=permno, booked_date=DAYS[booked], leg_id=name, kind=kind, fraction=fraction,
                effective_date=DAYS[effective], value_known_date=DAYS[known],
                available_date=None if due is None else DAYS[due],
                first_trade_date=None if trade is None else DAYS[trade], successor_permno=successor,
                evidence_status=status, source="Synthetic sourced record", allocation_complete=complete,
                embedded_in_terminal=embedded, nontransferable=nontransferable, parent_leg_id=parent)


def replay(*, market=None, legs=None, policy=POLICY, mode="research_v2", scenario="base",
           fee=0, first_weight=1.0, permno=1, legacy=None):
    engine = formal_engine(market or sample(), policy, mode=mode, scenario=scenario,
                           overlay=None if legs is None else pd.DataFrame(legs), legacy_terms=legacy)
    target = pd.DataFrame([(DAYS[0], permno, first_weight), (DAYS[5], 3, 1.0)],
                          columns=["signal_date", "permno", "target_weight"])
    return run_backtest(target, SCHEDULE, engine, cost_bps=fee)


def audit_leg(name, kind, *, amount=None, ratio=None, allowed=True, effective=2):
    return dict(event_id=f"1_{DAYS[2].date()}", permno=1, booking_date=DAYS[2],
                legal_effective_date=DAYS[effective], consideration_leg_id=name,
                consideration_type=kind, cash_per_share=amount, exchange_ratio=ratio,
                successor_permno=None, currency="USD", value_known_date=DAYS[2],
                unit="usd_per_predecessor_share",
                actual_available_date=None, first_executable_date=None,
                evidence_source="Synthetic terms", evidence_reference="Source-1",
                strict_eligible=False, research_proxy_eligible=allowed)


class PolicyV2Tests(TestCase):
    def test_delayed_mixed_cash_ads_right_and_anchor(self):
        legs = [leg("credit", "cash", 0.25, due=4),
                leg("ads", "ads", 0.50, successor=2, due=3, trade=5),
                leg("common", "stock", 0.25, successor=4, due=3, trade=3),
                leg("cvr", "cvr", 0, embedded=False, nontransferable=True),
                leg("payment", "rights_payment", 0.05, known=7, due=8, parent="cvr", embedded=False)]
        result = replay(market=sample(rf=0.01), legs=legs)
        daily = result.daily.set_index("date")
        self.assertAlmostEqual(daily.loc[DAYS[2], "cash_receivable"], 0.2)
        self.assertAlmostEqual(daily.loc[DAYS[2], "locked_claim_value"], 0.6)
        self.assertAlmostEqual(daily.loc[DAYS[2], "nav"], 0.8)
        self.assertAlmostEqual(daily.loc[DAYS[3], "nav"], 1.0)
        self.assertAlmostEqual(daily.loc[DAYS[4], "cash"], 0.2)
        self.assertAlmostEqual(daily.loc[DAYS[5], "cash"], 0.202)
        self.assertAlmostEqual(daily.loc[DAYS[5], "locked_claim_value"], 0)
        self.assertEqual(result.settlement.loc[result.settlement.action.eq("actual_rights_payment"), "date"].tolist(), [DAYS[8]])
        self.assertAlmostEqual(daily.loc[DAYS[8], "cash"], 0.05)
        terminal = result.ledger.loc[result.ledger.kind.eq("estimated_delisting")]
        self.assertEqual(len(terminal), 1)
        self.assertAlmostEqual(terminal.return_.item(), -0.2)
        self.assertAlmostEqual(terminal.value_after.item(), 0.8)
        strict = replay(legs=legs, mode="strict_v1")
        self.assertEqual(strict.daily.loc[~strict.daily.nav_valid, "date"].iloc[0], DAYS[2])

    def test_strict_reconciles_verified_delayed_stock_and_cash(self):
        legs = [leg("cash", "cash", 0.4, due=4), leg("s", "stock", 0.6, successor=2, due=5, trade=6)]
        primary = replay(legs=legs, mode="strict_v1", fee=5)
        reduced = replay(legs=legs, mode="strict_v1", fee=5, first_weight=0.27)
        rows = primary.settlement
        self.assertTrue(primary.monthly.nav_valid.all())
        self.assertTrue(reduced.monthly.nav_valid.all())
        self.assertAlmostEqual(rows.loc[rows.action.eq("stock_released"), "value_before"].item(), 0.72 / 1.0005)
        self.assertAlmostEqual(reduced.settlement.loc[reduced.settlement.action.eq("stock_released"),
                                                     "value_before"].item(), 0.72 * 0.27 / 1.000135)
        cash_rows = primary.ledger.query("kind == 'settlement_cash'")
        self.assertTrue(cash_rows.cost.eq(0).all())
        self.assertTrue(primary.ledger.query("kind == 'sell' and permno == 2").date.eq(DAYS[6]).all())
        self.assertFalse(np.isclose(primary.monthly.cost.sum(), reduced.monthly.cost.sum()))

    def test_cash_proxy_chosen_at_event_only_and_no_trade_fee(self):
        legs = [leg("stock", "stock", 1, successor=2, status="research_terms")]
        missing_at_anchor = replay(legs=legs, market=sample(anchor_missing=True), fee=5)
        self.assertTrue(missing_at_anchor.monthly.nav_valid.all())
        self.assertEqual(missing_at_anchor.settlement.assumption.unique().tolist(), ["known_stock_leg_cash_proxy"])
        self.assertEqual(missing_at_anchor.ledger.query("kind == 'settlement_cash'").cost.item(), 0)
        self.assertTrue(missing_at_anchor.ledger.query("permno == 2").empty)
        missing_after = replay(legs=legs, market=sample(future_successor_missing=True))
        self.assertEqual(missing_after.daily.loc[~missing_after.daily.nav_valid, "date"].iloc[0], DAYS[3])
        self.assertFalse(missing_after.settlement.assumption.eq("known_stock_leg_cash_proxy").any())

    def test_minus_one_requires_positive_proof_and_zero_nav_denominator(self):
        market = sample(terminal=-1)
        for mode in ("strict_v1", "research_v2"):
            with self.subTest(mode=mode):
                unknown = replay(market=market, mode=mode)
                self.assertFalse(unknown.monthly.nav_valid.any())
                self.assertTrue(unknown.settlement.empty)
                evidence = [leg("written_off", "extinguished", 0, embedded=False)]
                complete = replay(market=market, mode=mode, legs=evidence)
                self.assertEqual(complete.monthly.net_return.iloc[0], -1)
                self.assertFalse(complete.monthly.nav_valid.iloc[1])
                self.assertTrue(pd.isna(complete.monthly.net_return.iloc[1]))
                self.assertTrue(complete.daily.loc[complete.daily.date.ge(DAYS[2]), "nav"].eq(0).all())

    def test_embedded_but_unallocated_right_stops_both_paths(self):
        legs = [leg("cash", "cash", 0.9, due=3), leg("right", "dap", 0, embedded=True, nontransferable=True)]
        for mode in ("strict_v1", "research_v2"):
            invalid = replay(legs=legs, mode=mode)
            self.assertFalse(invalid.monthly.nav_valid.any())
            self.assertFalse(invalid.ledger.kind.eq("settlement_cash").any())
            self.assertFalse(invalid.ledger.query("date >= @DAYS[2]").kind.eq("buy").any())

    def test_bank_write_down_and_delayed_dp_do_not_release_cash(self):
        bank = 11786
        policy = {**POLICY, "event_controls": [{"permno": bank, "booked_date": DAYS[3],
            "effective_date": DAYS[2], "value_known_date": DAYS[3], "action": "bank_write_down", "source": "Bank synthetic"}]}
        market = sample(terminal=np.nan, status="unverified", event_permno=bank, effective=2, booked=3)
        base = replay(market=market, policy=policy, permno=bank)
        stress = replay(market=market, policy=policy, permno=bank, scenario="banks_minus_30")
        self.assertEqual(base.monthly.net_return.iloc[0], -1)
        self.assertAlmostEqual(stress.monthly.net_return.iloc[0], -0.3)
        self.assertFalse(stress.ledger.kind.eq("settlement_cash").any())
        self.assertTrue(stress.settlement.action.eq("book").any())
        policy["event_controls"][0].update(action="delayed_dp", value_known_date=DAYS[5])
        dp = replay(market=sample(event_permno=bank, effective=2, booked=3), policy=policy, permno=bank)
        marks = dp.daily.set_index("date")
        self.assertEqual(marks.loc[DAYS[3], "nav"], 1)
        self.assertEqual(marks.loc[DAYS[4], "nav"], 1)
        self.assertAlmostEqual(marks.loc[DAYS[5], "nav"], 0.8)
        self.assertEqual(marks.loc[DAYS[5], "locked_claim_value"], marks.loc[DAYS[5], "nav"])
        self.assertFalse(marks.loc[DAYS[6], "nav_valid"])
        self.assertFalse(dp.ledger.kind.eq("settlement_cash").any())

    def test_no_old_custody_promotion_and_no_duplicate_delisting_return(self):
        legacy = pd.DataFrame([dict(permno=1, deldlydt=DAYS[2], settlement_type="cash",
                                    cash_fraction=1, successor_permno=None,
                                    cash_available_date=DAYS[1], source="Synthetic vendor record")])
        strict = replay(legacy=legacy, mode="strict_v1")
        self.assertFalse(strict.monthly.nav_valid.any())
        research = replay(legacy=legacy)
        self.assertAlmostEqual(research.monthly.net_return.iloc[0], -0.2)
        self.assertEqual(research.settlement.query("action == 'cash_proxy_released'").date.item(), DAYS[2])
        supplemental = sample(dedicated=False, status="verified_supplement", mark_old=0.1)
        combined = replay(legacy=legacy, market=supplemental)
        self.assertAlmostEqual(combined.monthly.net_return.iloc[0], 1.1 * 0.8 - 1)

    def test_declared_event_scope_and_new_stamp_validation(self):
        with self.assertRaisesRegex(ValueError, "Invalid, duplicate"):
            read_evidence(pd.DataFrame([leg("cash", "cash", 1, due=1)]))
        with self.assertRaisesRegex(ValueError, "Invalid, duplicate"):
            read_evidence(pd.DataFrame([leg("cash", "cash", 1), leg("cash", "cash", 1)]))
        control = {**POLICY, "approved_generic_estimates": [{"permno": 1, "booked_date": DAYS[2],
                    "booking_date_verified": True, "consideration_unrecoverable": True, "source": "Synthetic decision"}]}
        with self.assertRaisesRegex(ValueError, "ineligible"):
            replay(policy=control)
        unknown = sample(terminal=np.nan, status="estimate_eligible")
        for scenario, expected in (("base", -0.3), ("generic_minus_10", -0.1), ("generic_minus_100", -1)):
            self.assertAlmostEqual(replay(market=unknown, policy=control, scenario=scenario).monthly.net_return.iloc[0], expected)
        self.assertFalse(replay(market=unknown).monthly.nav_valid.any())

    def test_adjudication_requires_full_event_and_reconciles_opening_right(self):
        rows = [audit_leg("cash", "cash", amount=8), audit_leg("right", "non_tradeable_CVR", ratio=1)]
        result = replay(legs=rows)
        self.assertTrue(result.monthly.nav_valid.all())
        self.assertEqual(result.settlement.loc[result.settlement.leg_id.eq("right"), "value_after"].item(), 0)
        self.assertTrue(result.settlement.assumption.eq("zero_initial_nontransferable_right").any())
        strict = replay(legs=rows, mode="strict_v1")
        self.assertFalse(strict.monthly.nav_valid.any())
        rows[0]["cash_per_share"] = 7.5
        self.assertFalse(replay(legs=rows).monthly.nav_valid.any())
        rows[0]["cash_per_share"] = 8
        rows[1]["research_proxy_eligible"] = False
        legacy = pd.DataFrame([dict(permno=1, deldlydt=DAYS[2], settlement_type="cash", cash_fraction=1,
                                    successor_permno=None, source="Legacy headline terms")])
        self.assertFalse(replay(legs=rows, legacy=legacy).monthly.nav_valid.any())

    def test_later_marks_do_not_replace_a_contemporaneous_bank_estimate(self):
        bank = 1
        policy = {**POLICY, "event_controls": [{"permno": bank, "booked_date": DAYS[2],
            "effective_date": DAYS[2], "value_known_date": DAYS[2], "action": "bank_write_down", "source": "Bank synthetic"}]}
        market = sample(terminal=np.nan, status="unverified")
        later = leg("cash", "cash", 1, known=7, due=8)
        later["verified_terminal_return"] = -0.25
        frozen = replay(market=market, policy=policy, legs=[later])
        self.assertEqual(frozen.monthly.net_return.iloc[0], -1)
        self.assertFalse(frozen.ledger.kind.eq("settlement_cash").any())
        dated = {**later, "value_known_date": DAYS[2], "available_date": DAYS[3]}
        timely = replay(market=market, policy=policy, legs=[dated])
        self.assertAlmostEqual(timely.monthly.net_return.iloc[0], -0.25)
        self.assertFalse(timely.settlement.assumption.eq("unextinguished_bank_equity_write_down").any())

    def test_phase14c_delivery_contains_metadata_but_no_certified_terms(self):
        from pathlib import Path

        path = Path("results/evidence_reconciliation_v04/Settlement_Evidence_Overlay.csv")
        if not path.is_file():
            self.skipTest("Separate 05 evidence delivery is unavailable")
        frame = pd.read_csv(path, keep_default_na=False)
        records = EvidenceAdjudication(frame)
        self.assertEqual(len(records.groups), 60)
        self.assertEqual(sum(map(len, records.groups.values())), 82)
        self.assertFalse(any(all(row.strict_eligible for row in group) for group in records.groups.values()))
        self.assertEqual(sum(all(row.research_proxy_eligible for row in group)
                             for group in records.groups.values()), 13)
