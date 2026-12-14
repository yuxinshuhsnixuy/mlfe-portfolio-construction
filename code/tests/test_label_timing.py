"""Preserve the reviewed event return and its March 2023 rank values."""

import unittest

import pandas as pd

from portfolio_fe.label_timing import apply_label_timing_correction


class LabelTimingTest(unittest.TestCase):
    def setUp(self):
        self.booked = pd.Timestamp("2023-05-01")
        self.available = pd.Timestamp("2023-05-03")
        self.signal = pd.Timestamp("2023-03-31")
        self.panel = pd.DataFrame({
            "permno": [12448, *range(20001, 20502), 12448],
            "signal_date": [self.signal] * 502 + [pd.Timestamp("2023-02-28")],
            "exit_date": [self.booked] * 502 + [pd.Timestamp("2023-04-03")],
            "eligible": [True] * 503,
            "label_known_date": [self.booked] * 501 + [pd.NaT, pd.Timestamp("2023-04-03")],
            "rank_known_date": [self.booked] * 501 + [pd.NaT, pd.Timestamp("2023-04-03")],
            "forward_return": [n / 2000 - 0.25 for n in range(501)] + [float("nan"), -0.006],
            "target_rank": [n / 500 for n in range(501)] + [float("nan"), 0.27],
        })
        self.events = pd.DataFrame({
            "permno": [12448],
            "delistingdt": [pd.Timestamp("2023-04-28")],
            "deldlydt": [self.booked],
            "delpaymenttype": ["PRCF"],
            "delret": [-0.904843],
            "delnextdt": [self.available],
        })

    def test_only_reviewed_label_and_rank_dates_change(self):
        expected = self.panel.copy()
        expected.loc[0, "label_known_date"] = self.available
        expected.loc[:500, "rank_known_date"] = self.available

        audit = apply_label_timing_correction(self.panel, self.events)

        pd.testing.assert_frame_equal(self.panel, expected)
        self.assertEqual(audit["label_rows_updated"], 1)
        self.assertEqual(audit["rank_rows_updated"], 501)

    def test_mismatched_event_or_rank_cohort_fails_before_mutating(self):
        for panel, events in (
            (self.panel.copy(), self.events.assign(delnextdt=self.booked)),
            (self.panel.drop(index=1), self.events),
        ):
            before = panel.copy()
            with self.assertRaisesRegex(ValueError, "reviewed PERMNO 12448"):
                apply_label_timing_correction(panel, events)
            pd.testing.assert_frame_equal(panel, before)

    def test_source_maturity_can_already_match_reviewed_exception(self):
        self.panel.loc[0, "label_known_date"] = self.available
        self.panel.loc[:500, "rank_known_date"] = self.available
        before = self.panel.copy()
        audit = apply_label_timing_correction(self.panel, self.events)
        pd.testing.assert_frame_equal(self.panel, before)
        self.assertEqual(audit["label_rows_updated"], 0)
        self.assertEqual(audit["rank_rows_updated"], 0)

    def test_panels_without_reviewed_signal_are_unchanged(self):
        panel = self.panel.tail(1).copy()
        before = panel.copy()
        self.assertIsNone(apply_label_timing_correction(panel, self.events.iloc[:0]))
        pd.testing.assert_frame_equal(panel, before)
