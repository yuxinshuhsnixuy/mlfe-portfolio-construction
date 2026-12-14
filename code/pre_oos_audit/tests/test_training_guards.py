"""Adversarial tests for calendar, approved features and value timestamps."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.features import FEATURES
from portfolio_fe.models import _validated_panel
from portfolio_fe.returns import MarketEngine, build_schedule, rank_labels
from portfolio_fe.trade_calendar import exchange_sessions
from pre_oos_audit.fixed_batch import fit_model
from pre_oos_audit.manifests import ARCHIVES, FIT_CODE_MODULES, _check_archive_sources


class TrainingGuardTests(unittest.TestCase):
    def setUp(self):
        self.panel = pd.DataFrame({
            "signal_date": pd.to_datetime(["2019-10-31"] * 2),
            "entry_date": pd.to_datetime(["2019-11-01"] * 2),
            "exit_date": pd.to_datetime(["2019-12-02"] * 2),
            "label_known_date": pd.to_datetime(["2019-12-02"] * 2),
            "rank_known_date": pd.to_datetime(["2019-12-02"] * 2),
            "eligible": [True, True], "permno": [101, 102],
            "target_rank": [0.0, 1.0], "forward_return": [-0.01, 0.015],
            **{feature: [-1.0, 1.0] for feature in FEATURES},
        })

    def test_rejects_reversed_dates_before_estimator_construction(self):
        bad = self.panel.assign(exit_date=pd.Timestamp("2019-09-02"))
        with patch("pre_oos_audit.fixed_batch.make_estimator") as estimator:
            with self.assertRaisesRegex(ValueError, "Holding dates must satisfy"):
                fit_model(bad, "M1", {"lambda": 0.01}, StudyConfig())
        estimator.assert_not_called()

    def test_rejects_causal_but_wrong_entry_date(self):
        schedule = self.panel[["signal_date", "entry_date", "exit_date"]].drop_duplicates()
        bad = self.panel.assign(entry_date=pd.Timestamp("2019-11-04"))
        with patch("pre_oos_audit.fixed_batch.make_estimator") as estimator:
            with self.assertRaisesRegex(ValueError, "scheduled entry_date"):
                fit_model(bad, "M1", {"lambda": 0.01}, StudyConfig(), schedule=schedule)
        estimator.assert_not_called()

    def test_rejects_undeclared_alias_and_forbidden_metadata(self):
        panel = self.panel.assign(convenient_cache=self.panel.target_rank)
        with self.assertRaisesRegex(ValueError, "approved model feature schema"):
            _validated_panel(panel, ("convenient_cache",))
        with self.assertRaisesRegex(ValueError, "approved model feature schema"):
            _validated_panel(panel, ("target_rank",), approved_features=("target_rank",))
        _validated_panel(panel, FEATURES)

    def test_joint_missing_session_fails_before_dates_shift(self):
        benchmark = pd.DataFrame({"date": exchange_sessions("2019-05-01", "2019-07-12")})
        schedule = build_schedule(benchmark, "2019-05", "2019-05", require_exchange_sessions=True)
        self.assertEqual(schedule.entry_date.iloc[0], pd.Timestamp("2019-06-03"))
        broken = benchmark.loc[benchmark.date.ne(pd.Timestamp("2019-06-03"))]
        with self.assertRaisesRegex(ValueError, "2019-06-03"):
            build_schedule(broken, "2019-05", "2019-05", require_exchange_sessions=True)

    def test_market_holidays_and_exceptional_closures(self):
        sessions = exchange_sessions("2018-12-01", "2025-01-31")
        expected_closures = pd.to_datetime(["2018-12-05", "2022-06-20", "2024-03-29", "2025-01-09"])
        self.assertFalse(expected_closures.isin(sessions).any())
        expected_opens = pd.to_datetime(["2021-06-18", "2021-12-31", "2024-11-29"])
        self.assertTrue(expected_opens.isin(sessions).all())


class LabelValueTimingTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2019-02-01", "2019-02-04", "2019-02-05", "2019-02-06", "2019-02-07"])
        self.entry, self.booking, self.exit, self.valuation, self.delivery = self.days
        self.benchmark = pd.DataFrame({"date": self.days, "rf_ret": 0, "sp500_total_ret": 0})
        self.prices = pd.DataFrame({
            "permno": [101, 101], "date": [self.entry, self.booking], "ret_total": [0.0, -0.2],
            "price_flag": ["TR", "DP"], "trading_status": ["A", "D"],
            "delist_flag": ["N", "Y"], "close_usd": [100.0, float("nan")],
        })
        self.events = pd.DataFrame({
            "permno": [101], "delistingdt": [self.booking], "deldlydt": [self.booking],
            "delpaymenttype": ["PRCF"], "delnextdt": [self.valuation], "delret": [-0.2],
            "daily_event_ret": [-0.2], "reconciliation_status": ["reflected_exact"],
        })

    def label(self, events):
        market = SimpleNamespace(benchmark=self.benchmark, daily=self.prices, events=events)
        return MarketEngine(market).label(101, self.entry, self.exit)

    def test_price_reference_time_moves_label_and_all_rank_dates_only(self):
        base = self.label(self.events.drop(columns="delnextdt"))
        updated = self.label(self.events)
        self.assertAlmostEqual(base[0], updated[0])
        self.assertEqual(base[2], self.exit)
        self.assertEqual(updated[2], self.valuation)
        panel = pd.DataFrame({
            "signal_date": [pd.Timestamp("2019-01-31")] * 2, "permno": [101, 102],
            "eligible": [True, True], "forward_return": [updated[0], 0.1],
            "label_known_date": [updated[2], self.exit],
        })
        ranked = rank_labels(panel)
        self.assertTrue(ranked.rank_known_date.eq(self.valuation).all())
        self.assertEqual(ranked.target_rank.tolist(), [0.0, 1.0])

    def test_delivery_date_does_not_change_cash_label_maturity(self):
        baseline = self.events.assign(delpaymenttype="CASH", delnextdt=self.delivery)
        self.assertEqual(self.label(baseline)[2], self.exit)
        with_source = baseline.assign(label_value_known_date=self.valuation)
        self.assertEqual(self.label(with_source)[2], self.valuation)


class ArchiveSourceReviewTests(unittest.TestCase):
    def test_only_exact_reviewed_source_changes_are_allowed(self):
        old, new = sha256(b"frozen").hexdigest(), sha256(b"reviewed").hexdigest()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            sources = root / "portfolio_fe"
            sources.mkdir()
            for name in FIT_CODE_MODULES:
                (sources / name).write_bytes(b"frozen")
            changed_file = sources / "models.py"
            changed_file.write_bytes(b"reviewed")
            archived_sources = dict.fromkeys(FIT_CODE_MODULES, old)
            review = {
                "schema_version": 1, "stage": 14, "reviewed_by": "06", "decision": "compatible",
                "scope": "frozen_validation_selection_reuse", "archives": {
                    key: {"prepared_manifest_sha256": archive.prepared_sha256,
                          "selection_manifest_sha256": archive.selection_sha256,
                          "model_ids": list(archive.ids),
                          "source_changes": {"models.py": {"archived_sha256": old, "current_sha256": new}}}
                    for key, archive in ARCHIVES.items()
                },
            }
            with self.assertRaisesRegex(ValueError, "new 06 archive compatibility review"):
                _check_archive_sources(root, "rui_raw", archived_sources, None)
            _check_archive_sources(root, "rui_raw", archived_sources, review)
            with self.assertRaisesRegex(ValueError, "Invalid 06 archive compatibility review header"):
                _check_archive_sources(root, "rui_raw", archived_sources, {**review, "scope": "refit"})
            changed_file.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "does not match the frozen and current digests"):
                _check_archive_sources(root, "rui_raw", archived_sources, review)


if __name__ == "__main__":
    unittest.main()
