"""Adversarial integrity checks on synthetic portfolio replay outputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import pandas as pd

from portfolio_fe.backtest import build_targets, run_backtest
from portfolio_fe.data import file_sha256
from portfolio_fe.pipeline import output_directory, read_json, write_json
from portfolio_fe.replay_checkpoints import (
    LEDGER_FILES, bind_path, load_path_checkpoint, publish_path_checkpoint, seal_completion,
    seal_summary, verified_receipts, verify_completion, verify_summary,
)
from portfolio_fe.returns import MarketEngine


DATES = pd.to_datetime(["2040-01-31", "2040-02-01", "2040-02-15", "2040-02-29",
                        "2040-03-01", "2040-03-05", "2040-03-29", "2040-04-01"])
SCHEDULE = pd.DataFrame({"signal_date": DATES[[0, 3]], "entry_date": DATES[[1, 4]], "exit_date": DATES[[4, 7]]})
PREDICTIONS = pd.DataFrame({"signal_date": DATES[[0, 0, 0, 3, 3, 3]], "permno": [11, 12, 13, 11, 12, 13],
                            "prediction": [8.0, 7.0, 6.0, 7.0, 6.0, 8.0]})
TARGETS = build_targets(PREDICTIONS, top_n=2)
BASE_PATHS = ["runs/strict/M1-equal-5", "runs/strict/M2-equal-5"]
REQUEST = {"batch_id": "synthetic", "batch_path": "synthetic/abc", "planned_base_paths": BASE_PATHS}
SUMMARY_FILES = frozenset({"coverage.csv", "monthly_returns.csv"})


def binding(**changes):
    inputs = {
        "model_id": "M1", "training_scheme": "fixed", "weighting_scheme": "equal", "pool": "full",
        "pool_keys": PREDICTIONS, "schedule": SCHEDULE, "targets": TARGETS, "predictions_sha256": "1" * 64,
        "market_sha256": {"daily": "2" * 64, "calendar": "3" * 64}, "settlement_sha256": {"evidence": "4" * 64},
        "policy_sha256": "5" * 64, "fee_bps": 5, "scenario": "v1_strict", "fallback": -0.30, "request": REQUEST,
    }
    return bind_path(**(inputs | changes))


def replay_frames():
    daily = pd.MultiIndex.from_product(([11, 12, 13], DATES), names=["permno", "date"]).to_frame(index=False)
    daily = daily.assign(ret_total=0.0, price_flag="TR", trading_status="A", close_usd=100.0, delist_flag="N")
    daily.loc[daily.permno.eq(11) & daily.date.eq(DATES[2]), "ret_total"] = 0.20
    daily.loc[daily.permno.eq(13) & daily.date.eq(DATES[5]), "ret_total"] = -0.12
    benchmark = pd.DataFrame({"date": DATES, "rf_ret": 0.001, "sp500_total_ret": 0.02})
    events = pd.DataFrame(columns=["permno", "delistingdt", "deldlydt", "delret", "delpaymenttype", "delpermno",
                                   "reconciliation_status", "daily_event_ret"])
    result = run_backtest(TARGETS, SCHEDULE, MarketEngine(SimpleNamespace(daily=daily, benchmark=benchmark,
                                                                           events=events)), cost_bps=5)
    return {"daily.csv": result.daily, "monthly.csv": result.monthly, "trades_and_events.csv": result.ledger,
            "holdings.csv": result.holdings, "targets.csv": TARGETS, "settlement.csv": pd.DataFrame(columns=["date"])}


class FormalReplayCheckpointTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / BASE_PATHS[0]
        self.expected = binding()
        self.frames = replay_frames()
        self.audit = {"verified_day_marks": 7, "verified_months": 2, "estimated_events": 0,
                      "first_unverified_date": None}

    def publish(self):
        return publish_path_checkpoint(self.path, self.expected, self.audit, self.frames)

    def expected_batch(self, root=None):
        root = self.root if root is None else root
        return {root / BASE_PATHS[0]: self.expected, root / BASE_PATHS[1]: binding(model_id="M2")}

    def summary(self, root, expected):
        receipts = verified_receipts(root, expected)
        with output_directory(root / "summary") as stage:
            for name in SUMMARY_FILES:
                (stage / name).write_text("synthetic\n1\n", encoding="utf-8")
            seal_summary(stage, REQUEST, receipts, SUMMARY_FILES)
        verify_summary(root, REQUEST, receipts, SUMMARY_FILES)

    def test_same_fee_cannot_resume_changed_replay_identity(self):
        self.publish()
        changed_targets = build_targets(PREDICTIONS.assign(prediction=-PREDICTIONS.prediction), top_n=2)
        changed_weights = TARGETS.assign(target_weight=[0.75, 0.25] * 2)
        data_changes = {
            "different model": {"model_id": "M2"},
            "different target": {"targets": changed_targets},
            "changed predictions": {"predictions_sha256": "7" * 64},
            "changed pool membership": {"pool_keys": PREDICTIONS.drop(index=2)},
            "different pool": {"pool": "valuation"},
            "changed policy": {"policy_sha256": "8" * 64},
            "different scenario": {"scenario": "v2_research"},
            "different sensitivity": {"fallback": -1.0},
            "rank vs equal": {"weighting_scheme": "rank"},
            "same names with different weights": {"targets": changed_weights},
            "annual vs fixed": {"training_scheme": "annual"},
            "changed schedule": {"schedule": SCHEDULE.assign(exit_date=SCHEDULE.exit_date + pd.Timedelta(days=1))},
            "changed market": {"market_sha256": {"daily": "7" * 64, "calendar": "3" * 64}},
            "changed evidence": {"settlement_sha256": {"evidence": "9" * 64}},
            "different approved batch": {"request": REQUEST | {"batch_path": "synthetic/other"}},
            "different cost": {"fee_bps": 10},
        }
        for case, change in data_changes.items():
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "input or version mismatch"):
                load_path_checkpoint(self.path, binding(**change))

    def test_selection_and_weights_have_independent_hashes(self):
        ranked = binding(targets=build_targets(PREDICTIONS, top_n=2, weighting="rank"), weighting_scheme="rank")
        self.assertEqual(ranked["target_selection_sha256"], self.expected["target_selection_sha256"])
        self.assertNotEqual(ranked["target_weights_sha256"], self.expected["target_weights_sha256"])

    def test_missing_ledger_and_incomplete_manifest_fail_closed(self):
        original = self.publish()
        for bad in ({}, original | {"artifact_sha256": {}}, original | {"audit": {}},
                    original | {"audit": {"verified_months": 2}},
                    original | {"artifact_sha256": {"monthly.csv": original["artifact_sha256"]["monthly.csv"]}}):
            with self.subTest(fields=list(bad)):
                write_json(self.path / "manifest.json", bad)
                with self.assertRaises(ValueError):
                    load_path_checkpoint(self.path, self.expected)
        write_json(self.path / "manifest.json", original)
        (self.path / "settlement.csv").unlink()
        with self.assertRaisesRegex(ValueError, "settlement.csv"):
            load_path_checkpoint(self.path, self.expected)

    def test_corruption_and_self_consistently_rewritten_targets_fail_closed(self):
        original = self.publish()
        daily_file = self.path / "daily.csv"
        daily_content = daily_file.read_bytes()
        daily_file.write_bytes(daily_content + b"corrupt")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            load_path_checkpoint(self.path, self.expected)
        daily_file.write_bytes(daily_content)
        targets = self.path / "targets.csv"
        targets.write_bytes(targets.read_bytes().replace(b",11,", b",13,", 1))
        original["artifact_sha256"]["targets.csv"] = file_sha256(targets)
        write_json(self.path / "manifest.json", original)
        with self.assertRaisesRegex(ValueError, "targets differ"):
            load_path_checkpoint(self.path, self.expected)

    def test_incomplete_plan_cannot_be_sealed_even_with_valid_subset_summary(self):
        write_json(self.root / "job.json", REQUEST)
        self.publish()
        subset = {self.path: self.expected}
        self.summary(self.root, subset)
        empty_summary = self.root / "summary/coverage.csv"
        original_summary = empty_summary.read_bytes()
        empty_summary.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Empty replay artifact"):
            verify_summary(self.root, REQUEST, verified_receipts(self.root, subset), SUMMARY_FILES)
        empty_summary.write_bytes(original_summary)
        with self.assertRaisesRegex(ValueError, "lacks one or more planned"):
            seal_completion(self.root, REQUEST, subset, SUMMARY_FILES)
        with self.assertRaisesRegex(ValueError, "inventory"):
            seal_completion(self.root, REQUEST, self.expected_batch(), SUMMARY_FILES)
        self.assertFalse((self.root / "complete").exists())

    def test_unexpected_path_and_stale_summary_cannot_be_sealed(self):
        write_json(self.root / "job.json", REQUEST)
        self.publish()
        self.summary(self.root, {self.path: self.expected})
        paths = self.expected_batch()
        extra = self.root / "runs/old/M1-equal-5"
        publish_path_checkpoint(extra, self.expected, self.audit, self.frames)
        for path, configured in paths.items():
            if not path.exists():
                publish_path_checkpoint(path, configured, self.audit, self.frames)
        with self.assertRaisesRegex(ValueError, "inventory"):
            seal_completion(self.root, REQUEST, paths, SUMMARY_FILES)
        (extra / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "summary request or path receipts"):
            seal_completion(self.root, REQUEST, paths, SUMMARY_FILES)
        self.assertFalse((self.root / "complete").exists())

    def test_interrupted_resume_matches_uninterrupted_replay_byte_for_byte(self):
        clean = self.root / "from_start"
        resumed = self.root / "resumed"
        for folder in (clean, resumed):
            folder.mkdir()
            write_json(folder / "job.json", REQUEST)
        for path, configured in self.expected_batch(clean).items():
            publish_path_checkpoint(path, configured, self.audit, self.frames)

        expected = self.expected_batch(resumed)
        first, second = tuple(expected)
        publish_path_checkpoint(first, expected[first], self.audit, self.frames)
        wrong_frames = self.frames | {"targets.csv": TARGETS.assign(target_weight=0.25)}
        with self.assertRaisesRegex(ValueError, "output targets differ"):
            publish_path_checkpoint(second, expected[second], self.audit, wrong_frames)
        self.assertFalse(second.exists())
        abandoned = second.parent / f".{second.name}-abandoned"
        abandoned.mkdir()
        (abandoned / "manifest.json").write_text("{", encoding="utf-8")
        load_path_checkpoint(first, expected[first])
        publish_path_checkpoint(second, expected[second], self.audit, replay_frames())

        releases = []
        for folder in (clean, resumed):
            active = self.expected_batch(folder)
            self.summary(folder, active)
            release = seal_completion(folder, REQUEST, active, SUMMARY_FILES)
            releases.append(release)
            self.assertEqual(verify_completion(folder, REQUEST, active, SUMMARY_FILES), release)
            self.assertEqual(len(release["artifact_sha256"]), len(LEDGER_FILES) * 2 + len(SUMMARY_FILES) + 4)
        self.assertEqual(releases[0], releases[1])
        write_json(resumed / "complete/manifest.json", releases[1] | {"artifact_sha256": {}})
        with self.assertRaisesRegex(ValueError, "completion manifest"):
            verify_completion(resumed, REQUEST, expected, SUMMARY_FILES)
