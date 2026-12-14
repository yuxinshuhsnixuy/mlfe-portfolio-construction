import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from submission_repro.raw.market_audit import delisting_timing
from submission_repro.raw.run_handoff import fingerprint, main, save, source_paths


class RawSubmissionRebuildTests(unittest.TestCase):
    def test_missing_and_valid_delisting_dates_are_classified(self):
        labels = pd.DataFrame({
            "delistingdt": [float("nan"), "", "2020-01-31", "2020-02-05", "2020-04-01"],
            "signal_date": ["2020-01-31"] * 5,
            "target_month": ["2020-02"] * 5,
        })
        timing, on_or_before_signal = delisting_timing(labels)
        self.assertEqual(timing.tolist(), [
            "no_observed_delisting", "no_observed_delisting", "on_or_before_signal",
            "in_target_month", "later_than_target_month",
        ])
        self.assertEqual(on_or_before_signal.tolist(), [False, False, True, False, False])

    def test_nonempty_invalid_delisting_dates_raise(self):
        for malformed in ("not-a-date", "2020-02-30", "2020-2-01", " "):
            with self.subTest(malformed=malformed):
                labels = pd.DataFrame({
                    "delistingdt": [None, malformed],
                    "signal_date": ["2020-01-31", "2020-01-31"],
                    "target_month": ["2020-02", "2020-02"],
                })
                with self.assertRaisesRegex(ValueError, "delistingdt contains invalid ISO dates"):
                    delisting_timing(labels)

    def test_frozen_verify_resolves_each_explicit_input_directory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "licensed"
            audit = root / "outside-audit"
            panel = root / "other" / "base.csv"
            output = root / "handoff"
            files = source_paths(raw, audit, panel)
            for name, path in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name, encoding="utf-8")
            normalized = output / "data" / "one.csv"
            normalized.parent.mkdir(parents=True)
            normalized.write_text("column\nvalue\n", encoding="utf-8")
            checks = output / "checks"
            checks.mkdir()
            save(checks / "input_sha256.csv", fingerprint(files))
            save(checks / "output_sha256.csv", fingerprint({"data/one.csv": normalized}))
            args = ["--verify", "--raw-root", str(raw), "--audit-root", str(audit),
                    "--out", str(output), "--panel", str(panel)]
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(args)
            self.assertIn("Verified 11 original inputs.", stdout.getvalue())
            self.assertIn("Verified 1 delivered files.", stdout.getvalue())
            with self.assertRaisesRegex(ValueError, "input_sha256.csv differs"):
                panel.write_text("changed", encoding="utf-8")
                main(args)
