"""Fit-only safety and normal execution on disposable synthetic records."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from . import fit_fixed as fit


class FitFixedTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.candidate = self.root / fit.CANDIDATE_DIR
        (self.candidate / "approvals").mkdir(parents=True)
        (self.candidate / "reviews").mkdir()
        self.spec_path = self.candidate / "fit_spec.json"
        self.approval = self.candidate / "approvals" / "synthetic.json"
        self.review = self.candidate / "reviews" / "synthetic.json"
        self.run = self.root / fit.RELEASE_DIR / "e_synthetic"
        production = json.loads((fit.ROOT / fit.CANDIDATE_DIR / "fit_spec.json").read_bytes())
        self.spec = production.copy()
        self.spec.update(train_start="2019-10", train_end="2019-11", training_rows=6, training_months=2)
        self.params = {"E1": {"lambda": 0.001},
                       "E2": {"num_leaves": 15, "min_child_samples": 1000, "n_estimators": 300},
                       "E3": {"max_depth": 5, "min_samples_leaf": 200, "max_features": 0.33}}
        rows = [
            {"signal_date": pd.Timestamp(signal), "permno": i+1, "entry_date": pd.Timestamp(entry),
             "exit_date": pd.Timestamp(exit_), "eligible": True, "forward_return": i/10, "target_rank": (i+1)/3,
             "label_known_date": pd.Timestamp(exit_), "rank_known_date": pd.Timestamp(exit_),
             **{name: j + i/10 for j, name in enumerate(self.spec["features"])}}
            for signal, entry, exit_ in (("2019-10-31", "2019-11-01", "2019-12-02"),
                                         ("2019-11-29", "2019-12-02", "2020-01-02"))
            for i in range(3)
        ]
        self.rows = pd.DataFrame(rows)
        for rel in self.spec["estimator_source_sha256"]:
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(fit.ROOT / rel, dest)
        for name in ("fit_fixed.py", "test_fit_fixed.py"):
            copyfile(fit.ROOT / fit.CANDIDATE_DIR / name, self.candidate / name)
        self.write_inputs()
        self.issue_synthetic_records()

    def write_inputs(self, *, freeze_fingerprints=True):
        train = self.root / self.spec["train_csv"]
        train.parent.mkdir(parents=True, exist_ok=True)
        self.rows.to_csv(train, index=False, date_format="%Y-%m-%d")
        if freeze_fingerprints:
            reread = pd.read_csv(train, parse_dates=fit.DATES, date_format="%Y-%m-%d", float_precision="round_trip")
            self.spec["training_key_sha256"] = fit.sample_hash(reread, fit.KEY)
            self.spec["training_target_clock_sha256"] = fit.sample_hash(reread, fit.META + fit.LABELS)
        prep = {"engineered_model_input_order": self.spec["features"],
                "engineered_selected_validation_params": self.params,
                "fixed_train_mature_rows": self.spec["training_rows"],
                "fixed_train_mature_key_sha256": self.spec["training_key_sha256"],
                "fixed_train_target_and_clock_sha256": self.spec["training_target_clock_sha256"],
                "artifact_sha256": {"raw_crosscheck/engineered_fixed_fit_input.csv": fit.digest_file(train)}}
        fit.write_record(self.root / self.spec["input_manifest"], prep)
        param_file = self.root / self.spec["params_json"]
        param_file.parent.mkdir(parents=True, exist_ok=True)
        fit.write_record(param_file, self.params)
        fit.write_record(self.root / self.spec["tune_manifest"],
                         {"stage": "tune", "features": self.spec["features"], "validation_only": True,
                          "seed": 42, "params": self.params,
                          "artifact_sha256": {"selected_params.json": fit.digest_file(param_file)}})
        (self.root / "OOS_Engineered_Buffer_Snapshot_Addendum.md").write_text("synthetic", encoding="utf-8")
        self.spec["expected_input_sha256"] = {
            rel: fit.digest_file(self.root / rel) for rel in self.spec["expected_input_sha256"]
        }
        fit.write_record(self.spec_path, self.spec)

    def issue_synthetic_records(self):
        current = fit.binding(self.root, self.spec, fit.digest_file(self.spec_path))
        receipt = fit.expected_record("review_engineered_fixed_fit", "06", "passed", current)
        fit.write_record(self.review, receipt)
        auth = fit.expected_record("authorize_engineered_fixed_fit", "01", "active", current)
        fit.write_record(self.approval, dict(auth, approval_id="synthetic",
                         output_dir=self.run.relative_to(self.root).as_posix(), review_sha256=fit.digest_file(self.review)))

    def execute(self, **options):
        if options.get("resume") and "checkpoint_sha256" not in options:
            checkpoint = self.run / "manifest.json"
            options["checkpoint_sha256"] = fit.digest_file(checkpoint) if checkpoint.is_file() else "0"*64
        return fit.execute(self.root, **{
            "output": self.run, "approval": self.approval, "approval_sha256": fit.digest_file(self.approval),
            "review": self.review, **options,
        })

    def fit_once(self):
        self.assertEqual(self.execute()["stage"], "complete_fit_fixed")

    def corrupt_approval(self, **values):
        record, _ = fit.read_record(self.approval)
        fit.write_record(self.approval, dict(record, **values))

    def test_cli_fits_three_real_estimators_on_synthetic_rows_and_reuses_sealed_outputs(self):
        args = ["fit_fixed", "fit-fixed", "--output", str(self.run), "--approval", str(self.approval),
                "--review", str(self.review), "--approval-sha256", fit.digest_file(self.approval)]
        with patch.object(fit, "ROOT", self.root), patch.object(sys, "argv", args), redirect_stdout(StringIO()) as stdout:
            fit.main()
        self.assertEqual(json.loads(stdout.getvalue())["models"], list(fit.MODEL_IDS))
        before = fit.digest_file(self.run / "manifest.json")
        with patch.object(fit, "make_estimator", side_effect=AssertionError("resume must not fit")):
            self.assertEqual(self.execute(resume=True, checkpoint_sha256=before)["stage"], "complete_fit_fixed")
        self.assertEqual(fit.digest_file(self.run / "manifest.json"), before)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.execute()

    def test_wrong_model_is_rejected_before_loading_training(self):
        self.corrupt_approval(models=["M1", "E2", "E3"])
        with patch.object(fit, "training_rows", side_effect=AssertionError("authorization must come first")):
            with self.assertRaisesRegex(ValueError, "model set"):
                self.execute()

    def test_wrong_action_is_rejected(self):
        self.corrupt_approval(actions=["fit_fixed", "predict_fixed"])
        with self.assertRaisesRegex(ValueError, "fit-only scope"):
            self.execute()

    def test_wrong_approval_digest_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON hash"):
            self.execute(approval_sha256="0"*64)

    def test_wrong_review_hash_is_rejected(self):
        fit.write_record(self.review, {"status": "tampered"})
        with self.assertRaisesRegex(ValueError, "JSON hash"):
            self.execute()

    def test_unauthorized_output_and_core_namespace_are_rejected(self):
        for rel, error in [("results/formal_oos_v04/core_03", "direct child"),
                           (str(fit.RELEASE_DIR / "e_other"), "model set"),
                           (str(fit.RELEASE_DIR / "e_synthetic" / "E1"), "direct child")]:
            with self.subTest(rel=rel), self.assertRaisesRegex(ValueError, error):
                self.execute(output=self.root / rel)
        self.assertFalse(self.run.exists())

    def test_changed_input_bytes_are_rejected(self):
        with (self.root / self.spec["train_csv"]).open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Changed sealed source or input"):
            self.execute()

    def test_changed_estimator_source_is_rejected(self):
        with (self.root / "portfolio_fe/models.py").open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "models.py"):
            self.execute()

    def test_late_label_rank_and_exit_each_rejected_even_if_file_is_reconfirmed(self):
        original = self.rows.copy()
        for column in ("label_known_date", "rank_known_date", "exit_date"):
            with self.subTest(column=column):
                self.rows = original.copy()
                self.rows.loc[0, column] = pd.Timestamp("2020-02-01")
                self.write_inputs()
                self.issue_synthetic_records()
                with self.assertRaisesRegex(ValueError, "maturity date exceeds"), patch.object(
                        fit, "make_estimator", side_effect=AssertionError("invalid maturity must not fit")):
                    self.execute()
                self.assertFalse(self.run.exists())

    def test_invalid_rank_clock_is_not_accepted_as_mature(self):
        self.rows.loc[0, "rank_known_date"] -= pd.Timedelta(days=1)
        self.write_inputs()
        self.issue_synthetic_records()
        with self.assertRaisesRegex(ValueError, "ranks must mature together"):
            self.execute()

    def test_changed_training_keys_are_rejected_even_if_file_is_reconfirmed(self):
        self.rows.loc[0, "permno"] = 8
        self.write_inputs(freeze_fingerprints=False)
        self.issue_synthetic_records()
        with self.assertRaisesRegex(ValueError, "Training key fingerprint"):
            self.execute()

    def test_changed_target_is_rejected_even_with_same_keys_and_reconfirmed_file(self):
        self.rows.loc[0, "target_rank"] = 0.42
        self.write_inputs(freeze_fingerprints=False)
        self.issue_synthetic_records()
        with self.assertRaisesRegex(ValueError, "target, calendar or maturity fingerprint"):
            self.execute()

    def test_incomplete_checkpoint_rejected_on_resume(self):
        self.run.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "checkpoint layout"):
            self.execute(resume=True)

    def test_resume_requires_external_manifest_digest(self):
        self.fit_once()
        with self.assertRaisesRegex(ValueError, "externally recorded"):
            self.execute(resume=True, checkpoint_sha256=None)
        with self.assertRaisesRegex(ValueError, "JSON hash"):
            self.execute(resume=True, checkpoint_sha256="0"*64)

    def test_tampered_model_bytes_rejected_on_resume_without_loading_artifact(self):
        self.fit_once()
        with (self.run / "E1" / "model.joblib").open("ab") as handle:
            handle.write(b"tamper")
        with patch.object(fit.joblib, "load", side_effect=AssertionError("never unpickle checkpoints")):
            with self.assertRaisesRegex(ValueError, "artifact, model or training metadata"):
                self.execute(resume=True)

    def test_missing_checkpoint_hash_cannot_be_interpreted_as_optional(self):
        self.fit_once()
        manifest, _ = fit.read_record(self.run / "manifest.json")
        manifest["models"]["E1"] = None
        fit.write_record(self.run / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            self.execute(resume=True)

    def test_cross_model_checkpoint_manifest_does_not_resume(self):
        self.fit_once()
        copyfile(self.run / "E2" / "manifest.json", self.run / "E1" / "manifest.json")
        with self.assertRaisesRegex(ValueError, "JSON hash"):
            self.execute(resume=True)

    def test_failed_fit_does_not_publish_a_partial_run(self):
        with patch.object(fit, "make_estimator", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                self.execute()
        self.assertFalse(self.run.exists())


if __name__ == "__main__":
    unittest.main()
