"""Exercise the E prediction entry exclusively on disposable synthetic data."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile, copytree
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from results.oos_engineered_fixed_fit_candidate_v04 import fit_fixed as fit
from results.oos_engineered_fixed_fit_candidate_v04 import test_fit_fixed
from . import predict_fixed as predict


KEY = ["signal_date", "permno"]
PREDICTION_COLUMNS = ["model_id", "training_scheme", *KEY, "prediction", "split", "fit_date"]
REVIEW = "review_engineered_fixed_predict"
APPROVAL = "authorize_engineered_fixed_predict"


class PredictFixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the fit candidate's synthetic fixture, and run its three fits only once.
        fixture = test_fit_fixed.FitFixedTests()
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.run = fixture.root / fit.RELEASE_DIR / "e_01"
        fixture.issue_synthetic_records()
        fixture.fit_once()
        cls.fit_fixture = fixture

    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        copytree(self.fit_fixture.root, self.root, dirs_exist_ok=True)
        self.candidate = self.root / predict.CANDIDATE_DIR
        (self.candidate / "approvals").mkdir(parents=True)
        (self.candidate / "reviews").mkdir()
        self.approval = self.candidate / "approvals" / "synthetic.json"
        self.review = self.candidate / "reviews" / "synthetic.json"
        self.spec_path = self.candidate / "predict_spec.json"
        input_base = "results/oos_engineered_buffer_input_v04"
        core_base = "results/formal_oos_v04/core_03/predictions"
        self.spec = {
            "schema_version": 1, "scope": fit.CORE_SCOPE,
            "fit_run": (fit.RELEASE_DIR / "e_01").as_posix(),
            "output_dir": (fit.RELEASE_DIR / "e_01_predictions").as_posix(),
            "feature_columns": self.fit_fixture.spec["features"], "fit_date": "2020-01-31",
            "features_csv": f"{input_base}/features/engineered_features_oos_70_months.csv",
            "schedule_csv": f"{input_base}/features/engineered_oos_schedule.csv",
            "core_predictions_csv": f"{core_base}/predictions.csv",
            "core_predictions_manifest": f"{core_base}/manifest.json",
            "prepared_manifest": f"{input_base}/Input_Preparation_Manifest.json",
            "expected_input_sha256": {}, "source_sha256": {},
        }
        self.fit_run = self.root / self.spec["fit_run"]
        self.output = self.root / self.spec["output_dir"]
        self.feature_path = self.root / self.spec["features_csv"]
        self.schedule_path = self.root / self.spec["schedule_csv"]
        self.raw_path = self.root / self.spec["core_predictions_csv"]
        self.features = self.spec["feature_columns"]
        for source in (
            predict.CANDIDATE_DIR / "predict_fixed.py",
            predict.CANDIDATE_DIR / "test_predict_fixed.py",
            *map(Path, self.spec["source_sha256"]),
        ):
            dest = self.root / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(predict.ROOT / source, dest)
        self.schedule = pd.DataFrame([
            ("2020-01-31", "2020-02-03", "2020-03-02"),
            ("2020-02-28", "2020-03-02", "2020-04-01"),
        ], columns=["signal_date", "entry_date", "exit_date"])
        feature_rows = []
        for date in self.schedule["signal_date"]:
            for permno in (1, 2, 3, 10):
                eligible = permno < 10
                feature_rows.append({
                    "signal_date": date, "permno": permno, "engineered_eligible": eligible,
                    "exclusion_reason": "" if eligible else "synthetic exclusion",
                    **{name.replace("eng_", "eng_raw_", 1): 500 + permno * i
                       for i, name in enumerate(self.features, 1)},
                    **{name: permno * i / 10 if eligible else "" for i, name in enumerate(self.features, 1)},
                })
        self.feature_rows = pd.DataFrame(feature_rows)
        self.keys = self.feature_rows.loc[self.feature_rows["engineered_eligible"], KEY].reset_index(drop=True)
        # Valid CSV column with intentionally nonnumeric scores. Only its keys are relevant.
        self.raw_rows = pd.concat([
            self.keys.assign(model_id=model, training_scheme="fixed", prediction="not-a-score",
                             split="test", fit_date="2020-01-31").loc[:, PREDICTION_COLUMNS]
            for model in ("M1", "M2", "M3", "M4", "M5", "M6")
        ], ignore_index=True)
        keys = self.keys.assign(signal_date=pd.to_datetime(self.keys["signal_date"]))
        self.spec.update(
            fit_manifest_sha256=fit.digest_file(self.fit_run / "manifest.json"),
            first_signal_month="2020-01", last_signal_month="2020-02", expected_rows=len(self.keys),
            expected_months=len(self.schedule), forecast_key_sha256=fit.sample_hash(keys, KEY),
        )
        self.write_input_files()
        self.issue_records()

    def write_input_files(self):
        """Pin synthetic fixtures before verifying their semantic contract."""
        for path, rows in ((self.feature_path, self.feature_rows), (self.schedule_path, self.schedule),
                           (self.raw_path, self.raw_rows)):
            path.parent.mkdir(parents=True, exist_ok=True)
            rows.to_csv(path, index=False)
        raw_digest = fit.digest_file(self.raw_path)
        fit.write_record(self.root / self.spec["core_predictions_manifest"], {
            "stage": "predict_fixed", "model_scope": "core_only", "predictions_sha256": raw_digest,
            "artifact_sha256": {"predictions.csv": raw_digest},
            "prediction_rows_by_model": self.raw_rows.groupby("model_id").size().to_dict(),
        })
        prepared_file = self.root / self.spec["prepared_manifest"]
        prepared, _ = fit.read_record(prepared_file)
        prepared.update(
            oos_feature_eligible_rows=self.spec["expected_rows"],
            oos_feature_eligible_key_sha256=self.spec["forecast_key_sha256"],
        )
        prepared["artifact_sha256"].update({
            f"features/{path.name}": fit.digest_file(path) for path in (self.feature_path, self.schedule_path)
        })
        fit.write_record(prepared_file, prepared)
        frozen_files = ("features_csv", "schedule_csv", "core_predictions_csv", "core_predictions_manifest", "prepared_manifest")
        self.spec["expected_input_sha256"].update({self.spec[field]: fit.digest_file(self.root / self.spec[field])
                                                   for field in frozen_files})
        fit.write_record(self.spec_path, self.spec)

    def issue_records(self):
        binding = predict.audit_inputs(self.root)
        fit.write_record(self.review, predict.expected_record(REVIEW, "06", "passed", binding))
        auth = predict.expected_record(APPROVAL, "01", "active", binding)
        fit.write_record(self.approval, dict(auth, approval_id="synthetic-predict",
                         output_dir=self.output.relative_to(self.root).as_posix(), review_sha256=fit.digest_file(self.review)))

    def execute(self, **kwargs):
        return predict.execute(self.root, **{
            "output": self.output, "approval": self.approval,
            "approval_sha256": fit.digest_file(self.approval), "review": self.review, **kwargs,
        })

    def test_synthetic_cli_produces_compatible_finite_predictions_on_identical_eligible_keys(self):
        args = ["predict_fixed", "predict-fixed", "--output", str(self.output), "--approval", str(self.approval),
                "--approval-sha256", fit.digest_file(self.approval), "--review", str(self.review)]
        with patch.object(predict, "ROOT", self.root), patch.object(sys, "argv", args), redirect_stdout(StringIO()) as stdout:
            predict.main()
        manifest, manifest_sha = fit.read_record(self.output / "manifest.json")
        receipt = json.loads(stdout.getvalue())
        self.assertEqual(receipt["manifest_sha256"], manifest_sha)
        self.assertEqual(receipt["prediction_rows_by_model"], {model: len(self.keys) for model in fit.MODEL_IDS})
        self.assertEqual(manifest["stage"], "complete_predict_fixed")
        predictions = pd.read_csv(self.output / "predictions.csv")
        self.assertEqual(predictions.columns.tolist(), PREDICTION_COLUMNS)
        self.assertEqual(len(predictions), 3 * len(self.keys))
        self.assertTrue(np.isfinite(predictions["prediction"]).all())
        self.assertTrue(predictions["training_scheme"].eq("fixed").all() and predictions["split"].eq("test").all())
        self.assertTrue(predictions["fit_date"].eq("2020-01-31").all())
        self.assertEqual(set(predictions["model_id"]), {"E1", "E2", "E3"})
        matrix = self.feature_rows.loc[self.feature_rows["engineered_eligible"], self.features].astype(float)
        for model in ("E1", "E2", "E3"):
            observed = predictions.loc[predictions["model_id"].eq(model)].reset_index(drop=True)
            pd.testing.assert_frame_equal(observed[KEY], self.keys)
            bundle = fit.joblib.load(self.fit_run / model / "model.joblib")
            np.testing.assert_allclose(observed["prediction"], bundle["estimator"].predict(matrix),
                                       rtol=1e-12, atol=1e-12)

    def test_audit_accepts_only_key_projection_from_raw_archive_without_deserializing(self):
        with patch.object(predict.joblib, "load", side_effect=AssertionError("audit must not load estimators")):
            self.assertEqual(predict.audit_inputs(self.root), fit.read_record(self.review)[0]["binding"])
        self.assertFalse(self.output.exists())

    def test_changed_feature_bytes_are_rejected_before_deserialization(self):
        with self.feature_path.open("ab") as handle:
            handle.write(b"\n")
        with patch.object(predict.joblib, "load", side_effect=AssertionError("invalid inputs must not load estimators")):
            with self.assertRaisesRegex(ValueError, r"(?i)feature|input|hash|digest"):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_wrong_feature_order_is_rejected_even_when_new_bytes_are_pinned(self):
        columns = self.feature_rows.columns.tolist()
        columns[-2:] = reversed(columns[-2:])
        self.feature_rows = self.feature_rows.loc[:, columns]
        self.write_input_files()
        with self.assertRaisesRegex(ValueError, r"(?i)feature|column|order"):
            predict.audit_inputs(self.root)

    def test_wrong_raw_keys_are_rejected_even_when_new_bytes_are_pinned(self):
        self.raw_rows.loc[self.raw_rows["model_id"].eq("M5") & self.raw_rows["permno"].eq(1), "permno"] = 99
        self.write_input_files()
        with self.assertRaisesRegex(ValueError, r"(?i)raw|key|pool|m5"):
            predict.audit_inputs(self.root)

    def test_duplicate_raw_keys_are_rejected_even_when_row_count_and_bytes_match(self):
        self.raw_rows.loc[self.raw_rows["model_id"].eq("M2") & self.raw_rows["permno"].eq(1), "permno"] = 2
        self.write_input_files()
        with self.assertRaisesRegex(ValueError, r"(?i)raw|key|duplicate|m2"):
            predict.audit_inputs(self.root)

    def test_duplicate_engineered_keys_are_rejected_even_when_new_bytes_are_pinned(self):
        self.feature_rows.loc[self.feature_rows["permno"].eq(1), "permno"] = 2
        self.write_input_files()
        with self.assertRaisesRegex(ValueError, r"(?i)feature|key|duplicate"):
            predict.audit_inputs(self.root)

    def test_invalid_schedule_is_rejected_even_when_new_bytes_are_pinned(self):
        self.schedule.loc[0, "entry_date"] = "2020-01-30"
        self.write_input_files()
        with self.assertRaisesRegex(ValueError, r"(?i)date|schedule|interval|calendar"):
            predict.audit_inputs(self.root)

    def test_tampered_last_model_fails_before_any_model_is_deserialized(self):
        with (self.fit_run / "E3" / "model.joblib").open("ab") as handle:
            handle.write(b"tampered")
        with patch.object(predict.joblib, "load", side_effect=AssertionError("verify all models before unpickling")):
            with self.assertRaisesRegex(ValueError, r"(?i)fit|artifact|E3|hash|digest"):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_modified_fit_manifest_rejected_before_deserialization(self):
        with (self.fit_run / "manifest.json").open("ab") as handle:
            handle.write(b"\n")
        with patch.object(predict.joblib, "load", side_effect=AssertionError("unverified fit must not load estimators")):
            with self.assertRaisesRegex(ValueError, r"(?i)fit|manifest|hash|digest"):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_wrong_approval_rejects_before_any_model_is_deserialized(self):
        for overrides in ({"actions": ["fit_fixed"]}, {"models": ["M1", "E2", "E3"]}):
            with self.subTest(overrides=overrides):
                approved, _ = fit.read_record(self.approval)
                fit.write_record(self.approval, dict(approved, **overrides))
                with patch.object(predict.joblib, "load", side_effect=AssertionError("authorization must come first")):
                    with self.assertRaisesRegex(ValueError, r"(?i)authorization|approval|scope|model|predict"):
                        self.execute()
                self.assertFalse(self.output.exists())
                fit.write_record(self.approval, approved)
        with self.assertRaisesRegex(ValueError, r"(?i)hash|digest|approval"):
            self.execute(approval_sha256="0" * 64)

    def test_prediction_cannot_publish_inside_the_sealed_fit_directory(self):
        fit_digest = fit.digest_file(self.fit_run / "manifest.json")
        with self.assertRaisesRegex(ValueError, r"(?i)output|directory|path|scope"):
            self.execute(output=self.fit_run)
        self.assertEqual(fit.digest_file(self.fit_run / "manifest.json"), fit_digest)
        self.assertFalse((self.fit_run / "predictions.csv").exists())

    def test_resume_checks_external_digest_and_skips_scoring_and_deserialization(self):
        original = self.execute()
        digest = fit.digest_file(self.output / "manifest.json")
        with patch.object(predict.joblib, "load", side_effect=AssertionError("resume must not deserialize")), patch.object(
            predict, "_predict", side_effect=AssertionError("resume must not score")
        ):
            self.assertEqual(self.execute(resume=True, checkpoint_sha256=digest), original)
            with self.assertRaisesRegex(ValueError, r"(?i)external|hash|digest|sha"):
                self.execute(resume=True)
            with self.assertRaisesRegex(ValueError, r"(?i)hash|digest"):
                self.execute(resume=True, checkpoint_sha256="0" * 64)
            with self.assertRaisesRegex((FileExistsError, ValueError), r"(?i)exist|resume|checkpoint"):
                self.execute()
        self.assertEqual(fit.digest_file(self.output / "manifest.json"), digest)

    def test_resume_rejects_reissued_authorization_or_corrupt_forecast_file(self):
        self.execute()
        digest = fit.digest_file(self.output / "manifest.json")
        approved, _ = fit.read_record(self.approval)
        fit.write_record(self.approval, dict(approved, approval_id="new-approval"))
        with self.assertRaisesRegex(ValueError, r"(?i)identity|authorization|approval|checkpoint|binding"):
            self.execute(resume=True, checkpoint_sha256=digest)
        fit.write_record(self.approval, approved)
        with (self.output / "predictions.csv").open("ab") as handle:
            handle.write(b"tamper")
        with self.assertRaisesRegex(ValueError, r"(?i)forecast|prediction|artifact|hash|digest"):
            self.execute(resume=True, checkpoint_sha256=digest)

    def test_failed_csv_write_does_not_publish_a_partial_checkpoint(self):
        before = set(self.output.parent.iterdir())

        def fail_after_partial_write(_self, path, *args, **kwargs):
            Path(path).write_bytes(b"partial")
            raise OSError("synthetic disk-write failure")

        with patch.object(pd.DataFrame, "to_csv", new=fail_after_partial_write):
            with self.assertRaisesRegex(OSError, "synthetic disk-write failure"):
                self.execute()
        self.assertFalse(self.output.exists())
        self.assertEqual(set(self.output.parent.iterdir()), before)

    def test_silently_changed_disk_values_are_not_sealed(self):
        write = predict._write_predictions

        def write_wrong_score(frame, path):
            changed = frame.copy()
            changed.loc[0, "prediction"] += 1
            write(changed, path)

        with patch.object(predict, "_write_predictions", side_effect=write_wrong_score):
            with self.assertRaisesRegex(ValueError, r"(?i)written|prediction|forecast"):
                self.execute()
        self.assertFalse(self.output.exists())

    def test_nonfinite_model_output_does_not_publish(self):
        with patch.object(Ridge, "predict", return_value=np.full(len(self.keys), np.nan)):
            with self.assertRaisesRegex(ValueError, r"(?i)finite|prediction|score"):
                self.execute()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
