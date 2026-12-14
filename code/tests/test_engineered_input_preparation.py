import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portfolio_fe.data import file_sha256
from results.oos_engineered_buffer_input_v04.build_supervised_inputs import (
    FIT, FORECAST, SUPERVISED_MANIFEST, TRAIN, build,
)
from results.oos_engineered_buffer_input_v04.input_preparation_manifest import (
    MANIFEST, SCHEDULE, SUMMARY_FIELDS, build_manifest, verify_manifest,
)


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class EngineeredInputPreparationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rebuild = self.root / "rebuild"
        self.features = self.rebuild / "features"
        self.supervised = self.rebuild / "raw_crosscheck"
        self.features.mkdir(parents=True)
        self.supervised.mkdir()
        self.frozen = self.root / "readonly"
        self.frozen.mkdir()
        self.raw = self.frozen / "raw.csv"
        self.raw.write_bytes(b"raw\n1\n")
        names = [f"eng_feature_{i}" for i in range(8)]
        for name in (TRAIN, FORECAST, SCHEDULE):
            (self.features / name).write_bytes(b"test\n1\n")
        artifacts = {name: file_sha256(self.features / name) for name in (TRAIN, FORECAST, SCHEDULE)}
        write_json(self.features / "manifest.json", {
            "scope": "engineered_8_preparation_only", "official_outcomes_parsed": False,
            "candidate_final_fit_cutoff": "2020-01-31", "features_in_order": names,
            "artifact_sha256": artifacts, "source_sha256": {"raw.csv": file_sha256(self.raw)},
        })
        (self.supervised / FIT).write_bytes(b"supervised\n1\n")
        self.supervision = {
            **dict.fromkeys(SUMMARY_FIELDS, 1),
            "stage": "engineered_supervision_rebuild", "official_outcomes_parsed": False,
            "engineered_model_input_order": names, "fit_cutoff": "2020-01-31",
            "feature_artifact_sha256": {"manifest.json": file_sha256(self.features / "manifest.json"), **artifacts},
            "frozen_source_sha256": {"raw.csv": file_sha256(self.raw)},
            "artifact_sha256": {FIT: file_sha256(self.supervised / FIT)},
        }
        write_json(self.supervised / SUPERVISED_MANIFEST, self.supervision)

    def test_seal_verifies_and_cannot_be_replaced(self):
        receipt = build_manifest(self.rebuild, self.frozen)
        self.assertEqual(receipt["verified_artifacts"], 6)
        self.assertEqual(verify_manifest(self.rebuild, self.frozen, receipt["manifest_sha256"]), receipt)
        with self.assertRaises(FileExistsError):
            build_manifest(self.rebuild, self.frozen)
        with self.assertRaisesRegex(ValueError, "Top-level.*differs"):
            verify_manifest(self.rebuild, self.frozen, "0" * 64)

    def test_verify_rejects_a_changed_feature_or_frozen_source(self):
        build_manifest(self.rebuild, self.frozen)
        forecast = self.features / FORECAST
        original = forecast.read_bytes()
        forecast.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            verify_manifest(self.rebuild, self.frozen)
        forecast.write_bytes(original)
        self.raw.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            verify_manifest(self.rebuild, self.frozen)

    def test_seal_rejects_cross_input_manifest_and_does_not_publish(self):
        self.supervision["feature_artifact_sha256"][FORECAST] = "0" * 64
        write_json(self.supervised / SUPERVISED_MANIFEST, self.supervision)
        with self.assertRaisesRegex(ValueError, "different feature manifest or feature input"):
            build_manifest(self.rebuild, self.frozen)
        self.assertFalse((self.rebuild / MANIFEST).exists())

    def test_supervision_cannot_write_inside_frozen_archive(self):
        out = self.frozen / "results/oos_engineered_buffer_input_v04/raw_crosscheck/revised"
        with self.assertRaisesRegex(ValueError, "outside the frozen Engineered archive"):
            build(self.frozen, self.features, out)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
