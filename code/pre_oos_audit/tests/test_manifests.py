import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES
from pre_oos_audit.manifests import ARCHIVES, FrozenWorkflow, _mature, load_workflow, pinned_json


class ManifestGuardTests(unittest.TestCase):
    def test_pinned_json_rejects_changed_bytes(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"stage":"tune"}', encoding="utf-8")
            digest = file_sha256(manifest)
            self.assertEqual(pinned_json(manifest, digest), {"stage": "tune"})
            manifest.write_text('{"stage":"prepare"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Frozen manifest digest differs"):
                pinned_json(manifest, digest)

    def test_selection_must_link_to_exact_prepared_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = ARCHIVES["rui_raw"]
            for path in (archive.prepared, archive.tuned):
                (root / path).mkdir(parents=True)
            prepared = root / archive.prepared / "manifest.json"
            selection = root / archive.tuned / "manifest.json"
            prepared.write_text(json.dumps({"origin": "handoff", "stage": "prepare"}), encoding="utf-8")
            selection.write_text(json.dumps({"prepared_manifest_sha256": "different"}), encoding="utf-8")
            with patch("pre_oos_audit.manifests.ARCHIVES", {"rui_raw": type(archive)(
                archive.prepared, archive.tuned, file_sha256(prepared), file_sha256(selection), archive.ids,
            )}):
                with self.assertRaisesRegex(ValueError, "prepared manifest does not match"):
                    load_workflow(root, "rui_raw")

    def test_ordinary_feature_order_and_membership(self):
        workflow = FrozenWorkflow("ordinary_valuation", Path("prep"), Path("tune"), StudyConfig(),
                                  {"V1": {"lambda": 1}, "V4": {"lambda": .3}}, "", "", {})
        self.assertEqual(workflow.features("V1"), FEATURES)
        self.assertEqual(workflow.features("V4"), (*FEATURES, "bm_z", "ep_z"))
        with self.assertRaisesRegex(ValueError, "does not belong"):
            workflow.features("M3")

    def test_mature_row_needs_label_rank_and_exit_by_cutoff(self):
        cutoff = pd.Timestamp("2020-01-31")
        late = pd.Timestamp("2020-02-03")
        rows = pd.DataFrame({
            "eligible": [True, True, True, True, False, True],
            "target_rank": [.1, .2, .3, .4, .5, None],
            "label_known_date": [cutoff, late, cutoff, cutoff, cutoff, cutoff],
            "rank_known_date": [cutoff, cutoff, late, cutoff, cutoff, cutoff],
            "exit_date": [cutoff, cutoff, cutoff, late, cutoff, cutoff],
        })
        self.assertEqual(_mature(rows, cutoff).index.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
