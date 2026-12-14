"""Exercise formal authorization using temporary synthetic records and inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portfolio_fe.config import EXPERIMENTS, RAW_IDS
from portfolio_fe.data import file_sha256
from portfolio_fe.pipeline import write_json

from pre_oos_audit.authorization import (
    COMPATIBILITY_ATTESTATION, PREREGISTRATION, RANK_ADDENDUM, RECEIPT_NAME, RELEASE_PATH, SCHEMA_VERSION, SETTLEMENT_SPEC,
    frozen_input_paths, require_authorization, reviewed_source_paths,
)


class SyntheticReview:
    def __init__(self, root):
        self.root = root.resolve()
        self.review = self.root / "review"
        self.receipt_path = self.review / RECEIPT_NAME
        self.approval_path = self.root / "approval.json"
        self.run = self.root / RELEASE_PATH / "synthetic_batch"
        self.source = self.root / "portfolio_fe" / "main.py"
        self.evidence = self.review / "audit.csv"
        self.policy = self.root / "policy.json"
        self.overlay = self.root / "events.csv"
        self.input = self.root / "configs" / "study.toml"
        self._materialize((self.source, self.evidence, self.policy, self.overlay))
        self._materialize(reviewed_source_paths(self.root))
        self._materialize(frozen_input_paths(self.root))
        research_docs = tuple(self.root / path for path in (PREREGISTRATION, RANK_ADDENDUM, SETTLEMENT_SPEC))
        self._materialize(research_docs)
        self.receipt = {
            "stage": 14, "schema_version": SCHEMA_VERSION,
            "technical_readiness": {action: "READY" for action in (
                "fit_fixed", "predict_fixed", "score_fixed", "replay", "replay_rank_weight", "annual",
            )},
            "artifact_sha256": {self.evidence.name: file_sha256(self.evidence)},
            "source_sha256": self.hashes(reviewed_source_paths(self.root)),
            "input_sha256": self.hashes([*frozen_input_paths(self.root), self.overlay]),
            "research_sha256": self.hashes(research_docs),
            "replay_policy_sha256": self.hashes((self.policy,)),
        }
        self.approval = {
            "stage": 14, "schema_version": SCHEMA_VERSION, "status": "active", "approved_by": "01 Master Plan",
            "approval_reference": "synthetic fixture", "batch_id": self.run.name,
            "batch_path": self.relative(self.run), "approved_actions": [], "action_scopes": {},
            "preregistration_sha256": file_sha256(self.root / PREREGISTRATION),
            "rank_weight_addendum_sha256": file_sha256(self.root / RANK_ADDENDUM),
        }

    @staticmethod
    def _materialize(paths):
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"synthetic fixture for {path.name}\n", encoding="utf-8")

    def relative(self, path):
        return path.relative_to(self.root).as_posix()

    def hashes(self, paths):
        return {self.relative(path): file_sha256(path) for path in paths}

    def grant(self, *actions):
        self.approval["approved_actions"] = list(actions)
        self.approval["action_scopes"] = {}
        for action in actions:
            request = self.request(action)
            self.approval["action_scopes"][action] = {
                "models": list(request["models"]), "training_scheme": request["training_scheme"],
                "weighting_schemes": list(request["weighting_schemes"]),
                "output_paths": [self.relative(path) for path in request["output_paths"]],
            }
            if request["settlement_policy"] is not None:
                self.approval["action_scopes"][action]["settlement_policy_sha256"] = file_sha256(self.policy)
        self.seal()

    def seal(self):
        write_json(self.receipt_path, self.receipt)
        self.approval["review_receipt_sha256"] = file_sha256(self.receipt_path)
        write_json(self.approval_path, self.approval)

    def request(self, action):
        output = {
            "fit_fixed": ("fits",), "predict_fixed": ("predictions",), "score_fixed": ("forecast_evaluation",),
            "replay": ("replay_v2",), "replay_rank_weight": ("replay_rank_weight_v2",),
            "annual": ("annual_checkpoints", "annual_predictions"),
        }[action]
        return {
            "run": self.run, "root": self.root, "output_paths": tuple(self.run / name for name in output),
            "models": RAW_IDS if action in {"annual", "replay_rank_weight"} else tuple(EXPERIMENTS),
            "training_scheme": "annual" if action == "annual" else "fixed",
            "weighting_schemes": ("rank",) if action == "replay_rank_weight" else ("equal",),
            "settlement_policy": self.policy if action in {"replay", "replay_rank_weight"} else None,
            "extra_inputs": (self.overlay,) if action in {"replay", "replay_rank_weight"} else (),
        }

    def authorize(self, action="fit_fixed", **changes):
        return require_authorization(self.approval_path, self.review, action, **{**self.request(action), **changes})


class ProductionAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture = SyntheticReview(Path(self.temp.name))
        self.fixture.grant("fit_fixed")

    def test_paused_and_empty_approval_and_legacy_approval_are_refused(self):
        updates = ({"status": "paused"}, {"approved_actions": []}, {"schema_version": 1}, {"status": None})
        for update in updates:
            with self.subTest(update=update):
                write_json(self.fixture.approval_path, {**self.fixture.approval, **update})
                with self.assertRaisesRegex(ValueError, "does not authorize"):
                    self.fixture.authorize()
        self.assertFalse(self.fixture.run.exists())

    def test_legacy_receipt_cannot_back_new_approval(self):
        self.fixture.receipt.pop("schema_version")
        self.fixture.seal()
        with self.assertRaisesRegex(ValueError, "does not designate"):
            self.fixture.authorize()

    def test_wrong_batch_and_noncanonical_approval_paths_are_refused(self):
        other = self.fixture.run.with_name("different_batch")
        with self.assertRaisesRegex(ValueError, "different batch"):
            self.fixture.authorize(run=other, output_paths=(other / "fits",))
        self.fixture.approval["batch_path"] = self.fixture.relative(other) + "/../" + self.fixture.run.name
        self.fixture.seal()
        with self.assertRaisesRegex(ValueError, "canonical path"):
            self.fixture.authorize()

    def test_normalized_cli_path_and_exact_output_scope(self):
        aliased = self.fixture.run.parent / "different_batch" / ".." / self.fixture.run.name
        result = self.fixture.authorize(run=aliased, output_paths=(aliased / "fits",))
        self.assertEqual(result["batch_path"], self.fixture.relative(self.fixture.run))
        with self.assertRaisesRegex(ValueError, "requested output paths"):
            self.fixture.authorize(output_paths=(self.fixture.run / "another_output",))
        with self.assertRaisesRegex(ValueError, "formal output path must be inside"):
            self.fixture.authorize(output_paths=(self.fixture.run.parent / "different_batch" / "fits",))

    def test_wrong_action_and_unapproved_annual_are_refused(self):
        for action in ("predict_fixed", "annual", "replay_rank_weight"):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "does not authorize"):
                self.fixture.authorize(action)

    def test_wrong_models_weighting_and_training_schemes_are_refused(self):
        changes = ({"models": ("M1",)}, {"weighting_schemes": ("rank",)}, {"training_scheme": "annual"})
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "approved and frozen"):
                self.fixture.authorize(**change)
        self.fixture.grant("annual")
        self.assertEqual(self.fixture.authorize("annual")["approved_actions"], ["annual"])
        with self.assertRaisesRegex(ValueError, "approved and frozen"):
            self.fixture.authorize("annual", training_scheme="fixed")

    def test_modified_receipt_and_reviewed_source_or_input_are_refused(self):
        self.fixture.receipt_path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different Phase 14 review receipt"):
            self.fixture.authorize()
        self.fixture.seal()
        self.fixture.input.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed input changed"):
            self.fixture.authorize()
        self.fixture._materialize((self.fixture.input,))
        self.fixture.source.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed source changed"):
            self.fixture.authorize()

    def test_required_source_and_input_entries_cannot_be_omitted(self):
        entry = self.fixture.relative(self.fixture.source)
        digest = self.fixture.receipt["source_sha256"].pop(entry)
        self.fixture.seal()
        with self.assertRaisesRegex(ValueError, "omits required source"):
            self.fixture.authorize()
        self.fixture.receipt["source_sha256"][entry] = digest
        self.fixture.receipt["input_sha256"].pop(self.fixture.relative(self.fixture.input))
        self.fixture.seal()
        with self.assertRaisesRegex(ValueError, "omits required input"):
            self.fixture.authorize()

    def test_replay_needs_exact_policy_and_reviewed_extra_inputs(self):
        f = self.fixture
        f.grant("replay")
        self.assertEqual(f.authorize("replay")["approved_actions"], ["replay"])
        with self.assertRaisesRegex(ValueError, "explicitly approved settlement policy"):
            f.authorize("replay", settlement_policy=None)
        with self.assertRaisesRegex(ValueError, "does not match the approved and reviewed version"):
            f.authorize("replay", settlement_policy=f.root / "other-policy.json")
        with self.assertRaisesRegex(ValueError, "omits required input"):
            f.authorize("replay", extra_inputs=(f.root / "different-events.csv",))
        f.policy.write_text("new", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed replay policy changed"):
            f.authorize("replay")

    def test_preregistration_and_rank_weight_addendum_are_pinned(self):
        f = self.fixture
        f.grant("replay_rank_weight")
        self.assertEqual(f.authorize("replay_rank_weight")["approved_actions"], ["replay_rank_weight"])
        (f.root / RANK_ADDENDUM).write_text("new", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed Rank Weight addendum changed"):
            f.authorize("replay_rank_weight")
        (f.root / PREREGISTRATION).write_text("new", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed preregistration changed"):
            f.authorize("replay_rank_weight")

    def test_reissued_approval_and_settlement_only_review_preserve_forecast_lineage(self):
        f = self.fixture
        initial = f.authorize()
        f.overlay.write_text("updated settlement evidence", encoding="utf-8")
        f.receipt["input_sha256"].update(f.hashes([f.overlay]))
        f.approval["approval_reference"] = "synthetic staged release"
        f.grant("predict_fixed", "score_fixed", "replay")
        predict = f.authorize("predict_fixed")
        score = f.authorize("score_fixed")
        replay = f.authorize("replay")
        self.assertNotEqual(initial["review_receipt_sha256"], predict["review_receipt_sha256"])
        self.assertNotEqual(initial["authorization_sha256"], predict["authorization_sha256"])
        for approval in (predict, score, replay):
            self.assertEqual(initial["forecast_lineage_sha256"], approval["forecast_lineage_sha256"])
        self.assertFalse(f.run.exists())

    def test_compatibility_decision_is_verified_and_bound_to_forecast_lineage(self):
        f = self.fixture
        before = f.authorize()
        decision = {"stage": 14, "reviewed_by": "06", "decision": "synthetic-compatible"}
        artifact = f.review / COMPATIBILITY_ATTESTATION
        write_json(artifact, decision)
        f.receipt["artifact_sha256"][artifact.name] = file_sha256(artifact)
        f.seal()
        after = f.authorize()
        self.assertEqual(after["archive_source_compatibility"], decision)
        self.assertNotEqual(before["forecast_lineage_sha256"], after["forecast_lineage_sha256"])
        write_json(artifact, {**decision, "decision": "changed"})
        with self.assertRaisesRegex(ValueError, "review artifact changed"):
            f.authorize()


if __name__ == "__main__":
    unittest.main()
