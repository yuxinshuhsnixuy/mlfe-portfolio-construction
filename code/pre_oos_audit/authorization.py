"""Require a scoped 01 approval and a verified 06 review before formal execution."""

from hashlib import sha256
import json
from pathlib import Path
import re

from portfolio_fe.config import EXPERIMENTS, RAW_IDS
from portfolio_fe.data import REQUIRED_TABLES, file_sha256


ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = ROOT / "results/pre_oos_audit_v04"
RELEASE_PATH = Path("results/formal_oos_v04")
RECEIPT_NAME = "Pre_OOS_Review_Receipt.json"
COMPATIBILITY_ATTESTATION = "Archive_Source_Compatibility.json"
SCHEMA_VERSION = 2
PREREGISTRATION = Path("OOS_Preregistration_v1.md")
RANK_ADDENDUM = Path("OOS_Rank_Weight_Addendum.md")
SETTLEMENT_SPEC = Path("Settlement_Policy_v2.md")
SHA256 = re.compile(r"[0-9a-f]{64}")
RUNNABLE_STATES = {"READY", "READY WITH LIMITATIONS"}
REPLAY_ACTIONS = {"replay", "replay_rank_weight"}
ACTIONS = {"fit_fixed", "predict_fixed", "score_fixed", "annual"} | REPLAY_ACTIONS
MODEL_SCOPES = ("full", "core_only")


def fixed_models(model_scope):
    if model_scope not in MODEL_SCOPES:
        raise ValueError(f"Unknown registered model scope: {model_scope}")
    return tuple(model for model, spec in EXPERIMENTS.items() if model_scope == "full" or spec.pool == "full")


def reviewed_portfolio_paths(root):
    """Current portfolio code, excluding the separate Snapshot PIT research line."""
    return tuple(sorted(path for path in (root / "portfolio_fe").glob("*.py")
                        if not path.name.startswith("snapshot_pit_")))


def reviewed_source_paths(root):
    """Return current project source required in a 06 receipt."""
    return tuple(sorted({
        root / "pre_oos_audit/authorization.py",
        root / "team_integration/scripts/pca_audit.py",
        *reviewed_portfolio_paths(root),
        *(root / "pre_oos_audit").glob("*.py"),
    }))


def frozen_input_paths(root, model_scope="full"):
    """List shared formal inputs. Archive manifests additionally pin their artifacts."""
    from .manifests import ARCHIVES, CONFIG, FUNDAMENTALS, PCA_ACCEPTANCE, PHASE13_HASH_LIST, R1
    from portfolio_fe.valuation_validation import PROXY_FILE, TRACE_FILE

    models = set(fixed_models(model_scope))
    archives = [archive for archive in ARCHIVES.values() if models.intersection(archive.ids)]
    ordinary_inputs = {root / FUNDAMENTALS / name for name in (
        PROXY_FILE, TRACE_FILE, "model_pair_manifest.json", "compustat_sec_proxy_build_manifest.json",
        "fundamental_config.toml",
    )} if model_scope == "full" else set()
    return tuple(sorted({
        root / CONFIG, root / PCA_ACCEPTANCE, root / PHASE13_HASH_LIST,
        root / "results/delivery/Xinshu_Validation_r1.zip",
        *(root / R1 / name for name in ("panel_full.csv", "schedule.csv")),
        *(root / archive.prepared / "manifest.json" for archive in archives),
        *(root / archive.tuned / "manifest.json" for archive in archives),
        *ordinary_inputs,
        *(root / "handoff_xinshu/data" / f"{table}.csv.gz" for table in REQUIRED_TABLES),
    }))


def _valid_digest(digest):
    return isinstance(digest, str) and SHA256.fullmatch(digest) is not None


def _read_record(path):
    content = path.read_bytes()
    record = json.loads(content)
    if not isinstance(record, dict):
        raise ValueError(f"Formal approval and review records must be JSON objects: {path}")
    return record, sha256(content).hexdigest()


def _check_pinned(path, expected, description):
    if not _valid_digest(expected) or not path.is_file() or file_sha256(path) != expected:
        raise ValueError(f"The reviewed {description} changed or is missing: {path}")


def _relative(path, parent, description):
    path = Path(path).resolve()
    if path == parent or not path.is_relative_to(parent):
        raise ValueError(f"The {description} must be inside {parent}: {path}")
    return path.relative_to(parent).as_posix()


def _verify_hashes(root, expected, description, required=()):
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"The review receipt has no {description} hashes.")
    missing = {_relative(path, root, description) for path in required} - expected.keys()
    if missing:
        raise ValueError(f"The review receipt omits required {description}: {sorted(missing)}")
    for name, digest in expected.items():
        path = (root / name).resolve()
        if name != _relative(path, root, description):
            raise ValueError(f"Noncanonical {description} path in review receipt: {name}")
        _check_pinned(path, digest, description)


def _strings(values):
    if not isinstance(values, (list, tuple)) or not values:
        return False
    return all(isinstance(value, str) and bool(value.strip()) for value in values) and len(set(values)) == len(values)


def _check_scope(approval, action, run, root, models, model_scope, training_scheme, weighting_schemes, output_paths):
    batch_path = _relative(run, root, "batch path")
    if approval.get("batch_id") != run.name or approval.get("batch_path") != batch_path:
        raise ValueError("01 approval is bound to a different batch ID or canonical path.")
    if run.parent != (root / RELEASE_PATH).resolve():
        raise ValueError(f"Choose a separate child batch directory of {root / RELEASE_PATH}.")
    scopes = approval.get("action_scopes")
    if not isinstance(scopes, dict) or set(scopes) != set(approval["approved_actions"]):
        raise ValueError("Every approved action requires an explicit execution scope.")
    scope = scopes[action]
    if not isinstance(scope, dict):
        raise ValueError(f"Invalid action scope for {action!r}.")
    fixed = fixed_models(model_scope)
    if approval.get("model_scope", "full") != model_scope:
        raise ValueError("The requested model scope does not match the approved batch model scope.")
    allowed_models = set(RAW_IDS if action in {"annual", "replay_rank_weight"} else fixed)
    frozen_scheme = "annual" if action == "annual" else "fixed"
    frozen_weight = "rank" if action == "replay_rank_weight" else "equal"
    for name, requested, allowed in (
        ("models", tuple(models), allowed_models),
        ("weighting_schemes", tuple(weighting_schemes), {frozen_weight}),
    ):
        granted = scope.get(name)
        if not _strings(requested) or not _strings(granted) or set(requested) != set(granted) or set(requested) != allowed:
            raise ValueError(f"The requested {name} do not match the approved and frozen {action!r} scope.")
    if training_scheme != frozen_scheme or scope.get("training_scheme") != training_scheme:
        raise ValueError(f"The requested training scheme does not match the approved and frozen {action!r} scope.")
    output_paths = tuple(output_paths)
    for path in output_paths:
        _relative(path, run, "formal output path")
    outputs = tuple(_relative(path, root, "formal output path") for path in output_paths)
    granted = scope.get("output_paths")
    if not _strings(outputs) or not _strings(granted) or set(outputs) != set(granted):
        raise ValueError("The requested output paths do not match the approved canonical output paths.")
    return scope


def require_authorization(
    path: Path, review_dir: Path, action: str, *, run: Path, models, training_scheme: str,
    weighting_schemes=("equal",), output_paths, settlement_policy: Path | None = None,
    extra_inputs=(), model_scope="full", root: Path = ROOT,
) -> dict:
    """Verify an exact formal request before any fitting, projection or replay."""
    if not path.is_file():
        raise FileNotFoundError("The requested formal action requires a separate 01 approval record.")
    approval, approval_hash = _read_record(path)
    approved_actions = approval.get("approved_actions")
    if (
        approval.get("stage") != 14
        or approval.get("schema_version") != SCHEMA_VERSION
        or approval.get("status") != "active"
        or approval.get("approved_by") != "01 Master Plan"
        or not isinstance(approval.get("approval_reference"), str)
        or not approval["approval_reference"].strip()
        or not _strings(approved_actions)
        or not set(approved_actions) <= ACTIONS
        or action not in approved_actions
    ):
        raise ValueError(f"Active Phase 14B 01 approval does not authorize {action!r}.")

    root, run, review_dir = root.resolve(), run.resolve(), review_dir.resolve()
    scope = _check_scope(approval, action, run, root, models, model_scope, training_scheme, weighting_schemes, output_paths)
    receipt, receipt_hash = _read_record(review_dir / RECEIPT_NAME)
    if approval.get("review_receipt_sha256") != receipt_hash:
        raise ValueError("01 approval is bound to a different Phase 14 review receipt.")
    readiness = receipt.get("technical_readiness")
    if (
        receipt.get("stage") != 14 or receipt.get("schema_version") != SCHEMA_VERSION
        or not isinstance(readiness, dict) or readiness.get(action) not in RUNNABLE_STATES
    ):
        raise ValueError(f"The reviewed Phase 14B receipt does not designate {action!r} as runnable.")
    reviewed_scopes = receipt.get("model_scopes")
    if reviewed_scopes is not None or model_scope != "full":
        if (not isinstance(reviewed_scopes, dict) or not _strings(reviewed_scopes.get(action))
                or not set(reviewed_scopes[action]) <= set(MODEL_SCOPES) or model_scope not in reviewed_scopes[action]):
            raise ValueError(f"The independent receipt does not cover the {model_scope!r} model scope for {action!r}.")

    research = receipt.get("research_sha256", {})
    if not isinstance(research, dict):
        raise ValueError("The review receipt must bind the frozen research documents.")
    prereg_sha = research.get(PREREGISTRATION.as_posix())
    if approval.get("preregistration_sha256") != prereg_sha:
        raise ValueError("01 approval is bound to a different preregistration.")
    _check_pinned(root / PREREGISTRATION, prereg_sha, "preregistration")
    _check_pinned(root / SETTLEMENT_SPEC, research.get(SETTLEMENT_SPEC.as_posix()), "settlement specification")
    if action == "replay_rank_weight":
        addendum_sha = research.get(RANK_ADDENDUM.as_posix())
        if approval.get("rank_weight_addendum_sha256") != addendum_sha:
            raise ValueError("01 approval is bound to a different Rank Weight addendum.")
        _check_pinned(root / RANK_ADDENDUM, addendum_sha, "Rank Weight addendum")
    if action in REPLAY_ACTIONS:
        if settlement_policy is None:
            raise ValueError("Replay requires an explicitly approved settlement policy.")
        name = _relative(settlement_policy, root, "settlement policy")
        policies = receipt.get("replay_policy_sha256")
        policy_sha = policies.get(name) if isinstance(policies, dict) else None
        if scope.get("settlement_policy_sha256") != policy_sha:
            raise ValueError("Replay settlement policy does not match the approved and reviewed version.")
        _check_pinned(root / name, policy_sha, "replay policy")
    elif settlement_policy is not None:
        raise ValueError(f"{action!r} cannot authorize replay or select a settlement policy.")

    sources = receipt.get("source_sha256")
    inputs = receipt.get("input_sha256")
    artifacts = receipt.get("artifact_sha256")
    core_inputs = frozen_input_paths(root, model_scope)
    _verify_hashes(review_dir, artifacts, "review artifact")
    _verify_hashes(root, sources, "source", reviewed_source_paths(root))
    _verify_hashes(root, inputs, "input", (*core_inputs, *extra_inputs))
    core_names = tuple(_relative(path, root, "input") for path in core_inputs)
    lineage = {
        "batch_path": approval["batch_path"], "model_scope": model_scope,
        "source_sha256": sources, "preregistration_sha256": prereg_sha,
        "input_sha256": {name: inputs[name] for name in core_names},
    }
    compatibility = None
    if COMPATIBILITY_ATTESTATION in artifacts:
        compatibility, digest = _read_record(review_dir / COMPATIBILITY_ATTESTATION)
        if digest != artifacts[COMPATIBILITY_ATTESTATION]:
            raise ValueError("The reviewed archive source compatibility attestation changed.")
        lineage["archive_source_compatibility_sha256"] = digest
    lineage_hash = sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()
    return {**approval, "model_scope": model_scope, "authorization_sha256": approval_hash, "forecast_lineage_sha256": lineage_hash,
            "reviewed_input_sha256": inputs, "archive_source_compatibility": compatibility}


def require_reviewed_inputs(approval, paths, *, root=ROOT):
    """Check the policy's dependent files after its reviewed JSON has been parsed."""
    root = root.resolve()
    inputs = approval["reviewed_input_sha256"]
    for path in paths:
        name = _relative(path, root, "input")
        _check_pinned(root / name, inputs.get(name), "input")


def checkpoint_review_fields(approval):
    """Keep forecast seals stable when a later review adds replay-only evidence."""
    if "forecast_lineage_sha256" in approval:
        return {"forecast_lineage_sha256": approval["forecast_lineage_sha256"]}
    return {"review_receipt_sha256": approval["review_receipt_sha256"]}
