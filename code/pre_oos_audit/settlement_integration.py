"""Resolve the 14G evidence release without granting permission to replay it."""

from pathlib import Path, PurePosixPath

from portfolio_fe.data import file_sha256
from portfolio_fe.pipeline import read_json


DECISION = "2-T1-01-14FG"
FORMAL_SCOPE = "05_formal_candidate_events_only"
INTEGRATION_RULES = {
    "decision": DECISION,
    "locked_terminal_value": True,
    "theoretical_fractional_shares": True,
}
INPUT_KEYS = (
    "overlay", "reconciliation", "historical_overlay", "verification_manifest",
    "dictionary", "source_register",
)


def _checked_reference(reference, root):
    name = reference.get("path") if isinstance(reference, dict) else None
    relative = PurePosixPath(name) if isinstance(name, str) else PurePosixPath()
    if (not relative.parts or relative.is_absolute() or ".." in relative.parts
            or "\\" in name or ":" in name or relative.as_posix() != name):
        raise ValueError("Integrated settlement references must be canonical project paths")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != reference.get("sha256"):
        raise ValueError(f"Changed or missing integrated settlement input: {relative}")
    return path


def integrated_evidence_paths(policy, root, *, formal):
    """Return exact dependent inputs for the requested scope, without parsing event rows."""
    controls = policy.get("integration_controls")
    reviewed = policy.get("reviewed_integrated_evidence")
    candidate = policy.get("integration_binding_candidate")
    if controls is None and reviewed is None and candidate is None:
        return {}

    activation = "reviewed_formal" if formal else "development_candidate"
    if not isinstance(controls, dict) or controls.get("activation") != activation:
        raise ValueError(f"Integrated settlement requires {activation} activation")
    if (controls.get("decision") != DECISION or controls.get("locked_terminal_value") is not True
            or controls.get("theoretical_fractional_shares") is not True):
        raise ValueError("Integrated settlement controls do not match the research decision")
    if policy.get("reviewed_event_overlay") is not None:
        raise ValueError("Integrated evidence cannot be combined with the legacy reviewed event overlay")
    if not formal and reviewed is not None:
        raise ValueError("Development candidate cannot declare a formal evidence binding")
    if formal and candidate is not None and candidate != reviewed:
        raise ValueError("Reviewed integration binding differs from its declared candidate")

    root = Path(root).resolve()
    binding = _checked_reference(reviewed if formal else candidate, root)
    record = read_json(binding)
    inputs = record.get("inputs")
    if (record.get("schema_version") != 1 or record.get("scope") != FORMAL_SCOPE
            or record.get("decision") != DECISION or not isinstance(inputs, dict) or set(inputs) != set(INPUT_KEYS)):
        raise ValueError("Invalid integrated event evidence binding schema")
    paths = {name: _checked_reference(inputs[name], root) for name in INPUT_KEYS}
    if len(set(paths.values()) | {binding}) != len(INPUT_KEYS) + 1:
        raise ValueError("Integrated settlement references must identify distinct inputs")
    return {"binding": binding, **paths}


def load_bound_events(paths):
    """Read distinct official-event evidence after the caller has checked its scope and pins."""
    from portfolio_fe.settlement_integration_evidence import load_integrated_evidence

    return load_integrated_evidence(
        paths["overlay"], paths["reconciliation"], baseline_path=paths["historical_overlay"],
        manifest_path=paths["verification_manifest"], source_register_path=paths["source_register"],
    )
