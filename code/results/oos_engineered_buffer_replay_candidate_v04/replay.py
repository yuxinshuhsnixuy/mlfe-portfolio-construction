"""Audit the fixed Engineered 8 Buffer Zone candidate or run it after approval."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.backtest import run_backtest
from portfolio_fe.replay_checkpoints import LEDGER_FILES, _artifact_hashes, _calendar, _csv_bytes, _fingerprint, _keys
from portfolio_fe.settlement_v2 import EVENT_LEDGER_COLUMNS
from pre_oos_audit.replay import audited_path
from results.oos_engineered_top50_replay_candidate_v04 import replay as strict
from results.oos_engineered_top50_replay_candidate_v04.comparison import load_ledger

from .comparison import compare_buffer_ledgers


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path("results/oos_engineered_buffer_replay_candidate_v04")
SPEC = CANDIDATE_DIR / "replay_spec.json"
MODELS = strict.MODELS
FEES = strict.FEES
RETAIN = (60, 80)
KEY = strict.KEY
TOP_N = strict.TOP_N
FALLBACK = strict.FALLBACK
MODE = strict.MODE
SCENARIO = strict.SCENARIO
MAIN_FEE = strict.MAIN_FEE
ANALYSIS = strict.ANALYSIS
RELEASE_DIR = strict.RELEASE_DIR
CORE_SCOPE = strict.CORE_SCOPE
BUFFER_FILES = (LEDGER_FILES - {"targets.csv"}) | {"decisions.csv"}
PATH_SCHEMA = "formal-engineered-buffer-path-v1"
BASELINE_SUMMARIES = {"paired_top50_monthly.csv", "paired_top50_summary.csv", "paired_top50_5bps.csv"}
BASELINE_RECEIPT_FIELDS = {"approval_id", "approval_sha256", "review_sha256"}
INPUT_NAMES = {"strict_spec", "strict_50_50_completion", "engineered_addendum", "buffer_readiness"}

check = strict.check
digest_file = strict.digest_file
source_path = strict.source_path
read_record = strict.read_record
write_record = strict.write_record
canonical_json = strict.canonical_json
output_directory = strict.output_directory


def _frame_digest(frame):
    return sha256(_csv_bytes(frame)).hexdigest()


def _pool_calendar_digests(pool, schedule):
    return _frame_digest(_keys(pool).sort_values(KEY)), _frame_digest(_calendar(schedule))


def specification(root):
    spec, digest = read_record(source_path(root, SPEC.as_posix()))
    check(type(spec.get("schema_version")) is int and spec["schema_version"] == 1
          and spec.get("scope") == CORE_SCOPE and spec.get("retain_limits") == list(RETAIN)
          and set(spec.get("inputs", {})) == INPUT_NAMES, "Invalid Buffer replay specification.")
    return spec, digest


def _checked_inputs(root, spec):
    paths = {}
    for name, ref in spec["inputs"].items():
        path = source_path(root, ref["path"])
        check(digest_file(path) == ref["sha256"], f"Changed sealed Buffer input: {ref['path']}")
        paths[name] = path
    return paths


def verify_baseline_ledgers(root, manifest_path, expected_sha256, strict_binding, pool, schedule):
    """Verify the prior formal E 50/50 seal and its twelve read-only paths."""
    manifest, _ = read_record(manifest_path, expected_sha256)
    baseline = manifest_path.parent
    lineage = manifest["binding"]
    inputs_match = {key: value for key, value in lineage.items() if key not in BASELINE_RECEIPT_FIELDS}
    check(manifest["stage"] == "complete_engineered_top50_equal_replay"
          and baseline.relative_to(root).as_posix() == strict_binding["output_dir"]
          and canonical_json(inputs_match) == canonical_json(strict_binding)
          and BASELINE_RECEIPT_FIELDS <= set(lineage)
          and lineage["approval_id"] == "2-T1-01-E-01-REPLAY-EQUAL"
          and strict.HASH.fullmatch(lineage["approval_sha256"]) and strict.HASH.fullmatch(lineage["review_sha256"]),
          "The strict E replay seal is for a different forecasting, market, calendar or policy binding.")
    ledgers = {(model, fee): baseline / "runs" / model / f"{fee}bps" / SCENARIO
               for model in MODELS for fee in FEES}
    expected_files = BASELINE_SUMMARIES | {
        (folder / name).relative_to(baseline).as_posix()
        for folder in ledgers.values() for name in {*LEDGER_FILES, "manifest.json"}
    }
    artifacts = manifest["artifact_sha256"]
    check(set(artifacts) == expected_files, "Strict E replay does not contain the twelve sealed paths and summary tables.")
    for relative, expected in artifacts.items():
        path = source_path(root, (baseline / relative).relative_to(root).as_posix())
        check(digest_file(path) == expected, f"Changed strict E replay artifact: {relative}")
    pool_sha, calendar_sha = _pool_calendar_digests(pool, schedule)
    verified = {}
    for (model, fee), folder in ledgers.items():
        relative = folder.relative_to(baseline).as_posix()
        path_manifest, _ = read_record(folder / "manifest.json", artifacts[f"{relative}/manifest.json"])
        path_binding = path_manifest["binding"]
        expected = {
            "request_sha256": _fingerprint(lineage), "model_id": model, "fee_bps": fee,
            "pool": "full", "training_scheme": "fixed", "weighting_scheme": "equal",
            "scenario": SCENARIO, "fallback_delret": FALLBACK, "pool_keys_sha256": pool_sha,
            "calendar_sha256": calendar_sha,
            **{key: strict_binding[key] for key in (
                "predictions_sha256", "market_sha256", "settlement_sha256", "policy_sha256",
            )},
        }
        audit = path_manifest["audit"]
        check(path_manifest["schema"] == "formal-replay-path-v2"
              and all(path_binding.get(key) == value for key, value in expected.items())
              and path_manifest["artifact_sha256"] == {name: artifacts[f"{relative}/{name}"] for name in LEDGER_FILES}
              and path_binding["target_contents_sha256"] == artifacts[f"{relative}/targets.csv"]
              and audit.get("fee_bps") == fee and audit.get("scenario") == SCENARIO
              and type(audit.get("verified_months")) is int
              and audit["verified_months"] == (22 if model == "E2" else len(schedule)),
              f"Strict E path identity or certified coverage differs: {relative}")
        verified[model, fee] = (folder, path_manifest, artifacts[f"{relative}/manifest.json"])
    return verified


def _audit(root, spec, spec_sha):
    paths = _checked_inputs(root, spec)
    strict_spec, strict_spec_sha = strict.specification(root)
    check(paths["strict_spec"] == root / strict.SPEC
          and strict_spec_sha == spec["inputs"]["strict_spec"]["sha256"],
          "The source and preflight specification differ from the reviewed strict replay.")
    strict_binding, context = strict._audit(root, strict_spec, strict_spec_sha)
    _, pool, schedule, *_ = context
    baseline = verify_baseline_ledgers(
        root, paths["strict_50_50_completion"], spec["inputs"]["strict_50_50_completion"]["sha256"],
        strict_binding, pool, schedule,
    )
    own_sources = [SPEC, *(CANDIDATE_DIR / item for item in ("replay.py", "comparison.py"))]
    source_sha = dict(strict_binding["source_sha256"])
    for name in [*own_sources, strict.SPEC]:
        relative = name.as_posix()
        source_sha[relative] = digest_file(source_path(root, relative))
    binding = {
        "scope": CORE_SCOPE, "analysis": ANALYSIS, "spec_sha256": spec_sha,
        "source_sha256": source_sha, "strict_preflight_sha256": _fingerprint(strict_binding),
        "packages": strict_binding["packages"], "output_dir": spec["output_dir"], "inputs": spec["inputs"],
        "consumption_binding": strict_binding["consumption_binding"],
        "models": list(MODELS), "training_scheme": "fixed", "weighting_scheme": "equal",
        "eligible_stock_months": len(pool), "execution_calendar": strict_binding["execution_calendar"],
        "engineered_forecast_key_sha256": strict_binding["engineered_forecast_key_sha256"],
        "top_n": TOP_N, "baseline_retain_n": TOP_N, "retain_limits": list(RETAIN), "primary_retain_n": 80,
        "fees_bps": list(FEES), "main_fee_bps": MAIN_FEE, "planned_buffer_paths": len(MODELS) * len(FEES) * len(RETAIN),
        **{key: strict_binding[key] for key in (
            "settlement_mode", "scenario", "fallback_delret", "predictions_sha256", "market_sha256",
            "market_paths", "policy_sha256", "settlement_sha256",
        )},
        "baseline_paths": {
            folder.relative_to(root).as_posix(): {
                "manifest_sha256": manifest_sha,
                "verified_months": manifest["audit"]["verified_months"],
                "first_unverified_date": manifest["audit"]["first_unverified_date"],
            }
            for folder, manifest, manifest_sha in baseline.values()
        },
    }
    return binding, (context, baseline)


def audit_inputs(root):
    """Run read-only provenance and calendar checks without replaying E holdings."""
    root = root.resolve()
    return _audit(root, *specification(root))[0]


def ranked_inputs(forecasts, pool, schedule):
    """Keep all eligible fixed scores so the core can decide each path's holdings."""
    check(set(forecasts) == set(strict.PREDICTION_COLUMNS)
          and np.isfinite(forecasts.prediction.to_numpy(float)).all(), "Invalid fixed forecasts.")
    strict._check_forecast_keys(forecasts, pool, schedule, MODELS, strict.FIT_DATE)
    return {
        model: forecasts.loc[forecasts.model_id.eq(model), [*KEY, "prediction"]]
        .sort_values(KEY, ignore_index=True)
        for model in MODELS
    }


def bind_buffer_path(model, retain_n, fee, ranked, pool, schedule, request):
    check(model in MODELS and type(retain_n) is int and retain_n in RETAIN and fee in FEES,
          "Unsupported Buffer model, retention threshold or fee.")
    check(set(ranked) == {*KEY, "prediction"} and np.isfinite(ranked.prediction.to_numpy(float)).all()
          and strict._key_index(ranked).equals(strict._key_index(pool)),
          "Buffer path requires the complete, unique and finite ranked pool.")
    check(set(pool.signal_date) == set(schedule.signal_date) and not schedule.signal_date.duplicated().any()
          and pool.groupby("signal_date").size().ge(TOP_N).all(),
          "Each scheduled signal month needs at least 50 eligible stocks.")
    pool_sha, calendar_sha = _pool_calendar_digests(pool, schedule)
    return {
        "request_sha256": _fingerprint(request), "model_id": model, "retain_n": retain_n,
        "top_n": TOP_N, "fee_bps": fee, "training_scheme": "fixed", "weighting_scheme": "equal",
        "pool": "full", "pool_keys_sha256": pool_sha, "calendar_sha256": calendar_sha,
        "ranked_input_sha256": _frame_digest(ranked.sort_values(KEY)), "scenario": SCENARIO, "fallback_delret": FALLBACK,
        **{key: request[key] for key in ("predictions_sha256", "market_sha256", "settlement_sha256", "policy_sha256")},
    }


def _read_verified_path(folder, expected_binding):
    check(not (folder / "manifest.json").is_symlink()
          and {path.name for path in folder.iterdir()} == BUFFER_FILES | {"manifest.json"},
          f"Incomplete or unexpected Buffer path inventory: {folder}")
    manifest, manifest_sha = read_record(folder / "manifest.json")
    check(manifest["schema"] == PATH_SCHEMA and manifest["binding"] == expected_binding,
          f"Buffer path input binding differs: {folder}")
    audit = manifest["audit"]
    check(audit.get("fee_bps") == expected_binding["fee_bps"]
          and audit.get("scenario") == expected_binding["scenario"]
          and audit.get("retain_n") == expected_binding["retain_n"]
          and type(audit.get("verified_months")) is int and "first_unverified_date" in audit,
          f"Buffer path audit is incomplete: {folder}")
    check(manifest["artifact_sha256"] == _artifact_hashes(folder, BUFFER_FILES),
          f"Buffer path artifact differs from its seal: {folder}")
    return manifest, manifest_sha


def verify_path(folder, expected_binding):
    return _read_verified_path(folder, expected_binding)[0]


def _verify_staged_publication(staging, expected):
    """Check the complete tree against digests captured before publication."""
    files, directories = {}, set()
    for path in staging.rglob("*"):
        relative = path.relative_to(staging).as_posix()
        check(not path.is_symlink() and path.resolve() == path,
              f"Redirected staged Buffer publication entry: {relative}")
        if path.is_dir():
            directories.add(relative)
        else:
            check(path.is_file(), f"Invalid staged Buffer publication entry: {relative}")
            files[relative] = path
    expected_directories = {parent.as_posix() for name in expected for parent in Path(name).parents if parent.parts}
    missing = sorted((set(expected) - files.keys()) | (expected_directories - directories))
    extra = sorted((files.keys() - expected.keys()) | (directories - expected_directories))
    check(not missing and not extra, f"Staged Buffer publication inventory differs. Missing {missing}. Unexpected {extra}.")
    for name, pin in sorted(expected.items()):
        check(digest_file(files[name]) == pin, f"Staged Buffer artifact changed before publication: {name}")


def _publish_path(folder, ranked, schedule, engine, binding):
    if folder.exists():
        return verify_path(folder, binding)
    retain_n, fee = binding["retain_n"], binding["fee_bps"]
    result = run_backtest(ranked, schedule, engine, cost_bps=fee, fallback_delret=FALLBACK,
                          buffer_limit=retain_n, top_n=TOP_N)
    audit = {"scenario": SCENARIO, "fee_bps": fee, "retain_n": retain_n,
             **audited_path(result, fee, SCENARIO)}
    check(result.decisions is not None and not result.decisions.empty, "Buffer path is missing close decisions.")
    settlement = pd.DataFrame(columns=EVENT_LEDGER_COLUMNS) if result.settlement is None else result.settlement
    frames = {
        "daily.csv": result.daily, "monthly.csv": result.monthly, "holdings.csv": result.holdings,
        "trades_and_events.csv": result.ledger, "settlement.csv": settlement, "decisions.csv": result.decisions,
    }
    with output_directory(folder) as stage:
        for name, frame in frames.items():
            (stage / name).write_bytes(_csv_bytes(frame))
        write_record(stage / "manifest.json", {
            "schema": PATH_SCHEMA, "binding": binding, "audit": audit,
            "artifact_sha256": _artifact_hashes(stage, BUFFER_FILES),
        })
    return verify_path(folder, binding)


def replay_ledgers(output, rankings, pool, schedule, engine, binding):
    """Simulate twelve new books at each retention threshold, from unit NAV."""
    check(set(rankings) == set(MODELS), "Expected exactly E1, E2 and E3 ranked books.")
    folders = {}
    for model in MODELS:
        for retain_n in RETAIN:
            for fee in FEES:
                folder = Path(output) / "runs" / model / f"50_{retain_n}" / f"{fee}bps" / SCENARIO
                path_binding = bind_buffer_path(model, retain_n, fee, rankings[model], pool, schedule, binding)
                _publish_path(folder, rankings[model], schedule, engine, path_binding)
                folders[model, retain_n, fee] = folder
    return folders


def expected_record(stage, role, status, binding):
    return {"schema_version": 1, "stage": stage, "role": role, "status": status,
            "actions": ["replay_buffer"], "scope": CORE_SCOPE, "models": list(MODELS), "binding": binding}


def _authorization(root, approval, approval_sha256, review, output):
    approved_path = strict.scoped_path(root, approval, CANDIDATE_DIR / "approvals", "01 Buffer approval")
    review_path = strict.scoped_path(root, review, CANDIDATE_DIR / "reviews", "06 Buffer review")
    check(isinstance(approval_sha256, str) and strict.HASH.fullmatch(approval_sha256),
          "An independent 01 Buffer approval SHA-256 is required.")
    approved, approval_digest = read_record(approved_path, approval_sha256)
    check(set(approved) == strict.RECORD_FIELDS | {"approval_id", "output_dir", "review_sha256"},
          "Unexpected Buffer approval fields.")
    required = expected_record("authorize_engineered_buffer_replay", "01", "active", approved["binding"])
    check(canonical_json({key: approved[key] for key in required}) == canonical_json(required)
          and approved["output_dir"] == output and isinstance(approved["approval_id"], str)
          and approved["approval_id"].strip(), "01 approval does not cover this Buffer action, scope or output.")
    check(isinstance(approved["review_sha256"], str) and strict.HASH.fullmatch(approved["review_sha256"]),
          "01 approval must pin the independent 06 Buffer receipt.")
    reviewed, review_digest = read_record(review_path, approved["review_sha256"])
    required = expected_record("review_engineered_buffer_replay", "06", "passed", reviewed.get("binding"))
    check(canonical_json(reviewed) == canonical_json(required), "06 receipt does not cover this Buffer action.")
    return approved, approval_digest, reviewed, review_digest


def execute(root, *, output, approval, approval_sha256, review):
    root = root.resolve()
    spec, spec_sha = specification(root)
    run = strict.scoped_path(root, output, RELEASE_DIR, "Buffer output")
    relative = run.relative_to(root).as_posix()
    check(relative == spec["output_dir"], "Output differs from the proposed Buffer destination.")
    approved, approval_digest, reviewed, review_digest = _authorization(root, approval, approval_sha256, review, relative)
    binding, (context, baseline) = _audit(root, spec, spec_sha)
    check(canonical_json(approved["binding"]) == canonical_json(reviewed["binding"]) == canonical_json(binding),
          "01 approval or 06 receipt differs from the verified Buffer replay binding.")
    paths, pool, schedule, market_dir, policy, settle, history_path, *_ = context
    request = {**binding, "approval_id": approved["approval_id"], "approval_sha256": approval_digest,
               "review_sha256": review_digest}
    with output_directory(run) as staging:
        forecasts = strict._read_forecasts(paths["e_predictions"], expected_sha256=binding["predictions_sha256"])
        ranked = ranked_inputs(forecasts, pool, schedule)
        market = strict.load_market(market_dir, root=root, binding=binding, staging=staging)
        market = strict._checked_bundle(root, policy, market)
        market = strict.add_successor_history(market, strict.SealedFile(root, history_path, binding["settlement_sha256"]))
        evidence = strict.load_bound_events(settle, root=root, hashes=binding["settlement_sha256"])
        engine = strict.formal_engine(market, policy, mode=MODE, scenario=SCENARIO, integrated_evidence=evidence)
        folders = replay_ledgers(staging, ranked, pool, schedule, engine, request)
        buffers, artifacts = {}, {}
        for (model, retain_n, fee), folder in folders.items():
            path_binding = bind_buffer_path(model, retain_n, fee, ranked[model], pool, schedule, request)
            manifest, manifest_sha = _read_verified_path(folder, path_binding)
            buffers[model, retain_n, fee] = load_ledger(folder, manifest)
            path_prefix = folder.relative_to(staging).as_posix()
            artifacts[f"{path_prefix}/manifest.json"] = manifest_sha
            artifacts.update({f"{path_prefix}/{name}": pin for name, pin in manifest["artifact_sha256"].items()})
        baseline_monthly = {key: load_ledger(folder, manifest) for key, (folder, manifest, _) in baseline.items()}
        monthly, summary, coverage = compare_buffer_ledgers(buffers, baseline_monthly, schedule)
        tables = {
            "paired_buffer_monthly.csv": monthly.assign(analysis=ANALYSIS),
            "paired_buffer_summary.csv": summary.assign(analysis=ANALYSIS),
            "paired_buffer_5bps.csv": summary.loc[summary.fee_bps.eq(MAIN_FEE)].assign(analysis=ANALYSIS),
            "buffer_path_coverage.csv": coverage.assign(analysis=ANALYSIS),
        }
        for name, frame in tables.items():
            payload = _csv_bytes(frame)
            (staging / name).write_bytes(payload)
            artifacts[name] = sha256(payload).hexdigest()
        root_manifest = {
            "stage": "complete_engineered_buffer_equal_replay", "binding": request,
            "artifact_sha256": artifacts,
        }
        payload = (canonical_json(root_manifest) + "\n").encode("utf-8")
        (staging / "manifest.json").write_bytes(payload)
        manifest_sha = sha256(payload).hexdigest()
        _verify_staged_publication(staging, {**artifacts, "manifest.json": manifest_sha})
    return {"stage": "complete_engineered_buffer_equal_replay", "output": relative,
            "manifest_sha256": manifest_sha, "verified_buffer_paths": len(folders),
            "read_only_baseline_paths": len(baseline)}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit-inputs", help="Read-only provenance check of E inputs and the 50/50 ledger.")
    replay = commands.add_parser("replay-buffer", help="Run the separately authorized 50/80 and 50/60 paths.")
    for flag in ("output", "approval", "review"):
        replay.add_argument(f"--{flag}", type=Path, required=True)
    replay.add_argument("--approval-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit_inputs(ROOT) if args.action == "audit-inputs" else execute(
            ROOT, output=args.output, approval=args.approval, approval_sha256=args.approval_sha256, review=args.review,
        )
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
        parser.exit(2, f"Engineered Buffer replay entry rejected: {error}\n")


if __name__ == "__main__":
    main()
