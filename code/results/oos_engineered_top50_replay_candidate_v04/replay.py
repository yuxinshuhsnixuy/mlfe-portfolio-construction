"""Read-only audit or separately authorized Engineered 8 strict Top 50 replay."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from portfolio_fe.backtest import build_targets
from portfolio_fe.config import StudyConfig
from portfolio_fe.data import _load_table, identify_tables, load_market as _core_load_market
from portfolio_fe.metrics import FORECAST_KEYS as KEY, HOLDING_KEYS as HOLD
from portfolio_fe.models import PREDICTION_COLUMNS
from portfolio_fe.pipeline import output_directory
from portfolio_fe.rank_weight import TOP_N
from portfolio_fe.replay_checkpoints import LEDGER_FILES, bind_path
from portfolio_fe.settlement import add_successor_history as _core_add_successor_history
from portfolio_fe.settlement_integration_evidence import load_integrated_evidence
from portfolio_fe.settlement_v2 import formal_engine
from pre_oos_audit.leakage import read_panel
from pre_oos_audit.replay import _checked_bundle, archived_input_dir, coverage, run_path, stage13_source, test_schedule
from pre_oos_audit.settlement_integration import integrated_evidence_paths
from results.oos_engineered_fixed_fit_candidate_v04.fit_fixed import (
    CORE_SCOPE, HASH, RECORD_FIELDS, RELEASE_DIR, canonical_json, check, digest_file, read_record,
    sample_hash, scoped_path, source_path, write_record as write_record,
)

from .comparison import FEES, PAIRS, compare_ledgers, load_ledger, verify_raw_ledgers


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path("results/oos_engineered_top50_replay_candidate_v04")
SPEC = CANDIDATE_DIR / "replay_spec.json"
MODELS = tuple(engineered for engineered, _ in PAIRS)
RAW_MODELS = tuple(raw for _, raw in PAIRS)
FIT_DATE = "2020-01-31"
MODE = "research_v2"
SCENARIO = "base"
FALLBACK = -0.30
MAIN_FEE = 5
ANALYSIS = "secondary_course_analysis"
CONSUMPTION_BINDING = "verified_consumed_bytes_v1"
INPUT_NAMES = {
    "e_predictions", "e_manifest", "e_external_receipt", "raw_predictions", "raw_prediction_manifest",
    "raw_completion", "core_replay_review", "policy", "prepared_manifest", "prepared_panel",
    "prepared_schedule", "engineered_schedule", "preregistration", "engineered_addendum",
}


def _key_index(frame):
    keys = frame[KEY]
    check(not keys.isna().any().any() and not keys.duplicated().any()
          and pd.api.types.is_integer_dtype(keys.permno) and keys.permno.gt(0).all(),
          "Invalid or repeated stock-month keys.")
    return pd.MultiIndex.from_frame(keys).sort_values()


def _check_forecast_keys(forecasts, pool, schedule, models, fit_date):
    check(set(forecasts.model_id) == set(models)
          and forecasts.split.eq("test").all() and forecasts.training_scheme.eq("fixed").all()
          and forecasts.fit_date.eq(pd.Timestamp(fit_date)).all(), "Invalid fixed-test forecast metadata or model set.")
    expected = _key_index(pool)
    check(set(pool.signal_date) == set(schedule.signal_date) and not schedule.signal_date.duplicated().any()
          and pool.groupby("signal_date").size().ge(TOP_N).all(),
          "Eligible pool does not span the execution calendar with at least 50 stocks per month.")
    for model, arm in forecasts.groupby("model_id", sort=False):
        check(_key_index(arm).equals(expected), f"Prediction keys differ from the eligible pool: {model}.")


def strict_targets(forecasts, pool, schedule, fit_date=FIT_DATE):
    """Use the core Top 50 selection, including ascending PERMNO for score ties."""
    check(set(forecasts) == set(PREDICTION_COLUMNS) and np.isfinite(forecasts.prediction.to_numpy(float)).all(),
          "Unexpected forecast columns or nonfinite scores.")
    _check_forecast_keys(forecasts, pool, schedule, MODELS, fit_date)
    return {
        model: build_targets(forecasts.loc[forecasts.model_id.eq(model), [*KEY, "prediction"]],
                             top_n=TOP_N, weighting="equal")
        for model in MODELS
    }


def replay_ledgers(output, targets, pool, schedule, engine, binding):
    """Start each model/fee book at unit NAV; emit only standard core ledgers."""
    check(set(targets) == set(MODELS), "Expected exactly the three Engineered target books.")
    folders = {}
    for model in MODELS:
        frame = targets[model]
        check(set(frame) == {*KEY, "target_weight"} and not frame.duplicated(KEY).any()
              and set(frame.signal_date) == set(schedule.signal_date)
              and frame.groupby("signal_date").size().eq(TOP_N).all()
              and frame.target_weight.eq(1 / TOP_N).all(),
              f"Target book is not complete strict Top 50 equal weight: {model}.")
        for fee in FEES:
            folder = Path(output) / "runs" / model / f"{fee}bps" / SCENARIO
            path_binding = bind_path(
                model_id=model, training_scheme="fixed", weighting_scheme="equal", pool="full",
                pool_keys=pool, schedule=schedule, targets=frame,
                predictions_sha256=binding["predictions_sha256"], market_sha256=binding["market_sha256"],
                settlement_sha256=binding["settlement_sha256"], policy_sha256=binding["policy_sha256"],
                fee_bps=fee, scenario=SCENARIO, fallback=FALLBACK, request=binding,
            )
            run_path(folder, frame, schedule, engine, fee, SCENARIO, FALLBACK, binding=path_binding)
            folders[model, fee] = folder
    return folders


def specification(root):
    spec, digest = read_record(source_path(root, SPEC.as_posix()))
    check(type(spec.get("schema_version")) is int and spec["schema_version"] == 1
          and spec["scope"] == CORE_SCOPE and spec["model_pairs"] == dict(PAIRS)
          and set(spec["inputs"]) == INPUT_NAMES, "Invalid Top 50 replay specification.")
    return spec, digest


def _checked_inputs(root, spec):
    paths = {}
    for name, ref in spec["inputs"].items():
        file = source_path(root, ref["path"])
        check(digest_file(file) == ref["sha256"], f"Changed sealed input: {ref['path']}")
        paths[name] = file
    return paths


def _committed_bytes(path, expected_sha256):
    content = path.read_bytes()
    check(sha256(content).hexdigest() == expected_sha256, f"Consumed input differs from its seal: {path}")
    return content


def _read_forecasts(path, *, expected_sha256, keys_only=False):
    columns = [field for field in PREDICTION_COLUMNS if field != "prediction"] if keys_only else PREDICTION_COLUMNS
    source = BytesIO(_committed_bytes(path, expected_sha256))
    return pd.read_csv(source, usecols=columns, parse_dates=["signal_date", "fit_date"],
                       date_format="%Y-%m-%d", float_precision="round_trip")


@dataclass(frozen=True)
class SealedFile:
    root: Path
    path: Path
    hashes: dict[str, str]

    def digest(self):
        relative = self.path.relative_to(self.root).as_posix()
        check(relative in self.hashes, f"Consumed input is outside the sealed inventory: {relative}")
        return self.hashes[relative]


def _snapshot_market_file(source, target, expected_sha256):
    # Retain the actual bytes and filename suffix for the core CSV/parquet readers.
    digest = sha256()
    with source.open("rb") as original, target.open("xb") as snapshot:
        for block in iter(lambda: original.read(1024 * 1024), b""):
            digest.update(block)
            snapshot.write(block)
    check(digest.hexdigest() == expected_sha256, f"Consumed market input differs from its seal: {source}")


def load_market(directory, *, root, binding, staging):
    """Feed the core loader only the snapshots whose bytes match the signed market inputs."""
    approved_paths = binding["market_paths"]
    hashes = binding["market_sha256"]
    paths = identify_tables(directory)
    check(set(approved_paths) == set(hashes)
          and {name: path.relative_to(root).as_posix() for name, path in paths.items()} == approved_paths,
          "Consumed market inventory differs from its seal.")
    with TemporaryDirectory(prefix=".market-inputs-", dir=staging) as temporary:
        snapshot = Path(temporary)
        for name, relative in approved_paths.items():
            original = source_path(root, relative)
            _snapshot_market_file(original, snapshot / original.name, hashes[name])
        market = _core_load_market(snapshot)
    return replace(market, paths=paths)


def add_successor_history(market, source):
    """Parse the same successor-history bytes that were verified."""
    content = _committed_bytes(source.path, source.digest())
    return _core_add_successor_history(market, BytesIO(content))


def load_bound_events(paths, *, root, hashes):
    """Require the signed digest for every byte buffer parsed by the evidence loader."""
    consumed = [paths[name] for name in ("overlay", "reconciliation", "historical_overlay",
                                         "verification_manifest", "source_register")]
    expected = {path.name: SealedFile(root, path, hashes).digest() for path in consumed}
    return load_integrated_evidence(
        paths["overlay"], paths["reconciliation"], baseline_path=paths["historical_overlay"],
        manifest_path=paths["verification_manifest"], source_register_path=paths["source_register"],
        expected_hashes=expected,
    )


def _prediction_identity(paths, pins):
    e, raw, receipt = (
        read_record(paths[name], pins[name])[0] for name in ("e_manifest", "raw_prediction_manifest", "e_external_receipt")
    )
    check(e["stage"] == receipt["stage"] == "complete_predict_fixed"
          and receipt["manifest_sha256"] == pins["e_manifest"]
          and e["predictions_sha256"] == receipt["predictions_sha256"] == pins["e_predictions"]
          and e["artifact_sha256"] == {"predictions.csv": pins["e_predictions"]}
          and all(e["identity"][field] == receipt[field] for field in ("approval_id", "approval_sha256", "review_sha256"))
          and e["prediction_rows_by_model"] == {model: 35082 for model in MODELS}
          and e["signal_months"] == 70, "Engineered seal or external prediction receipt differs.")
    check(raw["stage"] == "predict_fixed" and raw["model_scope"] == "core_only"
          and raw["predictions_sha256"] == pins["raw_predictions"], "Raw fixed prediction seal differs.")
    return e["forecast_key_sha256"]


def _settlement_sources(root, policy):
    legacy_ref = policy["legacy_evidence_policy"]
    legacy_path = source_path(root, legacy_ref["path"])
    legacy = read_record(legacy_path, legacy_ref["sha256"])[0]
    settle = integrated_evidence_paths(policy, root, formal=True)
    check(settle and policy["reviewed_event_overlay"] is None
          and policy.get("reviewed_formal_successor_history") is None,
          "Replay requires core_03 reviewed integrated evidence and the archived successor supplement.")
    stage13_manifest, terms, history = stage13_source(legacy, root)
    supplements = [legacy_path, stage13_manifest, terms, history, *settle.values()]
    digests = {path.relative_to(root).as_posix(): digest_file(path) for path in supplements}
    return settle, history, digests


def _audit(root, spec, spec_sha):
    paths = _checked_inputs(root, spec)
    pins = {key: item["sha256"] for key, item in spec["inputs"].items()}
    forecast_key_sha = _prediction_identity(paths, pins)
    prepared = read_record(paths["prepared_manifest"], pins["prepared_manifest"])[0]
    check(prepared["artifact_sha256"]["panel_full.csv"] == pins["prepared_panel"]
          and prepared["artifact_sha256"]["schedule.csv"] == pins["prepared_schedule"],
          "Prepared pool/calendar differ from the sealed r1 manifest.")
    config = StudyConfig.from_dict(prepared["config"])
    check(config.top_n == TOP_N and config.cost_bps == FEES and config.main_cost_bps == MAIN_FEE
          and config.fallback_delret == FALLBACK and config.hac_lags == 3
          and config.final_fit_date == FIT_DATE, "Replay settings differ from the frozen study.")
    market_dir = archived_input_dir(prepared["input_dir"], root)
    market_paths = identify_tables(market_dir)
    market_sha = {key: digest_file(source_path(root, path.relative_to(root).as_posix()))
                  for key, path in market_paths.items()}
    check(market_sha == prepared["input_sha256"], "Core market-table digests have changed.")
    benchmark = _load_table("benchmark_daily", market_paths["benchmark_daily"])
    schedule = test_schedule(paths["prepared_manifest"].parent, benchmark, config)
    e_window = pd.read_csv(paths["engineered_schedule"], parse_dates=HOLD, date_format="%Y-%m-%d")
    check(e_window.equals(schedule), "Engineered and core entry/exit calendars differ.")
    calendar_coverage = coverage(benchmark, schedule)

    panel = read_panel(paths["prepared_panel"], [*KEY, "eligible", "split"])
    panel = panel.loc[panel.signal_date.isin(schedule.signal_date)]
    check(panel.split.eq("test").all() and pd.api.types.is_bool_dtype(panel.eligible),
          "Prepared eligibility differs from the test-calendar split.")
    pool = panel.loc[panel.eligible, KEY].reset_index(drop=True)
    check(len(pool) == 35082 and sample_hash(pool, KEY) == forecast_key_sha, "Accepted Engineered universe has changed.")
    for name, models in (("e_predictions", MODELS), ("raw_predictions", RAW_MODELS)):
        frame = _read_forecasts(paths[name], expected_sha256=pins[name], keys_only=True)
        if name == "raw_predictions":
            frame = frame.loc[frame.model_id.isin(models)]
        _check_forecast_keys(frame, pool, schedule, models, config.final_fit_date)

    raw_root = paths["raw_completion"].parent.parent
    raw_manifests = verify_raw_ledgers(raw_root, pins["raw_completion"], pool_keys=pool, schedule=schedule)
    policy = read_record(paths["policy"], pins["policy"])[0]
    settle, history_path, settlement_sha = _settlement_sources(root, policy)
    review = read_record(paths["core_replay_review"], pins["core_replay_review"])[0]
    completion = read_record(paths["raw_completion"], pins["raw_completion"])[0]
    request = completion["request"]
    check(request["review_receipt_sha256"] == pins["core_replay_review"]
          and request["predictions_sha256"] == pins["raw_predictions"]
          and request["forecast_manifest_sha256"] == pins["raw_prediction_manifest"]
          and request["market_sha256"] == market_sha and request["settlement_sha256"] == settlement_sha
          and request["settlement_policy_sha256"] == pins["policy"]
          == review["replay_policy_sha256"][spec["inputs"]["policy"]["path"]],
          "Engineered replay policy, market or evidence differ from the sealed core_03 request.")

    reviewed_sources = review["source_sha256"]
    for file in spec["core_sources"]:
        check(digest_file(source_path(root, file)) == reviewed_sources[file], f"Changed core replay source: {file}")
    sources = {file: reviewed_sources[file] for file in spec["core_sources"]}
    entry_sources = [
        SPEC, CANDIDATE_DIR / "replay.py", CANDIDATE_DIR / "comparison.py",
        Path("results/oos_engineered_fixed_fit_candidate_v04/fit_fixed.py"),
    ]
    sources.update({file.as_posix(): digest_file(source_path(root, file.as_posix())) for file in entry_sources})
    binding = {
        "scope": CORE_SCOPE, "analysis": ANALYSIS, "spec_sha256": spec_sha, "source_sha256": sources,
        "consumption_binding": CONSUMPTION_BINDING,
        "packages": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy")},
        "inputs": spec["inputs"], "output_dir": spec["output_dir"], "model_pairs": dict(PAIRS),
        "training_scheme": "fixed", "weighting_scheme": "equal", "top_n": TOP_N,
        "settlement_mode": MODE, "scenario": SCENARIO, "fallback_delret": FALLBACK,
        "fees_bps": list(FEES), "main_fee_bps": MAIN_FEE, "eligible_stock_months": len(pool),
        "engineered_forecast_key_sha256": forecast_key_sha, "execution_calendar": calendar_coverage,
        "predictions_sha256": pins["e_predictions"], "market_sha256": market_sha,
        "market_paths": {key: path.relative_to(root).as_posix() for key, path in market_paths.items()},
        "policy_sha256": pins["policy"], "settlement_sha256": settlement_sha,
        "verified_raw_path_sha256": {
            f"{model}/{fee}bps/base": completion["path_manifest_sha256"][f"runs/{model}/{fee}bps/base"]
            for model, fee in raw_manifests
        },
    }
    context = (paths, pool, schedule, market_dir, policy, settle, history_path, raw_root, raw_manifests)
    return binding, context


def audit_inputs(root):
    """Verify archived inputs and calendar without selecting or replaying portfolios."""
    root = root.resolve()
    return _audit(root, *specification(root))[0]


def expected_record(stage, role, status, binding):
    return {"schema_version": 1, "stage": stage, "role": role, "status": status,
            "actions": ["replay_equal"], "scope": CORE_SCOPE, "models": list(MODELS), "binding": binding}


def _authorization(root, approval, approval_sha256, review, output):
    approved_path = scoped_path(root, approval, CANDIDATE_DIR / "approvals", "01 replay approval")
    review_path = scoped_path(root, review, CANDIDATE_DIR / "reviews", "06 replay review")
    check(isinstance(approval_sha256, str) and HASH.fullmatch(approval_sha256),
          "An independent 01 replay approval SHA-256 is required.")
    approved, approval_digest = read_record(approved_path, approval_sha256)
    check(set(approved) == RECORD_FIELDS | {"approval_id", "output_dir", "review_sha256"},
          "Unexpected replay approval fields.")
    required = expected_record("authorize_engineered_top50_equal_replay", "01", "active", approved["binding"])
    check(canonical_json({key: approved[key] for key in required}) == canonical_json(required)
          and approved["output_dir"] == output and isinstance(approved["approval_id"], str)
          and approved["approval_id"].strip(), "01 approval does not cover this replay action, scope or output.")
    check(isinstance(approved["review_sha256"], str) and HASH.fullmatch(approved["review_sha256"]),
          "01 approval must pin the independent 06 replay receipt.")
    reviewed, review_digest = read_record(review_path, approved["review_sha256"])
    required = expected_record("review_engineered_top50_equal_replay", "06", "passed", reviewed.get("binding"))
    check(canonical_json(reviewed) == canonical_json(required), "06 receipt does not cover this replay action.")
    return approved, approval_digest, reviewed, review_digest


def _verify_staged_publication(staging, expected):
    """Check the exact staged tree against the receipts retained before pairing."""
    entries = {path.relative_to(staging).as_posix(): path for path in staging.rglob("*")}
    directories = {parent.as_posix() for name in expected for parent in Path(name).parents if parent.parts}
    expected_entries = set(expected) | directories
    missing, extra = sorted(expected_entries - entries.keys()), sorted(entries.keys() - expected_entries)
    check(not missing and not extra,
          f"Staged Top 50 publication inventory differs. Missing {missing}. Unexpected {extra}.")
    for relative, path in entries.items():
        check(not path.is_symlink() and path.resolve() == path,
              f"Redirected staged Top 50 publication entry: {relative}")
        if relative in directories:
            check(path.is_dir(), f"Invalid staged Top 50 publication directory: {relative}")
        else:
            check(path.is_file() and digest_file(path) == expected[relative],
                  f"Staged Top 50 artifact changed before publication: {relative}")


def execute(root, *, output, approval, approval_sha256, review):
    root = root.resolve()
    spec, spec_sha = specification(root)
    run = scoped_path(root, output, RELEASE_DIR, "Replay output")
    relative = run.relative_to(root).as_posix()
    check(relative == spec["output_dir"], "Output differs from the proposed replay destination.")
    approved, approval_digest, reviewed, review_digest = _authorization(root, approval, approval_sha256, review, relative)
    binding, context = _audit(root, spec, spec_sha)
    check(canonical_json(approved["binding"]) == canonical_json(reviewed["binding"]) == canonical_json(binding),
          "01 authorization or 06 receipt differs from the verified replay binding.")
    paths, pool, schedule, market_dir, policy, settle, history_path, raw_root, raw_manifests = context
    request = {**binding, "approval_id": approved["approval_id"], "approval_sha256": approval_digest,
               "review_sha256": review_digest}
    with output_directory(run) as staging:
        forecasts = _read_forecasts(paths["e_predictions"], expected_sha256=binding["predictions_sha256"])
        targets = strict_targets(forecasts, pool, schedule)
        market = _checked_bundle(root, policy, load_market(market_dir, root=root, binding=binding, staging=staging))
        market = add_successor_history(market, SealedFile(root, history_path, binding["settlement_sha256"]))
        engine = formal_engine(market, policy, mode=MODE, scenario=SCENARIO,
                               integrated_evidence=load_bound_events(settle, root=root, hashes=binding["settlement_sha256"]))
        folders = replay_ledgers(staging, targets, pool, schedule, engine, request)
        engineered, artifacts = {}, {}
        for key, folder in folders.items():
            manifest, manifest_sha256 = read_record(folder / "manifest.json")
            hashes = manifest["artifact_sha256"]
            check(set(hashes) == LEDGER_FILES, f"Incomplete staged Top 50 path manifest: {folder}")
            engineered[key] = load_ledger(folder, manifest)
            prefix = folder.relative_to(staging).as_posix()
            artifacts[f"{prefix}/manifest.json"] = manifest_sha256
            artifacts.update({f"{prefix}/{name}": pin for name, pin in hashes.items()})
        raw = {key: load_ledger(raw_root / "runs" / key[0] / f"{key[1]}bps" / SCENARIO, manifest)
               for key, manifest in raw_manifests.items()}
        monthly, summary = compare_ledgers(engineered, raw, schedule)
        summary = summary.assign(analysis=ANALYSIS)
        tables = {
            "paired_top50_monthly.csv": monthly.assign(analysis=ANALYSIS), "paired_top50_summary.csv": summary,
            "paired_top50_5bps.csv": summary.loc[summary.fee_bps.eq(MAIN_FEE)],
        }
        for name, frame in tables.items():
            payload = frame.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
            (staging / name).write_bytes(payload)
            artifacts[name] = sha256(payload).hexdigest()
        root_manifest = {
            "stage": "complete_engineered_top50_equal_replay", "binding": request, "artifact_sha256": artifacts,
        }
        payload = (canonical_json(root_manifest) + "\n").encode("utf-8")
        (staging / "manifest.json").write_bytes(payload)
        manifest_sha256 = sha256(payload).hexdigest()
        _verify_staged_publication(staging, {**artifacts, "manifest.json": manifest_sha256})
    return {"stage": "complete_engineered_top50_equal_replay", "output": relative,
            "manifest_sha256": manifest_sha256, "verified_ledger_paths": len(folders)}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit-inputs", help="Read-only replay input and Raw archive verification.")
    replay = commands.add_parser("replay-equal", help="Run the separate 01-authorized strict Top 50 replay.")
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
        parser.exit(2, f"Engineered Top 50 replay entry rejected: {error}\n")


if __name__ == "__main__":
    main()
