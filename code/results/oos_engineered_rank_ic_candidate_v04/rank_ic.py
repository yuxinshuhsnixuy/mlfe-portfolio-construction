"""Score sealed Engineered 8 forecasts with the core_03 Rank IC protocol."""

from argparse import ArgumentParser
import csv
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.metrics import FORECAST_KEYS, HOLDING_KEYS
from portfolio_fe.models import PREDICTION_COLUMNS
from portfolio_fe.oos_evaluation import IC_FINGERPRINTS, compare_monthly, formal_rank_ic, hac_t
from portfolio_fe.pipeline import output_directory
from pre_oos_audit.leakage import LABEL_COLUMNS, read_panel
from pre_oos_audit.score_fixed import _outcome_panel
from results.oos_engineered_fixed_fit_candidate_v04.fit_fixed import (
    CORE_SCOPE, HASH, RECORD_FIELDS, RELEASE_DIR, canonical_json, check, digest_file, read_record,
    scoped_path, source_path, write_record,
)


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_DIR = Path("results/oos_engineered_rank_ic_candidate_v04")
SPEC = CANDIDATE_DIR / "rank_ic_spec.json"
MODEL_PAIRS = {"E1": "M1", "E2": "M2", "E3": "M5"}
EXPECTED = {"prediction_rows": 35082, "mature_labels": 35077, "excluded_labels": 5, "valid_months": 70}
ANALYSIS = "secondary_course_analysis"
LAGS = 3
FIT_DATE = pd.Timestamp("2020-01-31")
POOL_COLUMNS = [*FORECAST_KEYS, "entry_date", "exit_date", "eligible"]
ARCHIVE_COLUMNS = [
    "model_id", "training_scheme", *HOLDING_KEYS, "rank_ic", "status", "prediction_rows",
    "rank_ic_observations", "eligible_rows", "label_rows", *IC_FINGERPRINTS,
]
INPUT_NAMES = {
    "e_predictions", "e_manifest", "e_external_receipt", "raw_predictions", "raw_manifest",
    "raw_score_manifest", "raw_monthly_ic", "outcome_panel", "schedule",
}


def _csv(path, columns=None):
    return pd.read_csv(path, usecols=columns, float_precision="round_trip")


def _dated(frame, dates):
    for field in dates:
        frame[field] = pd.to_datetime(frame[field], format="%Y-%m-%d", errors="raise")
    return frame


def _forecast_keys(forecasts, models, eligible):
    check(set(forecasts) == set(PREDICTION_COLUMNS), "Unexpected sealed prediction columns.")
    check(set(forecasts.model_id) == set(models) and forecasts.training_scheme.eq("fixed").all()
          and forecasts.split.eq("test").all() and forecasts.fit_date.eq(FIT_DATE).all()
          and np.isfinite(forecasts.prediction.to_numpy(float)).all(),
          "Unexpected model set, fixed batch metadata or invalid prediction value.")
    check(not forecasts.duplicated(["model_id", *FORECAST_KEYS]).any(),
          "Duplicate forecast stock-month keys.")
    for model, group in forecasts.groupby("model_id", sort=False):
        keys = group[FORECAST_KEYS].sort_values(FORECAST_KEYS, ignore_index=True)
        check(keys.equals(eligible), f"Forecast stock-month keys differ from the eligible pool for {model}.")


def _verified_raw_monthly(recomputed, archived):
    keys = ["model_id", "signal_date"]
    recomputed = recomputed[ARCHIVE_COLUMNS].sort_values(keys, ignore_index=True)
    archived = archived[ARCHIVE_COLUMNS].sort_values(keys, ignore_index=True)
    fields = [field for field in ARCHIVE_COLUMNS if field != "rank_ic"]
    check(not archived.duplicated(keys).any() and recomputed[fields].equals(archived[fields]),
          "Raw monthly archive differs in dates, coverage, statuses, eligible keys or mature label fingerprints.")
    check(np.allclose(recomputed.rank_ic, archived.rank_ic, rtol=0, atol=1e-14, equal_nan=True),
          "Recomputed Raw monthly Rank IC differs from the sealed core_03 archive.")
    return archived


def pair_months(engineered_monthly, raw_monthly, schedule):
    """Compare only exact common windows with equal eligible and mature samples."""
    monthly, summary = [], []
    for engineered, raw in MODEL_PAIRS.items():
        pair = compare_monthly(
            engineered_monthly.loc[engineered_monthly.model_id.eq(engineered)],
            raw_monthly.loc[raw_monthly.model_id.eq(raw)],
            schedule=schedule, candidate_value="rank_ic", baseline_value="rank_ic",
        ).rename(columns={
            "candidate": "engineered_rank_ic", "baseline": "raw_rank_ic", "difference": "rank_ic_difference",
            "candidate_status": "engineered_status", "baseline_status": "raw_status",
        })
        stats = hac_t(pair.rank_ic_difference, pair.signal_date, lags=LAGS)
        fields = {
            "analysis": ANALYSIS, "engineered_model": engineered, "raw_model": raw,
        }
        monthly.append(pair.assign(**fields))
        summary.append({
            **fields, "scheduled_months": len(pair), "common_months": stats["observations"],
            "missing_months": len(pair) - stats["observations"], "mean_difference": stats["mean"],
            **{name: stats[name] for name in (
                "hac_lags", "hac_se", "ci95_lower", "ci95_upper", "inference_status",
            )},
        })
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(summary)


def _label_exclusions(scored, original, cutoff):
    excluded = scored.loc[~np.isfinite(scored.forward_return.to_numpy(float))].copy()
    excluded["exclusion_reason"] = np.select(
        [
            excluded.exit_date.gt(cutoff), excluded.label_known_date.gt(cutoff),
            excluded.rank_known_date.gt(cutoff), excluded.target_rank.isna(),
            excluded.label_known_date.isna() | excluded.rank_known_date.isna(),
        ],
        [
            "exit_after_cutoff", "security_label_after_cutoff", "pool_rank_after_cutoff",
            "missing_target_rank", "missing_maturity_date",
        ],
        default="nonfinite_return",
    )
    if "label_status" in original:
        excluded = excluded.merge(
            original[[*FORECAST_KEYS, "label_status"]], on=FORECAST_KEYS, validate="one_to_one",
        )
    else:
        excluded["label_status"] = pd.NA
    fields = [*FORECAST_KEYS, "entry_date", "exit_date", "label_known_date", "rank_known_date",
              "label_status", "exclusion_reason"]
    return excluded[fields].sort_values(FORECAST_KEYS, ignore_index=True)


def _reconcile_labels(monthly, summary, archive, expected):
    monthly_labels = monthly[["model_id", *HOLDING_KEYS, "prediction_rows", "label_rows", "status"]].copy()
    monthly_labels["raw_model"] = monthly_labels.model_id.map(MODEL_PAIRS)
    raw_labels = archive[["model_id", *HOLDING_KEYS, "prediction_rows", "label_rows", "status"]].rename(columns={
        "model_id": "raw_model", "prediction_rows": "raw_prediction_rows",
        "label_rows": "raw_label_rows", "status": "raw_status",
    })
    recon = monthly_labels.merge(raw_labels, on=["raw_model", *HOLDING_KEYS], validate="one_to_one")
    recon["mature_label_difference"] = recon.label_rows - recon.raw_label_rows
    recon["excluded_rows"] = recon.prediction_rows - recon.label_rows
    recon["raw_excluded_rows"] = recon.raw_prediction_rows - recon.raw_label_rows
    recon["exclusion_difference"] = recon.excluded_rows - recon.raw_excluded_rows
    recon["valid_ic_month_difference"] = recon.status.eq("ok").astype(int) - recon.raw_status.eq("ok").astype(int)
    summary = summary.assign(excluded_rows=summary.prediction_rows - summary.label_rows)
    for actual, reference in (
        ("prediction_rows", "prediction_rows"), ("label_rows", "mature_labels"),
        ("excluded_rows", "excluded_labels"), ("rank_ic_months", "valid_months"),
    ):
        summary[f"expected_{reference}"] = expected[reference]
        summary[f"delta_{reference}"] = summary[actual] - expected[reference]
    return summary, recon


def evaluate_frames(engineered, raw, pool, outcomes, schedule, raw_archive, *, cutoff, expected=EXPECTED):
    """Evaluate both arms on the independently reconstructed core outcome sample."""
    check(not pool[POOL_COLUMNS].isna().any().any() and not pool.duplicated(FORECAST_KEYS).any()
          and pd.api.types.is_bool_dtype(pool.eligible) and pool.eligible.all(),
          "Missing or repeated eligible stock-month keys or invalid eligibility.")
    check(set(pool.signal_date) == set(schedule.signal_date), "Eligible pool and scoring calendar months differ.")
    eligible = pool[FORECAST_KEYS].sort_values(FORECAST_KEYS, ignore_index=True)
    _forecast_keys(engineered, MODEL_PAIRS, eligible)
    _forecast_keys(raw, MODEL_PAIRS.values(), eligible)
    if outcomes[FORECAST_KEYS].isna().any().any() or outcomes.duplicated(FORECAST_KEYS).any():
        raise ValueError("Missing or duplicate outcome stock-month keys.")
    scored = _outcome_panel(pool, outcomes, pd.Timestamp(cutoff))
    exclusions = _label_exclusions(scored, outcomes, pd.Timestamp(cutoff))
    monthly, summaries = formal_rank_ic(pd.concat([engineered, raw], ignore_index=True), scored, schedule, lags=LAGS)
    engineered_monthly = monthly.loc[monthly.model_id.isin(MODEL_PAIRS), ARCHIVE_COLUMNS].copy()
    raw_monthly = _verified_raw_monthly(monthly.loc[monthly.model_id.isin(MODEL_PAIRS.values())], raw_archive)
    pair_detail, pair_summary = pair_months(engineered_monthly, raw_monthly, schedule)
    summary, reconciliation = _reconcile_labels(
        engineered_monthly, summaries.loc[summaries.model_id.isin(MODEL_PAIRS)], raw_monthly, expected,
    )
    summary = summary.drop(columns=[
        "decile_spread_mean", "decile_spread_months", "decile_coverage", "decile_target_rows",
        "rank_ic_hac_se", "rank_ic_t", "rank_ic_ci95_lower", "rank_ic_ci95_upper", "rank_ic_p_value", "hac_lags",
    ])
    return {
        "monthly_rank_ic.csv": engineered_monthly.assign(analysis=ANALYSIS),
        "model_rank_ic_summary.csv": summary.assign(analysis=ANALYSIS),
        "paired_rank_ic_monthly.csv": pair_detail,
        "paired_rank_ic_summary.csv": pair_summary,
        "label_reconciliation.csv": reconciliation,
        "label_exclusions.csv": exclusions,
    }


def specification(root):
    spec, digest = read_record(source_path(root, SPEC.as_posix()))
    check(type(spec.get("schema_version")) is int and spec["schema_version"] == 1
          and spec["scope"] == CORE_SCOPE and spec["model_pairs"] == MODEL_PAIRS
          and set(spec["inputs"]) == INPUT_NAMES, "Invalid Engineered Rank IC specification.")
    return spec, digest


def _verify_input_files(root, spec):
    paths = {}
    for key, item in spec["inputs"].items():
        path = source_path(root, item["path"])
        check(digest_file(path) == item["sha256"], f"Changed sealed scoring input: {item['path']}")
        paths[key] = path
    return paths


def _audit(root, spec, spec_sha):
    paths = _verify_input_files(root, spec)
    inputs = {name: item["sha256"] for name, item in spec["inputs"].items()}
    engine, raw, archived, receipt = (
        read_record(paths[name], inputs[name])[0]
        for name in ("e_manifest", "raw_manifest", "raw_score_manifest", "e_external_receipt")
    )
    check(engine["stage"] == receipt["stage"] == "complete_predict_fixed"
          and receipt["manifest_sha256"] == inputs["e_manifest"]
          and engine["predictions_sha256"] == receipt["predictions_sha256"] == inputs["e_predictions"]
          and engine["artifact_sha256"] == {"predictions.csv": inputs["e_predictions"]}
          and engine["identity"]["output_dir"] == receipt["output"] == paths["e_predictions"].parent.relative_to(root).as_posix()
          and all(engine["identity"][name] == receipt[name] for name in ("approval_id", "approval_sha256", "review_sha256"))
          and engine["signal_months"] == spec["signal_months"]
          and engine["prediction_rows_by_model"] == {model: EXPECTED["prediction_rows"] for model in MODEL_PAIRS},
          "Engineered prediction seal or external receipt does not match.")
    check(raw["stage"] == "predict_fixed" and archived["stage"] == "score_fixed"
          and raw["model_scope"] == archived["model_scope"] == "core_only"
          and raw["predictions_sha256"] == archived["predictions_sha256"] == inputs["raw_predictions"]
          and archived["prediction_manifest_sha256"] == inputs["raw_manifest"]
          and raw["forecast_lineage_sha256"] == archived["forecast_lineage_sha256"]
          and archived["artifact_sha256"]["monthly_prediction_metrics.csv"] == inputs["raw_monthly_ic"]
          and archived["phase14_input_sha256"]["raw_panel_sha256"] == inputs["outcome_panel"]
          and archived["phase14_input_sha256"]["schedule_sha256"] == inputs["schedule"]
          and archived["outcome_cutoff"] == spec["outcome_cutoff"],
          "Raw score provenance does not match the sealed predictions, panel, schedule or cutoff.")
    headers = {
        "e_predictions": PREDICTION_COLUMNS, "raw_predictions": PREDICTION_COLUMNS,
        "outcome_panel": [*POOL_COLUMNS, *LABEL_COLUMNS, "split", "label_status"],
        "schedule": HOLDING_KEYS, "raw_monthly_ic": [*ARCHIVE_COLUMNS, "pool"],
    }
    for name, required in headers.items():
        with paths[name].open(encoding="utf-8-sig", newline="") as handle:
            observed = next(csv.reader(handle), [])
        check(len(observed) == len(set(observed)) and set(required) <= set(observed),
              f"Unexpected scoring input header: {name}")

    sources = dict(spec["source_sha256"])
    for path, pin in sources.items():
        check(digest_file(source_path(root, path)) == pin, f"Changed core scoring dependency: {path}")
    entry = (CANDIDATE_DIR / "rank_ic.py").as_posix()
    sources.update({entry: digest_file(source_path(root, entry)), SPEC.as_posix(): spec_sha})
    packages = {package: version(package) for package in ("numpy", "pandas", "scipy")}
    check(all(archived["runtime"]["packages"][name] == value for name, value in packages.items()),
          "Scoring runtime differs from the core_03 archive.")
    return {
        "spec_sha256": spec_sha, "source_sha256": sources, "inputs": spec["inputs"], "packages": packages,
        "scope": CORE_SCOPE, "analysis": ANALYSIS, "model_pairs": MODEL_PAIRS,
        "output_dir": spec["output_dir"], "outcome_cutoff": spec["outcome_cutoff"],
        "signal_window": [spec["first_signal_month"], spec["last_signal_month"]],
        "signal_months": spec["signal_months"], "eligible_key_sha256": engine["forecast_key_sha256"],
        "core_reconciliation_expectations": EXPECTED, "hac_lags": LAGS,
    }


def audit_inputs(root):
    """Verify sealed bytes, provenance and headers without parsing any CSV rows."""
    root = root.resolve()
    return _audit(root, *specification(root))


def expected_record(stage, role, status, binding):
    return {"schema_version": 1, "stage": stage, "role": role, "status": status,
            "actions": ["score_fixed"], "scope": CORE_SCOPE, "models": list(MODEL_PAIRS), "binding": binding}


def _authorization(root, approval, approval_sha256, review, output):
    approved_path = scoped_path(root, approval, CANDIDATE_DIR / "approvals", "01 score approval")
    review_path = scoped_path(root, review, CANDIDATE_DIR / "reviews", "06 score review")
    check(isinstance(approval_sha256, str) and HASH.fullmatch(approval_sha256),
          "An independent 01 scoring approval SHA-256 is required.")
    approved, approval_digest = read_record(approved_path, approval_sha256)
    check(set(approved) == RECORD_FIELDS | {"approval_id", "output_dir", "review_sha256"},
          "Unexpected scoring approval fields.")
    required = expected_record("authorize_engineered_fixed_rank_ic", "01", "active", approved["binding"])
    check(canonical_json({key: approved[key] for key in required}) == canonical_json(required)
          and approved["output_dir"] == output and isinstance(approved["approval_id"], str)
          and approved["approval_id"].strip(), "01 approval does not cover this scoring action, scope or output.")
    check(isinstance(approved["review_sha256"], str) and HASH.fullmatch(approved["review_sha256"]),
          "01 approval must pin the independent 06 scoring receipt.")
    reviewed, review_digest = read_record(review_path, approved["review_sha256"])
    required = expected_record("review_engineered_fixed_rank_ic", "06", "passed", reviewed.get("binding"))
    check(canonical_json(reviewed) == canonical_json(required), "06 receipt does not cover this scoring action.")
    return approved, approval_digest, reviewed, review_digest


def _read_inputs(root, spec):
    paths = {name: source_path(root, item["path"]) for name, item in spec["inputs"].items()}
    start, end = spec["first_signal_month"], spec["last_signal_month"]
    schedule = _dated(_csv(paths["schedule"], HOLDING_KEYS), HOLDING_KEYS)
    schedule = schedule.loc[schedule.signal_date.dt.to_period("M").between(start, end)].copy()
    expected = pd.period_range(start, end, freq="M")
    check(pd.PeriodIndex(schedule.signal_date, freq="M").equals(expected)
          and len(schedule) == spec["signal_months"]
          and schedule.exit_date.le(pd.Timestamp(spec["outcome_cutoff"])).all(),
          "Scoring schedule is missing, reordered, duplicated or outside the available outcome window.")
    panel = read_panel(paths["outcome_panel"], [*POOL_COLUMNS, *LABEL_COLUMNS, "split", "label_status"])
    panel = panel.loc[panel.signal_date.dt.to_period("M").between(start, end)]
    check(panel.split.eq("test").all() and pd.api.types.is_bool_dtype(panel.eligible),
          "r1 signal window does not match frozen test eligibility.")
    pool = panel.loc[panel.eligible, POOL_COLUMNS]
    forecasts = {
        name: _dated(_csv(paths[name]), ["signal_date", "fit_date"])
        for name in ("e_predictions", "raw_predictions")
    }
    raw = forecasts["raw_predictions"]
    archive = _dated(_csv(paths["raw_monthly_ic"], [*ARCHIVE_COLUMNS, "pool"]), HOLDING_KEYS)
    return (forecasts["e_predictions"], raw.loc[raw.model_id.isin(MODEL_PAIRS.values())],
            pool, panel, schedule,
            archive.loc[archive.model_id.isin(MODEL_PAIRS.values()) & archive.pool.eq("full")])


def execute(root, *, output, approval, approval_sha256, review):
    root = root.resolve()
    spec, spec_sha = specification(root)
    run = scoped_path(root, output, RELEASE_DIR, "Scoring output")
    relative = run.relative_to(root).as_posix()
    check(relative == spec["output_dir"], "Output differs from the proposed scoring destination.")
    approved, approval_digest, reviewed, review_digest = _authorization(root, approval, approval_sha256, review, relative)
    binding = _audit(root, spec, spec_sha)
    check(canonical_json(approved["binding"]) == canonical_json(reviewed["binding"]) == canonical_json(binding),
          "01 authorization or 06 receipt differs from the frozen scoring binding.")
    with output_directory(run) as staging:
        tables = evaluate_frames(*_read_inputs(root, spec), cutoff=spec["outcome_cutoff"])
        _verify_input_files(root, spec)
        for name, frame in tables.items():
            frame.to_csv(staging / name, index=False, date_format="%Y-%m-%d", lineterminator="\n")
        manifest = {
            "stage": "complete_engineered_fixed_rank_ic", "approval_id": approved["approval_id"],
            "approval_sha256": approval_digest, "review_sha256": review_digest, "binding": binding,
            "artifact_sha256": {name: digest_file(staging / name) for name in tables},
        }
        write_record(staging / "manifest.json", manifest)
    return {"stage": manifest["stage"], "output": relative,
            "manifest_sha256": digest_file(run / "manifest.json"), "artifact_sha256": manifest["artifact_sha256"]}


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("audit-inputs", help="Read-only scoring source, input seal and header audit.")
    score = commands.add_parser("evaluate-forecasts", help="Score the sealed forecasts after separate 01 authorization.")
    for flag in ("output", "approval", "review"):
        score.add_argument(f"--{flag}", type=Path, required=True)
    score.add_argument("--approval-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit_inputs(ROOT) if args.action == "audit-inputs" else execute(
            ROOT, output=args.output, approval=args.approval, approval_sha256=args.approval_sha256, review=args.review,
        )
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"Engineered Rank IC entry rejected: {error}\n")


if __name__ == "__main__":
    main()
