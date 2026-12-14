"""Read bounded training outcomes and forecast-time keys to audit the E/Raw panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES, standardize_cross_section
from portfolio_fe.models import _validate_ranked, _validated_panel
from portfolio_fe.pipeline import read_json, verify_artifacts
from portfolio_fe.trade_calendar import validate_holding_intervals
from pre_oos_audit.leakage import assert_calendar, read_panel


OUT = Path(__file__).resolve().parent
PREP = ROOT / "results/real_data_prepared_v04_r1"
ARCHIVE = ROOT / "results/factor_engineering_v04"
LEAKAGE = ROOT / "results/pre_oos_audit_v04/Leakage_Training_Windows.csv"
E_TUNE = ROOT / "results/engineered_validation_v04/tune"
KEY = ["signal_date", "permno"]
SCHEDULE = ["signal_date", "entry_date", "exit_date"]
META = [*KEY, "entry_date", "exit_date", "eligible"]
LABELS = ["forward_return", "target_rank", "label_known_date", "rank_known_date"]
RAW = [f"raw_{name}" for name in FEATURES]
PAIRS = {"E1": "M1", "E2": "M2", "E3": "M5"}


def fingerprint(frame, columns=KEY):
    values = pd.util.hash_pandas_object(frame.sort_values(KEY)[columns], index=False)
    return sha256(values.to_numpy(dtype="<u8").tobytes()).hexdigest()


def window(frame, start, end):
    return frame.loc[frame.signal_date.dt.to_period("M").between(start, end)].copy()


def maturity(frame, cutoff):
    return frame.eligible & frame.target_rank.notna() & frame.label_known_date.le(cutoff) & (
        frame.rank_known_date.le(cutoff) & frame.exit_date.le(cutoff)
    )


def audit_ranks(frame):
    """Re-derive frozen rank metadata without calling the ranking producer."""
    sample = frame.loc[frame.eligible & frame.forward_return.notna()]
    grouped = sample.groupby("signal_date", sort=False)
    count = grouped.forward_return.transform("size")
    ranked = sample.loc[count.ge(2)]
    expected_rank = (grouped.forward_return.rank(method="average") - 1) / (count - 1).where(count.ge(2))
    expected_date = grouped.label_known_date.transform("max")
    np.testing.assert_array_equal(ranked.target_rank.to_numpy(), expected_rank.loc[ranked.index].to_numpy())
    pd.testing.assert_series_equal(ranked.rank_known_date, expected_date.loc[ranked.index], check_names=False)
    if not frame.loc[~frame.index.isin(ranked.index), ["target_rank", "rank_known_date"]].isna().all().all():
        raise ValueError("An unrankable row has frozen rank output")
    _validate_ranked(frame)


def compare_raw_scaling(frame, mask):
    selected = frame.loc[mask]
    scaled, _ = standardize_cross_section(selected[RAW].set_axis(FEATURES, axis=1), selected.signal_date, (0.01, 0.99))
    archived = selected[list(FEATURES)]
    max_error = float(np.max(np.abs(scaled.to_numpy() - archived.to_numpy()), initial=0.0))
    return max_error


def read_engineered(path, names, start, end):
    feature_names = [*KEY, "engineered_eligible", "exclusion_reason", *[f"eng_raw_{n[4:]}" for n in names], *names]
    if list(pd.read_csv(path, nrows=0).columns) != feature_names:
        raise ValueError(f"Unexpected or unapproved file columns: {path}")
    table = pd.read_csv(path, parse_dates=["signal_date"], float_precision="round_trip", keep_default_na=False, na_values=[""])
    if table[KEY].isna().any().any() or table.duplicated(KEY).any() or not pd.api.types.is_bool_dtype(table.engineered_eligible):
        raise ValueError(f"Invalid or duplicate engineered input keys: {path}")
    table = table.sort_values(KEY, ignore_index=True)
    if not table.signal_date.dt.to_period("M").between(start, end).all():
        raise ValueError(f"Unexpected signal months in {path}")
    assert_calendar(table, start, end)
    if not np.isfinite(table.loc[table.engineered_eligible, names].to_numpy(float)).all():
        raise ValueError(f"An eligible Engineered row has non-finite model values: {path}")
    if not table.loc[~table.engineered_eligible, names].isna().all().all():
        raise ValueError(f"An ineligible Engineered row has populated model values: {path}")
    return table


def join_eligible(raw, eng):
    joined = raw.merge(eng, on=KEY, validate="one_to_one", how="outer", indicator=True)
    if not joined.pop("_merge").eq("both").all():
        raise ValueError("Engineered rows must preserve every Raw membership key")
    if (joined.engineered_eligible & ~joined.eligible).any():
        raise ValueError("Engineered eligibility is not a subset of Raw signal eligibility")
    return joined


def coverage_row(name, raw, cutoff=None, *, eng=None):
    row = {
        "window": name,
        "signal_months": int(raw.signal_date.nunique()),
        "membership_rows": len(raw),
        "raw_eligible_rows": int(raw.eligible.sum()),
        "raw_eligible_key_sha256": fingerprint(raw.loc[raw.eligible]),
        "raw_mature_rows": None,
        "raw_mature_key_sha256": None,
        "engineered_eligible_rows": None,
        "engineered_mature_rows_on_original_rank": None,
        "lost_raw_eligible_rows": None,
        "raw_mature_rows_lost_on_engineered_pool": None,
    }
    if cutoff is not None:
        eligible_mature = maturity(raw, cutoff)
        row.update(
            raw_mature_rows=int(eligible_mature.sum()),
            raw_mature_key_sha256=fingerprint(raw.loc[eligible_mature]),
        )
    if eng is not None:
        row.update(
            engineered_eligible_rows=int(eng.engineered_eligible.sum()),
            lost_raw_eligible_rows=int((eng.eligible & ~eng.engineered_eligible).sum()),
        )
        if cutoff is not None:
            mature = maturity(eng, cutoff)
            row.update(
                engineered_mature_rows_on_original_rank=int((mature & eng.engineered_eligible).sum()),
                raw_mature_rows_lost_on_engineered_pool=int((mature & ~eng.engineered_eligible).sum()),
            )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineered-final", type=Path)
    parser.add_argument("--engineered-oos", type=Path)
    args = parser.parse_args()
    if (args.engineered_final is None) != (args.engineered_oos is None):
        raise ValueError("Specify both Engineered files, or neither for the independent Raw baseline")

    panel = PREP / "panel_full.csv"
    schedule_path = PREP / "schedule.csv"
    frozen_path = ARCHIVE / "screening/frozen_features.json"
    archived_features_path = ARCHIVE / "final/features/engineered_features_train_validation.csv"
    raw_manifest = read_json(PREP / "manifest.json")
    release = read_json(ARCHIVE / "final/manifest.json")
    config = StudyConfig.from_dict(raw_manifest["config"])
    names = tuple(read_json(frozen_path)["model_input_order"])
    if list(names) != release["model_input_order"] or file_sha256(frozen_path) != release["frozen_features_sha256"]:
        raise ValueError("Frozen Engineered column order or hash differs from the validated release")
    if file_sha256(archived_features_path) != release["artifacts_sha256"]["features/engineered_features_train_validation.csv"]:
        raise ValueError("Frozen Engineered development panel changed")
    parameter_path = E_TUNE / "selected_params.json"
    parameter_digest = file_sha256(parameter_path)
    e_manifest = read_json(E_TUNE / "manifest.json")
    e_parameters = read_json(parameter_path)
    if (parameter_digest != e_manifest["artifact_sha256"][parameter_path.name]
            or e_parameters != e_manifest["params"] or set(e_parameters) != set(PAIRS)
            or e_manifest["paired_raw_ids"] != PAIRS or e_manifest["features"] != list(names)
            or e_manifest["prepared_manifest_sha256"] != file_sha256(PREP / "manifest.json")
            or e_manifest["validation_only"] is not True):
        raise ValueError("Frozen E1–E3 validation parameter archive changed")
    verify_artifacts(PREP, {path.name: raw_manifest["artifact_sha256"][path.name] for path in (panel, schedule_path)})

    # Never parse an outcome past the frozen final-training signal cutoff.
    training = read_panel(panel, [*META, *LABELS, *RAW, *FEATURES], last_signal_month=config.validation_end)
    training = window(training, config.train_start, config.validation_end)
    assert_calendar(training, config.train_start, config.validation_end)
    audit_ranks(training)
    all_raw_meta = read_panel(panel, META)
    oos = window(all_raw_meta, config.test_start, config.test_end)
    assert_calendar(oos, config.test_start, config.test_end)
    schedule = pd.read_csv(schedule_path, parse_dates=SCHEDULE)
    for raw in (training, oos):
        original = schedule.loc[schedule.signal_date.isin(raw.signal_date), SCHEDULE].reset_index(drop=True)
        pd.testing.assert_frame_equal(raw[SCHEDULE].drop_duplicates(ignore_index=True), original)
        validate_holding_intervals(raw, schedule)

    cutoff = pd.Timestamp(config.final_fit_date)
    initial_cutoff = pd.Timestamp(config.initial_fit_date)
    initial = window(training, config.train_start, config.initial_train_end)
    december = window(training, "2015-12", "2015-12")
    validation = window(training, config.validation_start, config.validation_end)
    fit = training.loc[maturity(training, cutoff)]
    scale_error = compare_raw_scaling(training, training.eligible)
    if scale_error > 5e-12:
        raise ValueError(f"Unexpected Raw preprocessing discrepancy: {scale_error}")

    historical_raw = pd.concat([initial, validation], ignore_index=True)
    archived_features = pd.read_csv(archived_features_path, parse_dates=["signal_date"], usecols=[*KEY, "engineered_eligible"])
    historical = join_eligible(historical_raw, archived_features)
    if not historical.eligible.eq(historical.engineered_eligible).all():
        raise ValueError("Frozen historical Engineered and Raw eligible keys differ")
    for row in release["sample_audit"]:
        scope = initial if row["window"] == "train" else validation
        known = initial_cutoff if row["window"] == "train" else cutoff
        if fingerprint(scope.loc[scope.eligible]) != row["eligible_key_sha256"] or (
            fingerprint(scope.loc[maturity(scope, known)]) != row["mature_key_sha256"]
        ):
            raise ValueError("Archived development sample key identity not replicated")
    recorded = pd.read_csv(LEAKAGE).set_index(["pool", "stage"]).loc["raw", "final"]
    if len(fit) != recorded.mature_rows or fit.signal_date.nunique() != recorded.mature_months or fingerprint(fit) != recorded.key_sha256:
        raise ValueError("Canonical Raw final training sample is not replicated")

    summary = {
        "final_fit_cutoff": cutoff.date().isoformat(),
        "raw_final_eligible_rows": int(training.eligible.sum()),
        "raw_final_mature_rows": len(fit),
        "raw_final_mature_months": int(fit.signal_date.nunique()),
        "raw_final_mature_key_sha256": fingerprint(fit),
        "raw_final_target_and_clock_sha256": fingerprint(fit, [*META, *LABELS]),
        "raw_final_last_exit": fit.exit_date.max().date().isoformat(),
        "raw_final_latest_label": fit.label_known_date.max().date().isoformat(),
        "raw_final_latest_rank": fit.rank_known_date.max().date().isoformat(),
        "raw_z_scaled_max_abs_diff": scale_error,
        "raw_z_scaled_replicated_cells": int(training.eligible.sum()) * len(FEATURES),
        "raw_oos_panels_have_metadata_fields_only": list(oos.columns),
        "pairs": PAIRS,
        "engineered_selected_validation_parameters": e_parameters,
        "source_sha256": {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in (
            panel, schedule_path, PREP / "manifest.json", frozen_path, archived_features_path, LEAKAGE,
            parameter_path, E_TUNE / "manifest.json",
        )},
    }
    if args.engineered_final is None:
        rows = [coverage_row(name, raw, date) for name, raw, date in (
            ("initial_train", initial, initial_cutoff), ("2015_12_final_fit_patch", december, cutoff),
            ("validation", validation, cutoff), ("final_fit", training, cutoff), ("official_signal_keys_only", oos, None),
        )]
        (OUT / "raw_baseline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(rows).to_csv(OUT / "raw_baseline_windows.csv", index=False)
        print(json.dumps({"raw_final_rows": len(fit), "windows": rows}, ensure_ascii=False))
        return

    final = read_engineered(args.engineered_final, names, config.train_start, config.validation_end)
    formal = read_engineered(args.engineered_oos, names, config.test_start, config.test_end)
    training_match = join_eligible(training, final)
    oos_match = join_eligible(oos, formal)
    train_exact = bool(training_match.eligible.eq(training_match.engineered_eligible).all())
    formal_exact = bool(oos_match.eligible.eq(oos_match.engineered_eligible).all())
    paired = train_exact and formal_exact
    train_loss = training_match.loc[training_match.eligible & ~training_match.engineered_eligible]
    oos_loss = oos_match.loc[oos_match.eligible & ~oos_match.engineered_eligible]
    rows = [coverage_row(name, raw, date, eng=engineered) for name, raw, date, engineered in (
        ("initial_train", initial, initial_cutoff, window(training_match, config.train_start, config.initial_train_end)),
        ("2015_12_final_fit_patch", december, cutoff, window(training_match, "2015-12", "2015-12")),
        ("validation", validation, cutoff, window(training_match, config.validation_start, config.validation_end)),
        ("final_fit", training, cutoff, training_match), ("official_signal_keys_only", oos, None, oos_match),
    )]
    pd.DataFrame(rows).to_csv(OUT / "raw_engineered_window_crosscheck.csv", index=False)
    loss_columns = [*KEY, "entry_date", "exit_date", "exclusion_reason"]
    pd.concat([train_loss[loss_columns].assign(window="final_fit"), oos_loss[loss_columns].assign(window="official_signal_keys_only")],
              ignore_index=True).to_csv(OUT / "raw_engineered_eligible_differences.csv", index=False, date_format="%Y-%m-%d")
    summary.update(
        engineered_final_signal_keys_exact=train_exact,
        engineered_official_signal_keys_exact=formal_exact,
        same_pool_comparison_ready=paired,
        train_archived_raw_z_max_abs_diff_on_engineered_common_pool=compare_raw_scaling(training_match, training_match.engineered_eligible),
        engineered_official_eligible_key_sha256=fingerprint(oos_match.loc[oos_match.engineered_eligible]),
        engineered_final_eligible_key_sha256=fingerprint(training_match.loc[training_match.engineered_eligible]),
        pairs={name: {"raw": raw, "same_pool_ready": paired} for name, raw in PAIRS.items()},
        engineered_feature_file_sha256={args.engineered_final.name: file_sha256(args.engineered_final),
                                        args.engineered_oos.name: file_sha256(args.engineered_oos)},
    )
    if train_exact and summary["train_archived_raw_z_max_abs_diff_on_engineered_common_pool"] > 5e-12:
        raise ValueError("Equal training keys unexpectedly changed Raw z-scores")
    if train_exact:
        candidate = training_match.loc[maturity(training_match, cutoff), [*META, *LABELS, *names]].copy()
        candidate = _validated_panel(candidate, names, schedule=schedule)
        audit_ranks(candidate)
        pd.testing.assert_frame_equal(candidate[[*META, *LABELS]],
                                      fit[[*META, *LABELS]].reset_index(drop=True), check_exact=True)
        fit_path = OUT / "engineered_fixed_fit_input.csv"
        candidate.to_csv(fit_path, index=False, date_format="%Y-%m-%d")
        loaded = pd.read_csv(fit_path, parse_dates=[*SCHEDULE, "label_known_date", "rank_known_date"],
                             float_precision="round_trip")
        pd.testing.assert_frame_equal(loaded, candidate, check_exact=True)
        summary.update(
            engineered_final_mature_rows=len(candidate), engineered_final_mature_key_sha256=fingerprint(candidate),
            engineered_final_target_and_clock_sha256=fingerprint(candidate, [*META, *LABELS]),
            engineered_final_fixed_fit_file_sha256=file_sha256(fit_path),
        )
    summary["windows"] = rows
    (OUT / "raw_engineered_crosscheck.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"same_pool_comparison_ready": paired, "windows": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
