"""Evaluate frozen fundamental exposures on the r1 development sample only."""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import file_sha256
from .factor_diagnostics import check_tuning_samples, select_windows
from .factor_engineering_metrics import _coverage_tables, _ic_tables
from .features import FEATURES, standardize_cross_section
from .fundamental_diagnostic_metrics import (
    FACTORS, KEY, coverage_tables, economics_tables, incremental_tables, matched_samples,
    structure_tables,
)
from .models import _sample_fingerprint
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json


LOG = logging.getLogger(__name__)
RAW = tuple(f"raw_{feature}" for feature in FEATURES)
COVERAGE_COLUMNS = [*KEY, "ff12", "industry_status", "eligible", "split"]
DEVELOPMENT_COLUMNS = [
    *COVERAGE_COLUMNS, *FEATURES, *RAW, "signal_market_cap_usd", "entry_date", "exit_date", "forward_return",
    "holding_return", "label_known_date", "entry_executable", "target_rank", "rank_known_date",
]
DATES = ("signal_date", "entry_date", "exit_date", "label_known_date", "rank_known_date")
EXPECTED_WINDOWS = {"train": (119, 59_049), "validation": (47, 23_556)}


def read_panel_windows(path, config):
    """Project test stock-months onto coverage columns before decoding any outcomes."""
    coverage, development = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        coverage_indices = [header.index(column) for column in COVERAGE_COLUMNS]
        development_indices = [header.index(column) for column in DEVELOPMENT_COLUMNS]
        date_index = header.index("signal_date")
        split_index = header.index("split")
        for row in reader:
            month, split = row[date_index][:7], row[split_index]
            if split not in {"train", "validation", "test"}:
                continue
            coverage.append(tuple(row[index] for index in coverage_indices))
            if (config.train_start <= month <= config.initial_train_end
                    or config.validation_start <= month <= config.validation_end):
                development.append(tuple(row[index] for index in development_indices))

    coverage = pd.DataFrame.from_records(coverage, columns=COVERAGE_COLUMNS)
    development = pd.DataFrame.from_records(development, columns=DEVELOPMENT_COLUMNS)
    for frame in (coverage, development):
        frame["permno"] = pd.to_numeric(frame.permno, errors="raise").astype("int64")
        frame["ff12"] = pd.to_numeric(frame.ff12, errors="raise").astype("Int64")
        frame["eligible"] = frame.eligible.map({"True": True, "False": False})
        if frame.eligible.isna().any() or frame.duplicated(KEY).any():
            raise ValueError("r1 eligibility or stock-month keys are invalid.")
        for name in set(DATES) & set(frame):
            frame[name] = pd.to_datetime(frame[name], errors="raise")
    if development.signal_date.dt.to_period("M").ge(pd.Period(config.test_start)).any():
        raise ValueError("A test signal reached the development reader.")
    for name in [*FEATURES, *RAW, "signal_market_cap_usd", "forward_return", "holding_return", "target_rank"]:
        development[name] = pd.to_numeric(development[name], errors="raise")
    development["entry_executable"] = development.entry_executable.map({"True": True, "False": False})
    return coverage, development


def _check_keys(frame, label):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"{label} contains missing or duplicated stock-month keys.")


def _read_sources(prepared, engineered, fit_audit, factor_path, universe, config):
    prepared_file = prepared / "manifest.json"
    prepared_manifest = read_json(prepared_file)
    verify_artifacts(prepared, {name: prepared_manifest["artifact_sha256"][name]
                                for name in ("panel_full.csv", "schedule.csv")})
    engineered_manifest = read_json(engineered / "manifest.json")
    if (engineered_manifest["inputs"]["prepared_manifest_sha256"] != file_sha256(prepared_file)
            or engineered_manifest["inputs"]["panel_sha256"] != prepared_manifest["artifact_sha256"]["panel_full.csv"]):
        raise ValueError("The frozen Engineered 8 must use the supplied r1 panel.")
    engineered_name = "features/engineered_features_train_validation.csv"
    verify_artifacts(engineered, {engineered_name: engineered_manifest["artifacts_sha256"][engineered_name]})
    engineered_columns = tuple(name.replace("eng_", "eng_raw_", 1) for name in engineered_manifest["model_input_order"])
    coverage, development = read_panel_windows(prepared / "panel_full.csv", config)
    schedule = read_frame(prepared / "schedule.csv")
    _, calendars, scored, archive_audit = select_windows(development, schedule, config)
    check_tuning_samples(archive_audit, read_frame(fit_audit))
    for row in archive_audit.itertuples(index=False):
        if (row.months, row.rank_ic_rows) != EXPECTED_WINDOWS[row.window]:
            raise ValueError(f"Unexpected r1 development baseline for {row.window}.")

    factors = pd.read_csv(factor_path, parse_dates=["signal_date"], dtype={"gvkey": "string"})
    _check_keys(factors, "Fundamental feature table")
    universe_keys = pd.read_csv(universe, usecols=KEY, parse_dates=["signal_date"])
    if not universe_keys[KEY].equals(factors[KEY]):
        raise ValueError("Fundamental rows must match universe rows in original order.")
    if len(universe_keys) != 132_557:
        raise ValueError("Expected the 132,557-row team universe export.")
    if not pd.MultiIndex.from_frame(coverage[KEY]).isin(pd.MultiIndex.from_frame(factors[KEY])).all():
        raise ValueError("The r1 stock-month keys are absent from the fundamental table.")
    for name in FACTORS:
        factors[name] = pd.to_numeric(factors[name], errors="raise")
        if np.isinf(factors[name]).any():
            raise ValueError(f"Non-finite values in the canonical {name} feature.")

    engineered_frame = pd.read_csv(engineered / engineered_name,
                                   usecols=[*KEY, "engineered_eligible", *engineered_columns],
                                   parse_dates=["signal_date"])
    _check_keys(engineered_frame, "Frozen Engineered 8")
    if engineered_frame.signal_date.dt.to_period("M").ge(pd.Period(config.test_start)).any():
        raise ValueError("The Engineered 8 archive contains post-validation stock-month keys.")
    status_columns = [name for name in factors if name.endswith("_status")]
    age_columns = [name for name in factors if name.endswith("_age_days")]
    factor_coverage = factors[[*KEY, *FACTORS, *status_columns, *age_columns]]
    return coverage.merge(factor_coverage, on=KEY, validate="1:1"), scored, calendars, archive_audit, factors, (
        engineered_frame, engineered_columns, engineered / engineered_name,
    )


def _settlement_inputs(ledger_path, benchmark_path, config):
    """Use reviewed isolated path returns and known risk-free cash for blocked entries."""
    usecols = [*KEY, "split", "corrected_holding_return", "resolution_status", "reconciliation_status",
               "settlement_date", "entry_date", "exit_date"]
    rows = []
    with ledger_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["split"] in {"train", "validation"} and row["signal_date"][:7] < config.test_start:
                rows.append({name: row[name] for name in usecols})
    ledger = pd.DataFrame(rows, columns=usecols)
    for name in [column for column in DATES if column in ledger] + ["settlement_date"]:
        ledger[name] = pd.to_datetime(ledger[name], errors="raise")
    ledger["permno"] = pd.to_numeric(ledger.permno).astype("int64")
    ledger["corrected_holding_return"] = pd.to_numeric(ledger.corrected_holding_return)
    _check_keys(ledger, "Settlement ledger")
    benchmark = pd.read_csv(benchmark_path, usecols=["date", "rf_ret"], parse_dates=["date"])
    benchmark = benchmark.loc[benchmark.date.le(config.final_fit_date)]
    return ledger, benchmark


def _apply_reviewed_returns(work, ledger, config, window):
    cutoff = config.initial_fit_date if window == "train" else config.final_fit_date
    relevant = ledger.loc[ledger.split.eq(window)].drop(columns="split")
    combined = work.merge(relevant, on=KEY, how="left", suffixes=("", "_ledger"), validate="1:1")
    arrived = combined.settlement_date.le(cutoff)
    approved = combined.reconciliation_status.eq("reflected_exact") & combined.resolution_status.isin(
        ["resolved_original_data", "resolved_other_reliable_evidence"]
    )
    interval_match = combined.entry_date.eq(combined.entry_date_ledger) & combined.exit_date.eq(combined.exit_date_ledger)
    if (approved & ~interval_match).any():
        raise ValueError("A reviewed settlement path disagrees with the r1 holding interval.")
    return combined.holding_return.fillna(combined.corrected_holding_return.where(approved & arrived & interval_match))


def _read_directions(frozen_config):
    import tomllib

    with frozen_config.open("rb") as stream:
        frozen = tomllib.load(stream)
    configured = frozen.get("directions") or frozen.get("direction")
    if configured is None:
        configured = {name: frozen.get("factors", {}).get(name, {}).get("direction") for name in FACTORS}
    translations = {"higher": 1, "positive": 1, "lower": -1, "negative": -1}
    directions = {name: translations.get(configured.get(name), configured.get(name)) for name in FACTORS}
    if any(direction not in {-1, 1} for direction in directions.values()):
        raise ValueError(f"Every factor direction must be frozen in {frozen_config} before diagnostics.")
    return directions


def _verify_completed_build(manifest_path, factors, latest, config):
    build = read_json(manifest_path)
    archive = build.get("snapshot_extract_manifest", {})
    if build.get("is_pilot") or not archive.get("full_scan") or not archive.get("crc_verified"):
        raise ValueError("Empirical diagnostics require a completed build from the CRC-verified full snapshot.")
    paths = [factors, config] + ([latest] if latest.is_file() else [])
    actual = {path.name: file_sha256(path) for path in paths}
    if any(build.get("outputs_sha256", {}).get(name) != digest for name, digest in actual.items()):
        raise ValueError("The factor artifacts differ from the completed build manifest.")
    return actual


def run(args):
    from .fundamental_diagnostic_reports import write_reports
    from .fundamental_version_diagnostics import version_comparison
    from .raw_validation_diagnostics import monthly_risk_free

    config = load_config(args.config)
    frozen_config = args.root / "fundamental_config.toml"
    frozen_definitions = args.root / "Fundamental_Feature_Definitions.md"
    build_manifest = args.root / "fundamental_build_manifest.json"
    source_hashes = _verify_completed_build(build_manifest, args.factors, args.latest, frozen_config)
    directions = _read_directions(frozen_config)
    source_hashes.update({path.name: file_sha256(path) for path in
                          (build_manifest, frozen_definitions, args.universe, args.fit_audit, args.ledger, args.benchmark,
                           args.config, args.prepared / "panel_full.csv", args.prepared / "schedule.csv")})
    coverage, scored, calendars, archive_audit, factors, engineered = _read_sources(
        args.prepared, args.engineered, args.fit_audit, args.factors, args.universe, config,
    )
    engineered_frame, engineered_columns, engineered_path = engineered
    source_hashes[engineered_path.name] = file_sha256(engineered_path)
    ledger, benchmark = _settlement_inputs(args.ledger, args.benchmark, config)
    tables = {**coverage_tables(coverage), "r1_sample_audit": archive_audit}
    manifest_rows = []
    output_parts = {}
    raw_scored = {}
    for window, candidates in scored.items():
        LOG.info("Running %s diagnostics on %s eligible rows", window, len(candidates))
        work = candidates.merge(factors, on=KEY, how="left", validate="1:1", suffixes=("", "_fundamental"))
        work = work.merge(engineered_frame, on=KEY, how="left", validate="1:1", suffixes=("", "_engineered"))
        if len(work) != len(candidates) or not work[KEY].equals(candidates[KEY].reset_index(drop=True)):
            raise ValueError(f"Fundamental join changed the r1 {window} eligible sample.")
        if work.engineered_eligible.isna().any():
            raise ValueError("The frozen Engineered 8 must account for every r1 development stock-month.")
        work["holding_return"] = _apply_reviewed_returns(work, ledger, config, window)
        raw_scored[window] = work.copy(deep=False)
        feature_sets, sample_rows = matched_samples(work, RAW, engineered_columns, window)
        manifest_rows.extend(sample_rows)
        dates = pd.DatetimeIndex(calendars[window].signal_date)
        risk_free = monthly_risk_free(calendars[window], benchmark).set_index("signal_date").rf_return
        standard, constants = standardize_cross_section(work[list(FACTORS)], work.signal_date, config.winsor_limits)
        standard = standard.mul(directions)
        scaled = work.assign(**{name: standard[name] for name in FACTORS})
        outcome = scaled[[*KEY, *FACTORS, "forward_return"]]
        outputs = _ic_tables(outcome, FACTORS, window, dates, {}, (), config.hac_lags)
        outputs.pop("partial_ic_summary")
        outputs.pop("ic_blocks")
        pre = _coverage_tables(work, list(FACTORS), window, dates)["distributions"].assign(stage="raw")
        post = _coverage_tables(scaled, list(FACTORS), window, dates)["distributions"].assign(stage="winsorized_z")
        outputs["factor_distributions"] = pd.concat([pre, post], ignore_index=True)
        outputs["constant_months"] = constants.assign(window=window)
        outputs.update(structure_tables(work, feature_sets, window, config))
        outputs.update(incremental_tables(scaled, RAW, engineered_columns, window, config))
        outputs.update(economics_tables(work, scaled, window, risk_free, config))
        for name, table in outputs.items():
            output_parts.setdefault(name, []).append(table)

    tables.update({name: pd.concat(parts, ignore_index=True) for name, parts in output_parts.items()})
    tables["matched_sample_audit"] = pd.DataFrame(manifest_rows)
    latest_available = args.latest.is_file()
    if latest_available:
        latest = pd.read_csv(args.latest, parse_dates=["signal_date"], dtype={"gvkey": "string"})
        tables.update(version_comparison(raw_scored, latest, FACTORS, directions, config))
    if file_sha256(frozen_config) != source_hashes[frozen_config.name] or file_sha256(frozen_definitions) != source_hashes[
        frozen_definitions.name
    ]:
        raise ValueError("Frozen factor definitions changed during diagnostics.")

    with output_directory(args.root / "diagnostics") as staging:
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        report_dir = staging / "reports"
        report_dir.mkdir()
        write_reports(report_dir, tables, directions, latest_available)
        write_json(staging / "diagnostic_manifest.json", {
            "source_sha256": source_hashes, "directions": directions, "archive_audit": archive_audit.to_dict("records"),
            "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in (
                "fundamental_diagnostics.py", "fundamental_diagnostic_metrics.py", "fundamental_diagnostic_reports.py",
                "fundamental_version_diagnostics.py",
            )},
            "development_samples": manifest_rows, "factors": FACTORS, "formal_test_outcomes_used": 0,
            "formal_test_scope": "coverage columns only", "formal_model_fits": 0,
            "fundamental_r1_join_rows": len(coverage), "covered_key_sha256": _sample_fingerprint(coverage),
            "artifact_sha256": {path.relative_to(staging).as_posix(): file_sha256(path)
                                for path in sorted(staging.rglob("*")) if path.is_file()},
        })
    for name in ("Fundamental_Diagnostics_Report.md", "Fundamental_Diagnostics_Summary.md"):
        source = args.root / "diagnostics" / "reports" / name
        (args.root / name).write_bytes(source.read_bytes())
    LOG.info("Diagnostics complete under %s", args.root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/fundamental_features_v04"))
    parser.add_argument("--prepared", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    parser.add_argument("--engineered", type=Path, default=Path("results/factor_engineering_v04/final"))
    parser.add_argument("--fit-audit", type=Path, default=Path("results/raw_models_validation_v04/tune/fit_audit.csv"))
    parser.add_argument("--universe", type=Path, default=Path("handoff_xinshu/data/universe_monthly.csv.gz"))
    parser.add_argument("--ledger", type=Path, default=Path("results/settlement_review_v04/settlement_audit_ledger.csv"))
    parser.add_argument("--benchmark", type=Path, default=Path("handoff_xinshu/data/benchmark_daily.csv.gz"))
    parser.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    parser.add_argument("--factors", type=Path)
    parser.add_argument("--latest", type=Path)
    args = parser.parse_args(argv)
    args.factors = args.factors or args.root / "fundamental_features_monthly.csv.gz"
    args.latest = args.latest or args.root / "latest_compustat_same_quarters.csv.gz"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
