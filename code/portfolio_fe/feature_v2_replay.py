"""Run strict Stage 12 validation portfolios on independently audited cohorts."""

import argparse
from dataclasses import dataclass, field
import logging
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from results.raw_validation_backtest_v04_r1.verify_replay_invariants import (
    DATE_GRID, TRADE_KINDS, benchmark_reference, csv, expected_targets, relative_path, verify_path,
)
from results.settlement_review_v04.audit_final_validation_exposure import BOOKING_KINDS, identify_blockers

from .backtest import build_targets
from .config import StudyConfig
from .data import KEY, file_sha256, identify_tables, load_market
from .engineered_valuation_backtest_analysis import PATH_FILES, _check_unfilled_orders
from .metrics import performance_metrics, prediction_metrics
from .pipeline import output_directory, read_frame, read_json, runtime_info, verify_artifacts, write_json
from .replay import ReplayPath, Strategy, _passive_path, _simulate
from .returns import MarketEngine
from .settlement import add_successor_history, read_settlements


VALIDATION = Path("results/feature_v2_validation_v04")
BACKTEST = Path("results/feature_v2_backtest_v04")
R1 = Path("results/real_data_prepared_v04_r1/manifest.json")
APPROVED = Path("results/raw_validation_backtest_v04_r1/manifest.json")
MATRIX = "Feature_V2_Experiment_Matrix.csv"
FEES = (0, 5, 10, 25)
LOG = logging.getLogger(__name__)


@dataclass
class MarketContext:
    engine: MarketEngine
    config: StudyConfig
    input_hashes: dict
    evidence: dict
    benchmark: pd.DataFrame
    events: pd.DataFrame
    terms: pd.DataFrame
    security_intervals: dict = field(default_factory=dict)
    archive_forecasts: dict = field(default_factory=dict)

    def holding(self, permno, entry, exit_):
        """Return the verified individual holding outcome once across all nested pools."""
        key = (int(permno), entry, exit_)
        if key not in self.security_intervals:
            self.security_intervals[key] = self.engine.label(*key)
        _, holding, _, note = self.security_intervals[key]
        return holding, note


def market_context(root):
    r1 = read_json(root / R1)
    config = StudyConfig.from_dict(r1["config"])
    if tuple(config.cost_bps) != FEES or config.top_n != 50 or config.main_cost_bps != 5:
        raise ValueError("Expected existing strict Top 50 and four approved validation fees.")
    data_dir = root / relative_path(r1["input_dir"])
    files = identify_tables(data_dir)
    if {table: file_sha256(path) for table, path in files.items()} != r1["input_sha256"]:
        raise ValueError("Handoff market SHA-256 differs from r1.")
    evidence = read_json(root / APPROVED)["supplemental_evidence"]
    overlays = {name: root / relative_path(item["path"]) for name, item in evidence.items()}
    for name, path in overlays.items():
        if file_sha256(path) != evidence[name]["sha256"]:
            raise ValueError(f"Approved {name} SHA-256 differs from Stage 5.")
    data = load_market(data_dir)
    instructions = read_settlements(overlays["settlements"], data.events)
    data = add_successor_history(data, overlays["successor_history"])
    engine = MarketEngine(data, settlement_instructions=instructions, require_verified_settlements=True)
    benchmark = csv(files["benchmark_daily"])
    events = csv(files["delisting_events"], usecols=["permno", "deldlydt", "daily_event_ret"])
    terms = csv(overlays["settlements"])
    return MarketContext(engine, config, r1["input_sha256"], evidence, benchmark,
                         events.rename(columns={"deldlydt": "date"}), terms.rename(columns={"deldlydt": "date"}))


def covered_segments(schedule, observed_signals):
    """Split observed signal dates at gaps without synthesizing missing monthly rebalances."""
    known = pd.Index(observed_signals)
    signals = schedule.signal_date
    if not known.isin(signals).all() or signals.isna().any() or not signals.is_unique:
        raise ValueError("Observed forecast dates must belong to the unique validation calendar.")
    if (not signals.is_monotonic_increasing or
            not np.array_equal(schedule.entry_date.iloc[1:], schedule.exit_date.iloc[:-1])):
        raise ValueError("The source validation calendar must be continuous.")
    covered = np.flatnonzero(signals.isin(known))
    breaks = np.flatnonzero(np.diff(covered) > 1) + 1
    blocks = np.split(covered, breaks)
    return [schedule.iloc[block].reset_index(drop=True) for block in blocks if len(block)]


def _load_cohort(prepared, tuned, market, cohort):
    prep, tune = (read_json(folder / "manifest.json") for folder in (prepared, tuned))
    prep_hash = file_sha256(prepared / "manifest.json")
    tune_hash = file_sha256(tuned / "manifest.json")
    prediction_hash = file_sha256(tuned / "predictions.csv")
    if (prep["stage"] != "prepare" or prep.get("validation_only") is not True
            or prep.get("test_outcome_rows_parsed") != 0 or tune["stage"] != "tune"
            or tune.get("validation_only") is not True
            or prep["input_sha256"] != market.input_hashes
            or StudyConfig.from_dict(prep["config"]) != market.config
            or tune["prepared_manifest_sha256"] != prep_hash or tune["predictions_sha256"] != prediction_hash):
        raise ValueError(f"{cohort}: prepared inputs or validation forecast provenance mismatch.")
    verify_artifacts(prepared, {name: prep["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    panel = read_frame(prepared / "panel_full.csv")
    if not panel.split.isin(["train", "validation"]).all() or panel.duplicated(KEY).any():
        raise ValueError(f"{cohort}: stage 12 preparation has repeated keys or includes another split.")
    panel = panel.loc[panel.split.eq("validation")].copy()
    scores = read_frame(tuned / "predictions.csv")
    if (scores.empty or not scores.split.eq("validation").all() or not scores.training_scheme.eq("fixed").all()
            or scores.duplicated(["model_id", *KEY]).any() or not np.isfinite(scores.prediction).all()
            or not scores.fit_date.le(scores.signal_date).all()):
        raise ValueError(f"{cohort}: invalid fixed validation scores.")
    expected = panel.loc[panel.eligible, KEY].sort_values(KEY, ignore_index=True)
    for name, group in scores.groupby("model_id", sort=False):
        if not group[KEY].sort_values(KEY, ignore_index=True).equals(expected):
            raise ValueError(f"{cohort}/{name}: validation forecast keys differ from the eligible sample.")
    schedule = read_frame(prepared / "schedule.csv")
    month = schedule.signal_date.dt.strftime("%Y-%m")
    config = market.config
    schedule = schedule.loc[month.between(config.validation_start, config.validation_end), DATE_GRID].reset_index(drop=True)
    if not schedule.signal_date.dt.to_period("M").equals(pd.Series(pd.period_range(
            config.validation_start, config.validation_end, freq="M"), name="signal_date")):
        raise ValueError(f"{cohort}: validation calendar differs from the approved monthly schedule.")
    execution = panel.loc[panel.eligible, DATE_GRID].drop_duplicates().sort_values("signal_date", ignore_index=True)
    if not execution.equals(schedule.loc[schedule.signal_date.isin(execution.signal_date)].reset_index(drop=True)):
        raise ValueError(f"{cohort}: eligible execution dates differ from the common market schedule.")
    hashes = dict(prepared_manifest_sha256=prep_hash, prediction_manifest_sha256=tune_hash,
                  predictions_sha256=prediction_hash, benchmark_daily_sha256=market.input_hashes["benchmark_daily"],
                  settlements_sha256=market.evidence["settlements"]["sha256"],
                  successor_history_sha256=market.evidence["successor_history"]["sha256"])
    return panel, scores, schedule, hashes


def _path(root, model, fee, fallback):
    return root / "runs" / model / "fixed" / "equal" / f"{fee:g}bps" / f"delret_{fallback:g}"


def _reusable_archive(root, market, record, group, schedule):
    """Only copy historical path bytes for a validated frozen scoring vector and schedule."""
    if not record.archive_model_id or not record.archive_tune or not record.archive_replay:
        return None
    archived, tune = (root / relative_path(getattr(record, key)) for key in ("archive_replay", "archive_tune"))
    source_tune = read_json(tune / "manifest.json")
    manifest = read_json(archived / "manifest.json")
    if (manifest.get("split") != "validation" or manifest.get("rank_weight")
            or not manifest.get("require_verified_settlements") or tuple(manifest["fee_bps"]) != FEES
            or manifest["supplemental_evidence"] != market.evidence
            or manifest["prediction_manifest_sha256"] != file_sha256(tune / "manifest.json")
            or manifest["prepared_manifest_sha256"] != source_tune["prepared_manifest_sha256"]
            or manifest["predictions_sha256"] != source_tune["predictions_sha256"]):
        raise ValueError(f"{record.model_id}: replay archive provenance or execution rules differ.")
    if tune not in market.archive_forecasts:
        source = tune / "predictions.csv"
        if file_sha256(source) != source_tune["predictions_sha256"]:
            raise ValueError(f"{record.model_id}: archived prediction bytes have changed.")
        market.archive_forecasts[tune] = read_frame(source)
    archive_scores = market.archive_forecasts[tune]
    original = archive_scores.loc[archive_scores.model_id.eq(record.archive_model_id)]
    fields = [*KEY, "prediction", "fit_date", "split", "training_scheme"]
    pd.testing.assert_frame_equal(original[fields].sort_values(KEY, ignore_index=True),
                                  group[fields].sort_values(KEY, ignore_index=True), check_exact=True)
    date_grid = read_frame(archived / "SP500_TR_monthly.csv")[DATE_GRID]
    if not date_grid.equals(schedule[DATE_GRID]):
        return None
    return archived, record.archive_model_id


def _archive_path(source, destination):
    destination.mkdir(parents=True)
    hashes = {}
    for filename in PATH_FILES:
        path = source / filename
        copyfile(path, destination / filename)
        hashes[filename] = file_sha256(path)
        if file_sha256(destination / filename) != hashes[filename]:
            raise ValueError(f"Archive path copy differs for {filename}.")
    daily = csv(destination / "daily.csv", parse_dates=["date", "signal_date"])
    monthly = read_frame(destination / "monthly.csv")
    return ReplayPath(daily, monthly), hashes


def _preflight(out, planned, eligible, market):
    rows = eligible[KEY + ["entry_date", "exit_date", "entry_executable"]].copy()
    checks = [market.holding(*key) for key in rows[["permno", "entry_date", "exit_date"]].itertuples(index=False, name=None)]
    checked = pd.DataFrame(checks, columns=["holding_return", "forward_label_review_status"], index=rows.index)
    rows = rows.join(checked)
    rows["entry_unexecutable"] = rows.forward_label_review_status.eq("entry_unexecutable")
    rows["entry_evidence_revision"] = rows.entry_executable.ne(~rows.entry_unexecutable)
    rows["entry_executable"] = ~rows.entry_unexecutable
    rows["holding_evidence_missing"] = rows.holding_return.isna() & ~rows.entry_unexecutable
    summaries, exceptions = [], []
    for name, targets in planned.items():
        held = targets.merge(rows, on=KEY, how="left", validate="one_to_one")
        if held.forward_label_review_status.isna().any():
            raise AssertionError(f"{name}: target missing from settlement screening.")
        unknown = held.holding_evidence_missing
        unexecutable = held.entry_unexecutable
        summaries.append(dict(model_id=name, planned_targets=len(held),
                              screened_signal_months=int(held.signal_date.nunique()),
                              planned_unexecutable_entries=int(unexecutable.sum()),
                              planned_entry_evidence_revisions=int(held.entry_evidence_revision.sum()),
                              planned_missing_holding_evidence=int(unknown.sum()),
                              signal_months_with_missing_planned_evidence=int(held.loc[unknown, "signal_date"].nunique()),
                              first_signal_with_missing_planned_evidence=held.loc[unknown, "signal_date"].min()))
        exceptions.append(held.loc[unknown | unexecutable | held.entry_evidence_revision].assign(model_id=name))
    pd.DataFrame(summaries).to_csv(out / "settlement_preflight.csv", index=False)
    pd.concat(exceptions, ignore_index=True).to_csv(out / "settlement_preflight_exceptions.csv", index=False)
    fields = ["holding_return", "entry_executable"]
    return eligible.drop(columns=fields).merge(rows[KEY + fields], on=KEY, validate="one_to_one")


def _save_passive(out, sample):
    for name, daily_col, monthly_col in (
        ("SP500_TR", "sp500_total_ret", "sp500_return"), ("RF", "rf_ret", "rf_return"),
    ):
        passive = _passive_path(sample, daily_col, monthly_col)
        passive.daily[["date", "net_return", "nav"]].to_csv(out / f"{name}_daily.csv", index=False)
        passive.monthly[DATE_GRID + ["net_return"]].to_csv(out / f"{name}_monthly.csv", index=False)


def _strict_review(out, market, schedule, scores, panel, paths, summary, cohort, sources, hashes):
    """Reconcile the simulated cash, securities, fills, fees and returns independently from ledgers."""
    audit_schedule = schedule.assign(**{key: schedule[key].dt.strftime("%Y-%m-%d") for key in DATE_GRID})
    audit_scores = scores.assign(signal_date=scores.signal_date.dt.strftime("%Y-%m-%d"))
    keys = panel[KEY].assign(signal_date=panel.signal_date.dt.strftime("%Y-%m-%d"))
    benchmark_days, benchmark_months, passive_checks = benchmark_reference(out, market.benchmark, audit_schedule)
    checks, blockers, settlements = [], [], []
    for name, fee in paths:
        folder = _path(out, name, fee, market.config.fallback_delret)
        source = sources[name]
        model = name if name != f"EW_{cohort}" else "EW"
        expected = expected_targets(model, audit_scores, keys, market.config.top_n)
        actual = summary.loc[summary.model_id.eq(name) & summary.cost_bps.eq(fee)]
        check = verify_path(folder, name, fee, market.config.fallback_delret,
                            audit_schedule, benchmark_days, benchmark_months, market.events, market.terms,
                            expected, actual, passive_checks, hashes)
        if check["estimated_events"]:
            raise AssertionError(f"{cohort}/{name}: estimate entered a strict real validation portfolio.")
        daily = paths[name, fee].daily
        ledger = csv(folder / "trades_and_events.csv", dtype={"successor": "Int64"},
                     parse_dates=["signal_date", "date", "cash_available_date"])
        check.update(_check_unfilled_orders(folder, ledger, audit_schedule))
        check.update(source=source, training_scheme="fixed", weighting_scheme="equal")
        checks.append(check)
        bookings = ledger.loc[ledger.kind.isin(BOOKING_KINDS)]
        unresolved = identify_blockers(name, ledger, bookings, daily)
        blockers.append(unresolved.rename(columns={"portfolio": "model_id"}).assign(cost_bps=fee))
        settlements.append(ledger.loc[~ledger.kind.isin(TRADE_KINDS)].assign(model_id=name, cost_bps=fee))
    verified = pd.DataFrame(checks)
    verified["first_unverified_permno"] = verified.first_unverified_permno.astype("Int64")
    return verified, pd.concat(blockers, ignore_index=True), pd.concat(settlements, ignore_index=True)


def _run_segment(root, market, out, cohort, segment, panel, scores, schedule, matrix, hashes, planned_months):
    config = market.config
    panel = panel.loc[panel.signal_date.isin(schedule.signal_date)].copy()
    eligible = panel.loc[panel.eligible].copy()
    scores = scores.loc[scores.signal_date.isin(schedule.signal_date)].copy()
    ids = list(matrix.model_id)
    ew = f"EW_{cohort}"
    if len(ids) != len(set(ids)) or set(ids) != set(scores.model_id) or ew in ids:
        raise ValueError(f"{cohort}: experiment matrix and Stage 12 forecasts disagree.")
    planned = {name: build_targets(scores.loc[scores.model_id.eq(name)], config.top_n) for name in ids}
    planned[ew] = build_targets(eligible[KEY], top_n=None)
    strict_panel = _preflight(out, planned, eligible, market)
    cutoff = pd.Timestamp(config.final_fit_date)
    mature = strict_panel.label_known_date.le(cutoff) & strict_panel.rank_known_date.le(cutoff)
    strict_panel["forward_return"] = strict_panel.forward_return.where(mature)
    groups = {name: group for name, group in scores.groupby("model_id", sort=False)}
    record_by_model = {record.model_id: record for record in matrix.itertuples(index=False)}
    paths, reused, sources = {}, [], {}
    for name, targets in planned.items():
        archive = (_reusable_archive(root, market, record_by_model[name], groups[name], schedule)
                   if name != ew else None)
        sources[name] = "reused_archive" if archive is not None else "replayed"
        for fee in config.cost_bps:
            fallback = config.fallback_delret
            if archive is None:
                paths[name, fee] = _simulate(Strategy(name, cohort), targets, schedule, market.engine,
                                              fee, fallback, out, panel)
            else:
                original, archived_id = archive
                source = _path(original, archived_id, fee, fallback)
                paths[name, fee], digests = _archive_path(source, _path(out, name, fee, fallback))
                reused.append({"model_id": name, "fee_bps": fee, "original_model_id": archived_id,
                               "source": source.relative_to(root).as_posix(), "sha256": digests})

    summary = pd.DataFrame([dict(model_id=name, cost_bps=fee, training_scheme="fixed", weighting_scheme="equal",
                                 fallback_delret=config.fallback_delret,
                                 **performance_metrics(path.daily, path.monthly, {"ew": paths[ew, fee].daily},
                                                       gross_daily=paths[name, 0].daily, annual_days=config.annual_days))
                            for (name, fee), path in paths.items()])
    sample = paths[ew, 0]
    _save_passive(out, sample)
    verified, blockers, settlements = _strict_review(out, market, schedule, scores, eligible, paths, summary,
                                                     cohort, sources, hashes)
    paths_summary = zip(("replay_invariants", "settlement_blockers", "settlement_events"),
                        (verified, blockers, settlements))
    for name, frame in paths_summary:
        frame.to_csv(out / f"{name}.csv", index=False)
    # These counts are audit metrics for the simulated block. Returns at the
    # first unverified economic mark remain unavailable throughout the path.
    summary.to_csv(out / "performance.csv", index=False)
    forecast, forecast_summary = prediction_metrics(scores, strict_panel, rf_monthly=sample.monthly,
                                                     hac_lags=config.hac_lags, date_grid=schedule.signal_date)
    returns = [paths[model, 0].monthly[["signal_date", "net_return", "nav_valid"]].assign(model_id=model)
               for model in ids]
    top50 = pd.concat(returns, ignore_index=True).rename(columns={"net_return": "top50_gross_return",
                                                                "nav_valid": "top50_gross_verified"})
    forecast = forecast.merge(top50, on=["signal_date", "model_id"], validate="one_to_one")
    forecast.to_csv(out / "prediction_monthly.csv", index=False)
    forecast_summary.to_csv(out / "prediction_summary.csv", index=False)
    write_json(out / "manifest.json", {
        "stage": "replay", "split": "validation", "experiment": "feature_v2", "cohort": cohort,
        "segment": segment, "scheduled_validation_months": planned_months, "segment_signal_months": len(schedule),
        "first_signal_date": schedule.signal_date.iloc[0].strftime("%Y-%m-%d"),
        "last_signal_date": schedule.signal_date.iloc[-1].strftime("%Y-%m-%d"),
        "model_ids": ids, "ew_model_id": ew, "fee_bps": list(config.cost_bps),
        "require_verified_settlements": True, "rank_weight": False,
        "fallback_delret": config.fallback_delret, "supplemental_evidence": market.evidence,
        "input_sha256": market.input_hashes, "archive_paths_reused": reused,
        "output_sha256": {file.name: file_sha256(file) for file in sorted(out.glob("*.csv"))}, **hashes,
    })
    LOG.info("%s block %s: independently audited %s paths on %s signal months, EW has %s verified months at 5 bps.",
             cohort, segment, len(verified), len(schedule),
             verified.loc[verified.model_id.eq(ew) & verified.cost_bps.eq(config.main_cost_bps), "verified_months"].item())
    return forecast


def replay_cohort(root, validation, destination, cohort, matrix, market):
    prepared, tuned = (validation / subdir / cohort for subdir in ("prepared", "tune"))
    panel, scores, schedule, hashes = _load_cohort(prepared, tuned, market, cohort)
    segments = covered_segments(schedule, panel.loc[panel.eligible, "signal_date"].unique())
    if not segments:
        raise ValueError(f"{cohort}: no validation signal dates with eligible input.")
    with output_directory(destination) as out:
        months = []
        ledger = []
        for number, segment in enumerate(segments, 1):
            block = out if number == 1 else out / "segments" / f"block_{number:02d}"
            block.mkdir(parents=True, exist_ok=True)
            forecast = _run_segment(root, market, block, cohort, number, panel, scores, segment, matrix, hashes,
                                    len(schedule))
            months.append(forecast.assign(segment=number))
            ledger.append(dict(segment=number, forecast_months=len(segment),
                               first_signal_date=segment.signal_date.iloc[0], last_signal_date=segment.signal_date.iloc[-1]))
        pd.concat(months, ignore_index=True).to_csv(out / "prediction_monthly_all_blocks.csv", index=False)
        coverage = pd.DataFrame(ledger)
        coverage.insert(0, "cohort", cohort)
        coverage.to_csv(out / "signal_coverage.csv", index=False)
        manifest = read_json(out / "manifest.json")
        manifest["segments"] = len(segments)
        manifest["forecast_signal_months"] = int(coverage.forecast_months.sum())
        manifest["output_sha256"].update({name: file_sha256(out / name) for name in (
            "prediction_monthly_all_blocks.csv", "signal_coverage.csv",
        )})
        write_json(out / "manifest.json", manifest)


def consolidate(destination, matrix):
    """Combine audit records for completed cohorts; fee paths remain immutable in their cohort folders."""
    files = ("replay_invariants", "settlement_preflight", "settlement_blockers", "signal_coverage")
    tables = {name: [] for name in files}
    manifests = {}
    for cohort in matrix.cohort.unique():
        folder = destination / "replays" / cohort
        if not (folder / "manifest.json").exists():
            continue
        phase = read_json(folder / "manifest.json")
        manifests[cohort] = file_sha256(folder / "manifest.json")
        coverage = csv(folder / "signal_coverage.csv")
        tables["signal_coverage"].append(coverage)
        for number in coverage.segment:
            block = folder if number == 1 else folder / "segments" / f"block_{number:02d}"
            release = read_json(block / "manifest.json")
            common = dict(cohort=cohort, segment=number, scheduled_validation_months=phase["scheduled_validation_months"],
                          forecast_signal_months=phase["forecast_signal_months"],
                          covered_first_signal_month=release["first_signal_date"],
                          covered_last_signal_month=release["last_signal_date"],
                          strategy_path=block.relative_to(destination).as_posix())
            for name in files[:-1]:
                check = block / f"{name}.csv"
                if file_sha256(check) != release["output_sha256"][check.name]:
                    raise ValueError(f"Published block audit differs from its manifest: {check}")
                tables[name].append(csv(check).assign(**common))
    if not manifests:
        return
    for name, frames in tables.items():
        temporary = destination / f".{name}.tmp.csv"
        pd.concat(frames, ignore_index=True).to_csv(temporary, index=False)
        temporary.replace(destination / f"{name}.csv")
    temporary = destination / ".replay_manifest.tmp.json"
    write_json(temporary, {
        "stage": "feature_v2_replay_rollup", "split": "validation", "cohort_manifests_sha256": manifests,
        "fees": FEES, "runtime": runtime_info(),
        "output_sha256": {f"{name}.csv": file_sha256(destination / f"{name}.csv") for name in tables},
    })
    temporary.replace(destination / "replay_manifest.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--out", type=Path, default=BACKTEST)
    parser.add_argument("--cohort", action="append")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.root.resolve()
    validation, destination = (root / path for path in (args.validation, args.out))
    matrix = csv(validation / MATRIX, keep_default_na=False)
    requested = args.cohort or list(matrix.cohort.unique())
    if not set(requested).issubset(matrix.cohort.unique()):
        raise ValueError("An explicitly requested replay cohort does not appear in the Stage 12 matrix.")
    failures = []
    if not args.consolidate_only:
        market = market_context(root)
        for cohort in requested:
            tuned = validation / "tune" / cohort
            if not (tuned / "manifest.json").exists():
                LOG.warning("Pending forecasts for %s", cohort)
                continue
            output = destination / "replays" / cohort
            if output.exists():
                LOG.info("Keeping the published cohort %s", cohort)
                continue
            rows = matrix.loc[matrix.cohort.eq(cohort)]
            try:
                replay_cohort(root, validation, output, cohort, rows, market)
            except (OSError, ValueError, AssertionError) as exc:
                failures.append(cohort)
                LOG.exception("Replay audit could not publish %s: %s", cohort, exc)
    consolidate(destination, matrix)
    if failures:
        raise SystemExit(f"Replay audit failed for {', '.join(failures)}. Other verified cohorts were published.")


if __name__ == "__main__":
    main()
