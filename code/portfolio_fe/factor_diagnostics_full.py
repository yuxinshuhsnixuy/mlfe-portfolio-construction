"""Run the complete Project 2 factor diagnostics on the frozen development samples."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .factor_diagnostics import collect_tables, select_windows
from .factor_full_extensions import run_extensions
from .factor_full_horizons import run_horizons
from .factor_full_ic import run_ic
from .factor_full_quality import run_quality
from .factor_full_regressions import run_regressions
from .factor_full_sorts import run_sorts
from .factor_full_structure import run_structure
from .metrics import FORECAST_KEYS, hac_mean
from .pipeline import output_directory, read_frame, read_json, runtime_info, verify_artifacts, write_json


LOG = logging.getLogger(__name__)


def _use_tuned_inputs(prepared_dir, tuned_dir, data_dir):
    prepare_manifest = prepared_dir / "manifest.json"
    tune_manifest = tuned_dir / "manifest.json"
    prepared, tuned = read_json(prepare_manifest), read_json(tune_manifest)
    prepared_hash = file_sha256(prepare_manifest)
    if prepared["stage"] != "prepare" or tuned["stage"] != "tune" or tuned["prepared_manifest_sha256"] != prepared_hash:
        raise ValueError("Raw model tuning must come from the supplied prepared panel.")
    files = ("panel_full.csv", "schedule.csv")
    verify_artifacts(prepared_dir, {name: prepared["artifact_sha256"][name] for name in files})
    verify_artifacts(tuned_dir, {"predictions.csv": tuned["predictions_sha256"]})
    handoff = identify_tables(data_dir or Path(prepared["input_dir"]))
    expected = prepared["input_sha256"]
    for name in ("benchmark_daily", "universe_monthly", "daily_market", "delisting_events"):
        if file_sha256(handoff[name]) != expected[name]:
            raise ValueError(f"The {name} handoff has changed since preparation.")
    return StudyConfig.from_dict(prepared["config"]), handoff, {
        "prepared_manifest_sha256": prepared_hash, "tuned_manifest_sha256": file_sha256(tune_manifest),
        "prepared_sha256": {name: prepared["artifact_sha256"][name] for name in files},
        "handoff_sha256": {name: expected[name] for name in ("benchmark_daily", "universe_monthly", "daily_market",
                                                            "delisting_events")},
    }


def verify_model_summary(base_summary, archived):
    observed = base_summary.loc[base_summary.representation.eq("existing_model")]
    paired = observed.merge(archived, left_on="signal", right_on="model_id", validate="1:1", suffixes=("", "_old"))
    if len(paired) != len(archived) or len(paired) != len(observed):
        raise ValueError("The three reconstructed models must match the archived summary keys.")
    expected = {
        "mean_rank_ic": "rank_ic_mean", "rank_ic_hac_se": "rank_ic_hac_se_old",
        "rank_ic_hac_t": "rank_ic_t", "rank_ic_months": "rank_ic_months_old",
        "mean_decile_spread": "decile_spread_mean", "decile_months": "decile_spread_months",
    }
    for new, old in expected.items():
        np.testing.assert_allclose(paired[new], paired[old], rtol=1e-11, atol=1e-12, equal_nan=True)


def _model_explanations(monthly, hac_lags):
    models = monthly.loc[monthly.representation.eq("existing_model")]
    columns = ["signal_date", "signal", "rank_ic", "decile_spread", "top_n_minus_ew"]
    rows = []
    for signal, group in models.groupby("signal", sort=False):
        both = group.dropna(subset=["rank_ic", "decile_spread"])
        idx = both.rank_ic.gt(0)
        spreads = hac_mean(both.decile_spread, both.signal_date, lags=hac_lags)
        rows.append({"signal": signal, "common_ic_spread_months": len(both),
                     "positive_ic_negative_spread_months": int((idx & both.decile_spread.lt(0)).sum()),
                     "mean_spread_on_positive_ic_months": both.loc[idx, "decile_spread"].mean(),
                     "mean_spread_on_nonpositive_ic_months": both.loc[~idx, "decile_spread"].mean(),
                     "monthly_ic_spread_pearson": both.rank_ic.corr(both.decile_spread),
                     "mean_spread": spreads["mean"], "spread_hac_t": spreads["t_stat"]})
    return {"models_ic_spread_joint_monthly": models[columns], "models_ic_spread_joint_summary": pd.DataFrame(rows)}


def _write_tables(tables, out):
    for name, frame in tables.items():
        frame.to_csv(out / "tables" / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def run(prepared_dir, tuned_dir, out, data_dir=None):
    config, handoff, hashes = _use_tuned_inputs(prepared_dir, tuned_dir, data_dir)
    panel = read_frame(prepared_dir / "panel_full.csv")
    panel = panel.loc[panel.signal_date.dt.to_period("M").le(pd.Period(config.validation_end))].copy()
    schedule = read_frame(prepared_dir / "schedule.csv")
    windows, calendars, scored, audit = select_windows(panel, schedule, config)
    validation_calendar = calendars["validation"]
    last_signal = validation_calendar.signal_date.max()
    last_exit = validation_calendar.exit_date.max()
    benchmark = _load_table("benchmark_daily", handoff["benchmark_daily"])
    benchmark = benchmark.loc[benchmark.date.le(last_exit)].copy()
    membership = _load_table("universe_monthly", handoff["universe_monthly"])
    membership = membership.loc[membership.signal_date.le(last_signal), FORECAST_KEYS].copy()
    predictions = read_frame(tuned_dir / "predictions.csv")
    fit_audit = read_frame(tuned_dir / "fit_audit.csv")
    raw_summary = tuned_dir.parent / "diagnostics" / "validation_selected_summary.csv"

    with output_directory(out) as staging:
        for name in ("tables", "figures", "diagnostics", "logs"):
            (staging / name).mkdir()
        handler = logging.FileHandler(staging / "logs" / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger = logging.getLogger("portfolio_fe")
        previous_level = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            LOG.info("Strict development windows: %s", audit[["window", "months", "rank_ic_rows"]].to_dict("records"))
            base = collect_tables(panel, schedule, benchmark, predictions, fit_audit, config)
            verify_model_summary(base["factor_signal_summary"], read_frame(raw_summary))
            LOG.info("Reproduced the three archived model IC, HAC and decile results on identical sample keys")
            _write_tables({**base, **_model_explanations(base["factor_signal_monthly"], config.hac_lags)}, staging)

            tasks = (
                ("Quality and coverage", lambda: run_quality(windows, staging, membership_history=membership,
                                                              winsor_limits=config.winsor_limits,
                                                              minimum_peers=config.minimum_peers)),
                ("Collinearity and PCA motivation", lambda: run_structure(windows, scored, base, staging, config)),
                ("Single-factor IC and time stability", lambda: run_ic(
                    scored, benchmark.loc[benchmark.date.le(last_signal)], staging, config)),
                ("Deciles and membership persistence", lambda: run_sorts(
                    scored, windows, calendars, benchmark, predictions, staging, config)),
                ("Regressions and nonlinear associations", lambda: run_regressions(scored, staging, config)),
                ("Preprocessing, composites and saved-model interpretation", lambda: run_extensions(
                    scored, tuned_dir, staging, config)),
                ("Verified 1/3/6-month horizons", lambda: run_horizons(
                    scored, calendars, benchmark, handoff, staging, config)),
            )
            for description, task in tasks:
                LOG.info("Start %s", description)
                task()
                LOG.info("Completed %s", description)
        finally:
            logger.removeHandler(handler)
            handler.close()
            logger.setLevel(previous_level)

        write_json(staging / "manifest.json", {
            "stage": "full_factor_diagnostics", "source": hashes, "archived_summary_sha256": file_sha256(raw_summary),
            "sample_audit": audit.to_dict("records"), "last_signal_date": last_signal,
            "formal_models_refit": 0, "test_signal_months": 0, "runtime": runtime_info(),
            "artifact_sha256": {path.relative_to(staging).as_posix(): file_sha256(path)
                                for path in sorted(staging.rglob("*")) if path.is_file()},
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--tuned", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, help="Override the handoff directory while retaining its hash.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.prepared, args.tuned, args.out, args.data_dir)
    LOG.info("Wrote the full factor diagnosis to %s", args.out)


if __name__ == "__main__":
    main()
