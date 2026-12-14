"""Compare selected Engineered and archived Raw predictions on the shared validation sample."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .factor_engineering_study import load_r1_window
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean, prediction_metrics, summarize_prediction_months
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .raw_validation_diagnostics import _key_hash, monthly_risk_free
from .validation_plots import STYLE, _figure, _grid


MODEL_PAIRS = (("M1", "E1", "Ridge"), ("M2", "E2", "LightGBM"), ("M5", "E3", "Random Forest"))
MODEL_IDS = tuple(model for raw, engineered, _ in MODEL_PAIRS for model in (raw, engineered))
DECILE_FIELDS = ["decile_spread", "decile_target_rows", "decile_observed_rows", "decile_status"]
Z_95 = NormalDist().inv_cdf(0.975)


def _aligned_validation(predictions, panel, schedule, config):
    periods = schedule.loc[schedule.signal_date.dt.to_period("M").between(
        pd.Period(config.validation_start, "M"), pd.Period(config.validation_end, "M")
    ), HOLDING_KEYS].sort_values("signal_date", ignore_index=True)
    dates = pd.DatetimeIndex(periods.signal_date)
    if not dates.to_period("M").equals(pd.period_range(config.validation_start, config.validation_end, freq="M")):
        raise ValueError("Expected one signal per configured validation month.")
    if not (panel.split.eq("validation").all() and panel[FORECAST_KEYS].notna().all().all()
            and not panel.duplicated(FORECAST_KEYS).any() and panel.eligible.notna().all()
            and pd.api.types.is_bool_dtype(panel.eligible)):
        raise ValueError("Unexpected split, eligibility, or keys in the validation panel.")
    if not panel[HOLDING_KEYS].drop_duplicates().sort_values("signal_date", ignore_index=True).equals(periods):
        raise ValueError("Panel and trading schedule have different holding periods.")

    eligible = panel.loc[panel.eligible].copy()
    fit_date, cutoff = pd.Timestamp(config.initial_fit_date), pd.Timestamp(config.final_fit_date)
    if not (fit_date <= dates.min() and periods.exit_date.le(cutoff).all()):
        raise ValueError("Validation dates fall outside the fit and scoring cutoffs.")
    if not (set(predictions.model_id) == set(MODEL_IDS)
            and predictions.split.eq("validation").all() and predictions.training_scheme.eq("fixed").all()
            and predictions.fit_date.eq(fit_date).all() and np.isfinite(predictions.prediction).all()
            and not predictions.duplicated(["model_id", *FORECAST_KEYS]).any()):
        raise ValueError("Expected complete, fixed validation predictions for all six models.")
    keys = pd.MultiIndex.from_frame(eligible[FORECAST_KEYS]).sort_values()
    for model, rows in predictions.groupby("model_id"):
        if not pd.MultiIndex.from_frame(rows[FORECAST_KEYS]).sort_values().equals(keys):
            raise ValueError(f"{model} must predict exactly the common eligible keys.")
    mature = eligible.label_known_date.le(cutoff) & eligible.rank_known_date.le(cutoff)
    scoring = eligible.loc[mature & np.isfinite(eligible.forward_return)]
    if not (scoring.signal_date.nunique() == len(dates) and scoring.target_rank.between(0, 1).all()
            and scoring.label_known_date.ge(scoring.exit_date).all()
            and scoring.rank_known_date.ge(scoring.label_known_date).all()):
        raise ValueError("Invalid label or rank availability in the shared scoring sample.")
    eligible["forward_return"] = eligible.forward_return.where(mature)
    eligible["holding_return"] = eligible.holding_return.mask(eligible.label_known_date.gt(cutoff))
    return eligible, scoring, periods


def _score_summary(monthly, lags):
    return {
        **summarize_prediction_months(monthly, hac_lags=lags),
        "rank_ic_median": monthly.rank_ic.median(),
        "rank_ic_std": monthly.rank_ic.std(ddof=1),
        "positive_ic_ratio": monthly.positive_ic.mean(),
        "selection_rank_ic_mean": monthly.selection_rank_ic.mean(),
        "selection_scoring_months": int(monthly.selection_rank_ic.count()),
    }


def paired_ic(monthly, hac_lags):
    """Use one observation per common valid IC month, keeping gap positions in HAC."""
    monthly_pairs, statistics = [], []
    fields = ["signal_date", "rank_ic", "selection_rank_ic", "decile_spread"]
    for raw, engineered, name in MODEL_PAIRS:
        raw_scores = monthly.loc[monthly.model_id.eq(raw), fields].sort_values("signal_date")
        eng_scores = monthly.loc[monthly.model_id.eq(engineered), fields].sort_values("signal_date")
        if not raw_scores.signal_date.reset_index(drop=True).equals(eng_scores.signal_date.reset_index(drop=True)):
            raise ValueError(f"Paired diagnostics require the same signal dates for {engineered} and {raw}.")
        pair = eng_scores.merge(raw_scores, on="signal_date", validate="1:1", suffixes=("_engineered", "_raw"))
        pair["rank_ic_difference"] = pair.rank_ic_engineered - pair.rank_ic_raw
        pair["selection_rank_ic_difference"] = pair.selection_rank_ic_engineered - pair.selection_rank_ic_raw
        pair["decile_spread_difference"] = pair.decile_spread_engineered - pair.decile_spread_raw
        pair = pair.assign(engineered_model_id=engineered, raw_model_id=raw, model_family=name)
        monthly_pairs.append(pair)
        hac = hac_mean(pair.rank_ic_difference, pair.signal_date, lags=hac_lags)
        level, se = hac["mean"], hac["hac_se"]
        low, high = level - Z_95 * se, level + Z_95 * se
        meaningful = bool(se > 0 and (low > 0 or high < 0))
        ic_ok = pair.rank_ic_difference.notna()
        decile_ok = pair.decile_spread_difference.notna()
        statistics.append({
            "engineered_model_id": engineered, "raw_model_id": raw, "model_family": name,
            "total_months": len(pair), "matched_rank_ic_months": hac["observations"],
            "matched_raw_rank_ic_mean": pair.loc[ic_ok, "rank_ic_raw"].mean(),
            "matched_engineered_rank_ic_mean": pair.loc[ic_ok, "rank_ic_engineered"].mean(),
            "mean_rank_ic_difference": level, "median_rank_ic_difference": pair.rank_ic_difference.median(),
            "positive_rank_ic_difference_rate": pair.loc[ic_ok, "rank_ic_difference"].gt(0).mean(),
            "rank_ic_difference_hac_se": se, "rank_ic_difference_hac_t": hac["t_stat"],
            "rank_ic_ci_lower_95": low, "rank_ic_ci_upper_95": high,
            "rank_ic_difference_p_value_2sided": 2 * NormalDist().cdf(-abs(hac["t_stat"])),
            "pointwise_95_excludes_zero": meaningful, "hac_lags": hac["hac_lags"],
            "mean_selection_rank_ic_difference": pair.selection_rank_ic_difference.mean(),
            "matched_selection_months": int(pair.selection_rank_ic_difference.count()),
            "matched_decile_months": int(decile_ok.sum()),
            "matched_raw_decile_spread_mean": pair.loc[decile_ok, "decile_spread_raw"].mean(),
            "matched_engineered_decile_spread_mean": pair.loc[decile_ok, "decile_spread_engineered"].mean(),
            "mean_decile_spread_difference": pair.decile_spread_difference.mean(),
        })
    return pd.concat(monthly_pairs, ignore_index=True), pd.DataFrame(statistics)


def _settled_deciles(monthly, settled):
    keys = ["model_id", "training_scheme", "signal_date"]
    checks = ["rank_ic", "status", "prediction_rows", "rank_ic_observations", "eligible_rows", "label_rows"]
    base = monthly.set_index(keys).sort_index()
    reviewed = settled.set_index(keys, verify_integrity=True).sort_index()
    if not base.index.equals(reviewed.index):
        raise ValueError("Replay decile rows must cover the original validation months for all six models.")
    pd.testing.assert_frame_equal(base[checks], reviewed[checks], atol=1e-13, rtol=0)
    base["prepared_decile_spread"] = base["decile_spread"]
    base["prepared_decile_status"] = base["decile_status"]
    base[DECILE_FIELDS] = reviewed[DECILE_FIELDS]
    return base.reset_index()


def evaluate_predictions(predictions, panel, schedule, benchmark, config, *, settled=None):
    eligible, scoring, periods = _aligned_validation(predictions, panel, schedule, config)
    rf = monthly_risk_free(periods, benchmark)
    monthly, _ = prediction_metrics(predictions, eligible, rf_monthly=rf, hac_lags=config.hac_lags,
                                    date_grid=periods.signal_date)
    if settled is not None:
        monthly = _settled_deciles(monthly, settled)
    monthly = monthly.sort_values(["model_id", "signal_date"], ignore_index=True)
    monthly["selection_rank_ic"] = monthly.rank_ic.mask(monthly.status.eq("constant_prediction"), 0.0)
    monthly["positive_ic"] = monthly.rank_ic.gt(0).where(monthly.rank_ic.notna()).astype(float)
    monthly["cumulative_rank_ic"] = monthly.groupby("model_id").rank_ic.cumsum()
    monthly["year"] = monthly.signal_date.dt.year
    monthly = monthly.merge(periods, on="signal_date", validate="m:1")
    pair_monthly, pair_summary = paired_ic(monthly, config.hac_lags)
    audit = pd.DataFrame([{
        "model_id": model,
        "prediction_rows": len(group), "scoring_rows": len(scoring), "scoring_months": len(periods),
        "prediction_keys_sha256": _key_hash(group, FORECAST_KEYS),
        "scoring_keys_sha256": _key_hash(scoring, FORECAST_KEYS),
        "scoring_cutoff": config.final_fit_date,
        "max_label_known_date": scoring.label_known_date.max(), "max_rank_known_date": scoring.rank_known_date.max(),
    } for model, group in predictions.groupby("model_id", sort=True)])
    return {
        "validation_monthly": monthly,
        "validation_summary": pd.DataFrame([
            {"model_id": model, **_score_summary(group, config.hac_lags)}
            for model, group in monthly.groupby("model_id", sort=True)
        ]),
        "validation_annual": pd.DataFrame([
            {"model_id": model, "year": year, **_score_summary(group, config.hac_lags)}
            for (model, year), group in monthly.groupby(["model_id", "year"], sort=True)
        ]),
        "paired_ic_monthly": pair_monthly,
        "paired_ic_summary": pair_summary,
        "validation_sample_audit": audit,
    }


def compare_candidates(raw_scores, engineered_scores, budget):
    parameters = {
        "M1": ["lambda"],
        "M2": ["num_leaves", "min_child_samples", "n_estimators"],
        "M5": ["max_depth", "min_samples_leaf", "max_features"],
    }
    measures = ["candidate", "mean_rank_ic", "selected", "scoring_months", "constant_prediction_months"]
    rows = []
    for raw, engineered, name in MODEL_PAIRS:
        raw_pool = raw_scores.loc[raw_scores.model_id.eq(raw)].sort_values("candidate", ignore_index=True)
        eng_pool = engineered_scores.loc[engineered_scores.model_id.eq(engineered)].sort_values(
            "candidate", ignore_index=True
        )
        params = parameters[raw]
        for candidates in (raw_pool, eng_pool):
            if not (candidates.candidate.tolist() == list(range(1, budget + 1))
                    and pd.api.types.is_bool_dtype(candidates.selected) and candidates.selected.sum() == 1):
                raise ValueError(f"Expected the full ordered {name} grid and one selected configuration.")
            if not np.isfinite(candidates.mean_rank_ic).all() or not candidates.loc[
                candidates.mean_rank_ic.idxmax(), "selected"
            ]:
                raise ValueError(f"Selected {name} candidate is not the first Rank IC maximizer.")
        pd.testing.assert_frame_equal(raw_pool[params], eng_pool[params], check_dtype=False)
        if not raw_pool.scoring_months.equals(eng_pool.scoring_months):
            raise ValueError(f"Candidate scoring month counts differ for {name}.")
        raw_grid = raw_pool[measures + params]
        comparison = eng_pool[measures].merge(raw_grid, on="candidate", validate="1:1",
                                             suffixes=("_engineered", "_raw"))
        comparison["difference_at_same_configuration"] = comparison.mean_rank_ic_engineered - comparison.mean_rank_ic_raw
        comparison["candidate_configuration"] = raw_grid[params].apply(
            lambda row: " / ".join(f"{value:g}" for value in row), axis=1
        )
        rows.append(comparison.assign(raw_model_id=raw, engineered_model_id=engineered, model_family=name))
    return pd.concat(rows, ignore_index=True)


def _plot_monthly(monthly):
    figure = _figure(11.5, 8)
    axes = figure.subplots(3, 1, sharex=True, sharey=True)
    for axis, (raw, engineered, name) in zip(axes, MODEL_PAIRS, strict=True):
        for key, label, color in ((raw, "Raw", "#697C8F"), (engineered, "Engineered", "#007C71")):
            group = monthly.loc[monthly.model_id.eq(key)]
            axis.plot(group.signal_date, group.rank_ic, label=label, color=color, linewidth=1.55)
        axis.axhline(0, color="#90A2B2", linewidth=0.7)
        axis.set_title(f"{name}  |  {engineered} vs {raw}", loc="left")
        _grid(axis)
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].set_xlabel("Signal month")
    figure.supylabel("Monthly Rank IC")
    figure.suptitle("Validation Rank IC on the shared stock universe")
    return figure


def _plot_paired(summary):
    figure = _figure(8.5, 3.4)
    axis = figure.subplots()
    labels = [f"{row.engineered_model_id} − {row.raw_model_id}  ({row.model_family})"
              for row in summary.itertuples(index=False)]
    y = np.arange(len(labels))
    points = summary.mean_rank_ic_difference
    intervals = np.vstack([points - summary.rank_ic_ci_lower_95, summary.rank_ic_ci_upper_95 - points])
    axis.errorbar(points, y, xerr=intervals, fmt="o", color="#007C71", capsize=5, markersize=6, linewidth=1.7)
    axis.axvline(0, color="#8397AA", linewidth=0.85)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Mean monthly Rank IC change (Engineered − Raw)")
    axis.set_title("Paired differences with pointwise 95% Newey–West intervals")
    _grid(axis, "x")
    return figure


def _plot_candidates(candidates):
    figure = _figure(14, 5)
    axes = figure.subplots(1, 3, sharey=True)
    descriptions = ["Penalty λ", "Leaves / min. samples / trees", "Depth / min. samples / feature fraction"]
    for axis, (_, engineered, name), description in zip(axes, MODEL_PAIRS, descriptions, strict=True):
        group = candidates.loc[candidates.engineered_model_id.eq(engineered)]
        for arm, color in (("raw", "#697C8F"), ("engineered", "#007C71")):
            field = f"mean_rank_ic_{arm}"
            axis.plot(group.candidate, group[field], color=color, marker="o", markersize=3.2,
                      label=arm.title(), linewidth=1.55)
            selected = group.loc[group[f"selected_{arm}"]]
            axis.scatter(selected.candidate, selected[field], marker="D", c=color,
                         edgecolors="white", linewidths=0.9, s=66, zorder=3)
        axis.axhline(0, color="#8397AA", linewidth=0.85)
        axis.set_xticks(group.candidate, group.candidate_configuration, fontsize=8, rotation=35, ha="right")
        axis.set(title=name, xlabel=description)
        axis.yaxis.set_major_locator(MaxNLocator(6))
        _grid(axis)
    axes[0].set_ylabel("Monthly mean selection Rank IC")
    axes[-1].legend(loc="best")
    figure.suptitle("Validation sensitivity across the frozen candidate grids")
    return figure


def _write_figures(out, tables):
    out.mkdir()
    with mpl.rc_context(STYLE):
        plots = {
            "01_monthly_rank_ic": _plot_monthly(tables["validation_monthly"]),
            "02_paired_rank_ic": _plot_paired(tables["paired_ic_summary"]),
            "03_candidate_rank_ic": _plot_candidates(tables["candidate_comparison"]),
        }
        for name, figure in plots.items():
            figure.savefig(out / f"{name}.png", dpi=250)
            figure.savefig(out / f"{name}.pdf")


def _read_predictions(path, prepared_digest, model_ids):
    manifest = read_json(path / "manifest.json")
    if manifest["stage"] != "tune" or manifest["prepared_manifest_sha256"] != prepared_digest:
        raise ValueError("Only validation predictions anchored to this canonical prepared table are accepted.")
    verify_artifacts(path, {"predictions.csv": manifest["predictions_sha256"]})
    forecasts = read_frame(path / "predictions.csv")
    if set(forecasts.model_id) != set(model_ids):
        raise ValueError(f"Prediction identifiers differ at {path}.")
    return forecasts, manifest


def _read_replay(path, tuning, tune_dir, model_ids):
    manifest = read_json(path / "manifest.json")
    if not (manifest["stage"] == "replay" and manifest["split"] == "validation"
            and manifest["require_verified_settlements"] and set(manifest["model_ids"]) == set(model_ids)
            and manifest["predictions_sha256"] == tuning["predictions_sha256"]
            and manifest["prediction_manifest_sha256"] == file_sha256(tune_dir / "manifest.json")
            and manifest["prepared_manifest_sha256"] == tuning["prepared_manifest_sha256"]):
        raise ValueError(f"Replay manifest and frozen predictions differ at {path}.")
    return read_frame(path / "prediction_monthly.csv"), {
        role: info["sha256"] for role, info in manifest["supplemental_evidence"].items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("prepared", "raw", "engineered", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--raw-replay", type=Path)
    parser.add_argument("--engineered-replay", type=Path)
    args = parser.parse_args(argv)
    if bool(args.raw_replay) != bool(args.engineered_replay):
        parser.error("Settlement-adjusted spreads require both replays.")

    prepared_path = args.prepared / "manifest.json"
    prepared = read_json(prepared_path)
    if prepared["stage"] != "prepare":
        raise ValueError("Expected the canonical prepare manifest.")
    verify_artifacts(args.prepared, {name: prepared["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    config = StudyConfig.from_dict(prepared["config"])
    ids_raw, ids_eng, _ = zip(*MODEL_PAIRS, strict=True)
    raw, raw_manifest = _read_predictions(args.raw, file_sha256(prepared_path), ids_raw)
    engineered, engine_manifest = _read_predictions(args.engineered, file_sha256(prepared_path), ids_eng)

    settled = None
    replay_sources = []
    if args.raw_replay:
        raw_months, raw_overlays = _read_replay(args.raw_replay, raw_manifest, args.raw, ids_raw)
        eng_months, eng_overlays = _read_replay(args.engineered_replay, engine_manifest, args.engineered, ids_eng)
        if raw_overlays != eng_overlays:
            raise ValueError("Raw and Engineered deciles require the same supplementary settlement evidence.")
        settled = pd.concat([raw_months, eng_months], ignore_index=True)
        replay_sources = [path / name for path in (args.raw_replay, args.engineered_replay)
                          for name in ("manifest.json", "prediction_monthly.csv")]

    benchmark_file = identify_tables(args.data_dir or Path(prepared["input_dir"]))["benchmark_daily"]
    if file_sha256(benchmark_file) != prepared["input_sha256"]["benchmark_daily"]:
        raise ValueError("The benchmark hash differs from the prepared inputs.")
    panel = load_r1_window(args.prepared / "panel_full.csv", config.validation_start, config.validation_end, "validation")
    tables = evaluate_predictions(
        pd.concat([raw, engineered], ignore_index=True), panel, read_frame(args.prepared / "schedule.csv"),
        _load_table("benchmark_daily", benchmark_file), config, settled=settled,
    )
    raw_scores = read_frame(args.raw / "validation_scores.csv")
    engine_scores = read_frame(args.engineered / "validation_scores.csv")
    tables["candidate_comparison"] = compare_candidates(raw_scores, engine_scores, config.candidate_budget)
    candidates = pd.concat([raw_scores, engine_scores], ignore_index=True)
    chosen = candidates.loc[candidates.selected].set_index("model_id")
    rescored = tables["validation_summary"].set_index("model_id").reindex(chosen.index)
    np.testing.assert_allclose(rescored.selection_rank_ic_mean, chosen.mean_rank_ic, atol=1e-13, rtol=0)
    pd.testing.assert_series_equal(rescored.selection_scoring_months, chosen.scoring_months, check_names=False)
    sources = [prepared_path, benchmark_file, Path(__file__), *replay_sources]
    sources.extend(path / name for path in (args.raw, args.engineered)
                   for name in ("manifest.json", "predictions.csv", "validation_scores.csv"))
    with output_directory(args.out) as out:
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False)
        _write_figures(out / "figures", tables)
        write_json(out / "manifest.json", {
            "stage": "engineered_validation_diagnostics", "split": "validation", "hac_lags": config.hac_lags,
            "pointwise_interval": "normal approximation, two-sided 95%, Newey-West Bartlett variance",
            "interpretation": "exploratory validation; no correction for selection on this fold or multiple comparisons",
            "paired_sample": "common valid rank IC months; selection IC reported separately",
            "decile_outcomes": "shared verified settlement replay" if settled is not None else "canonical prepared labels",
            "input_sha256": {path.as_posix(): file_sha256(path) for path in sources},
            "artifact_sha256": {path.relative_to(out).as_posix(): file_sha256(path)
                                for path in sorted(out.rglob("*")) if path.is_file()},
        })
    print(f"Wrote paired validation diagnostics to {args.out}")


if __name__ == "__main__":
    main()
