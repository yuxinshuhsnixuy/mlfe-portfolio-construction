"""Evaluate the frozen V1–V6 predictions on their shared valuation stock pool."""

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean, prediction_metrics, summarize_prediction_months
from .models import MODEL_GRIDS, _sample_fingerprint
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .raw_validation_diagnostics import monthly_risk_free


MODEL_PAIRS = (("V1", "V4", "Ridge"), ("V2", "V5", "Random Forest"), ("V3", "V6", "LightGBM"))
MODEL_IDS = tuple(model for pair in MODEL_PAIRS for model in pair[:2])
PROXY = "valuation_monthly_compustat_sec_proxy.csv.gz"
PROXY_SOURCE = "compustat_sec_bm_ep_proxy"
Z_95 = NormalDist().inv_cdf(0.975)


def aligned_inputs(predictions, panel, schedule, config, holding_returns=None):
    """Preserve every signal-eligible key and mask scoring labels by both maturity dates."""
    validation_months = pd.period_range(config.validation_start, config.validation_end, freq="M")
    periods = schedule.loc[schedule.signal_date.dt.to_period("M").isin(validation_months), HOLDING_KEYS]
    periods = periods.sort_values("signal_date", ignore_index=True)
    dates = pd.DatetimeIndex(periods.signal_date)
    fit_date, cutoff = pd.Timestamp(config.initial_fit_date), pd.Timestamp(config.final_fit_date)
    if not (dates.to_period("M").equals(validation_months) and fit_date <= dates.min()
            and periods.entry_date.gt(periods.signal_date).all() and periods.exit_date.gt(periods.entry_date).all()
            and periods.exit_date.le(cutoff).all()):
        raise ValueError("Validation schedule diverges from the frozen dates and information cutoffs.")
    if not (panel.split.eq("validation").all() and panel[FORECAST_KEYS].notna().all().all()
            and not panel.duplicated(FORECAST_KEYS).any() and panel.eligible.notna().all()
            and pd.api.types.is_bool_dtype(panel.eligible)):
        raise ValueError("Expected a validation panel with unique keys and known signal-date eligibility.")
    calendar = panel[HOLDING_KEYS].drop_duplicates().sort_values("signal_date", ignore_index=True)
    if not calendar.equals(periods):
        raise ValueError("Valuation labels and schedule use different holding periods.")
    eligible = panel.loc[panel.eligible].copy().sort_values(FORECAST_KEYS, ignore_index=True)
    if eligible.signal_date.nunique() != len(dates):
        raise ValueError("Every scheduled validation month must have eligible prediction keys.")
    if not (set(predictions.model_id) == set(MODEL_IDS) and predictions.split.eq("validation").all()
            and predictions.training_scheme.eq("fixed").all() and predictions.fit_date.eq(fit_date).all()
            and np.isfinite(predictions.prediction).all()
            and not predictions.duplicated(["model_id", *FORECAST_KEYS]).any()):
        raise ValueError("Expected unique finite fixed validation predictions for all V1–V6.")
    for model, rows in predictions.groupby("model_id"):
        if not rows[FORECAST_KEYS].sort_values(FORECAST_KEYS, ignore_index=True).equals(eligible[FORECAST_KEYS]):
            raise ValueError(f"{model}: forecasts differ from the common valuation eligible keys.")
    available_ranks = eligible.loc[eligible.target_rank.notna()]
    latest = available_ranks.groupby("signal_date").label_known_date.transform("max")
    if not (available_ranks.target_rank.between(0, 1).all() and np.isfinite(available_ranks.forward_return).all()
            and available_ranks.label_known_date.ge(available_ranks.exit_date).all()
            and available_ranks.rank_known_date.eq(latest).all()):
        raise ValueError("Valuation ranks diverge from the verified common-universe maturity dates.")
    mature = eligible.label_known_date.le(cutoff) & eligible.rank_known_date.le(cutoff) & eligible.target_rank.notna()
    scoring = eligible.loc[mature].copy()
    eligible["forward_return"] = eligible.forward_return.where(mature)
    if holding_returns is None:
        eligible["holding_return"] = np.nan
    else:
        reviewed = holding_returns[FORECAST_KEYS + ["holding_return"]].sort_values(FORECAST_KEYS, ignore_index=True)
        if not reviewed[FORECAST_KEYS].equals(eligible[FORECAST_KEYS]):
            raise ValueError("Settlement evidence must match all unique valuation eligible keys.")
        verified = reviewed.holding_return.dropna()
        if not (np.isfinite(verified).all() and verified.ge(-1).all()):
            raise ValueError("Invalid strict holding return in the settlement evidence.")
        eligible["holding_return"] = reviewed.holding_return
    return eligible, periods, scoring


def _inference(values, dates, lags):
    stats = hac_mean(values, dates, lags=lags)
    mean, se, t = stats["mean"], stats["hac_se"], stats["t_stat"]
    return {
        "mean": mean, "hac_se": se, "hac_t": t, "months": stats["observations"], "hac_lags": lags,
        "ci_lower_95": mean - Z_95 * se if se > 0 else np.nan,
        "ci_upper_95": mean + Z_95 * se if se > 0 else np.nan,
        "p_value_2sided": 2 * NormalDist().cdf(-abs(t)) if np.isfinite(t) else np.nan,
    }


def _model_stats(monthly, lags):
    stats = _inference(monthly.rank_ic, monthly.signal_date, lags)
    observed = monthly.rank_ic.dropna()
    return {
        **summarize_prediction_months(monthly, hac_lags=lags),
        "rank_ic_ci_lower_95": stats["ci_lower_95"], "rank_ic_ci_upper_95": stats["ci_upper_95"],
        "rank_ic_p_value_2sided": stats["p_value_2sided"],
        "rank_ic_median": observed.median(), "positive_ic_ratio": observed.gt(0).mean(),
        "mean_selection_rank_ic": monthly.selection_ic.mean(),
        "selection_scoring_months": int(monthly.selection_ic.count()),
    }


def _pair_stats(monthly, lags):
    observed = monthly.dropna(subset=["rank_ic_difference"])
    deciles = monthly.dropna(subset=["decile_spread_difference"])
    stats = _inference(monthly.rank_ic_difference, monthly.signal_date, lags)
    return {
        "scheduled_months": len(monthly), "matched_rank_ic_months": stats["months"],
        "mean_rank_ic_baseline": observed.rank_ic_baseline.mean(),
        "mean_rank_ic_valuation": observed.rank_ic_valuation.mean(),
        "mean_rank_ic_difference": stats["mean"], "rank_ic_difference_hac_se": stats["hac_se"],
        "rank_ic_difference_hac_t": stats["hac_t"], "rank_ic_ci_lower_95": stats["ci_lower_95"],
        "rank_ic_ci_upper_95": stats["ci_upper_95"], "rank_ic_difference_p_value_2sided": stats["p_value_2sided"],
        "pointwise_95_excludes_zero": bool(stats["ci_lower_95"] > 0 or stats["ci_upper_95"] < 0),
        "hac_lags": lags, "median_rank_ic_difference": observed.rank_ic_difference.median(),
        "positive_rank_ic_difference_rate": observed.rank_ic_difference.gt(0).mean(),
        "mean_selection_ic_difference": monthly.selection_ic_difference.mean(),
        "matched_selection_months": int(monthly.selection_ic_difference.count()),
        "matched_decile_months": len(deciles),
        "mean_decile_spread_baseline": deciles.decile_spread_baseline.mean(),
        "mean_decile_spread_valuation": deciles.decile_spread_valuation.mean(),
        "mean_decile_spread_difference": deciles.decile_spread_difference.mean(),
    }


def paired_ic(monthly, lags):
    pairs = []
    metrics = ["rank_ic", "selection_ic", "decile_spread", "decile_status"]
    for baseline, valuation, family in MODEL_PAIRS:
        left, right = (
            monthly.loc[monthly.model_id.eq(model), HOLDING_KEYS + metrics].sort_values("signal_date", ignore_index=True)
            for model in (baseline, valuation)
        )
        if not left[HOLDING_KEYS].equals(right[HOLDING_KEYS]) or left.empty:
            raise ValueError(f"{baseline}/{valuation} differ in their scheduled holding periods.")
        pair = right.merge(left, on=HOLDING_KEYS, validate="1:1", suffixes=("_valuation", "_baseline"))
        for value in metrics[:3]:
            pair[f"{value}_difference"] = pair[f"{value}_valuation"] - pair[f"{value}_baseline"]
        pairs.append(pair.assign(baseline_model_id=baseline, valuation_model_id=valuation, model_family=family,
                                 year=pair.signal_date.dt.year))
    table = pd.concat(pairs, ignore_index=True)
    keys = ["baseline_model_id", "valuation_model_id", "model_family"]
    summary, annual = (
        pd.DataFrame([dict(zip(grouping, labels, strict=True), **_pair_stats(rows, lags))
                      for labels, rows in table.groupby(grouping, sort=False)])
        for grouping in (keys, keys + ["year"])
    )
    return table, summary, annual


def evaluate_predictions(predictions, panel, schedule, benchmark, config, holding_returns=None):
    eligible, periods, scoring = aligned_inputs(predictions, panel, schedule, config, holding_returns)
    risk_free = monthly_risk_free(periods, benchmark)
    monthly, _ = prediction_metrics(predictions, eligible, rf_monthly=risk_free, hac_lags=config.hac_lags,
                                    date_grid=periods.signal_date)
    if holding_returns is None:
        monthly["decile_spread"] = np.nan
        monthly["decile_observed_rows"] = 0
        monthly["decile_status"] = "settlement_evidence_unavailable"
    monthly["selection_ic"] = monthly.rank_ic.mask(monthly.status.eq("constant_prediction"), 0.0)
    monthly = monthly.sort_values(["model_id", "signal_date"], ignore_index=True)
    monthly["year"] = monthly.signal_date.dt.year
    monthly = monthly.merge(periods, on="signal_date", validate="m:1")
    paired, comparison, annual_pairs = paired_ic(monthly, config.hac_lags)
    sample = pd.DataFrame([{
        "model_id": model_id, "prediction_rows": len(rows), "scoring_rows": len(scoring),
        "scoring_months": scoring.signal_date.nunique(), "scoring_cutoff": config.final_fit_date,
        "prediction_keys_sha256": _sample_fingerprint(rows.sort_values(FORECAST_KEYS)),
        "scoring_keys_sha256": _sample_fingerprint(scoring), "max_label_known_date": scoring.label_known_date.max(),
        "max_rank_known_date": scoring.rank_known_date.max(),
    } for model_id, rows in predictions.groupby("model_id", sort=True)])
    return {
        "validation_monthly": monthly, "validation_sample_audit": sample, "paired_ic_monthly": paired,
        "paired_ic_summary": comparison, "paired_ic_annual": annual_pairs,
        "validation_summary": pd.DataFrame([{"model_id": model, **_model_stats(rows, config.hac_lags)}
                                            for model, rows in monthly.groupby("model_id")]),
        "validation_annual": pd.DataFrame([{"model_id": model, "year": year, **_model_stats(rows, config.hac_lags)}
                                           for (model, year), rows in monthly.groupby(["model_id", "year"])]),
    }


def verify_selected_forecasts(tables, scores, tuning_monthly, tuning, fit_audit, config):
    """Check that archived candidates and selected predictions use the frozen scoring rule."""
    if len(scores) != len(MODEL_IDS) * config.candidate_budget or set(scores.model_id) != set(MODEL_IDS):
        raise ValueError("Expected exactly 48 candidate rows across V1 to V6.")
    selected = []
    for model_id, group in scores.groupby("model_id"):
        group = group.sort_values("candidate", ignore_index=True)
        grid = MODEL_GRIDS[EXPERIMENTS[model_id].model_kind]
        fields = list(grid[0])
        if not (group.candidate.tolist() == list(range(1, len(grid) + 1)) and np.isfinite(group.mean_rank_ic).all()
                and pd.api.types.is_bool_dtype(group.selected) and group.selected.sum() == 1):
            raise ValueError(f"{model_id}: malformed candidate results.")
        pd.testing.assert_frame_equal(group[fields], pd.DataFrame(grid), check_dtype=False)
        best = group.mean_rank_ic.idxmax()
        if not group.selected.iat[best] or group.loc[best, fields].to_dict() != tuning["params"][model_id]:
            raise ValueError(f"{model_id}: archived parameters differ from the first Rank IC maximizer.")
        selected.append(group.loc[best, ["model_id", "candidate"]].to_dict())
    expected = tables["validation_monthly"].set_index(["model_id", "signal_date"]).sort_index()
    # Recheck every candidate's score against its monthly records before checking selected forecasts.
    score_key = ["model_id", "candidate"]
    if tuning_monthly.duplicated([*score_key, "signal_date"]).any():
        raise ValueError("Duplicate candidate-month scores.")
    candidate_months = tuning_monthly.groupby(score_key).selection_ic.agg(["mean", "count"]).sort_index()
    pd.testing.assert_frame_equal(
        candidate_months, scores.set_index(score_key)[["mean_rank_ic", "scoring_months"]]
        .set_axis(["mean", "count"], axis=1).sort_index(), atol=1e-13, rtol=0,
    )
    actual = pd.DataFrame(selected).merge(tuning_monthly, on=score_key, validate="1:m")
    actual = actual.set_index(expected.index.names).sort_index()
    cols = ["rank_ic", "selection_ic", "status", "prediction_rows", "rank_ic_observations"]
    pd.testing.assert_frame_equal(expected[cols], actual[cols], atol=1e-13, rtol=0)
    samples = tables["validation_sample_audit"].set_index("model_id").sort_index()
    archived = fit_audit.set_index("model_id", verify_integrity=True).sort_index()
    pd.testing.assert_series_equal(samples.prediction_keys_sha256, archived.validation_prediction_sample_sha256,
                                   check_names=False)
    pd.testing.assert_series_equal(samples.scoring_keys_sha256, archived.validation_sample_sha256, check_names=False)


def compare_candidate_scores(scores):
    """Compare validation sensitivity for identical parameter configurations within each family."""
    fields = ["candidate", "mean_rank_ic", "selected"]
    tables = []
    for baseline, valuation, family in MODEL_PAIRS:
        left, right = (scores.loc[scores.model_id.eq(model), fields] for model in (baseline, valuation))
        paired = right.merge(left, on="candidate", suffixes=("_valuation", "_baseline"), validate="1:1")
        parameter_grid = MODEL_GRIDS[EXPERIMENTS[baseline].model_kind]
        labels = {i: " / ".join(f"{value:g}" for value in values.values())
                  for i, values in enumerate(parameter_grid, start=1)}
        tables.append(paired.assign(baseline_model_id=baseline, valuation_model_id=valuation,
                                    model_family=family, frozen_configuration=paired.candidate.map(labels),
                                    mean_rank_ic_change=paired.mean_rank_ic_valuation - paired.mean_rank_ic_baseline))
    return pd.concat(tables, ignore_index=True)


def write_figures(folder, tables):
    import matplotlib as mpl
    import matplotlib.dates as mdates

    from .validation_plots import STYLE, _figure, _grid

    folder.mkdir()
    with mpl.rc_context(STYLE):
        monthly = tables["validation_monthly"]
        figure = _figure(11, 7.5)
        axes = figure.subplots(3, 1, sharex=True, sharey=True)
        for axis, (baseline, valuation, family) in zip(axes, MODEL_PAIRS, strict=True):
            for model, color in ((baseline, "#687A91"), (valuation, "#007C71")):
                rows = monthly.loc[monthly.model_id.eq(model)]
                axis.plot(rows.signal_date, rows.rank_ic, label=model, color=color, linewidth=1.5)
            axis.axhline(0, color="#879AAD", linewidth=0.7)
            axis.set_title(f"{family}  |  {valuation} and {baseline}", loc="left")
            axis.legend(loc="upper right", ncol=2)
            _grid(axis)
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        axes[-1].set_xlim(monthly.signal_date.min() - pd.Timedelta(days=33),
                         monthly.signal_date.max() + pd.Timedelta(days=12))
        axes[-1].set_xlabel("Validation signal month")
        figure.supylabel("Monthly Rank IC")
        figure.suptitle("Validation Rank IC on the shared BM/EP stock universe")
        plots = {"01_monthly_rank_ic": figure}

        stats = tables["paired_ic_summary"]
        figure = _figure(9, 3.5)
        axis = figure.subplots()
        mean = stats.mean_rank_ic_difference
        intervals = np.vstack([mean - stats.rank_ic_ci_lower_95, stats.rank_ic_ci_upper_95 - mean])
        labels = [f"{row.valuation_model_id} − {row.baseline_model_id}  ({row.model_family})"
                  for row in stats.itertuples(index=False)]
        positions = np.arange(len(stats))
        axis.errorbar(mean, positions, xerr=intervals, fmt="o", color="#007C71", capsize=5, linewidth=1.7)
        axis.axvline(0, color="#879AAD", linewidth=0.8)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel("Mean monthly Rank IC change (BM/EP model minus matched Raw model)")
        axis.set_title("Paired Rank IC changes with 95% Newey–West intervals", loc="left")
        _grid(axis, "x")
        plots["02_paired_rank_ic_ci"] = figure

        annual = tables["paired_ic_annual"]
        figure = _figure(10, 4.3)
        axes = figure.subplots(1, 3, sharey=True)
        for axis, (baseline, valuation, family) in zip(axes, MODEL_PAIRS, strict=True):
            rows = annual.loc[annual.valuation_model_id.eq(valuation)]
            means = rows.mean_rank_ic_difference
            axis.bar(rows.year, means, color=np.where(means.ge(0), "#007C71", "#A34F38"), width=0.62)
            axis.axhline(0, color="#879AAD", linewidth=0.7)
            axis.set_xticks(rows.year)
            axis.set_title(f"{valuation} − {baseline}  |  {family}", fontsize=11)
            _grid(axis)
        axes[0].set_ylabel("Mean paired Rank IC change")
        figure.suptitle("Annual change in Rank IC from adding BM and EP")
        plots["03_annual_rank_ic_change"] = figure

        candidates = tables["candidate_comparison"]
        figure = _figure(12, 4.2)
        axes = figure.subplots(1, 3, sharey=True)
        headings = ["Penalty λ", "Depth / min. leaf / feature share", "Leaves / min. leaf / trees"]
        for axis, (_, valuation, family), heading in zip(axes, MODEL_PAIRS, headings, strict=True):
            rows = candidates.loc[candidates.valuation_model_id.eq(valuation)].sort_values("candidate")
            for arm, color, label in (("baseline", "#687A91", "Raw 13"), ("valuation", "#007C71", "Raw 13 + BM/EP")):
                field = f"mean_rank_ic_{arm}"
                axis.plot(rows.candidate, rows[field], color=color, marker="o", markersize=3.3, label=label)
                winner = rows.loc[rows[f"selected_{arm}"]]
                axis.scatter(winner.candidate, winner[field], marker="D", color=color, edgecolor="white", zorder=3)
            axis.axhline(0, color="#879AAD", linewidth=0.7)
            axis.set_xticks(rows.candidate, rows.frozen_configuration, fontsize=8, rotation=35, ha="right")
            axis.set(xlabel=heading, title=family)
            _grid(axis)
        axes[0].set_ylabel("Mean validation selection Rank IC")
        axes[-1].legend(loc="best")
        figure.suptitle("Matched sensitivity across the frozen candidate grids")
        plots["04_candidate_rank_ic"] = figure
        for name, chart in plots.items():
            chart.get_layout_engine().set(rect=(0, 0.066, 1, 0.934))
            chart.text(0.012, 0.015, "Compustat + SEC proxy. Financial amounts may include later restatements.",
                       ha="left", va="bottom", fontsize=9, color="#526A7E")
            chart.savefig(folder / f"{name}.png", dpi=250)
            chart.savefig(folder / f"{name}.pdf")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "tuned", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--holding-returns", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--r1", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    parser.add_argument("--fundamental", type=Path, default=Path("results/fundamental_features_v04"))
    args = parser.parse_args(argv)

    prepared_path, tuned_path = (folder / "manifest.json" for folder in (args.prepared, args.tuned))
    prepared, tuned = read_json(prepared_path), read_json(tuned_path)
    prepared_digest = file_sha256(prepared_path)
    if not (prepared["stage"] == "prepare" and tuned["stage"] == "tune"
            and prepared.get("validation_only") is True and tuned["prepared_manifest_sha256"] == prepared_digest):
        raise ValueError("Valuation predictions must be anchored to the validated prepare manifest.")
    fundamental_path = args.fundamental / "model_pair_manifest.json"
    handoff_audit_path = args.fundamental / "model_pair_sample_audit.csv"
    handoff = read_json(fundamental_path)
    proxy_path = args.fundamental / PROXY
    if not (prepared.get("source") == PROXY_SOURCE and tuned.get("source") == PROXY_SOURCE
            and prepared["upstream_sha256"][PROXY] == handoff["inputs_sha256"][PROXY] == file_sha256(proxy_path)):
        raise ValueError("Valuation validation requires the approved Compustat + SEC proxy.")
    if file_sha256(handoff_audit_path) != handoff["sample_audit_sha256"]:
        raise ValueError("The approved model-pair sample audit has changed.")
    verify_artifacts(args.prepared, {name: prepared["artifact_sha256"][name]
                                    for name in ("panel_valuation.csv", "schedule.csv")})
    verify_artifacts(args.tuned, {"predictions.csv": tuned["predictions_sha256"]})
    config = StudyConfig.from_dict(prepared["config"])
    r1_manifest_path = args.r1 / "manifest.json"
    r1 = read_json(r1_manifest_path)
    r1_digest = file_sha256(r1_manifest_path)
    if not (r1_digest == prepared["upstream_sha256"]["r1_manifest"] == handoff["prepared_manifest_sha256"]):
        raise ValueError("The prepared valuation sample derives from another r1 manifest.")
    data_dir = args.data_dir or Path(r1["input_dir"].replace("\\", "/"))
    benchmark = identify_tables(data_dir)["benchmark_daily"]
    if file_sha256(benchmark) != r1["input_sha256"]["benchmark_daily"]:
        raise ValueError("Benchmark for cash returns differs from the frozen r1 benchmark.")
    panel = read_frame(args.prepared / "panel_valuation.csv")
    if not panel.split.isin(["train", "validation"]).all():
        raise ValueError("Expected a valuation study panel containing only train and validation signals.")
    panel = panel.loc[panel.split.eq("validation")]
    holding_sources = []
    if args.holding_returns:
        receipt_path = args.holding_returns.with_name("holding_returns_manifest.json")
        receipt = read_json(receipt_path)
        if not (receipt["stage"] == "holding-returns" and receipt["split"] == "validation"
                and receipt["portfolio_performance_exported"] is False and receipt["r1_manifest_sha256"] == r1_digest
                and receipt["prepared_manifest_sha256"] == prepared_digest
                and receipt["prepared_valuation_panel_sha256"] == prepared["artifact_sha256"]["panel_valuation.csv"]
                and receipt["validation_schedule_sha256"] == prepared["artifact_sha256"]["schedule.csv"]
                and receipt["market_sha256"] == r1["input_sha256"]
                and receipt["holding_returns_sha256"] == file_sha256(args.holding_returns)):
            raise ValueError("Strict holding returns are not anchored to the valuation sample.")
        holdings = read_frame(args.holding_returns)
        if len(holdings) != receipt["eligible_security_months"] or (
            holdings.holding_return.count() != receipt["verified_security_months"]
        ):
            raise ValueError("Holding-return coverage differs from its settlement receipt.")
        holding_sources.extend([receipt_path, args.holding_returns])
    else:
        holdings = None
    tables = evaluate_predictions(
        read_frame(args.tuned / "predictions.csv"), panel, read_frame(args.prepared / "schedule.csv"),
        _load_table("benchmark_daily", benchmark), config, holdings,
    )
    audit = pd.read_csv(handoff_audit_path).query("pool == @PROXY_SOURCE and window == 'validation'").iloc[0]
    checked = tables["validation_sample_audit"]
    if not (checked.prediction_rows.eq(audit.prediction_rows).all() and checked.scoring_rows.eq(audit.mature_rows).all()
            and checked.prediction_keys_sha256.eq(audit.eligible_key_sha256).all()
            and checked.scoring_keys_sha256.eq(audit.mature_key_sha256).all()):
        raise ValueError("Validation predictions or labels differ from the approved handoff sample.")
    scores = read_frame(args.tuned / "validation_scores.csv")
    verify_selected_forecasts(tables, scores, read_frame(args.tuned / "validation_monthly.csv"),
                              tuned, read_frame(args.tuned / "fit_audit.csv"), config)
    tables["candidate_comparison"] = compare_candidate_scores(scores)
    sources = [Path(__file__), prepared_path, tuned_path, r1_manifest_path, benchmark, fundamental_path,
               handoff_audit_path, proxy_path, *holding_sources]
    sources.extend(args.tuned / f"{name}.csv" for name in
                   ("predictions", "validation_scores", "validation_monthly", "fit_audit"))
    with output_directory(args.out) as out:
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False)
        write_figures(out / "figures", tables)
        write_json(out / "manifest.json", {
            "stage": "valuation_validation_diagnostics", "split": "validation",
            "valuation_input": PROXY, "strict_point_in_time": False,
            "source_limitation": "The dates reflect original SEC disclosures. Compustat amounts may include later restatements.",
            "paired_design": "same stock-months, dates, mature returns, and candidate grid within model family",
            "hac_lags": config.hac_lags, "confidence_interval": "pointwise two-sided normal 95%, Bartlett/Newey-West",
            "settlement_adjusted_deciles": args.holding_returns is not None,
            "input_sha256": {path.as_posix(): file_sha256(path) for path in sources},
            "artifact_sha256": {path.relative_to(out).as_posix(): file_sha256(path)
                                for path in sorted(out.rglob("*")) if path.is_file()},
        })
    print(tables["paired_ic_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
