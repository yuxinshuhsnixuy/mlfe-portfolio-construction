"""Matched 2×2 contrasts on the frozen validation fold."""

from __future__ import annotations

import argparse
from math import erfc, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .metrics import HOLDING_KEYS, hac_mean
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .validation_backtest_report import (
    _check_alignment, _folder, _levels, _load_path, _verified_months, _verified_prefix,
)


V_VALIDATION = Path("results/valuation_validation_v04")
EV_VALIDATION = Path("results/engineered_valuation_validation_v04")
V_REPLAY = Path("results/valuation_validation_backtest_v04")
EV_REPLAY = Path("results/engineered_valuation_backtest_v04")
CELLS = ("A", "B", "C", "D")
MODEL_ARMS = {
    "Ridge": ("V1", "V4", "EV1", "EV4"),
    "Random Forest": ("V2", "V5", "EV2", "EV5"),
    "LightGBM": ("V3", "V6", "EV3", "EV6"),
}
CONTRASTS = {
    "B_minus_A": ("Valuation | Raw", (-1, 1, 0, 0)),
    "D_minus_C": ("Valuation | Engineered", (0, 0, -1, 1)),
    "C_minus_A": ("Engineering | No valuation", (-1, 0, 1, 0)),
    "D_minus_B": ("Engineering | Valuation", (0, -1, 0, 1)),
    "interaction": ("Interaction (D − C) − (B − A)", (1, -1, -1, 1)),
}
IC = "rank_ic"
NET = "net_return_5bps"
FAMILY_SIZE = len(MODEL_ARMS) * len(CONTRASTS)
Z_95 = NormalDist().inv_cdf(0.975)
FIT_KEY_FIELDS = (
    "training_rows", "training_months", "sample_sha256", "validation_prediction_rows",
    "validation_scoring_rows", "validation_months", "validation_sample_sha256",
    "validation_prediction_sample_sha256", "fit_date", "validation_score_cutoff",
    "max_label_known_date", "max_rank_known_date", "validation_max_label_known_date",
    "validation_max_rank_known_date",
)
TUNE_TABLES = ("fit_audit.csv", "validation_scores.csv", "validation_monthly.csv")
LEVEL_FIELDS = (
    "gross_cagr", "net_cagr", "annualized_volatility", "sharpe", "sortino_ratio",
    "max_drawdown", "calmar_ratio", "ir_sp500", "monthly_win_rate",
    "mean_monthly_turnover_half", "annualized_turnover", "total_transaction_costs_initial_nav",
)
INFERENCE_PLAN = {
    "common_window": "All four arms within a model and endpoint. Net returns use the continuous verified prefix.",
    "hac_lags": 3,
    "alpha": 0.05,
    "interval": "Pointwise normal 95% CI with Bartlett/Newey–West HAC standard error.",
    "multiplicity": "Holm FWER separately within Rank IC and 5 bps net returns, 15 planned hypotheses each.",
    "annual": "Signal-year descriptive means and sign stability. Annual slices are not an additional test family.",
    "scope": "Exploratory selected validation paths. Compustat amounts may include later restatements.",
}


def holm_adjust(p_values):
    """Retain missing results and count their planned tests in the family size."""
    values = np.asarray(p_values, dtype=float)
    finite = np.isfinite(values)
    if ((values[finite] < 0) | (values[finite] > 1)).any() or np.isinf(values).any():
        raise ValueError("P-values must be in [0, 1] or unavailable.")
    order = np.argsort(np.where(finite, values, np.inf), kind="stable")
    order = order[finite[order]]
    adjusted = np.full(len(values), np.nan)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * (len(values) - np.arange(len(order)))))
    return adjusted


def _inference(values, dates):
    stat = hac_mean(values, dates, lags=3)
    mean, se, t = stat["mean"], stat["hac_se"], stat["t_stat"]
    return {
        "n_months": stat["observations"], "mean_difference": mean, "hac_lags": stat["hac_lags"],
        "hac_se": se, "hac_t": t,
        "ci_lower_95": mean - Z_95 * se if se > 0 else np.nan,
        "ci_upper_95": mean + Z_95 * se if se > 0 else np.nan,
        "p_value": erfc(abs(t) / sqrt(2)) if np.isfinite(t) else np.nan,
        "positive_months": int(values.gt(0).sum()),
        "negative_months": int(values.lt(0).sum()),
    }


def _models(sources):
    return tuple(model for arms in MODEL_ARMS.values() for model in arms if model.startswith(sources))


def _monthly_grid(monthly, schedule, value):
    if set(monthly.model_id) != set(model for arms in MODEL_ARMS.values() for model in arms):
        raise ValueError("All 12 model arms must be present exactly once per scheduled month.")
    if monthly[HOLDING_KEYS].isna().any().any() or np.isinf(monthly[value].to_numpy(dtype=float)).any():
        raise ValueError("Missing date or infinite monthly outcome.")
    for _, group in monthly.groupby("model_id", sort=False):
        dates = group[HOLDING_KEYS].sort_values("signal_date", ignore_index=True)
        if not dates.equals(schedule[HOLDING_KEYS]):
            raise ValueError("Each arm must use the identical frozen holding-period keys.")
    return monthly.pivot(index=HOLDING_KEYS, columns="model_id", values=value).reset_index()


def factorial_tables(monthly, schedule, endpoint, value):
    """Evaluate one endpoint on its own four-arm common window per model."""
    wide = _monthly_grid(monthly, schedule, value)
    summaries, annual, coverage, monthly_rows, levels = [], [], [], [], []
    for family, arms in MODEL_ARMS.items():
        aligned = wide[HOLDING_KEYS + list(arms)].rename(columns=dict(zip(arms, CELLS)))
        common = aligned[list(CELLS)].notna().all(axis=1)
        aligned = aligned.assign(endpoint=endpoint, model=family, common_month=common,
                                 signal_year=aligned.signal_date.dt.year)
        paired = aligned.loc[common]
        for cell, model_id in zip(CELLS, arms):
            arm = aligned.loc[aligned[cell].notna()]
            row = {
                "endpoint": endpoint, "model": family, "cell": cell, "model_id": model_id,
                "scheduled_months": len(aligned), "available_months": len(arm), "common_months": len(paired),
                "first_available_month": arm.signal_date.min(), "last_available_month": arm.signal_date.max(),
                "first_common_month": paired.signal_date.min(), "last_common_month": paired.signal_date.max(),
            }
            coverage.append(row)
            levels.append({**row, "mean_cell_value_common": paired[cell].mean(),
                           "mean_cell_value_available": arm[cell].mean(), "cell_sd_common": paired[cell].std(ddof=1)})
        difference = pd.DataFrame(
            {name: aligned[list(CELLS)].to_numpy() @ weights for name, (_, weights) in CONTRASTS.items()},
            index=aligned.index,
        ).where(common, axis="index")
        aligned = pd.concat([aligned, difference], axis="columns")
        monthly_rows.append(aligned)
        for contrast, (label, _) in CONTRASTS.items():
            shared = {"endpoint": endpoint, "model": family, "contrast": contrast, "contrast_name": label}
            years = []
            for year, group in aligned.groupby("signal_year", sort=True):
                mean = group[contrast].mean()
                years.append(mean)
                annual.append({
                    **shared, "signal_year": year, "scheduled_months": len(group),
                    "n_months": group[contrast].count(), "mean_difference": mean,
                    "positive_months": int(group[contrast].gt(0).sum()),
                    "negative_months": int(group[contrast].lt(0).sum()),
                    "inference_scope": "descriptive",
                })
            yearly = pd.Series(years, dtype=float)
            summaries.append({
                **shared, **_inference(aligned[contrast], aligned.signal_date),
                "scheduled_months": len(aligned), "first_common_month": paired.signal_date.min(),
                "last_common_month": paired.signal_date.max(), "available_years": yearly.count(),
                "positive_years": int(yearly.gt(0).sum()), "negative_years": int(yearly.lt(0).sum()),
                "min_annual_mean": yearly.min(), "max_annual_mean": yearly.max(),
            })
    summary = pd.DataFrame(summaries)
    assert len(summary) == FAMILY_SIZE
    summary["p_holm"] = holm_adjust(summary.p_value)
    summary["holm_family_size"] = FAMILY_SIZE
    summary["reject_holm_5pct"] = summary.p_holm.le(0.05)
    return {
        "factorial_summary": summary, "factorial_monthly": pd.concat(monthly_rows, ignore_index=True),
        "factorial_annual": pd.DataFrame(annual), "factorial_coverage": pd.DataFrame(coverage),
        "factorial_cell_levels": pd.DataFrame(levels),
    }


def _validation_sources(valuation, engineered):
    train_sources, audits, monthly = [], [], []
    for directory, stem in ((valuation, "V"), (engineered, "EV")):
        tune = directory / "tune"
        manifest_file = tune / "manifest.json"
        manifest = read_json(manifest_file)
        if manifest["stage"] != "tune" or not manifest["validation_only"]:
            raise ValueError("Only frozen validation tuning archives may feed factorial inference.")
        verify_artifacts(tune, {name: manifest["artifact_sha256"][name] for name in TUNE_TABLES})
        fits = read_frame(tune / "fit_audit.csv")[["model_id", *FIT_KEY_FIELDS]]
        audit = fits.set_index("model_id", verify_integrity=True)
        if set(audit.index) != set(_models(stem)):
            raise ValueError(f"Unexpected fit model IDs for {stem} archives.")
        scores = read_frame(tune / "validation_scores.csv")
        chosen = scores.loc[scores.selected.eq(True), ["model_id", "candidate"]].set_index(
            "model_id", verify_integrity=True,
        )
        if set(chosen.index) != set(audit.index):
            raise ValueError("Each arm requires exactly one selected Rank IC candidate.")
        month = read_frame(tune / "validation_monthly.csv")
        selected = month.merge(chosen.reset_index(), on=["model_id", "candidate"], validate="many_to_one")
        monthly.append(selected[["model_id", "signal_date", IC]])
        audits.append(audit)
        train_sources.extend([manifest_file, *(tune / name for name in TUNE_TABLES)])
    joint = pd.concat(audits, verify_integrity=True)
    if not joint.nunique(dropna=False).eq(1).all():
        raise ValueError("Frozen fit samples, forecast/scoring keys or maturity dates differ across the 12 arms.")
    prepared = valuation / "prepared"
    manifest_file = prepared / "manifest.json"
    manifest = read_json(manifest_file)
    verify_artifacts(prepared, {"schedule.csv": manifest["artifact_sha256"]["schedule.csv"]})
    config = StudyConfig.from_dict(manifest["config"])
    if config.hac_lags != 3 or config.main_cost_bps != 5:
        raise ValueError("Stage 10 inference requires frozen HAC(3) and 5 bps.")
    schedule = read_frame(prepared / "schedule.csv")
    allowed = pd.period_range(config.validation_start, config.validation_end, freq="M")
    schedule = schedule.loc[schedule.signal_date.dt.to_period("M").isin(allowed), HOLDING_KEYS]
    schedule = schedule.sort_values("signal_date", ignore_index=True)
    if not pd.PeriodIndex(schedule.signal_date, freq="M").equals(allowed):
        raise ValueError("Expected the entire canonical validation calendar.")
    train_sources.extend([manifest_file, prepared / "schedule.csv"])
    observations = pd.concat(monthly, ignore_index=True).merge(schedule, on="signal_date", how="left", validate="many_to_one")
    return observations, schedule, config, train_sources


def _portfolio_sources(valuation_replay, engineered_replay, valuation, engineered, config):
    paths, sources = {}, []
    evidence = []
    for replay, validation, prefix in (
        (valuation_replay, valuation, "V"), (engineered_replay, engineered, "EV"),
    ):
        replay_file = replay / "manifest.json"
        tune_file = validation / "tune/manifest.json"
        manifest, tune = read_json(replay_file), read_json(tune_file)
        if (manifest["split"] != "validation" or not manifest["require_verified_settlements"]
                or manifest["rank_weight"] or set(manifest["model_ids"]) != set(_models(prefix))
                or set(manifest["fee_bps"]) != set(config.cost_bps)
                or manifest["predictions_sha256"] != tune["predictions_sha256"]
                or manifest["prediction_manifest_sha256"] != file_sha256(tune_file)
                or manifest["prepared_manifest_sha256"] != tune["prepared_manifest_sha256"]):
            raise ValueError("Replay identity does not match its frozen, strict-settlement forecasts.")
        evidence.append({key: record["sha256"] for key, record in manifest["supplemental_evidence"].items()})
        sources.append(replay_file)
        for model in _models(prefix):
            for fee in (0, config.main_cost_bps):
                folder = _folder(replay, model, fee, config.fallback_delret)
                paths[model, fee] = _load_path(folder)
                sources.extend([folder / "daily.csv", folder / "monthly.csv"])
    if evidence[0] != evidence[1]:
        raise ValueError("Valuation and engineered arms must use identical settlement evidence.")
    _check_alignment(paths["V1", config.main_cost_bps], paths, config, exact_schedule=True)
    return paths, sources


def _backtest_cells(paths, config):
    rows, curves = [], []
    for family, arms in MODEL_ARMS.items():
        fee = config.main_cost_bps
        count = min(_verified_months(paths[model, fee]) for model in arms)
        for cell, model in zip(CELLS, arms):
            path, gross = paths[model, fee], paths[model, 0]
            shared = {"model": family, "cell": cell, "model_id": model, "cost_bps": fee,
                      "common_months": count, "scheduled_months": len(path.monthly)}
            metrics = dict.fromkeys(LEVEL_FIELDS, np.nan)
            starts, ends = pd.NaT, pd.NaT
            if count:
                verified = _verified_prefix(path, count)
                matched_gross = _verified_prefix(gross, count) if _verified_months(gross) >= count else None
                complete = _levels(verified, matched_gross, config, full_complete=True)
                metrics = {name: complete[name] for name in LEVEL_FIELDS}
                daily = verified.daily[["date", "nav"]].copy()
                daily["drawdown"] = daily.nav / daily.nav.cummax().clip(lower=1.0) - 1
                curves.append(daily.assign(**shared))
                starts, ends = verified.daily.date.iloc[[0, -1]]
            rows.append({**shared, "window_first": starts, "window_last": ends, **metrics})
    nav = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(
        columns=["date", "nav", "drawdown", "model", "cell", "model_id", "cost_bps", "common_months", "scheduled_months"],
    )
    return pd.DataFrame(rows), nav


def analyze(mode, valuation, engineered, valuation_replay, engineered_replay, destination, *, plots=True):
    values, schedule, config, sources = _validation_sources(valuation, engineered)
    ic_tables = factorial_tables(values, schedule, IC, IC)
    settings = {**INFERENCE_PLAN, "stage": f"engineered_valuation_factorial_{mode}", "split": "validation"}
    protocol = engineered / "inference_protocol.json"
    if protocol.is_file():
        frozen = read_json(protocol)
        families = {
            "monthly Rank IC": FAMILY_SIZE, "monthly net portfolio return at 5 bps": FAMILY_SIZE,
        }
        if ({row["endpoint"]: row["tests"] for row in frozen["families"]} != families
                or frozen["contrasts"] != ["B-A", "D-C", "C-A", "D-B", "(D-C)-(B-A)"]):
            raise ValueError("The recorded inference families disagree with the planned 2×2 contrasts.")
        sources.append(protocol)
        settings["inference_protocol_sha256"] = file_sha256(protocol)
    if mode == "validation":
        tables = ic_tables
    else:
        paths, replays = _portfolio_sources(valuation_replay, engineered_replay, valuation, engineered, config)
        returns = pd.concat(
            [
                path.monthly[HOLDING_KEYS + ["net_return"]].assign(model_id=model)
                for (model, fee), path in paths.items() if fee == config.main_cost_bps
            ],
            ignore_index=True,
        )
        tables = factorial_tables(returns, schedule, NET, "net_return")
        levels, nav = _backtest_cells(paths, config)
        tables.update({"factorial_common_window_performance": levels, "factorial_common_window_nav": nav})
        sources.extend(replays)
    with output_directory(destination) as out:
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        if plots:
            from .engineered_valuation_factorial_plots import write_backtest, write_validation

            if mode == "validation":
                write_validation(out, tables, MODEL_ARMS)
            else:
                write_backtest(out, tables, ic_tables["factorial_summary"], MODEL_ARMS, CONTRASTS)
        write_json(out / "manifest.json", {
            **settings, "arms": MODEL_ARMS, "inputs_sha256": {path.as_posix(): file_sha256(path) for path in sources},
            "source_code_sha256": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in (Path(__file__).name, "engineered_valuation_factorial_plots.py", "metrics.py",
                             "validation_backtest_report.py")
            },
            "artifact_sha256": {path.relative_to(out).as_posix(): file_sha256(path)
                                for path in sorted(out.rglob("*")) if path.is_file()},
        })
    return tables["factorial_summary"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "backtest"))
    parser.add_argument("--valuation", type=Path, default=V_VALIDATION)
    parser.add_argument("--engineered", type=Path, default=EV_VALIDATION)
    parser.add_argument("--valuation-replay", type=Path, default=V_REPLAY)
    parser.add_argument("--engineered-replay", type=Path, default=EV_REPLAY)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args(argv)
    destination = args.out or (
        args.engineered if args.mode == "validation" else args.engineered_replay
    ) / "factorial_analysis"
    summary = analyze(args.mode, args.valuation, args.engineered, args.valuation_replay,
                      args.engineered_replay, destination, plots=not args.tables_only)
    print(summary[["model", "contrast", "n_months", "mean_difference", "hac_t", "p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
