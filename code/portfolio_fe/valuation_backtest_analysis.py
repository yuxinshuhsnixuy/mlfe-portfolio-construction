"""Summarize V1–V6 replays with matched holding periods and audited benchmarks."""

import argparse
from math import erfc, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .metrics import HOLDING_KEYS, hac_mean
from .pipeline import output_directory, read_json, write_json
from .validation_backtest_report import (
    SP500, _annual_table, _check_alignment, _cost_table, _folder, _levels, _load_path,
    _market_path, _verified_months, _verified_prefix, comparison_table, performance_tables,
)
from .valuation_validation import PAIR_IDS, PROXY_POOL, V_IDS


EW_VALUE = "EW_VALUE"
Z_95 = NormalDist().inv_cdf(0.975)
SOURCE_LIMIT = "Compustat + SEC proxy. Amounts may include later restatements."
PAIR_METRICS = (
    "gross_cagr", "net_cagr", "gross_minus_net_cagr", "net_cumulative_return",
    "annualized_volatility", "sharpe", "sortino_ratio", "max_drawdown", "calmar_ratio",
    "monthly_win_rate", "mean_monthly_turnover_half", "annualized_turnover",
    "total_transaction_costs_initial_nav",
)


def load_verified_paths(replay, validation):
    """Check that the replay used the frozen V forecasts and prechecked evidence."""
    manifest = read_json(replay / "manifest.json")
    prepared_file = validation / "prepared/manifest.json"
    tuned_file = validation / "tune/manifest.json"
    evidence_file = validation / "settlement_precheck/holding_returns_manifest.json"
    prepared, tuned, evidence = (read_json(path) for path in (prepared_file, tuned_file, evidence_file))
    config = StudyConfig.from_dict(prepared["config"])
    if (manifest["stage"] != "replay" or manifest["split"] != "validation"
            or not manifest["require_verified_settlements"] or manifest["rank_weight"]
            or set(manifest["model_ids"]) != set(V_IDS)
            or set(manifest["fee_bps"]) != set(config.cost_bps)):
        raise ValueError("Expected fixed equal-weight validation replays for V1–V6 at each frozen fee.")
    prepared_digest = file_sha256(prepared_file)
    prediction_digest = file_sha256(validation / "tune/predictions.csv")
    if (prepared["source"] != PROXY_POOL or tuned["source"] != PROXY_POOL
            or prepared_digest != manifest["prepared_manifest_sha256"]
            or prepared_digest != tuned["prepared_manifest_sha256"]
            or prepared_digest != evidence["prepared_manifest_sha256"]
            or prediction_digest != manifest["predictions_sha256"]
            or prediction_digest != tuned["predictions_sha256"]
            or file_sha256(tuned_file) != manifest["prediction_manifest_sha256"]
            or {name: item["sha256"] for name, item in manifest["supplemental_evidence"].items()}
            != evidence["settlement_evidence_sha256"]):
        raise ValueError("Replay inputs differ from the approved proxy, forecasts, or settlement evidence.")
    paths = {(model, fee): _load_path(_folder(replay, model, fee, config.fallback_delret))
             for model in (*V_IDS, EW_VALUE) for fee in config.cost_bps}
    reference = paths[("V1", 0)]
    paths[(SP500, 0)] = _market_path(reference)
    _check_alignment(reference, paths, config, exact_schedule=True)
    return paths, config


def valuation_benchmarks(paths, config):
    """Apply the shared reporting logic while preserving the valuation EW identity."""
    shared = {("EW" if model == EW_VALUE else model, fee): path for (model, fee), path in paths.items()}
    table = comparison_table(shared, config)
    return table.replace({"model_id": {"EW": EW_VALUE}, "benchmark": {"EW": EW_VALUE}})


def _monthly_pair(candidate, baseline, count, config):
    left, right = candidate.monthly.iloc[:count], baseline.monthly.iloc[:count]
    if not left[HOLDING_KEYS].equals(right[HOLDING_KEYS]):
        raise ValueError("Valuation pairs require identical holding windows.")
    difference = left.net_return - right.net_return
    if not np.isfinite(difference).all():
        raise ValueError("Paired monthly returns must be continuous and verified.")
    stats = hac_mean(difference, left.signal_date, lags=config.hac_lags)
    mean, se, t = stats["mean"], stats["hac_se"], stats["t_stat"]
    summary = {
        "pair_monthly_net_return_difference": mean,
        "hac_lags": stats["hac_lags"], "hac_se": se, "hac_t": t,
        "lower_95": mean - Z_95 * se if se > 0 else np.nan,
        "upper_95": mean + Z_95 * se if se > 0 else np.nan,
        "p_two_sided": erfc(abs(t) / sqrt(2)) if np.isfinite(t) else np.nan,
        "fraction_positive_monthly_difference": float(difference.gt(0).mean()) if count else np.nan,
    }
    monthly = left[HOLDING_KEYS].assign(
        baseline_net_return=right.net_return, valuation_net_return=left.net_return,
        net_return_difference=difference,
        baseline_turnover_half=right.turnover_half, valuation_turnover_half=left.turnover_half,
        turnover_half_difference=left.turnover_half - right.turnover_half,
        baseline_cost=right.cost, valuation_cost=left.cost,
        cost_difference=left.cost - right.cost,
    )
    return monthly, summary


def paired_valuation_performance(paths, config):
    """Measure strategy differences directly on the common verified prefix at each fee."""
    rows, monthly = [], []
    for candidate, baseline in PAIR_IDS.items():
        for fee in config.cost_bps:
            left, right = paths[(candidate, fee)], paths[(baseline, fee)]
            count = min(_verified_months(left), _verified_months(right))
            expected = len(left.monthly)
            shared = dict(pair=f"{candidate}−{baseline}", valuation_model_id=candidate, baseline_model_id=baseline,
                          cost_bps=fee, common_verified_months=count, expected_months=expected,
                          scope="full_validation" if count == expected else "common_verified_prefix",
                          window_first=left.monthly.entry_date.iloc[0] if count else pd.NaT,
                          window_last=left.monthly.exit_date.iloc[count - 1] if count else pd.NaT)
            report = {}
            for role, model, path in (("valuation", candidate, left), ("baseline", baseline, right)):
                metrics = dict.fromkeys(PAIR_METRICS, np.nan)
                if count:
                    path = _verified_prefix(path, count)
                    gross = paths[(model, 0)]
                    gross = _verified_prefix(gross, count) if _verified_months(gross) >= count else None
                    levels = _levels(path, gross, config, full_complete=True)
                    metrics = {name: levels[name] for name in PAIR_METRICS}
                report[role] = metrics
            month, stats = _monthly_pair(left, right, count, config)
            monthly.append(month.assign(**shared))
            values = {f"{role}_{metric}": value for role, data in report.items() for metric, value in data.items()}
            deltas = {f"delta_{metric}": report["valuation"][metric] - report["baseline"][metric]
                      for metric in PAIR_METRICS}
            rows.append({**shared, **values, **deltas, **stats})
    return pd.DataFrame(rows), pd.concat(monthly, ignore_index=True)


def _figures(output, table, main_fee):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    slopes, axis = plt.subplots(figsize=(8.1, 4.5), layout="constrained")
    for model, group in table.groupby("pair", sort=False):
        axis.plot(group.cost_bps, group.delta_net_cagr, "o-", label=model)
    axis.set(title="Valuation feature increment across fees", xlabel="Single-side transaction fee (bps)",
             ylabel="Valuation CAGR minus baseline CAGR", xticks=table.cost_bps.unique())
    axis.axhline(0, color="0.6", linewidth=0.8)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.legend(frameon=False)

    paired = table.loc[table.cost_bps.eq(main_fee)].reset_index(drop=True)
    intervals, axis = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    valid = paired.hac_se.gt(0)
    axis.errorbar(paired.loc[valid, "pair_monthly_net_return_difference"] * 10000, paired.index[valid],
                  xerr=paired.loc[valid, "hac_se"] * Z_95 * 10000, fmt="o", capsize=4, color="#286568")
    axis.axvline(0, color="0.6", linewidth=0.8)
    axis.set(title=f"Paired monthly net return at {main_fee:g} bps and HAC(3) 95% CI",
             xlabel="Valuation minus baseline (bps / month)", yticks=paired.index, yticklabels=paired.pair)
    axis.invert_yaxis()
    for figure, name in ((slopes, "valuation_fee_sensitivity"), (intervals, "valuation_paired_monthly_ci")):
        note = figure.text(0.5, -0.04, SOURCE_LIMIT, ha="center", fontsize=8, color="0.35")
        for extension in ("png", "pdf"):
            figure.savefig(output / f"{name}.{extension}", bbox_inches="tight", bbox_extra_artists=[note], dpi=210)
        plt.close(figure)


def analyze(replay, validation, destination, plots=True):
    paths, config = load_verified_paths(replay, validation)
    pair, monthly = paired_valuation_performance(paths, config)
    tables = {
        "performance_extended": performance_tables(paths, config),
        "benchmark_comparisons": valuation_benchmarks(paths, config),
        "annual_performance": _annual_table(paths, config.main_cost_bps),
        "cost_sensitivity_verified": _cost_table(paths, config),
        "valuation_paired_performance": pair, "valuation_paired_monthly": monthly,
    }
    with output_directory(destination) as output:
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False)
        if plots:
            _figures(output, pair, config.main_cost_bps)
        write_json(output / "manifest.json", {
            "stage": "valuation_validation_backtest_analysis", "split": "validation",
            "strict_point_in_time": False, "source_limitation": SOURCE_LIMIT,
            "main_cost_bps": config.main_cost_bps, "hac_lags": config.hac_lags,
            "confidence_interval": "Pointwise 95%, normal critical value and Bartlett/Newey–West HAC standard error",
            "replay_manifest_sha256": file_sha256(replay / "manifest.json"),
            "output_sha256": {path.name: file_sha256(path) for path in sorted(output.iterdir())},
        })
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path("results/valuation_validation_backtest_v04"))
    parser.add_argument("--validation", type=Path, default=Path("results/valuation_validation_v04"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args(argv)
    tables = analyze(args.replay, args.validation, args.out or args.replay / "analysis", plots=not args.tables_only)
    print(tables["valuation_paired_performance"].loc[lambda x: x.cost_bps.eq(5), [
        "pair", "common_verified_months", "delta_net_cagr", "hac_t", "lower_95", "upper_95",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
