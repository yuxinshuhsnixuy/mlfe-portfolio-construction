"""Compare validation-only Engineered and Raw replays on verified common windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig, load_config
from .data import file_sha256
from .metrics import HOLDING_KEYS, hac_mean
from .pipeline import read_json
from .validation_backtest_report import (
    _annual_table, _check_alignment, _cost_table, _folder, _levels, _load_path,
    _market_path, _read, _relative, _verified_months, _verified_prefix, comparison_table,
    performance_tables,
)


PAIRS = (("E1", "M1"), ("E2", "M2"), ("E3", "M5"))
KEYS = ["signal_date", "permno"]
EXPOSURES = ["ff12", "raw_beta_252d", "signal_market_cap_usd"]
FACTOR_COLUMNS = ["rev_21d", "vol_stress_21_252"]
METRICS = (
    "net_cumulative_return", "gross_cumulative_return", "net_cagr", "gross_cagr",
    "gross_minus_net_cagr", "annualized_volatility", "sharpe", "sortino_ratio",
    "max_drawdown", "calmar_ratio", "monthly_win_rate", "mean_monthly_turnover_half",
    "annualized_turnover", "total_transaction_costs_initial_nav",
)


def _key_index(rows):
    if rows[KEYS].isna().any(axis=None) or rows.duplicated(KEYS).any():
        raise ValueError("Portfolio keys must be non-null and unique.")
    return pd.MultiIndex.from_frame(rows[KEYS]).sort_values()


def _check_prediction_pool(panel, archive, models):
    forecasts = _read(archive)
    if set(forecasts.model_id) != set(models) or not (
        forecasts.split.eq("validation") & forecasts.training_scheme.eq("fixed")
        & np.isfinite(forecasts.prediction)
    ).all():
        raise ValueError(f"Unexpected forecasts in the fixed validation archive {archive}.")
    expected = _key_index(panel.loc[panel.eligible.eq(True)])
    for model in models:
        if not _key_index(forecasts.loc[forecasts.model_id.eq(model)]).equals(expected):
            raise ValueError(f"{model} does not use the same eligible validation securities as r1.")
    return len(expected)


def _load_replay(directory, predictions, model_ids, config):
    manifest = read_json(directory / "manifest.json")
    if manifest.get("split") != "validation" or manifest.get("rank_weight") or not manifest.get(
        "require_verified_settlements"
    ):
        raise ValueError("Expected a validation-only equal-weight replay with strict settlement evidence.")
    if set(manifest["model_ids"]) != set(model_ids) or set(manifest["fee_bps"]) != set(config.cost_bps):
        raise ValueError("Replay must use the declared models and all frozen fee levels.")
    if manifest["predictions_sha256"] != file_sha256(predictions):
        raise ValueError("Replay predictions do not match the validated forecast archive.")
    paths = {(model, fee): _load_path(_folder(directory, model, fee, config.fallback_delret))
             for model in (*model_ids, "EW") for fee in config.cost_bps}
    return paths, manifest


def _scope(paths, models, fees):
    return min(_verified_months(paths[(model, fee)]) for model in models for fee in fees)


def _window_fields(path, count):
    months = path.monthly
    return {
        "expected_months": len(months), "common_verified_months": count,
        "scope": "full_validation" if count == len(months) else "common_verified_prefix",
        "window_first": months.entry_date.iloc[0] if count else pd.NaT,
        "window_last": months.exit_date.iloc[count - 1] if count else pd.NaT,
    }


def _paired_economics(paths, config):
    performance, benchmarks, monthly, daily = [], [], [], []
    for engineered, raw in PAIRS:
        label = f"{engineered} vs {raw}"
        models = (engineered, raw)
        count = _scope(paths, models, config.cost_bps)
        raw_reference = paths[(raw, 0)]
        common = dict(pair=label, engineered=engineered, raw=raw, **_window_fields(raw_reference, count))
        for fee in config.cost_bps:
            figures = {}
            for role, model in (("engineered", engineered), ("raw", raw)):
                levels = dict.fromkeys(METRICS, np.nan)
                if count:
                    path = _verified_prefix(paths[(model, fee)], count)
                    gross = _verified_prefix(paths[(model, 0)], count)
                    levels = _levels(path, gross, config, True)
                    figures[role] = path
                    nav = path.daily.nav
                    daily.append(path.daily[["date", "nav"]].assign(
                        pair=label, model_id=model, cost_bps=fee, cumulative_return=nav - 1,
                        drawdown=nav.div(nav.cummax().clip(lower=1)) - 1,
                    ))
                performance.append(dict(**common, cost_bps=fee, role=role, model_id=model,
                                        **{key: levels[key] for key in METRICS}))
            if count:
                engineered_monthly = figures["engineered"].monthly
                raw_monthly = figures["raw"].monthly
                monthly.append(engineered_monthly[HOLDING_KEYS].assign(
                    pair=label, cost_bps=fee,
                    engineered_net_return=engineered_monthly.net_return,
                    raw_net_return=raw_monthly.net_return,
                    net_return_difference=engineered_monthly.net_return - raw_monthly.net_return,
                    engineered_half_turnover=engineered_monthly.turnover_half,
                    raw_half_turnover=raw_monthly.turnover_half,
                    half_turnover_difference=engineered_monthly.turnover_half - raw_monthly.turnover_half,
                ))
                for name, benchmark_fee in (("SP500_TR", 0), ("EW", fee)):
                    reference = paths[(name, benchmark_fee)]
                    benchmark_count = min(count, _verified_months(reference))
                    if not benchmark_count:
                        continue
                    benchmark = _verified_prefix(reference, benchmark_count)
                    benchmark_window = _window_fields(reference, benchmark_count)
                    for model in models:
                        strategy = _verified_prefix(paths[(model, fee)], benchmark_count)
                        benchmarks.append(dict(pair=label, model_id=model, benchmark=name, cost_bps=fee,
                                               **benchmark_window, **_relative(strategy, benchmark, config)))
    rows = pd.DataFrame(performance)
    engineered = rows.loc[rows.role.eq("engineered")].reset_index(drop=True)
    raw = rows.loc[rows.role.eq("raw")].reset_index(drop=True)
    schedule = ["pair", "engineered", "raw", "cost_bps", "expected_months", "common_verified_months",
                "scope", "window_first", "window_last"]
    comparison = engineered[schedule].copy()
    for metric in METRICS:
        comparison[f"engineered_{metric}"] = engineered[metric]
        comparison[f"raw_{metric}"] = raw[metric]
        comparison[f"delta_{metric}"] = engineered[metric] - raw[metric]
    comparison["cumulative_relative_return"] = ((1 + engineered.net_cumulative_return) /
                                                (1 + raw.net_cumulative_return) - 1)
    monthly = pd.concat(monthly, ignore_index=True) if monthly else pd.DataFrame(columns=[
        *HOLDING_KEYS, "pair", "cost_bps", "engineered_net_return", "raw_net_return", "net_return_difference",
        "engineered_half_turnover", "raw_half_turnover", "half_turnover_difference",
    ])
    for idx, row in comparison.iterrows():
        month = monthly.loc[monthly.pair.eq(row.pair) & monthly.cost_bps.eq(row.cost_bps)]
        stats = hac_mean(month.net_return_difference, month.signal_date, lags=config.hac_lags)
        comparison.loc[idx, ["mean_monthly_net_return_delta", "monthly_net_return_delta_hac_se",
                             "monthly_net_return_delta_hac_t"]] = [stats["mean"], stats["hac_se"], stats["t_stat"]]
    return {
        "raw_engineered_performance": comparison,
        "raw_engineered_benchmark_comparisons": pd.DataFrame(benchmarks),
        "raw_engineered_monthly": monthly,
        "raw_engineered_daily": pd.concat(daily, ignore_index=True) if daily else pd.DataFrame(columns=[
            "date", "nav", "pair", "model_id", "cost_bps", "cumulative_return", "drawdown",
        ]),
    }


def _positions(directory, model, path, fee, config):
    folder = _folder(directory, model, fee, config.fallback_delret)
    target = _read(folder / "targets.csv")
    holdings = _read(folder / "holdings.csv")
    # Use only positive holdings at an audited rebalance close.
    expected_dates = path.monthly.set_index("signal_date").entry_date
    if not holdings.date.eq(holdings.signal_date.map(expected_dates)).all():
        raise ValueError(f"{model} holdings occur outside their execution dates.")
    _key_index(target)
    _key_index(holdings)
    actual = holdings.loc[holdings.post_trade_weight.gt(1e-12) & holdings.weight_verified.eq(True)].rename(
        columns={"post_trade_weight": "weight"})
    planned = target.loc[target.target_weight.gt(1e-12)].rename(columns={"target_weight": "weight"})
    return {"planned": planned, "actual": actual}


def _position_sets(frame):
    by_signal = {}
    for date, rows in frame.groupby("signal_date"):
        by_signal[date] = rows.set_index("permno").weight
    return by_signal


def overlap_table(positions, paths, config):
    rows = []
    overlay = {key: _position_sets(frame) for key, frame in positions.items()}
    for engineered, raw in PAIRS:
        path = paths[(engineered, config.main_cost_bps)]
        count = _scope(paths, (engineered, raw), config.cost_bps)
        for index, signal in enumerate(path.monthly.signal_date):
            row = dict(pair=f"{engineered} vs {raw}", signal_date=signal, common_verified_month=index < count)
            for kind in ("planned", "actual"):
                left = overlay[(engineered, kind)].get(signal, pd.Series(dtype=float))
                right = overlay[(raw, kind)].get(signal, pd.Series(dtype=float))
                share_positions = left.index.intersection(right.index)
                stats = dict(engineered_count=len(left), raw_count=len(right), overlap_count=len(share_positions),
                             weighted_overlap=left.loc[share_positions].combine(right.loc[share_positions], min).sum())
                if kind == "actual" and index >= count:
                    stats = dict.fromkeys(stats, np.nan)
                row.update({f"{kind}_{key}": value for key, value in stats.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def _weighted(values, weights):
    valid = np.isfinite(values)
    covered = weights[valid].sum()
    return (float(weights[valid] @ values[valid] / covered) if covered > 0 else np.nan, covered)


def exposure_tables(positions, panel, paths, config):
    rows, sectors = [], []
    fee = config.main_cost_bps
    for engineered, raw in PAIRS:
        pair = f"{engineered} vs {raw}"
        count = _scope(paths, (engineered, raw), config.cost_bps)
        for model in (engineered, raw):
            path = paths[(model, fee)]
            signals = path.monthly.signal_date.iloc[:count]
            # An absent post-trade security row means that the verifiable portfolio is all cash.
            for kind in ("actual", "planned"):
                holding = positions[(model, kind)]
                security_rows = holding.loc[holding.signal_date.isin(signals)].merge(
                    panel[KEYS + EXPOSURES], on=KEYS, how="left", validate="one_to_one", suffixes=("_replay", ""))
                groups = dict(tuple(security_rows.groupby("signal_date")))
                for date in signals:
                    stocks = groups.get(date, security_rows.iloc[:0])
                    weights = stocks.weight
                    beta, beta_coverage = _weighted(stocks.raw_beta_252d, weights)
                    cap_log = np.log(stocks.signal_market_cap_usd.where(stocks.signal_market_cap_usd.gt(0)))
                    log_cap, cap_coverage = _weighted(cap_log, weights)
                    tags = stocks.ff12.fillna(0).astype(int)
                    sector = weights.groupby(tags).sum().reindex(range(13), fill_value=0.0)
                    total_equity = weights.sum()
                    common = dict(pair=pair, model_id=model, signal_date=date, position_kind=kind, cost_bps=fee)
                    rows.append(dict(**common, equity_weight=total_equity, non_equity_weight=1 - total_equity,
                                     unknown_industry_weight=sector.loc[0],
                                     nav_weighted_beta_known=beta * beta_coverage if beta_coverage else 0.0,
                                     holdings_weighted_raw_beta=beta, beta_covered_nav_weight=beta_coverage,
                                     holdings_weighted_log_market_cap=log_cap,
                                     holdings_geometric_market_cap_usd=np.exp(log_cap),
                                     size_covered_nav_weight=cap_coverage))
                    sectors.extend(dict(**common, ff12=industry, nav_weight=weight) for industry, weight in sector.items())
                    sectors.append(dict(**common, ff12=-1, nav_weight=1 - total_equity))
    return pd.DataFrame(rows), pd.DataFrame(sectors)


def turnover_proxy_table(monthly, factor_turnover, config):
    sources = _read(factor_turnover)
    sources = sources.loc[sources.window.eq("validation") & sources.feature.isin(FACTOR_COLUMNS)].copy()
    sources["signal_month"] = pd.to_datetime(sources.month).dt.to_period("M")
    series = sources.pivot(index="signal_month", columns="feature", values="turnover").reindex(columns=FACTOR_COLUMNS)
    paired = monthly.loc[monthly.cost_bps.eq(config.main_cost_bps)].copy()
    paired["signal_month"] = paired.signal_date.dt.to_period("M")
    paired = paired.join(series, on="signal_month")
    rows = []
    for pair, window in paired.groupby("pair", sort=False):
        for feature in FACTOR_COLUMNS:
            aligned = window.dropna(subset=[feature])
            stats = hac_mean(aligned.half_turnover_difference, aligned.signal_date, lags=config.hac_lags)
            correlations = {}
            for name, column in (("engineered", "engineered_half_turnover"), ("increment", "half_turnover_difference")):
                series_pair = aligned[[feature, column]]
                correlations[f"factor_proxy_vs_{name}_pearson"] = (
                    series_pair[feature].corr(series_pair[column]) if series_pair.nunique().min() > 1 else np.nan
                )
            rows.append(dict(pair=pair, single_factor=feature, full_validation_proxy_mean=series[feature].mean(),
                             matched_factor_proxy_mean=aligned[feature].mean(), observations=len(aligned),
                             engineered_actual_half_turnover=aligned.engineered_half_turnover.mean(),
                             raw_actual_half_turnover=aligned.raw_half_turnover.mean(),
                             mean_actual_half_turnover_delta=stats["mean"], hac_t_turnover_delta=stats["t_stat"],
                             **correlations))
    return pd.DataFrame(rows)


def _tree_cost_ranking(paths, config):
    trees = ("E2", "E3", "M2", "M5")
    count = _scope(paths, trees, config.cost_bps)
    rows = []
    for fee in config.cost_bps:
        returns = {model: _levels(_verified_prefix(paths[(model, fee)], count), None, config, True)["net_cagr"]
                   if count else np.nan for model in trees}
        rows.append(dict(cost_bps=fee, **_window_fields(paths[("E2", fee)], count),
                         **returns, engineered_lightgbm_minus_rf=returns["E2"] - returns["E3"],
                         raw_lightgbm_minus_rf=returns["M2"] - returns["M5"]))
    return pd.DataFrame(rows)


def _overlap_summary(overlap):
    rows = []
    for pair, parts in overlap.groupby("pair", sort=False):
        verified = parts.loc[parts.common_verified_month]
        rows.append(dict(pair=pair, scheduled_months=len(parts), verified_months=len(verified),
                         mean_target_stocks_overlap_all_signals=parts.planned_overlap_count.mean(),
                         mean_target_stocks_overlap_matched=verified.planned_overlap_count.mean(),
                         mean_actual_stocks_overlap_matched=verified.actual_overlap_count.mean(),
                         mean_actual_weight_overlap_matched=verified.actual_weighted_overlap.mean()))
    return pd.DataFrame(rows)


def _exposure_summary(exposures, sectors):
    rows, allocation = [], []
    if exposures.empty:
        return pd.DataFrame(rows), pd.DataFrame(allocation)
    variables = ["equity_weight", "non_equity_weight", "unknown_industry_weight",
                 "holdings_weighted_raw_beta", "beta_covered_nav_weight", "holdings_weighted_log_market_cap",
                 "holdings_geometric_market_cap_usd", "size_covered_nav_weight"]
    for engineered, raw in PAIRS:
        pair = f"{engineered} vs {raw}"
        for kind in ("actual", "planned"):
            exp = exposures.loc[exposures.pair.eq(pair) & exposures.position_kind.eq(kind)]
            group = sectors.loc[sectors.pair.eq(pair) & sectors.position_kind.eq(kind)]
            if exp.empty:
                continue
            avgs = exp.groupby("model_id")[variables].mean()
            sector_avgs = group.groupby(["model_id", "ff12"]).nav_weight.mean()
            sector_shift = sector_avgs[engineered] - sector_avgs[raw]
            for industry, value in sector_shift.items():
                allocation.append(dict(pair=pair, position_kind=kind, ff12=industry,
                                       engineered_mean_nav_weight=sector_avgs[engineered][industry],
                                       raw_mean_nav_weight=sector_avgs[raw][industry], delta_mean_nav_weight=value))
            sector_twosided = group.pivot(index=["signal_date", "ff12"], columns="model_id", values="nav_weight")
            sector_distance = sector_twosided[engineered].sub(sector_twosided[raw]).abs().groupby("signal_date").sum() / 2
            row = dict(pair=pair, position_kind=kind, verified_months=exp.signal_date.nunique(),
                       mean_monthly_sector_allocation_distance=sector_distance.mean())
            for column in variables:
                row.update({f"engineered_mean_{column}": avgs.at[engineered, column],
                            f"raw_mean_{column}": avgs.at[raw, column],
                            f"delta_mean_{column}": avgs.at[engineered, column] - avgs.at[raw, column]})
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(allocation)


def write_engineered_comparisons(engineered_replay, raw_replay, engineered_predictions, raw_predictions, panel,
                                  factor_turnover, out, *, config=None, plots=True):
    config = config or StudyConfig()
    portfolio_dirs = {model: root for side, root in enumerate((engineered_replay, raw_replay))
                      for model in (pair[side] for pair in PAIRS)}
    engineered_ids, raw_ids = zip(*PAIRS)
    raw_paths, raw_manifest = _load_replay(raw_replay, raw_predictions, raw_ids, config)
    engineered_paths, engineered_manifest = _load_replay(engineered_replay, engineered_predictions, engineered_ids, config)
    if raw_manifest["prepared_manifest_sha256"] != engineered_manifest["prepared_manifest_sha256"]:
        raise ValueError("Raw and Engineered use different prepared manifests.")
    prepared_manifest = panel.parent / "manifest.json"
    panel_sha256 = file_sha256(panel)
    if file_sha256(prepared_manifest) != raw_manifest["prepared_manifest_sha256"] or (
        read_json(prepared_manifest)["artifact_sha256"].get(panel.name) != panel_sha256
    ):
        raise ValueError("Exposure panel differs from the prepared model input verified by the replays.")
    evidence_digests = [{name: item["sha256"] for name, item in manifest["supplemental_evidence"].items()}
                        for manifest in (raw_manifest, engineered_manifest)]
    if evidence_digests[0] != evidence_digests[1]:
        raise ValueError("Raw and Engineered use different reviewed settlement evidence.")
    fields = [*KEYS, *EXPOSURES, "eligible", "split"]
    panel_validation = pd.concat([part.loc[part.split.eq("validation")] for part in
                                  pd.read_csv(panel, usecols=fields, parse_dates=["signal_date"], chunksize=25_000)],
                                 ignore_index=True)
    _key_index(panel_validation)
    rows = _check_prediction_pool(panel_validation, raw_predictions, raw_ids)
    _check_prediction_pool(panel_validation, engineered_predictions, engineered_ids)
    for fee in config.cost_bps:
        if not raw_paths[("EW", fee)].daily.equals(engineered_paths[("EW", fee)].daily):
            raise ValueError("Engineered and Raw EW must be the same audited replay on the common pool.")
    paths = {**raw_paths, **engineered_paths}
    reference = paths[("M1", 0)]
    paths[("SP500_TR", 0)] = _market_path(reference)
    _check_alignment(reference, paths, config, exact_schedule=True)
    fee = config.main_cost_bps
    positions = {(model, kind): frame for model, root in portfolio_dirs.items() for kind, frame in
                 _positions(root, model, paths[(model, fee)], fee, config).items()}
    tables = _paired_economics(paths, config)
    exposures, sectors = exposure_tables(positions, panel_validation, paths, config)
    overlap = overlap_table(positions, paths, config)
    exposure_summary, allocation_summary = _exposure_summary(exposures, sectors)
    tables.update({
        "performance_extended": performance_tables(paths, config),
        "benchmark_comparisons": comparison_table(paths, config),
        "annual_performance": _annual_table(paths, fee),
        "cost_sensitivity_verified": _cost_table(paths, config),
        "raw_engineered_overlap_monthly": overlap,
        "raw_engineered_overlap_summary": _overlap_summary(overlap),
        "raw_engineered_exposure_monthly": exposures,
        "raw_engineered_exposure_summary": exposure_summary,
        "raw_engineered_sector_weights_monthly": sectors,
        "raw_engineered_sector_weights_summary": allocation_summary,
        "factor_turnover_transmission": turnover_proxy_table(tables["raw_engineered_monthly"], factor_turnover, config),
        "tree_cost_ranking_common_window": _tree_cost_ranking(paths, config),
    })
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    if plots:
        from .engineered_backtest_plots import write_engineered_figures

        write_engineered_figures(out, tables, fee)
    provenance = {
        "split": "validation", "pairs": PAIRS, "eligible_predictions_per_model": rows,
        "cost_bps": config.cost_bps, "main_cost_bps": fee,
        "inputs_sha256": {str(path): file_sha256(path) for path in (
            engineered_replay / "manifest.json", raw_replay / "manifest.json", engineered_predictions,
            raw_predictions, panel, prepared_manifest, factor_turnover,
        )},
        "tables_sha256": {name: file_sha256(out / f"{name}.csv") for name in tables},
        "analysis_code_sha256": file_sha256(Path(__file__)),
    }
    if plots:
        provenance["plot_code_sha256"] = file_sha256(Path(__file__).with_name("engineered_backtest_plots.py"))
        provenance["figures_sha256"] = {str(path.relative_to(out)): file_sha256(path) for path in sorted(
            (out / "figures").glob("0[1-6]_raw_engineered_*"))}
    (out / "comparison_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engineered-replay", "raw-replay", "engineered-predictions", "raw-predictions", "panel",
                 "factor-turnover", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    parser.add_argument("--tables-only", action="store_true")
    args = vars(parser.parse_args())
    args["config"] = load_config(args["config"])
    args["plots"] = not args.pop("tables_only")
    write_engineered_comparisons(**args)


if __name__ == "__main__":
    main()
