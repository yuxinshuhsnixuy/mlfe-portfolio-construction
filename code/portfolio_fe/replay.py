"""Replay stored signals through the simulator and produce aligned result tables."""

from dataclasses import dataclass
from hashlib import sha256
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import build_targets, run_backtest
from .config import EXPERIMENTS, RAW_IDS
from .data import KEY, file_sha256, identify_tables, load_market
from .metrics import (
    paired_comparisons, performance_deltas, performance_metrics, prediction_metrics,
    slice_performance_window, summarize_prediction_months,
)
from .pipeline import (
    PREDICTION_KEY, _concat, _load_panels, output_directory, read_frame, read_json,
    runtime_info, write_json,
)
from .returns import MarketEngine
from .settlement import add_successor_history, read_settlements


LOG = logging.getLogger(__name__)
EW_IDS = {"full": "EW", "valuation": "EW_VALUE"}


@dataclass(frozen=True)
class Strategy:
    model_id: str
    pool: str
    training_scheme: str = "fixed"
    weighting_scheme: str = "equal"

    @property
    def is_ew(self):
        return self.model_id in EW_IDS.values()


@dataclass
class ReplayPath:
    daily: pd.DataFrame
    monthly: pd.DataFrame
    estimate_count: int = 0
    first_year_holdings_sha256: str = ""


def _eligible_scores(predictions, panels, schedule, model_pools):
    for (model_id, scheme), scores in predictions.groupby(["model_id", "training_scheme"], sort=True):
        pool = model_pools[model_id]
        panel = panels[pool]
        expected = panel.loc[panel.eligible & panel.signal_date.isin(schedule.signal_date), KEY]
        if not pd.MultiIndex.from_frame(scores[KEY]).sort_values().equals(
            pd.MultiIndex.from_frame(expected).sort_values()
        ):
            raise ValueError(f"{model_id}/{scheme}: stored prediction keys differ from the eligible signal pool.")
        if not np.isfinite(scores.prediction.to_numpy(dtype=float)).all():
            raise ValueError(f"{model_id}/{scheme}: nonfinite prediction.")
        yield Strategy(model_id, pool, scheme), scores


def _estimate_mask(ledger):
    return ledger.kind.eq("estimated_delisting")


def _simulate(strategy, targets, schedule, engine, fee, fallback, out, panel):
    LOG.info("Replaying %s %s %s at %g bps, delisting fallback %g",
             strategy.model_id, strategy.training_scheme, strategy.weighting_scheme, fee, fallback)
    result = run_backtest(targets, schedule, engine, cost_bps=fee, fallback_delret=fallback)
    folder = (out / "runs" / strategy.model_id / strategy.training_scheme / strategy.weighting_scheme
              / f"{fee:g}bps" / f"delret_{fallback:g}")
    folder.mkdir(parents=True)
    holdings = result.holdings.merge(
        panel[KEY + ["signal_market_cap_usd"]], on=KEY, how="left", validate="many_to_one",
    )
    for name, frame in (
        ("daily", result.daily), ("monthly", result.monthly), ("trades_and_events", result.ledger),
        ("holdings", holdings), ("targets", targets),
    ):
        frame.to_csv(folder / f"{name}.csv", index=False)
    first_year = schedule.signal_date.dt.year.min()
    first_year_holdings = holdings.loc[holdings.signal_date.dt.year.eq(first_year)]
    holding_digest = sha256(first_year_holdings.to_csv(index=False).encode("utf-8")).hexdigest()
    return ReplayPath(result.daily, result.monthly, int(_estimate_mask(result.ledger).sum()), holding_digest)


def _passive_path(template, return_column, monthly_column):
    daily, monthly = template.daily.copy(), template.monthly.copy()
    daily["net_return"] = daily[return_column]
    monthly["net_return"] = monthly[monthly_column]
    daily["nav"] = (1 + daily.net_return).cumprod()
    daily["nav_valid"] = True
    monthly["nav_valid"] = True
    close_mark = daily.set_index("date").nav
    # Passive assets have no transaction cost. Each entry uses the same close mark as the prior exit.
    monthly["entry_nav"] = monthly.entry_date.map(close_mark)
    monthly["exit_nav"] = monthly.exit_date.map(close_mark)
    monthly[["turnover_half", "turnover_two_sided", "traded_notional", "cost"]] = 0.0
    return ReplayPath(daily, monthly)


def _extra_comparisons(paths, forecast_monthly, config, fee, base_fallback):
    default = {(strategy.model_id, strategy.training_scheme, strategy.weighting_scheme): path
               for (strategy, cost, fallback), path in paths.items()
               if cost == fee and fallback == base_fallback}
    gross = {(strategy.model_id, strategy.training_scheme, strategy.weighting_scheme): path
             for (strategy, cost, fallback), path in paths.items()
             if cost == 0 and fallback == base_fallback}
    rows = []
    pairs = [
        ("pca", ("M3", "fixed", "equal"), ("M1", "fixed", "equal")),
        ("pca", ("M4", "fixed", "equal"), ("M2", "fixed", "equal")),
        ("pca", ("M6", "fixed", "equal"), ("M5", "fixed", "equal")),
        ("valuation", ("V4", "fixed", "equal"), ("V1", "fixed", "equal")),
        ("valuation", ("V5", "fixed", "equal"), ("V2", "fixed", "equal")),
        ("valuation", ("V6", "fixed", "equal"), ("V3", "fixed", "equal")),
    ]
    for model in RAW_IDS:
        pairs.append(("annual", (model, "annual", "equal"), (model, "fixed", "equal")))
        pairs.append(("rank_weight", (model, "fixed", "rank"), (model, "fixed", "equal")))
    for comparison, candidate, baseline in pairs:
        if candidate not in default or baseline not in default:
            continue
        windows = [("full", None)]
        if comparison == "annual":
            first_year = pd.Period(config.test_start, "M").year + 1
            if default[candidate].monthly.signal_date.dt.year.ge(first_year).any():
                windows.append(("after_first_refit", f"{first_year}-01-01"))
        for window, first_signal in windows:
            performance, ics = [], []
            for key in (candidate, baseline):
                path, base = default[key], gross[key]
                daily, monthly = slice_performance_window(path.daily, path.monthly, first_signal=first_signal)
                gross_daily, _ = slice_performance_window(base.daily, base.monthly, first_signal=first_signal)
                performance.append(performance_metrics(
                    daily, monthly, gross_daily=gross_daily, annual_days=config.annual_days,
                ))
                ic = forecast_monthly.loc[
                    forecast_monthly.model_id.eq(key[0]) & forecast_monthly.training_scheme.eq(key[1])
                    & forecast_monthly.signal_date.isin(monthly.signal_date)
                ]
                ics.append(summarize_prediction_months(ic, hac_lags=config.hac_lags)["rank_ic_mean"])
            rows.append({
                "comparison": comparison, "window": window, "cost_bps": fee,
                "candidate": "/".join(candidate), "baseline": "/".join(baseline),
                **performance_deltas(*performance, candidate_ic=ics[0], baseline_ic=ics[1]),
            })
    return pd.DataFrame(rows)


def _check_first_annual_year(paths, schedule, base_fallback):
    first_year = int(schedule.signal_date.dt.year.min())
    rows = []
    for (strategy, fee, fallback), annual in paths.items():
        if strategy.training_scheme != "annual" or fallback != base_fallback:
            continue
        fixed = paths[Strategy(strategy.model_id, strategy.pool), fee, fallback]
        for attribute in ("daily", "monthly"):
            a, b = getattr(annual, attribute), getattr(fixed, attribute)
            a = a.loc[a.signal_date.dt.year.eq(first_year)].reset_index(drop=True)
            b = b.loc[b.signal_date.dt.year.eq(first_year)].reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b)
        if annual.first_year_holdings_sha256 != fixed.first_year_holdings_sha256:
            raise AssertionError(f"{strategy.model_id}: first-year realized holdings differ.")
        rows.append({
            "model_id": strategy.model_id, "year": first_year, "cost_bps": fee,
            "holdings_match": True, "daily_nav_match": True,
            "holdings_sha256": fixed.first_year_holdings_sha256,
        })
    return pd.DataFrame(rows)


def _paired_scenarios(paths, panels, schedule, config):
    fee = config.main_cost_bps
    base = config.fallback_delret
    strategy_keys = [
        strategy for strategy, cost, fallback in paths
        if cost == fee and fallback == base and not strategy.is_ew
        and strategy.training_scheme == "fixed" and strategy.weighting_scheme == "equal"
    ]
    ew_keys = {pool: Strategy(EW_IDS[pool], pool) for pool in panels}

    def chosen(strategy, fallback):
        return paths.get((strategy, fee, fallback), paths[strategy, fee, base])

    affected = {strategy.model_id: bool(chosen(strategy, base).estimate_count)
                for strategy in (*strategy_keys, *ew_keys.values())}
    tables = []
    for fallback in (base, *config.fallback_sensitivity):
        strategies = {strategy.model_id: chosen(strategy, fallback).monthly for strategy in strategy_keys}
        benchmarks = {pool: chosen(ew, fallback).monthly for pool, ew in ew_keys.items()}
        rows = paired_comparisons(strategies, benchmarks, lags=config.hac_lags, date_grid=schedule.signal_date)
        if rows.empty:
            continue
        if fallback != base:
            rows = rows.loc[
                rows.candidate.map(affected) | rows.baseline.map(affected)
                | rows.ew_pool.map(EW_IDS).map(affected)
            ]
        tables.append(rows.assign(cost_bps=fee, fallback_delret=fallback))
    return _concat(tables)


def replay(prepared, saved_predictions, destination, *, data_dir=None, ranked=False, costs=None,
           settlements=None, successor_history=None, require_verified_settlements=False,
           validation_only=False, validation_references=None):
    frozen = read_json(saved_predictions / "manifest.json")
    prepared_origin = read_json(prepared / "manifest.json").get("origin")
    if frozen.get("stage") == "predict" and prepared_origin != "synthetic":
        raise ValueError("Held-out replay requires the reviewed pre_oos_audit replay entry point.")
    if frozen["stage"] not in {"tune", "predict"} or frozen["prepared_manifest_sha256"] != file_sha256(prepared / "manifest.json"):
        raise ValueError("Predictions must come from a run on this prepared panel.")
    if validation_only and frozen["stage"] != "tune":
        raise ValueError("Validation-only replay requires saved tuning predictions.")
    path = saved_predictions / "predictions.csv"
    if file_sha256(path) != frozen["predictions_sha256"]:
        raise ValueError("The stored prediction file has changed.")
    predictions = read_frame(path)
    if predictions.empty or predictions.duplicated(PREDICTION_KEY).any():
        raise ValueError("Prediction keys must be unique, with at least one prediction.")
    model_ids = tuple(predictions.model_id.unique())
    references = dict.fromkeys(model_ids)
    if validation_references is not None:
        reference_key = "validation_reference_ids" if "validation_reference_ids" in frozen else "paired_raw_ids"
        allowed_references = set(RAW_IDS)
        if frozen.get("experiment") == "engineered_valuation":
            allowed_references = {name for name, spec in EXPERIMENTS.items() if spec.pool == "valuation"}
        if (not validation_only or ranked or frozen.get("validation_only") is not True
                or validation_references != frozen.get(reference_key)
                or set(validation_references) != set(model_ids)
                or not set(validation_references.values()) <= allowed_references):
            raise ValueError("Exploratory predictions require their frozen Raw references and validation-only equal weights.")
        references = validation_references
    if prepared_origin != "synthetic" and ("split" not in predictions or not predictions.split.eq("validation").all()):
        raise ValueError("The development entry point only accepts real validation predictions.")
    models = {name: reference or name for name, reference in references.items()}
    model_pools = {name: EXPERIMENTS[reference].pool for name, reference in models.items()}
    manifest, config, panels = _load_panels(prepared, models.values())
    data_dir = Path(data_dir if data_dir is not None else manifest["input_dir"])
    current_inputs = identify_tables(data_dir)
    if {name: file_sha256(file) for name, file in current_inputs.items()} != manifest["input_sha256"]:
        raise ValueError("Handoff inputs differ from the files recorded by prepare.")
    market = load_market(data_dir)
    supplements = {}
    instructions = None
    if settlements is not None:
        settlement_path = Path(settlements)
        instructions = read_settlements(settlement_path, market.events)
        supplements["settlements"] = {"path": str(settlement_path), "sha256": file_sha256(settlement_path)}
    if successor_history is not None:
        successor_path = Path(successor_history)
        market = add_successor_history(market, successor_path)
        supplements["successor_history"] = {"path": str(successor_path), "sha256": file_sha256(successor_path)}
    engine = MarketEngine(market, settlement_instructions=instructions,
                          require_verified_settlements=require_verified_settlements)
    schedule = read_frame(prepared / "schedule.csv")
    split = "validation" if frozen["stage"] == "tune" else "test"
    start = pd.Period(getattr(config, f"{split}_start"), "M")
    end = pd.Period(getattr(config, f"{split}_end"), "M")
    schedule = schedule.loc[schedule.signal_date.dt.to_period("M").between(start, end)]
    if not predictions.split.eq(split).all():
        raise ValueError("Stored prediction split does not match its manifest stage.")
    if predictions.fit_date.isna().any() or not predictions.fit_date.le(predictions.signal_date).all():
        raise ValueError("Every prediction requires a fit date on or before the signal.")
    fees = tuple(sorted(set((0, *(config.cost_bps if costs is None else costs)))))
    if any(not 0 <= fee < 10000 for fee in fees):
        raise ValueError("Costs must be nonnegative single-side basis points below 10000.")
    base_fallback = config.fallback_delret
    targets = {}
    for strategy, scores in _eligible_scores(predictions, panels, schedule, model_pools):
        targets[strategy] = build_targets(scores, config.top_n)
        if ranked and strategy.model_id in RAW_IDS and strategy.training_scheme == "fixed":
            targets[Strategy(strategy.model_id, strategy.pool, "fixed", "rank")] = build_targets(
                scores, config.top_n, weighting="rank",
            )
    for pool, panel in panels.items():
        eligible = panel.loc[panel.eligible & panel.signal_date.isin(schedule.signal_date), KEY]
        targets[Strategy(EW_IDS[pool], pool)] = build_targets(eligible, top_n=None)

    with output_directory(destination) as out:
        paths = {}
        for strategy, positions in targets.items():
            for fee in fees:
                result = _simulate(strategy, positions, schedule, engine, fee, base_fallback, out, panels[strategy.pool])
                paths[strategy, fee, base_fallback] = result
                if result.estimate_count:
                    for fallback in config.fallback_sensitivity:
                        paths[strategy, fee, fallback] = _simulate(
                            strategy, positions, schedule, engine, fee, fallback, out, panels[strategy.pool],
                        )
        sample = next(iter(paths.values()))
        annual_checks = _check_first_annual_year(paths, schedule, base_fallback)
        if not annual_checks.empty:
            annual_checks.to_csv(out / "annual_first_year_checks.csv", index=False)
        forecast_monthly, forecast_summary = [], []
        for pool, panel in panels.items():
            ids = [model for model in model_ids if model_pools[model] == pool]
            if split == "validation":
                cutoff = pd.Timestamp(config.final_fit_date)
                mature = panel.rank_known_date.le(cutoff) & panel.label_known_date.le(cutoff)
                panel = panel.copy()
                panel["forward_return"] = panel.forward_return.where(mature)
            if supplements or require_verified_settlements:
                # This recalculates the decile's holding value in the selected
                # replay window only. Frozen forward labels and ranks stay intact.
                if split != "validation":
                    panel = panel.copy()
                holding = panel.eligible & panel.signal_date.isin(schedule.signal_date)
                selected = panel.loc[holding, ["permno", "entry_date", "exit_date"]]
                panel.loc[holding, "holding_return"] = [
                    engine.label(row.permno, row.entry_date, row.exit_date)[1]
                    for row in selected.itertuples(index=False)
                ]
            year_monthly, overall = prediction_metrics(
                predictions.loc[predictions.model_id.isin(ids)], panel, rf_monthly=sample.monthly,
                date_grid=schedule.signal_date, hac_lags=config.hac_lags,
            )
            forecast_monthly.append(year_monthly)
            forecast_summary.append(overall.assign(pool=pool))
        predictions_by_month = _concat(forecast_monthly)
        predictions_by_month.to_csv(out / "prediction_monthly.csv", index=False)
        _concat(forecast_summary).to_csv(out / "prediction_summary.csv", index=False)

        performance = []
        for (strategy, fee, scenario), path in paths.items():
            if scenario != base_fallback:
                continue
            ew = Strategy(EW_IDS[strategy.pool], strategy.pool)
            ew_base = paths[ew, fee, base_fallback]
            base_gross = paths[strategy, 0, base_fallback]
            affected = path.estimate_count or ew_base.estimate_count or base_gross.estimate_count
            scenarios = (base_fallback, *config.fallback_sensitivity) if affected else (base_fallback,)
            for fallback in scenarios:
                net = paths.get((strategy, fee, fallback), path)
                gross = paths.get((strategy, 0, fallback), base_gross)
                benchmark = paths.get((ew, fee, fallback), ew_base)
                performance.append({
                    **strategy.__dict__, "cost_bps": fee, "fallback_delret": fallback,
                    "estimated_delistings": net.estimate_count, "ew_estimated_delistings": benchmark.estimate_count,
                    **performance_metrics(
                        net.daily, net.monthly, {"ew": benchmark.daily}, gross_daily=gross.daily,
                        annual_days=config.annual_days,
                    ),
                })
        for name, daily_col, monthly_col in (
            ("SP500_TR", "sp500_total_ret", "sp500_return"), ("RF", "rf_ret", "rf_return"),
        ):
            passive = _passive_path(sample, daily_col, monthly_col)
            passive.daily[["date", "net_return", "nav"]].to_csv(out / f"{name}_daily.csv", index=False)
            passive.monthly[["signal_date", "entry_date", "exit_date", "net_return"]].to_csv(
                out / f"{name}_monthly.csv", index=False,
            )
            performance.append({
                "model_id": name, "training_scheme": "passive", "cost_bps": 0,
                **performance_metrics(passive.daily, passive.monthly, gross_daily=passive.daily,
                                      annual_days=config.annual_days),
            })
        performance = pd.DataFrame(performance)
        performance["net_sharpe_rank"] = np.nan
        ranked_rows = (performance.fallback_delret.eq(base_fallback) & performance.training_scheme.eq("fixed")
                       & performance.weighting_scheme.eq("equal") & ~performance.model_id.isin(EW_IDS.values()))
        performance.loc[ranked_rows, "net_sharpe_rank"] = (
            performance.loc[ranked_rows].groupby(["pool", "cost_bps"]).sharpe.rank(ascending=False, method="min")
        )
        performance.to_csv(out / "performance.csv", index=False)
        if config.main_cost_bps in fees:
            _paired_scenarios(paths, panels, schedule, config).to_csv(out / "paired.csv", index=False)
            _extra_comparisons(paths, predictions_by_month, config, config.main_cost_bps, base_fallback).to_csv(
                out / "comparisons.csv", index=False,
            )
        write_json(out / "manifest.json", {
            "stage": "replay", "origin": manifest["origin"], "split": split, "fee_bps": fees,
            "rank_weight": ranked, "model_ids": model_ids,
            "require_verified_settlements": require_verified_settlements,
            "supplemental_evidence": supplements,
            "predictions_sha256": frozen["predictions_sha256"],
            "prepared_manifest_sha256": frozen["prepared_manifest_sha256"],
            "prediction_manifest_sha256": file_sha256(saved_predictions / "manifest.json"),
            **({reference_key: validation_references} if validation_references is not None else {}),
            "runtime": runtime_info(),
        })
