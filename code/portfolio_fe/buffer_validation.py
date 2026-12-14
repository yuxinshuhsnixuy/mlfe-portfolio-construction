"""Replay the three archived engineered forecasts with holding-rank buffers."""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import run_backtest, TARGET_COLUMNS
from .config import StudyConfig
from .data import identify_tables, load_market, file_sha256
from .metrics import hac_mean
from .pipeline import output_directory, read_frame, read_json, runtime_info, write_json
from .returns import MarketEngine
from .settlement import add_successor_history, read_settlements
from .validation_backtest_report import (
    _folder, _load_path, _market_path, _check_alignment, _verified_months,
    comparison_table, performance_tables,
)

PREP = Path("results/real_data_prepared_v04_r1")
ARCHIVE = Path("results/engineered_validation_backtest_v04")
TUNE = Path("results/engineered_validation_v04/tune")
DEFAULT = Path("results/buffer_validation_check_v04")
MODELS = ("E2", "E1", "E3")
LIMITS = (50, 80, 60)
KEY = ["signal_date", "permno"]
LOG = logging.getLogger(__name__)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs():
    archive = read_json(ARCHIVE / "manifest.json")
    meta = read_json(PREP / "manifest.json")
    cfg = StudyConfig.from_dict(meta["config"])
    tune = read_json(TUNE / "manifest.json")
    require(archive["split"] == "validation" and archive["require_verified_settlements"]
            and tune["stage"] == "tune" and tune["validation_only"], "Wrong archive")
    require(cfg.top_n == 50 and set(cfg.cost_bps) == {0,5,10,25}, "Design mismatch")
    for path, digest in [
        (PREP / "manifest.json", archive["prepared_manifest_sha256"]),
        (TUNE / "manifest.json", archive["prediction_manifest_sha256"]),
        (TUNE / "predictions.csv", archive["predictions_sha256"]),
        *((PREP / f, meta["artifact_sha256"][f]) for f in ("schedule.csv","panel_full.csv")),
    ]:
        require(file_sha256(path) == digest, f"Changed archive {path}")
    scores = read_frame(TUNE / "predictions.csv")
    schedule = read_frame(PREP / "schedule.csv")
    schedule = schedule[schedule.signal_date.dt.to_period("M").between(
        pd.Period(cfg.validation_start), pd.Period(cfg.validation_end))].reset_index(drop=True)
    require(len(schedule) == 47 and set(scores.model_id) == set(MODELS)
            and scores.split.eq("validation").all() and scores.training_scheme.eq("fixed").all()
            and scores.fit_date.le(scores.signal_date).all(), "Validation predictions required")
    panel = pd.read_csv(PREP / "panel_full.csv", usecols=KEY + ["eligible", "signal_market_cap_usd"],
                        parse_dates=["signal_date"], float_precision="round_trip")
    panel = panel.loc[panel.signal_date.isin(schedule.signal_date)]
    keys = panel.loc[panel.eligible, KEY]
    expected = pd.MultiIndex.from_frame(keys).sort_values()
    require(len(expected) == 23566 and expected.is_unique, "Unexpected validation sample")
    for name, group in scores.groupby("model_id"):
        require(pd.MultiIndex.from_frame(group[KEY]).sort_values().equals(expected), name)
    root = Path(meta["input_dir"])
    require({k:file_sha256(v) for k,v in identify_tables(root).items()} == meta["input_sha256"],
            "Market inputs changed")
    evidence = archive["supplemental_evidence"]
    for item in evidence.values():
        require(file_sha256(Path(item["path"])) == item["sha256"], "Settlement evidence changed")
    market = load_market(root)
    terms = read_settlements(Path(evidence["settlements"]["path"]), market.events)
    market = add_successor_history(market, Path(evidence["successor_history"]["path"]))
    engine = MarketEngine(market, settlement_instructions=terms, require_verified_settlements=True)
    signal_index = engine.calendar.get_indexer(schedule.signal_date)
    require((signal_index >= 0).all() and (signal_index + 1 < len(engine.calendar)).all()
            and engine.calendar.take(signal_index + 1).equals(pd.DatetimeIndex(schedule.entry_date)),
            "Execution must be on the first trading close after the signal")
    return cfg, scores, schedule, engine, panel[KEY + ["signal_market_cap_usd"]], archive


def audit(result, fee, baseline, folder, panel):
    d = result.decisions
    targets = d.loc[d.selected, TARGET_COLUMNS].reset_index(drop=True)
    require(len(targets) == 2350 and targets.groupby("signal_date").size().eq(50).all()
            and not targets.duplicated(KEY).any(), "Invalid target count")
    holdings = result.holdings.merge(panel, on=KEY, how="left", validate="many_to_one")
    frames = dict(daily=result.daily, monthly=result.monthly, trades_and_events=result.ledger,
                  holdings=holdings, targets=targets)
    exact_matches = {}
    for name, frame in frames.items():
        file = folder / f"{name}.csv"
        frame.to_csv(file, index=False)
        if baseline:
            reference_file = baseline / file.name
            exact_matches[f"{name}_byte_identical"] = file_sha256(file) == file_sha256(reference_file)
            reference = pd.read_csv(reference_file)
            observed = pd.read_csv(file)
            if name == "targets":
                observed = observed.sort_values(KEY).reset_index(drop=True)
                reference = reference.sort_values(KEY).reset_index(drop=True)
            pd.testing.assert_frame_equal(observed, reference, check_dtype=False,
                                          rtol=1e-11, atol=1e-12)
    d.to_csv(folder / "decisions.csv.gz", index=False)
    d.loc[d.held, ["signal_date", "permno", "holding_value", "weight_verified"]].to_csv(
        folder / "signal_holdings.csv", index=False,
    )
    trades = result.ledger[result.ledger.kind.isin(["buy","sell"])].copy()
    trades["resize"] = (trades.value_before > 1e-12) & (trades.value_after > 1e-12)
    months = result.monthly.set_index("signal_date")
    total = trades.groupby("signal_date").amount.sum().reindex(months.index,fill_value=0)
    resize = trades[trades.resize].groupby("signal_date").amount.sum().reindex(months.index,fill_value=0)
    np.testing.assert_allclose(total, months.traded_notional, atol=1e-10)
    np.testing.assert_allclose(total * fee / 10000, months.cost, atol=1e-10)
    n = int(months.nav_valid.cummin().sum())
    np.testing.assert_allclose((1 + months.net_return.iloc[:n]).cumprod(), months.exit_nav.iloc[:n],
                               atol=1e-10)
    holding = result.holdings.loc[result.holdings.holding_value.gt(1e-12)
                                   & result.holdings.signal_date.isin(months.index[:n])]
    # Count consecutive post-rebalance observations, including censored end spells.
    occupied = holding.assign(present=1).pivot(index="signal_date",columns="permno",values="present")
    occupied = occupied.reindex(months.index[:n]).fillna(0)
    entries = (occupied > occupied.shift(fill_value=0)).sum().sum()
    return dict(verified_months=n, mean_observed_spell_months=len(holding)/entries if entries else np.nan,
                mean_retained_outside_top50=d.loc[d.selected & d["rank"].gt(50)
                    & d.signal_date.isin(months.index[:n])].shape[0]/n if n else np.nan,
                resize_half_turnover=(resize / months.entry_nav).iloc[:n].mean()/2,
                entry_exit_half_turnover=((total-resize) / months.entry_nav).iloc[:n].mean()/2,
                estimated_events=int(result.ledger.kind.eq("estimated_delisting").sum()),
                blocked_orders=int(result.ledger.kind.isin(["unfilled_buy","unfilled_sell"]).sum()),
                **exact_matches)


def _write_replay(out):
    cfg, scores, schedule, engine, panel, source = inputs()
    paths = {("EW", fee): _load_path(_folder(ARCHIVE, "EW", fee, cfg.fallback_delret))
             for fee in cfg.cost_bps}
    checks = []
    for k in LIMITS:
        for model in MODELS:
            forecasts = scores.loc[scores.model_id.eq(model), KEY+["prediction"]].copy()
            name = f"{model}_{k}"
            for fee in sorted(cfg.cost_bps):
                result = run_backtest(forecasts, schedule, engine, cost_bps=fee,
                                      fallback_delret=cfg.fallback_delret, buffer_limit=k, top_n=50)
                folder = out / "runs" / name / f"{fee:g}bps"
                folder.mkdir(parents=True)
                base = _folder(ARCHIVE, model, fee, cfg.fallback_delret) if k == 50 else None
                row = audit(result, fee, base, folder, panel)
                require(not row["estimated_events"], "Estimated settlement requires fallback sensitivity")
                paths[name, fee] = _load_path(folder)
                checks.append(dict(model_id=name,cost_bps=fee,matched_archive=k==50,**row))
            LOG.info("%s: four fees checked, %s complete months at %g bps", name, row["verified_months"], fee)
    paths["SP500_TR",0] = _market_path(paths["E2_50",0])
    _check_alignment(paths["E2_50",0], paths, cfg, True)
    audit_frame = pd.DataFrame(checks)
    audit_frame.to_csv(out / "audit.csv", index=False)
    parity_columns = [name for name in audit_frame if name.endswith("_byte_identical")]
    audit_frame.loc[audit_frame.matched_archive, ["model_id", "cost_bps", "verified_months", *parity_columns]].to_csv(
        out / "baseline_reproduction.csv", index=False,
    )
    performance_tables(paths,cfg).to_csv(out/"performance.csv",index=False)
    comparison_table(paths,cfg).to_csv(out/"benchmarks.csv",index=False)
    pairs, months = [], []
    for model in MODELS:
        for k in (80,60):
            for fee in cfg.cost_bps:
                a, b = paths[f"{model}_{k}",fee], paths[f"{model}_50",fee]
                n = min(_verified_months(a), _verified_months(b))
                delta = (a.monthly.net_return - b.monthly.net_return).iloc[:n]
                saved = (b.monthly.turnover_half - a.monthly.turnover_half).iloc[:n]
                dates = a.monthly.signal_date.iloc[:n]
                fields = dict(model=model,limit=k,cost_bps=fee)
                months.append(pd.DataFrame(dict(**fields, signal_date=dates, net_delta=delta,
                                                half_turnover_saved=saved)))
                for metric, values in (("net_delta",delta),("half_turnover_saved",saved)):
                    stats = hac_mean(values, dates, lags=cfg.hac_lags)
                    margin = 1.96 * stats["hac_se"]
                    pairs.append(dict(**fields,metric=metric,**stats,
                                      lower=stats["mean"]-margin, upper=stats["mean"]+margin))
    pd.concat(months).to_csv(out/"monthly_paired.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"paired.csv",index=False)
    write_json(out / "manifest.json", {
        "stage": "replay", "split": "validation", "model_ids": list(MODELS), "fee_bps": cfg.cost_bps,
        "buffer_variants": {f"50_{limit}": limit for limit in LIMITS}, "rank_weight": False,
        "require_verified_settlements": True, "supplemental_evidence": source["supplemental_evidence"],
        "predictions_sha256": source["predictions_sha256"],
        "prepared_manifest_sha256": source["prepared_manifest_sha256"],
        "prediction_manifest_sha256": source["prediction_manifest_sha256"],
        "refits": 0, "primary_limit": 80, "source_archive": file_sha256(ARCHIVE / "manifest.json"),
        "inputs": {path.as_posix(): file_sha256(path) for path in (TUNE / "predictions.csv", PREP / "manifest.json",
                   Path(__file__), Path(__file__).with_name("backtest.py"))},
        "outputs": {path.relative_to(out).as_posix(): file_sha256(path) for path in out.rglob("*.csv*")},
        "runtime": runtime_info(),
    })


def run(out):
    with output_directory(out) as working:
        _write_replay(working)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(parser.parse_args().out)
