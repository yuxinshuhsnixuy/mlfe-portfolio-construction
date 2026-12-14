"""Exercise both weight schemes with immutable archived validation forecasts only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.backtest import build_targets, run_backtest
from portfolio_fe.config import RAW_IDS
from portfolio_fe.data import file_sha256
from portfolio_fe.factor_engineering_study import load_r1_window
from portfolio_fe.metrics import HOLDING_KEYS
from portfolio_fe.pipeline import read_frame, read_json, verify_artifacts, write_json
from portfolio_fe.rank_weight import KEYS, formal_model_targets, rank_weight_concentration, rank_weight_evaluation
from stage13_valuation_pca.evidence import approved_market_context


PREPARED = Path("results/real_data_prepared_v04_r1")
TUNED = Path("results/raw_models_validation_v04/tune")
ARCHIVED_RUNS = Path("results/raw_validation_backtest_v04_r1/runs")
VALIDATION_OUTPUT = Path("results/production_remediation_v04/rank_weight_validation")
MONTHS = pd.period_range("2016-01", "2019-11", freq="M")
FEES = (0, 5, 10, 25)


def validation_archive(root):
    prepared, tuned = root / PREPARED, root / TUNED
    panel_manifest = read_json(prepared / "manifest.json")
    tune_manifest = read_json(tuned / "manifest.json")
    prediction_path = tuned / "predictions.csv"
    verify_artifacts(prepared, {name: panel_manifest["artifact_sha256"][name]
                                for name in ("panel_full.csv", "schedule.csv")})
    if (file_sha256(prediction_path) != tune_manifest["predictions_sha256"]
            or file_sha256(prepared / "manifest.json") != tune_manifest["prepared_manifest_sha256"]):
        raise ValueError("Archived validation predictions no longer match their prepared inputs.")
    predictions = read_frame(prediction_path)
    if (set(predictions["model_id"]) != set(RAW_IDS) or not predictions["split"].eq("validation").all()
            or not predictions["training_scheme"].eq("fixed").all()
            or not predictions["fit_date"].eq(pd.Timestamp("2016-01-29")).all()):
        raise ValueError("Expected only the three archived fixed validation prediction series.")
    panel = load_r1_window(prepared / "panel_full.csv", str(MONTHS[0]), str(MONTHS[-1]), "validation")
    eligible = panel.loc[panel["eligible"], KEYS].reset_index(drop=True)
    if len(eligible) != 23_566:
        raise ValueError("Expected the archived validation prediction universe of 23,566 rows per model.")
    for _, scores in predictions.groupby("model_id"):
        pd.testing.assert_frame_equal(scores[KEYS].sort_values(KEYS, ignore_index=True), eligible)
    schedule = read_frame(prepared / "schedule.csv")
    schedule = schedule.loc[schedule["signal_date"].dt.to_period("M").isin(MONTHS), HOLDING_KEYS].reset_index(drop=True)
    if (not pd.PeriodIndex(schedule["signal_date"], freq="M").equals(MONTHS)
            or not schedule.equals(panel[HOLDING_KEYS].drop_duplicates().reset_index(drop=True))):
        raise ValueError("Archived validation dates and schedule differ.")
    return predictions, eligible, schedule, tune_manifest["predictions_sha256"]


def check_ledgers(path, fee):
    max_tol = 1e-11
    ledger = path.ledger
    trades = ledger.loc[ledger["kind"].isin(["buy", "sell"])]
    assert np.allclose(trades["cost"], trades["amount"] * fee / 10_000, atol=max_tol, rtol=0)
    assert ledger.loc[~ledger["kind"].isin(["buy", "sell"]), "cost"].eq(0).all()
    assert path.daily["cash"].ge(-max_tol).all()
    by_date = trades.groupby("date")[["amount", "cost"]].sum().reindex(path.daily["date"], fill_value=0.0)
    assert np.allclose(by_date["amount"], path.daily["traded_notional"], atol=max_tol, rtol=0)
    assert np.allclose(by_date["cost"], path.daily["cost"], atol=max_tol, rtol=0)
    expected_turn = path.monthly["traded_notional"] / (2 * path.monthly["entry_nav"])
    verified = path.monthly["entry_nav"].gt(0)
    assert np.allclose(path.monthly.loc[verified, "turnover_half"], expected_turn[verified], atol=max_tol, rtol=0)
    assert not trades["date"].eq(path.daily["date"].iloc[-1]).any()
    usable = path.monthly["net_return"].notna() & path.monthly["nav_valid"]
    return dict(months=int(usable.sum()), continuous_months=int(usable.cummin().sum()),
                first_unverified_date=path.daily.loc[~path.daily["nav_valid"], "date"].min(),
                unresolved_events=int(ledger["kind"].str.startswith("unresolved").sum()),
                estimated_events=int(ledger["kind"].eq("estimated_delisting").sum()),
                unfilled_buys=int(ledger["kind"].eq("unfilled_buy").sum()),
                unfilled_sells=int(ledger["kind"].eq("unfilled_sell").sum()),
                sum_trade_cost=float(trades["cost"].sum()))


def compare_old_equal(root, model, fee, targets, path):
    folder = root / ARCHIVED_RUNS / model / "fixed" / "equal" / f"{fee}bps" / "delret_-0.3"
    archived_targets = read_frame(folder / "targets.csv")
    pd.testing.assert_frame_equal(archived_targets, targets, check_exact=False, atol=5e-15, rtol=0)
    archived_monthly = read_frame(folder / "monthly.csv")
    pd.testing.assert_frame_equal(archived_monthly[HOLDING_KEYS], path.monthly[HOLDING_KEYS])
    delta = path.monthly["net_return"] - archived_monthly["net_return"]
    common = delta.notna()
    return dict(model_id=model, cost_bps=fee, matched_target_rows=len(targets),
                common_return_months=int(common.sum()),
                changed_return_months=int(delta.abs().gt(1e-12).sum()),
                max_absolute_monthly_return_difference=float(delta.abs().max()))


def run_validation(root, output, *, policy_mode, settlement_policy=None):
    predictions, eligible, schedule, prediction_hash = validation_archive(root)
    context, evidence = approved_market_context(root)
    if settlement_policy is None:
        if policy_mode != "v1_strict":
            raise ValueError("Research validation requires the approved machine-readable policy.")
        engine = context.engine
        policy_engine = "historical_strict_supply"
    else:
        from portfolio_fe.settlement_v2 import formal_engine

        mode = {"v1_strict": "strict_v1", "v2_research": "research_v2"}[policy_mode]
        engine = formal_engine(context.engine, settlement_policy, mode=mode, scenario="base",
                               validation_engine=context.engine, legacy_terms=context.terms)
        policy_engine = "formal_settlement_engine"
    targets_by_scheme = {("EW", "equal"): build_targets(eligible, top_n=None)}
    for model in RAW_IDS:
        scores = predictions.loc[predictions["model_id"].eq(model)]
        for weight in ("equal", "rank"):
            targets_by_scheme[model, weight] = formal_model_targets(scores, model_id=model, weighting_scheme=weight)
        pd.testing.assert_frame_equal(targets_by_scheme[model, "rank"][KEYS], targets_by_scheme[model, "equal"][KEYS])
    output.mkdir(parents=True, exist_ok=False)
    paths, concentration, checks, compatibility = {}, [], [], []
    for (model, scheme), targets in targets_by_scheme.items():
        for fee in FEES:
            path = run_backtest(targets, schedule, engine, cost_bps=fee,
                                fallback_delret=context.config.fallback_delret)
            keys = dict(policy=policy_mode, scenario="base", model_id=model, training_scheme="fixed",
                        weighting_scheme=scheme, cost_bps=fee)
            checks.append(dict(**keys, **check_ledgers(path, fee)))
            concentration.append(rank_weight_concentration(targets, path.holdings, path.daily).assign(**keys))
            paths[tuple(keys.values())] = path
            folder = output / model / scheme / f"{fee}bps"
            folder.mkdir(parents=True)
            for filename, frame in (("targets", targets), ("daily", path.daily), ("monthly", path.monthly),
                                    ("holdings", path.holdings), ("trades_and_events", path.ledger)):
                frame.to_csv(folder / f"{filename}.csv", index=False)
            if scheme == "equal" and model in RAW_IDS and policy_mode == "v1_strict":
                compatibility.append(compare_old_equal(root, model, fee, targets, path))
            print(f"{policy_mode}/{model}/{scheme}/{fee} bps verified", flush=True)
    if file_sha256(root / TUNED / "predictions.csv") != prediction_hash:
        raise AssertionError("Archived prediction content changed during replay.")
    summary, paired = rank_weight_evaluation(paths, annual_days=context.config.annual_days)
    summary.to_csv(output / "comparison_summary.csv", index=False)
    paired.to_csv(output / "comparison_monthly.csv", index=False)
    pd.concat(concentration, ignore_index=True).to_csv(output / "concentration_monthly.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "ledger_invariants.csv", index=False)
    pd.DataFrame(compatibility).to_csv(output / "archived_equal_compatibility.csv", index=False)
    write_json(output / "manifest.json", dict(
        input_prediction_file=(TUNED / "predictions.csv").as_posix(), prediction_sha256=prediction_hash,
        prepared_manifest_sha256=file_sha256(root / PREPARED / "manifest.json"),
        policy_mode=policy_mode, policy_engine=policy_engine, scenario="base",
        evidence=evidence, market_input_sha256=context.input_hashes,
        approved_source_evidence=context.evidence, validation_months=len(schedule), paths=len(paths),
        output_sha256={path.relative_to(output).as_posix(): file_sha256(path)
                       for path in sorted(output.rglob("*.csv"))},
        first_signal=schedule["signal_date"].iloc[0].strftime("%Y-%m-%d"),
        last_signal=schedule["signal_date"].iloc[-1].strftime("%Y-%m-%d"),
        fits=0, formal_oos_paths=0,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-mode", choices=("v1_strict", "v2_research"), default="v1_strict")
    parser.add_argument("--settlement-policy", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or root / VALIDATION_OUTPUT / args.policy_mode
    run_validation(root, output, policy_mode=args.policy_mode,
                   settlement_policy=read_json(args.settlement_policy) if args.settlement_policy else None)


if __name__ == "__main__":
    main()
