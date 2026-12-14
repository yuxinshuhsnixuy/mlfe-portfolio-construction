"""Authorize and replay sealed fixed forecasts without model training."""

import argparse
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from portfolio_fe.backtest import build_targets, run_backtest
from portfolio_fe.config import EXPERIMENTS, StudyConfig
from portfolio_fe.data import KEY, file_sha256, identify_tables, load_market
from portfolio_fe.metrics import hac_mean, performance_metrics, slice_performance_window
from portfolio_fe.pipeline import PREDICTION_KEY, output_directory, read_frame, read_json, verify_artifacts, write_json
from portfolio_fe.returns import MarketEngine, build_schedule
from portfolio_fe.settlement import add_successor_history, read_settlements
from pre_oos_audit.authorization import MODEL_SCOPES, fixed_models


REVIEW = Path("results/pre_oos_audit_v04")
OVERLAY = Path("results/team_integration/settlement_reconciliation")
FEES = (0, 5, 10, 25)
HOLD = ["signal_date", "entry_date", "exit_date"]
POLICY_VERSION = "phase14_strict_prefix_v1"
PAIRS = (("M3", "M1"), ("M4", "M2"), ("M6", "M5"), ("V4", "V1"), ("V5", "V2"), ("V6", "V3"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(reference, root=Path(".")):
    path = root / reference["path"]
    require(path.is_file() and file_sha256(path) == reference["sha256"], f"Changed or missing input: {path}")
    return path


def archived_input_dir(value, root):
    archived = PureWindowsPath(value)
    require(not archived.drive and not archived.root and bool(archived.parts) and ".." not in archived.parts,
            "The archived market directory must be project-relative")
    return root.joinpath(*archived.parts)


def test_schedule(prepared, benchmark, config):
    archived = read_frame(prepared / "schedule.csv")
    dates = archived.signal_date.dt.to_period("M").between(config.test_start, config.test_end)
    grid = archived.loc[dates, HOLD].reset_index(drop=True)
    expected = build_schedule(benchmark, config.test_start, config.test_end, require_exchange_sessions=True)
    pd.testing.assert_frame_equal(grid, expected)
    require(len(grid) == 70, "Expected the 70 frozen monthly windows")
    return grid


def coverage(benchmark, schedule):
    start, end = schedule.entry_date.iloc[0], schedule.exit_date.iloc[-1]
    window = benchmark.loc[benchmark.date.between(start, end), ["date", "rf_ret", "sp500_total_ret"]]
    require(window.date.is_unique and window.date.is_monotonic_increasing, "Duplicate or unsorted benchmark dates")
    require(window.date.iloc[0] == start and window.date.iloc[-1] == end, "Benchmark endpoints do not match")
    pnl = window[["rf_ret", "sp500_total_ret"]]
    finite = np.isfinite(pnl)
    require(finite.all().all() and pnl.ge(-1).all().all(), "RF or S&P total-return values lack full coverage")
    return {
        "signal_months": len(schedule), "first_signal": str(schedule.signal_date.iloc[0].date()),
        "last_signal": str(schedule.signal_date.iloc[-1].date()), "first_entry": str(start.date()),
        "last_exit": str(end.date()), "market_close_marks": len(window), "holding_return_days": len(window) - 1,
        "rf_missing": int((~finite.rf_ret).sum()), "sp500_tr_missing": int((~finite.sp500_total_ret).sum()),
        "benchmarks_from_close_after_entry": True,
    }


def inherited_terms(path, cutoff):
    terms = pd.read_csv(path, parse_dates=["deldlydt", "cash_available_date", "stock_available_date"])
    # The Stage 13 release was adjudicated for the development window. It also
    # contains unadjudicated vendor payout dates for later bookings.
    return terms.loc[terms.deldlydt.le(cutoff)].copy(), terms.loc[terms.deldlydt.gt(cutoff)].copy()


def stage13_source(policy, root=Path(".")):
    manifest_path = checked_file(policy["stage13_manifest"], root)
    manifest = read_json(manifest_path)
    require(manifest["split"] == "validation" and manifest["strict_market_verification_run"],
            "Expected the Phase 13 validation strict evidence release")
    terms_path = manifest_path.parent / "reviewed_terms_overlay.csv"
    history_path = manifest_path.parent / "successor_market_overlay.csv"
    verify_artifacts(manifest_path.parent, {
        path.name: manifest["output_sha256"][path.name] for path in (terms_path, history_path)
    })
    return manifest_path, terms_path, history_path


def verified_engine(market, policy):
    require(policy["policy_version"] == POLICY_VERSION, "Unexpected replay policy version")
    _, terms_path, history_path = stage13_source(policy)
    cutoff = pd.Timestamp(policy["development_terms_cutoff"])
    require(cutoff == pd.Timestamp("2020-01-02"), "Unexpected last development execution date")
    old, _ = inherited_terms(terms_path, cutoff)
    evidence = pd.read_csv(history_path, parse_dates=["date"])
    require(evidence.date.le(cutoff).all() and evidence.permno.eq(16752).sum() >= 10,
            "Historical overlay contains out-of-scope dates or omits the AABA supplement")
    market = add_successor_history(market, history_path)

    # Future receipts may add separately verified observations, never rewrite
    # market rows. Each file and its documentary evidence is SHA-256 pinned.
    new_history = policy.get("reviewed_formal_successor_history")
    if new_history is not None:
        require(bool(new_history.get("evidence")), "Formal market supplement must cite pinned evidence")
        for document in new_history["evidence"]:
            checked_file(document)
        market = add_successor_history(market, checked_file(new_history))
    new_terms = policy.get("reviewed_formal_terms")
    if new_terms is not None:
        require(bool(new_terms.get("evidence")), "Formal settlement supplement must cite pinned evidence")
        for document in new_terms["evidence"]:
            checked_file(document)
        extra = pd.read_csv(checked_file(new_terms),
                            parse_dates=["deldlydt", "cash_available_date", "stock_available_date"])
        require(extra.deldlydt.gt(cutoff).all(), "Formal terms may not change development terms")
        require(not extra.cash_available_date.lt(extra.deldlydt).any(),
                "Formal cash custody must establish availability on or after ledger booking")
        require(not extra.stock_available_date.lt(extra.deldlydt).any(),
                "Formal stock custody must establish availability on or after ledger booking")
        old = pd.concat([old, extra], ignore_index=True)
    with TemporaryDirectory() as staging:
        source = Path(staging) / "reviewed.csv"
        old.to_csv(source, index=False)
        instructions = read_settlements(source, market.events)
    blocked = set(map(int, policy["blocked_permnos"]))
    # Historical AABA can be used, but a newer documented outcome should first
    # be adjudicated in a new explicitly reviewed policy before it can be used.
    for permno, date in instructions:
        require(not (permno in blocked and date > cutoff),
                f"Formal terms cannot override an unresolved PERMNO in this policy: {permno}")
    approved = approved_estimate_keys(policy.get("approved_estimates", []), market.events,
                                      instructions, blocked)
    return StrictEngine(market, instructions, approved, blocked)


def approved_estimate_keys(rows, events, settled, blocked):
    """A cited review decision is required in addition to the archive flags."""
    index = events.set_index(["permno", "deldlydt"], verify_integrity=True)
    allowed = set()
    for row in rows:
        key = int(row["permno"]), pd.Timestamp(row["deldlydt"])
        require(key not in allowed and key not in settled and key[0] not in blocked and key in index.index,
                f"Ineligible, duplicate, or unrecognized estimation event: {key}")
        event = index.loc[key]
        require(pd.notna(event.delistingdt) and key[1] >= event.delistingdt
                and pd.isna(event.delret) and pd.isna(event.daily_event_ret)
                and event.reconciliation_status in ("estimate_eligible", "amount_unrecoverable")
                and row.get("booking_date_verified") is True and row.get("consideration_unrecoverable") is True
                and bool(row.get("evidence")), f"Estimation conditions are not met: {key}")
        for document in row["evidence"]:
            checked_file(document)
        allowed.add(key)
    return allowed


class StrictEngine(MarketEngine):
    """Separate verified accounting from evidence-approved estimate scenarios."""

    def __init__(self, market, instructions, estimate_keys=(), blocked=()):
        super().__init__(market, settlement_instructions=instructions, require_verified_settlements=True)
        self.estimate_keys = frozenset(estimate_keys)
        self.blocked = frozenset(blocked)
        for permno, date in self.estimate_keys:
            day = self._days.get(date)
            matches = [event for event in self._events.get(permno, ()) if event.booked == day]
            require(day is not None and len(matches) == 1 and matches[0].estimate_eligible,
                    f"Archive and engine did not independently verify est. booking: {permno} / {date}")

    def realized(self, permno, date, estimate=None):
        key = int(permno), date
        result = super().realized(permno, date, estimate=estimate if key in self.estimate_keys else None)
        if result.reason == "delisting_pending":
            # The core book carries provisional marks while awaiting a report.
            # Untimestamped claims do not provide a certified unchanged NAV.
            return replace(result, return_=None, reason="pending_delisting_missing_market_mark")
        if int(permno) in self.blocked and result.terminal and not result.estimated:
            return replace(result, return_=None, cash=False, successor=None,
                           cash_fraction=0.0, cash_available_date=None,
                           reason="unresolved_custody_or_executable_mark")
        return result


class StrictPath:
    """The core simulator passes a finite fallback argument on every day."""

    def __init__(self, engine):
        self.engine = engine
        self.calendar = engine.calendar
        self.benchmark = engine.benchmark

    def can_trade(self, permno, date):
        return self.engine.can_trade(permno, date)

    def realized(self, permno, date, estimate=None):
        return self.engine.realized(permno, date, estimate=None)


def validated_targets(predictions, full, valuation, schedule, fit_date, *, weighting_scheme="equal", model_scope="full"):
    from portfolio_fe.rank_weight import formal_model_targets

    models = fixed_models(model_scope)
    require(set(predictions.model_id) == set(models), "Forecast model IDs differ from the frozen model scope")
    require(not predictions.duplicated(PREDICTION_KEY).any() and predictions.split.eq("test").all()
            and predictions.training_scheme.eq("fixed").all()
            and predictions.fit_date.eq(pd.Timestamp(fit_date)).all()
            and np.isfinite(predictions.prediction).all(), "Invalid fixed forecast rows, dates, or values")
    require((valuation is not None) == (model_scope == "full"), "The valuation pool differs from the approved model scope")
    pools = {"full": full}
    if valuation is not None:
        pools["valuation"] = valuation
    for name, pool in pools.items():
        require(not pool.duplicated(KEY).any() and not pool[KEY].isna().any().any()
                and (pool.groupby("signal_date").permno.size() >= 50).all()
                and set(pool.signal_date) == set(schedule.signal_date), f"Invalid or incomplete {name} pool")
    if valuation is not None:
        require(pd.MultiIndex.from_frame(valuation[KEY]).isin(pd.MultiIndex.from_frame(full[KEY])).all(),
                "Ordinary valuation contains dates or securities outside the full Raw eligibility")
    targets = {}
    for model_id in models:
        spec = EXPERIMENTS[model_id]
        scores = predictions.loc[predictions.model_id.eq(model_id)]
        left = pd.MultiIndex.from_frame(scores[KEY]).sort_values()
        right = pd.MultiIndex.from_frame(pools[spec.pool][KEY]).sort_values()
        require(left.equals(right), f"Prediction keys mismatch the frozen {spec.pool} pool: {model_id}")
        if weighting_scheme == "equal" or model_id in ("M1", "M2", "M5"):
            targets[model_id] = formal_model_targets(scores, model_id=model_id, weighting_scheme=weighting_scheme)
    if weighting_scheme == "equal":
        targets["EW"] = build_targets(full, None)
        if valuation is not None:
            targets["EW_VALUE"] = build_targets(valuation, None)
    return targets


def audited_path(result, fee, scenario):
    daily, monthly, ledger = result.daily, result.monthly, result.ledger

    def reconciles(left, right, name):
        require(np.allclose(left, right, rtol=1e-11, atol=1e-12, equal_nan=True), f"Accounting differs: {name}")

    def daily_total(frame, column):
        return frame.groupby("date")[column].sum().reindex(daily.date, fill_value=0).to_numpy()

    assets = daily[["cash", "stock_value", "unresolved_cash", "cash_receivable"]].sum(axis=1)
    if "locked_claim_value" in daily:
        assets += daily.locked_claim_value
    reconciles(daily.provisional_nav, assets, "cash + stock + claims")
    reconciles(daily.nav, assets.where(daily.nav_valid), "certified NAV")
    reconciles(daily.cost, daily.traded_notional * fee / 10_000, "daily transaction cost")
    reconciles(daily.turnover_two_sided, 2 * daily.turnover_half, "half turnover")
    trades = ledger.loc[ledger.kind.isin(["buy", "sell"])]
    traded = trades.groupby("date")[["amount", "cost"]].sum().reindex(daily.date, fill_value=0)
    reconciles(traded.amount, daily.traded_notional, "filled traded notional")
    reconciles(traded.cost, daily.cost, "ledger transaction fees")
    terminal = ledger.loc[ledger.kind.isin(["delisting", "estimated_delisting"])]
    require(not terminal.duplicated(["date", "permno"]).any(), "A delisting booked more than once")
    leg_columns = ["cash_flow", "successor_value", "receivable_created"]
    if "other_claim_created" in terminal:
        leg_columns.append("other_claim_created")
    reconciles(terminal.value_after, terminal[leg_columns].sum(axis=1),
               "terminal asset legs")
    claims = ledger.loc[ledger.kind.eq("settlement_cash")]
    require(claims.empty or claims.date.ge(claims.cash_available_date).all(), "Cash credited before custody")
    require(not daily.nav_valid.astype(int).diff().gt(0).any(), "Verified NAV resumes after an unverified mark")
    valid_days = daily.loc[daily.nav_valid]
    reconciles(valid_days.pre_trade_nav - valid_days.cost, valid_days.nav, "fee-adjusted NAV")
    opening = daily.cash.shift(fill_value=1.0) * (1 + daily.rf_ret)
    new_cash = daily_total(terminal, "cash_flow") + daily_total(claims, "cash_flow")
    filled_cash = (daily_total(trades.loc[trades.kind.eq("sell")], "amount")
                   - daily_total(trades.loc[trades.kind.eq("buy")], "amount"))
    reconciles(valid_days.cash, (opening + new_cash + filled_cash - daily.cost).loc[daily.nav_valid],
               "RF accrual, dated custody, and executed trades")
    if "close_settlement_cash_credit" in daily:
        reconciles(valid_days.close_settlement_cash_credit, new_cash[daily.nav_valid.to_numpy()],
                   "dated close settlement credits")
        require((valid_days.cash + 1e-12 >= valid_days.close_settlement_cash_credit).all(),
                "A close settlement credit funded trades at the same close")
    receivables = daily.cash_receivable.shift(fill_value=0.0) + daily_total(terminal, "receivable_created")
    receivables -= daily_total(claims.loc[~claims.reason.eq("actual_rights_payment")], "cash_flow")
    reconciles(valid_days.cash_receivable, receivables.loc[daily.nav_valid], "dated claims")
    prior = daily.nav.shift(fill_value=1.0)
    reconciles(valid_days.net_return, (daily.nav / prior.where(prior.gt(0)) - 1).loc[daily.nav_valid],
               "daily close-to-close return")
    prefix = monthly.loc[monthly.nav_valid]
    reconciles(prefix.net_return, prefix.exit_nav / prefix.entry_nav - 1, "monthly holding return")
    estimates = terminal.loc[terminal.kind.eq("estimated_delisting")]
    require(scenario != "strict" or estimates.empty, "Estimated event entered the strict book")
    first_bad = daily.loc[~daily.nav_valid, "date"]
    return {
        "verified_day_marks": int(daily.nav_valid.sum()), "verified_months": len(prefix),
        "first_unverified_date": first_bad.iloc[0].isoformat()[:10] if len(first_bad) else None,
        "estimated_events": len(estimates),
    }


def run_path(folder, targets, schedule, engine, fee, scenario, fallback, *, binding):
    """Atomic path checkpoint. An intact checkpoint is reusable after interruption."""
    from portfolio_fe.replay_checkpoints import load_path_checkpoint, publish_path_checkpoint, validate_bound_replay_arguments
    from portfolio_fe.settlement_v2 import EVENT_LEDGER_COLUMNS

    validate_bound_replay_arguments(binding, targets, schedule, fee, scenario, fallback)
    if folder.exists():
        return load_path_checkpoint(folder, binding)
    result = run_backtest(targets, schedule, engine, cost_bps=fee, fallback_delret=fallback)
    audit = {"scenario": scenario, "fee_bps": fee, **audited_path(result, fee, scenario)}
    settlement = pd.DataFrame(columns=EVENT_LEDGER_COLUMNS) if result.settlement is None else result.settlement
    return publish_path_checkpoint(folder, binding, audit, {
        "daily.csv": result.daily, "monthly.csv": result.monthly, "trades_and_events.csv": result.ledger,
        "holdings.csv": result.holdings, "targets.csv": targets, "settlement.csv": settlement,
    })


def built_passive(benchmark, schedule):
    first, last = schedule.entry_date.iloc[0], schedule.exit_date.iloc[-1]
    daily = benchmark.loc[benchmark.date.between(first, last), ["date", "rf_ret", "sp500_total_ret"]].copy()
    daily.iloc[0, 1:] = 0.0
    dates = daily.set_index("date")
    monthly = schedule.copy()
    for source, target in (("rf_ret", "rf_return"), ("sp500_total_ret", "sp500_return")):
        monthly[target] = [(1 + dates.loc[start:end, source].iloc[1:]).prod() - 1
                           for start, end in zip(monthly.entry_date, monthly.exit_date)]
    return daily, monthly


def read_path(folder):
    d = pd.read_csv(folder / "daily.csv", parse_dates=["date"])
    m = pd.read_csv(folder / "monthly.csv", parse_dates=HOLD)
    return d, m


def matched_stats(monthly, benchmark, column, lags, expected_count):
    joined = monthly[HOLD + ["net_return"]].merge(benchmark[HOLD + [column]], how="inner", on=HOLD,
                                                 validate="one_to_one", suffixes=("_candidate", "_benchmark"))
    require(len(joined) == expected_count, "Comparison windows do not exactly match")
    c, b = "net_return", column
    if c == b:
        c, b = "net_return_candidate", "net_return_benchmark"
    valid = joined.loc[joined[c].notna() & joined[b].notna()]
    result = hac_mean(valid[c] - valid[b], valid.signal_date, lags=lags)
    cagr = np.nan
    first, last = pd.NaT, pd.NaT
    if len(valid):
        first, last = valid.entry_date.iloc[0], valid.exit_date.iloc[-1]
        if not valid[HOLD].equals(joined.iloc[:len(valid)][HOLD]):
            raise ValueError("Relative compound performance requires a continuous verified prefix")
        denominator = (1 + valid[b]).prod()
        if denominator > 0:
            cagr = ((1 + valid[c]).prod() / denominator) ** (365.25 / (last - first).days) - 1
    return {"expected_months": expected_count, "common_first_entry": first, "common_last_exit": last,
            "relative_compound_annualized": cagr, **result}


def prefix_daily(daily, months):
    return slice_performance_window(daily, months)[0]


def passive_result(daily, monthly, daily_column, monthly_column):
    d = daily.assign(net_return=daily[daily_column], nav_valid=True)
    d["nav"] = (1 + d.net_return).cumprod()
    d["pre_trade_nav"] = d.nav
    d[["turnover_half", "traded_notional", "cost"]] = 0.0
    m = monthly.assign(net_return=monthly[monthly_column], nav_valid=True, turnover_half=0.0, cost=0.0)
    m["entry_nav"] = m.entry_date.map(d.set_index("date").nav)
    m["exit_nav"] = m.exit_date.map(d.set_index("date").nav)
    return d, m


def relative_stats(daily, monthly, benchmark_daily, benchmark_monthly, config):
    summary = matched_stats(monthly, benchmark_monthly, "net_return", config.hac_lags, len(monthly))
    count = summary["observations"]
    summary["ir_common_daily"] = np.nan
    if count:
        window = monthly.iloc[:count]
        stats = performance_metrics(prefix_daily(daily, window), window,
                                    {"matched": prefix_daily(benchmark_daily, window)},
                                    annual_days=config.annual_days)
        summary["ir_common_daily"] = stats["ir_matched"]
    return summary


def produce_summary(out, records, passive_daily, passive_monthly, config):
    metrics, comparisons = [], []
    index_d, index_m = passive_result(passive_daily, passive_monthly, "sp500_total_ret", "sp500_return")
    zero_cost = {(model, scenario): folder for model, fee, scenario, folder, _ in records if fee == 0}
    for model, fee, scenario, folder, checkpoint in records:
        d, m = read_path(folder)
        prefix = m.loc[m.nav_valid]
        count = len(prefix)
        stats = {}
        if count:
            gross = None
            if (model, scenario) in zero_cost:
                base_d, base_m = read_path(zero_cost[(model, scenario)])
                if int(base_m.nav_valid.sum()) >= count:
                    gross = prefix_daily(base_d, prefix)
            stats = performance_metrics(prefix_daily(d, prefix), prefix, gross_daily=gross,
                                        annual_days=config.annual_days)
        metrics.append({
            "model_id": model, "cost_bps": fee, "scenario": scenario, "scheduled_months": len(m),
            **stats, **checkpoint,
        })
        if scenario == "strict":
            public = relative_stats(d, m, index_d, index_m, config)
            comparisons.append({"strategy": model, "benchmark": "SP500_TR", "cost_bps": fee, **public})
    for fee in FEES:
        paths = {model: folder for model, f, scenario, folder, _ in records if f == fee and scenario == "strict"}
        for model, spec in EXPERIMENTS.items():
            benchmark = "EW_VALUE" if spec.pool == "valuation" else "EW"
            d, m = read_path(paths[model])
            bd, b = read_path(paths[benchmark])
            comparisons.append({"strategy": model, "benchmark": benchmark, "cost_bps": fee,
                                **relative_stats(d, m, bd, b, config)})
        if fee == 5:
            for model, baseline in PAIRS:
                _, m = read_path(paths[model])
                _, b = read_path(paths[baseline])
                comparisons.append({"strategy": model, "benchmark": baseline, "cost_bps": fee,
                                    **matched_stats(m, b, "net_return", config.hac_lags, len(m))})
    for name, d, m in (("SP500_TR", index_d, index_m),
                       ("RF", *passive_result(passive_daily, passive_monthly, "rf_ret", "rf_return"))):
        metrics.append({"model_id": name, "cost_bps": 0, "scenario": "observed_passive",
                        "scheduled_months": len(m), "verified_months": len(m),
                        **performance_metrics(d, m, gross_daily=d, annual_days=config.annual_days)})
    pd.DataFrame(metrics).drop(columns=["artifact_sha256"], errors="ignore").to_csv(out / "verified_prefix_performance.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "matched_comparisons.csv", index=False)
    passive_daily.to_csv(out / "SP500_TR_RF_daily.csv", index=False)
    passive_monthly.to_csv(out / "SP500_TR_RF_monthly.csv", index=False)


def sealed_groups(full_prepared, valuation_prepared, forecast_path, forecast, *, model_scope="full"):
    require(forecast.get("model_scope") == model_scope and (valuation_prepared is not None) == (model_scope == "full"),
            "Prediction and prepared inputs do not match the approved model scope")
    full = read_json(full_prepared / "manifest.json")
    full_sha = file_sha256(full_prepared / "manifest.json")
    workflows = forecast["workflows"]
    expected = {
        "rui_raw": (full_sha, {"M1", "M2", "M5"}),
        "xinshu_pca": (full_sha, {"M3", "M4", "M6"}),
    }
    if valuation_prepared is not None:
        valuation = read_json(valuation_prepared / "manifest.json")
        expected["ordinary_valuation"] = (file_sha256(valuation_prepared / "manifest.json"), {f"V{i}" for i in range(1, 7)})
        require(full["input_sha256"] == valuation["input_sha256"] and full["config"] == valuation["config"]
                and valuation["source"] == "compustat_sec_bm_ep_proxy",
                "The ordinary V group needs the approved proxy, common market and identical execution config")
        verify_artifacts(valuation_prepared, {"schedule.csv": valuation["artifact_sha256"]["schedule.csv"]})
        require(file_sha256(forecast_path / "valuation_pool.csv") == forecast["valuation_pool_sha256"],
                "The Ordinary projection must contain the sealed eligibility artifact")
    require(set(workflows) == set(expected), "The prediction manifest requires exactly the reviewed cohort workflows")
    for name, (digest, models) in expected.items():
        group = workflows[name]
        require(group["prepared_manifest_sha256"] == digest and set(group["model_ids"]) == models
                and group["input_sha256"] == full["input_sha256"] and bool(group["selection_manifest_sha256"]),
                f"Unsealed prepared, selection, or market inputs: {name}")
    verify_artifacts(full_prepared, {name: full["artifact_sha256"][name] for name in ("schedule.csv", "panel_full.csv")})
    require(forecast["stage"] == "predict_fixed" and forecast["origin"] == "handoff"
            and file_sha256(forecast_path / "predictions.csv") == forecast["predictions_sha256"],
            "The projection artifact hash does not match")
    return full


def _checked_bundle(directory, manifest, market):
    """Install only independently reviewed successor observations from a pinned bundle."""
    record = manifest.get("reviewed_formal_successor_history")
    if record is None:
        return market
    require(bool(record.get("evidence")), "Successor history needs independent evidence references")
    for evidence in record["evidence"]:
        checked_file(evidence, directory)
    return add_successor_history(market, checked_file(record, directory))


def _ledger_plan(out, request, targets, pools, schedule, engines, fallback, *, verify_only=False):
    from portfolio_fe.replay_checkpoints import bind_path, load_path_checkpoint

    expected, records = {}, []
    base = "strict" if request["settlement_mode"] == "strict_v1" else "base"
    base_paths = [f"runs/{model}/{fee:g}bps/{base}" for model in targets for fee in FEES]
    require(request["planned_base_paths"] == base_paths, "Replay plan is missing expected base paths")

    def checkpoint(model, frame, fee, scenario):
        folder = out / "runs" / model / f"{fee:g}bps" / scenario
        pool = EXPERIMENTS[model].pool if model in EXPERIMENTS else ("full" if model == "EW" else "valuation")
        binding = bind_path(
            model_id=model, training_scheme="fixed", weighting_scheme=request["weighting_scheme"], pool=pool,
            pool_keys=pools[pool], schedule=schedule, targets=frame,
            predictions_sha256=request["predictions_sha256"], market_sha256=request["market_sha256"],
            settlement_sha256=request["settlement_sha256"], policy_sha256=request["settlement_policy_sha256"],
            fee_bps=fee, scenario=scenario, fallback=fallback, request=request,
        )
        expected[folder] = binding
        receipt = (load_path_checkpoint(folder, binding) if verify_only else
                   run_path(folder, frame, schedule, engines[scenario], fee, scenario, fallback, binding=binding))
        records.append((model, fee, scenario, folder, receipt["audit"]))
        return folder

    for model, frame in targets.items():
        for fee in FEES:
            folder = checkpoint(model, frame, fee, base)
            if base == "base" and len(engines) > 1:
                settlement = pd.read_csv(folder / "settlement.csv")
                booked = settlement.loc[settlement.action.eq("book") & settlement.weight_verified.eq(True)
                                        & settlement.weight_before.gt(0), "assumption"]
                for scenario in sorted(engines.keys() - {base}):
                    key = ("unextinguished_bank_equity_write_down" if scenario == "banks_minus_30"
                           else "approved_generic_delisting_value_proxy")
                    if booked.eq(key).any():
                        checkpoint(model, frame, fee, scenario)
    return expected, records


def run_authorized(args):
    authorization = read_json(args.authorization)
    require(authorization.get("status") == "active" and bool(authorization.get("approved_actions")),
            "Formal authorization is inactive or has no authorized actions")
    from pre_oos_audit.authorization import require_authorization, require_reviewed_inputs
    from pre_oos_audit.fixed_batch import FixedBatch, ROOT, _load_checkpoint, _run_path
    from pre_oos_audit.replay_reporting import summary_files, write_formal_summary
    from pre_oos_audit.score_fixed import read_verified_monthly_ic
    from pre_oos_audit.settlement_integration import integrated_evidence_paths, load_bound_events
    from portfolio_fe.replay_checkpoints import seal_completion, seal_summary, verified_receipts, verify_completion
    from portfolio_fe.settlement_v2 import formal_engine

    batch_dir = _run_path(args.prediction_run.resolve().parent, ROOT)
    weighting, mode = args.weighting, args.settlement_mode
    scope = args.model_scope
    base = "strict" if mode == "strict_v1" else "base"
    require(args.out.resolve() == batch_dir / f"replay_{mode}_{weighting}"
            and args.prediction_run.resolve() == batch_dir / "predictions"
            and args.score_run.resolve() == batch_dir / "forecast_evaluation",
            "Replay requires the separate reviewed prediction, score and output directories in its own batch")
    require((weighting == "rank") == (args.equal_replay_run is not None),
            "Rank replay requires a separate completed, same-policy equal-weight reference")
    if args.equal_replay_run is not None:
        require(args.equal_replay_run.resolve() == batch_dir / f"replay_{mode}_equal",
                "Equal-weight reference must be a different output in the same reviewed batch")
    models = fixed_models(scope) if weighting == "equal" else ("M1", "M2", "M5")
    approval = require_authorization(
        args.authorization, args.review_dir, "replay" if weighting == "equal" else "replay_rank_weight",
        run=batch_dir, models=models, training_scheme="fixed", weighting_schemes=(weighting,),
        output_paths=(args.out,), settlement_policy=args.settlement_policy,
        extra_inputs=(args.evidence_overlay,) if args.evidence_overlay else (), model_scope=scope,
    )
    policy = read_json(args.settlement_policy)
    integration_paths = integrated_evidence_paths(policy, ROOT, formal=True)
    evidence_overlay = policy.get("reviewed_event_overlay")
    if evidence_overlay is None:
        require(args.evidence_overlay is None, "Unreviewed event overlay was supplied")
    else:
        require(args.evidence_overlay is not None
                and checked_file(evidence_overlay, ROOT).resolve() == args.evidence_overlay.resolve(),
                "Replay requires the exact reviewed settlement evidence overlay")
    legacy_policy_path = checked_file(policy["legacy_evidence_policy"], ROOT)
    require_reviewed_inputs(approval, [legacy_policy_path], root=ROOT)
    legacy_policy = read_json(legacy_policy_path)
    supplement_paths = [args.evidence_overlay] if args.evidence_overlay else []
    supplement_paths += [legacy_policy_path, *stage13_source(legacy_policy, ROOT)]
    supplement_paths.extend(integration_paths.values())
    for field in ("reviewed_formal_successor_history",):
        item = policy.get(field)
        if item:
            supplement_paths.extend(checked_file(ref, ROOT) for ref in [item, *item.get("evidence", [])])
    require_reviewed_inputs(approval, supplement_paths, root=ROOT)
    integrated = load_bound_events(integration_paths) if integration_paths else None
    if args.out.exists() and not args.resume:
        raise FileExistsError(f"The destination exists: {args.out}. Use --resume for the same reviewed replay.")
    batch = FixedBatch(batch_dir, approval)
    expected_value = batch.valuation.prepared.resolve() if scope == "full" else None
    supplied_value = args.valuation_prepared.resolve() if args.valuation_prepared is not None else None
    require(args.full_prepared.resolve() == batch.raw.prepared.resolve() and supplied_value == expected_value,
            "Replay prepared inputs must be the exact reviewed workflow origins")
    forecast = _load_checkpoint(args.prediction_run, batch.prediction_metadata(batch._fit_artifacts()),
                                batch.forecast_artifacts, exact_artifacts=True)
    rank_ic = read_verified_monthly_ic(batch, args.score_run, forecast)
    full = sealed_groups(args.full_prepared, args.valuation_prepared, args.prediction_run, forecast, model_scope=scope)
    config = StudyConfig.from_dict(full["config"])
    require(config.cost_bps == FEES and config.main_cost_bps == 5 and config.top_n == 50
            and config.fallback_delret == -0.30 and config.hac_lags == 3,
            "Costs, scope and inference must match the preregistration")
    data = archived_input_dir(full["input_dir"], ROOT)
    require({name: file_sha256(path) for name, path in identify_tables(data).items()} == full["input_sha256"],
            "Market source hashes changed")
    market = _checked_bundle(ROOT, policy, load_market(data))
    schedule = test_schedule(args.full_prepared, market.benchmark, config)
    calendar_check = coverage(market.benchmark, schedule)
    covariates = pd.read_csv(args.full_prepared / "panel_full.csv", parse_dates=["signal_date"],
                             usecols=[*KEY, "eligible", "ff12", "signal_market_cap_usd", "raw_beta_252d"])
    covariates = covariates.loc[covariates.signal_date.isin(schedule.signal_date)]
    pools = {"full": covariates.loc[covariates.eligible, KEY]}
    if scope == "full":
        valuation_pool = read_frame(args.prediction_run / "valuation_pool.csv")
        require(valuation_pool[HOLD].merge(schedule, how="left", on=HOLD, indicator=True)["_merge"].eq("both").all(),
                "Saved valuation projection windows do not match the official test schedule")
        pools["valuation"] = valuation_pool.loc[valuation_pool.eligible, KEY]
    forecasts = read_frame(args.prediction_run / "predictions.csv")
    targets = validated_targets(forecasts, pools["full"], pools.get("valuation"), schedule, config.final_fit_date,
                                weighting_scheme=weighting, model_scope=scope)
    _, _, history_path = stage13_source(legacy_policy, ROOT)
    market = add_successor_history(market, history_path)
    engine_options = {"mode": mode, "overlay": args.evidence_overlay}
    if integrated is not None:
        engine_options["integrated_evidence"] = integrated
    engines = {base: formal_engine(market, policy, **engine_options)}
    if mode == "research_v2":
        for scenario in ("banks_minus_30", "generic_minus_10", "generic_minus_100"):
            engines[scenario] = formal_engine(market, policy, scenario=scenario, **engine_options)

    def identity(out, frame_map, scheme, reference=None):
        return {
            "batch_id": batch_dir.name, "batch_path": batch_dir.relative_to(ROOT).as_posix(),
            "output_path": out.resolve().relative_to(ROOT).as_posix(), "training_scheme": "fixed",
            "model_scope": scope,
            "weighting_scheme": scheme, "settlement_mode": mode, "fee_bps": list(FEES),
            "settlement_policy_sha256": file_sha256(args.settlement_policy),
            "review_receipt_sha256": approval["review_receipt_sha256"],
            "forecast_manifest_sha256": file_sha256(args.prediction_run / "manifest.json"),
            "predictions_sha256": forecast["predictions_sha256"],
            "score_manifest_sha256": file_sha256(args.score_run / "manifest.json"),
            "market_sha256": full["input_sha256"],
            "settlement_sha256": {path.resolve().relative_to(ROOT).as_posix(): file_sha256(path) for path in supplement_paths},
            "planned_base_paths": [f"runs/{model}/{fee:g}bps/{base}" for model in frame_map for fee in FEES],
            "equal_reference_sha256": reference,
        }

    equal_records, reference_sha = [], None
    if weighting == "rank":
        equal_dir = args.equal_replay_run
        equal_targets = validated_targets(forecasts, pools["full"], pools.get("valuation"), schedule, config.final_fit_date,
                                          model_scope=scope)
        for model in targets:
            pd.testing.assert_frame_equal(targets[model][KEY], equal_targets[model][KEY])
        equal_request = identity(equal_dir, equal_targets, "equal")
        require(read_json(equal_dir / "job.json") == equal_request, "Equal-weight baseline has a different replay identity")
        equal_expected, equal_records = _ledger_plan(equal_dir, equal_request, equal_targets, pools, schedule, engines,
                                                     config.fallback_delret, verify_only=True)
        verify_completion(equal_dir, equal_request, equal_expected, summary_files("equal"))
        reference_sha = file_sha256(equal_dir / "complete" / "manifest.json")

    request = identity(args.out, targets, weighting, reference_sha)
    if not args.out.exists():
        with output_directory(args.out) as staging:
            write_json(staging / "job.json", request)
    require(read_json(args.out / "job.json") == request, "Resume requires the same sealed replay request")
    done = (args.out / "complete").exists()
    expected, records = _ledger_plan(args.out, request, targets, pools, schedule, engines, config.fallback_delret,
                                     verify_only=done)
    files = summary_files(weighting)
    if done:
        verify_completion(args.out, request, expected, files)
        return
    summary = args.out / "summary"
    if not summary.exists():
        with output_directory(summary) as staging:
            d, m = built_passive(market.benchmark, schedule)
            write_formal_summary(staging, records, d, m, config, mode=mode, weighting=weighting,
                                 forecasts=forecasts, rank_ic=rank_ic, engine=engines[base],
                                 equal_records=equal_records, covariates=covariates, model_scope=scope)
            seal_summary(staging, request, verified_receipts(args.out, expected), files, {"coverage": calendar_check})
    seal_completion(args.out, request, expected, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-prepared", type=Path, required=True)
    parser.add_argument("--valuation-prepared", type=Path, help="Required for full scope. Omit for core_only.")
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="full")
    parser.add_argument("--prediction-run", type=Path, required=True)
    parser.add_argument("--score-run", type=Path, required=True)
    parser.add_argument("--settlement-policy", type=Path, required=True)
    parser.add_argument("--settlement-mode", choices=("research_v2", "strict_v1"), required=True)
    parser.add_argument("--weighting", choices=("equal", "rank"), required=True)
    parser.add_argument("--equal-replay-run", type=Path)
    parser.add_argument("--evidence-overlay", type=Path)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, default=REVIEW)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    run_authorized(parser.parse_args())


if __name__ == "__main__":
    main()
