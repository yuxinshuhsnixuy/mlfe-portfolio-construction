"""Synthetic pre-OOS regression tests. No authorized market replay is run here."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from portfolio_fe.backtest import build_targets, run_backtest
from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.data import file_sha256
from portfolio_fe.pipeline import write_json
from portfolio_fe.replay_checkpoints import bind_path, seal_completion
from portfolio_fe.settlement import SettlementInstruction
from pre_oos_audit.replay import (
    HOLD, StrictEngine, StrictPath, approved_estimate_keys, audited_path, built_passive,
    _ledger_plan, coverage, matched_stats, produce_summary, run_authorized, run_path, validated_targets,
)


DATES = pd.to_datetime(["2040-01-31", "2040-02-01", "2040-02-15", "2040-02-29",
                        "2040-03-01", "2040-03-05", "2040-03-29", "2040-04-01"])
SCHEDULE = pd.DataFrame(list(zip(DATES[[0, 3]], DATES[[1, 4]], DATES[[4, 7]])), columns=HOLD)
EVENTS = ["permno", "delistingdt", "deldlydt", "delret", "delpaymenttype", "delpermno",
          "reconciliation_status", "daily_event_ret"]


def market(*, terminal=None, missing=np.nan, flagged="verified_daily"):
    benchmark = pd.DataFrame({"date": DATES, "rf_ret": 0.001, "sp500_total_ret": 0.02})
    daily = pd.MultiIndex.from_product(([1, 2, 3], DATES), names=["permno", "date"]).to_frame(index=False)
    daily = daily.assign(ret_total=0.0, price_flag="TR", trading_status="A", close_usd=100.0, delist_flag="N")
    event_rows = []
    if terminal is not None:
        effective, book = terminal
        matched = daily.permno.eq(1) & daily.date.eq(book)
        daily.loc[matched, ["ret_total", "price_flag", "trading_status", "delist_flag"]] = [missing, "DP", "D", "Y"]
        after = daily.permno.eq(1) & daily.date.gt(effective) & daily.date.lt(book)
        daily.loc[after, ["ret_total", "price_flag", "trading_status"]] = [np.nan, "DP", "X"]
        event_rows.append((1, effective, book, missing, "CASH", 0, flagged, missing))
    return SimpleNamespace(benchmark=benchmark, daily=daily, events=pd.DataFrame(event_rows, columns=EVENTS))


def two_targets(first=1, second=2):
    return build_targets(pd.DataFrame({
        "signal_date": SCHEDULE.signal_date, "permno": [first, second], "prediction": 1.0,
    }), 1)


def path_binding(targets, fee=5, *, market_digest="2" * 64):
    return bind_path(
        model_id="M1", training_scheme="fixed", weighting_scheme="equal", pool="full", pool_keys=targets,
        schedule=SCHEDULE, targets=targets, predictions_sha256="1" * 64, market_sha256=market_digest,
        settlement_sha256="3" * 64, policy_sha256="4" * 64, fee_bps=fee, scenario="strict", fallback=-0.30,
        request={"batch_id": "synthetic", "batch_path": "synthetic"},
    )


class PreOOSReplayTests(TestCase):
    def test_replay_completion_rejects_a_zero_path_batch(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            request = {"job": "synthetic", "planned_base_paths": ["runs/M1/5bps/strict"]}
            write_json(out / "job.json", request)
            directory = out / "summary"
            directory.mkdir()
            (directory / "table.csv").write_text("test\n1\n", encoding="utf-8")
            write_json(directory / "manifest.json", {
                "artifact_sha256": {"table.csv": file_sha256(directory / "table.csv")},
            })
            (out / "unfinished.json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks one or more planned base paths"):
                seal_completion(out, request, {}, {"table.csv"})
            self.assertFalse((out / "complete").exists())

    def test_authorization_precedes_loading_sources(self):
        args = SimpleNamespace(authorization=Path("deliberately_absent_01_approval.json"), review_dir=Path("."))
        with patch("pre_oos_audit.replay.sealed_groups") as read_projection:
            with self.assertRaises(FileNotFoundError):
                run_authorized(args)
        read_projection.assert_not_called()

    def test_grid_cost_accounting_and_passive_window(self):
        data = market()
        engine = StrictPath(StrictEngine(data, {}))
        for fee in (0, 5, 10, 25):
            run = run_backtest(two_targets(), SCHEDULE, engine, cost_bps=fee)
            self.assertEqual(audited_path(run, fee, "strict")["verified_months"], 2)
            self.assertEqual(run.daily.traded_notional.iloc[-1], 0)
            self.assertAlmostEqual(run.daily.cost.sum(), fee / 10_000 * run.ledger.amount.sum())
        day, month = built_passive(data.benchmark, SCHEDULE)
        self.assertEqual(day.sp500_total_ret.iloc[0], 0)
        self.assertAlmostEqual(month.sp500_return.iloc[0], 1.02**3 - 1)
        self.assertAlmostEqual(month.rf_return.iloc[1], 1.001**3 - 1)
        self.assertEqual(coverage(data.benchmark, SCHEDULE)["sp500_tr_missing"], 0)
        dirty = run.ledger.copy()
        dirty.loc[dirty.kind.eq("sell"), "cost"] += 0.01
        with self.assertRaisesRegex(ValueError, "ledger transaction fees"):
            audited_path(SimpleNamespace(daily=run.daily, monthly=run.monthly, ledger=dirty), fee, "strict")

    def test_independent_ew_start_and_exact_common_pools(self):
        full = pd.MultiIndex.from_product([SCHEDULE.signal_date, range(1, 56)],
                                          names=["signal_date", "permno"]).to_frame(index=False)
        valuation = full.loc[full.permno.ge(5)]
        groups = []
        for model, spec in EXPERIMENTS.items():
            pool = full if spec.pool == "full" else valuation
            groups.append(pool.assign(model_id=model, split="test", training_scheme="fixed",
                                      fit_date=DATES[0], prediction=1.0))
        observed = pd.concat(groups, ignore_index=True)
        targets = validated_targets(observed, full, valuation, SCHEDULE, DATES[0])
        for model, count, first_permno, weight in (("M1", 50, 1, 0.02), ("V1", 50, 5, 0.02),
                                                  ("EW", 55, 1, 1 / 55), ("EW_VALUE", 51, 5, 1 / 51)):
            first = targets[model].loc[targets[model].signal_date.eq(DATES[0])]
            self.assertEqual(len(first), count)
            self.assertEqual(first.permno.min(), first_permno)
            self.assertTrue(np.isclose(first.target_weight, weight).all())
        with self.assertRaisesRegex(ValueError, "keys mismatch"):
            validated_targets(observed.iloc[1:], full, valuation, SCHEDULE, DATES[0])

    def test_cash_leg_waits_for_actual_payment_and_books_return_once(self):
        terminal = (DATES[2], DATES[2])
        data = market(terminal=terminal, missing=0.20)
        term = SettlementInstruction(0.25, 2, DATES[5], DATES[2], "synthetic receipt")
        strict = StrictPath(StrictEngine(data, {(1, DATES[2]): term}))
        result = run_backtest(two_targets(), SCHEDULE, strict, cost_bps=0)
        self.assertEqual(audited_path(result, 0, "strict")["estimated_events"], 0)
        d = result.daily.set_index("date")
        self.assertEqual(d.loc[DATES[2], "cash"], 0)
        self.assertAlmostEqual(d.loc[DATES[2], "cash_receivable"], 0.30)
        self.assertAlmostEqual(d.loc[DATES[2], "stock_value"], 0.90)
        self.assertAlmostEqual(d.loc[DATES[5], "cash"], 0.30)
        self.assertAlmostEqual(d.loc[DATES[6], "cash"], 0.30 * 1.001)
        self.assertEqual(result.ledger.kind.eq("delisting").sum(), 1)

    def test_strict_gap_cannot_be_stitched_or_fallback_when_delivery_unknown(self):
        data = market(terminal=(DATES[2], DATES[3]), missing=0.50)
        term = SettlementInstruction(0, 2, None, DATES[5], "delayed synthetic stock")
        strict = StrictPath(StrictEngine(data, {(1, DATES[3]): term}))
        run = run_backtest(two_targets(), SCHEDULE, strict, cost_bps=5)
        audit = audited_path(run, 5, "strict")
        self.assertEqual(audit["verified_months"], 0)
        self.assertEqual(audit["first_unverified_date"], str(DATES[3].date()))
        self.assertEqual(audit["estimated_events"], 0)
        self.assertTrue(run.daily.loc[run.daily.date.ge(DATES[3]), "nav"].isna().all())

    def test_positive_estimate_gate_and_scenarios(self):
        data = market(terminal=(DATES[2], DATES[2]), flagged="amount_unrecoverable")
        with TemporaryDirectory() as directory:
            evidence = Path(directory) / "booking.txt"
            evidence.write_text("Synthetic booking date verified. Consideration unrecoverable.", encoding="utf-8")
            proposed = {
                "permno": 1, "deldlydt": str(DATES[2].date()), "booking_date_verified": True,
                "consideration_unrecoverable": True,
                "evidence": [{"path": str(evidence), "sha256": file_sha256(evidence)}],
            }
            with self.assertRaisesRegex(ValueError, "conditions"):
                approved_estimate_keys([dict(proposed, consideration_unrecoverable=False)], data.events, {}, ())
            keys = approved_estimate_keys([proposed], data.events, {}, ())
            engine = StrictEngine(data, {}, keys)
        strict = run_backtest(two_targets(), SCHEDULE, StrictPath(engine), cost_bps=0)
        self.assertEqual(audited_path(strict, 0, "strict")["verified_months"], 0)
        for assumed in (-0.10, -0.30, -1.00):
            result = run_backtest(two_targets(), SCHEDULE, engine, cost_bps=0, fallback_delret=assumed)
            ledger = result.ledger.loc[result.ledger.kind.eq("estimated_delisting")]
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger.return_.iloc[0], assumed)

    def test_checkpoint_resume_hash_checks_and_matching_calendar(self):
        data = market()
        engine = StrictPath(StrictEngine(data, {}))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "strict"
            targets = two_targets()
            bound = path_binding(targets)
            first = run_path(path, targets, SCHEDULE, engine, 5, "strict", -0.3, binding=bound)
            with patch("pre_oos_audit.replay.run_backtest") as run:
                self.assertEqual(run_path(path, targets, SCHEDULE, engine, 5, "strict", -0.3, binding=bound), first)
                for changed in (
                    (two_targets(2, 2), SCHEDULE, 5, "strict", -0.3),
                    (targets, SCHEDULE.assign(exit_date=SCHEDULE.exit_date + pd.Timedelta(days=1)), 5, "strict", -0.3),
                    (targets, SCHEDULE, 10, "strict", -0.3),
                    (targets, SCHEDULE, 5, "generic_minus_10", -0.3),
                    (targets, SCHEDULE, 5, "strict", -1.0),
                ):
                    table, schedule, fee, scenario, fallback = changed
                    with self.assertRaisesRegex(ValueError, "arguments differ from the bound checkpoint inputs"):
                        run_path(path, table, schedule, engine, fee, scenario, fallback, binding=bound)
                run.assert_not_called()
            (path / "daily.csv").write_text("modified", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                run_path(path, targets, SCHEDULE, engine, 5, "strict", -0.3, binding=bound)
        m = SCHEDULE.assign(net_return=0)
        with self.assertRaisesRegex(ValueError, "exactly match"):
            matched_stats(m, m.assign(exit_date=m.exit_date + pd.Timedelta(days=1)), "net_return", 3, 2)

    def test_summaries_mask_unverified_windows_and_align_benchmarks(self):
        base = market()
        blocked = market(terminal=(DATES[5], DATES[5]), missing=0.50)
        benchmark = built_passive(base.benchmark, SCHEDULE)
        outputs = []
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for fee in (0, 5, 10, 25):
                clean, impaired = path / f"clean{fee}", path / f"partial{fee}"
                checkpoints = {}
                for folder, market_data in ((clean, base), (impaired, blocked)):
                    engine = StrictPath(StrictEngine(market_data, {}))
                    targets = two_targets(1, 1)
                    bound = path_binding(targets, fee, market_digest=("2" if folder == clean else "3") * 64)
                    manifest = run_path(folder, targets, SCHEDULE, engine, fee, "strict", -0.3, binding=bound)
                    checkpoints[folder] = manifest["audit"]
                for model in (*EXPERIMENTS, "EW", "EW_VALUE"):
                    folder = impaired if model == "EW" else clean
                    outputs.append((model, fee, "strict", folder, checkpoints[folder]))
            produce_summary(path, outputs, *benchmark, SimpleNamespace(annual_days=252, hac_lags=3))
            report = pd.read_csv(path / "matched_comparisons.csv")
            subset = report.loc[report.strategy.eq("M1")].set_index("benchmark")
            self.assertTrue(subset.loc["SP500_TR", "observations"].eq(2).all())
            self.assertTrue(subset.loc["EW", "observations"].eq(1).all())
            self.assertTrue(subset.relative_compound_annualized.notna().all())
            market_ir = subset.loc["SP500_TR"].set_index("cost_bps").ir_common_daily
            # Active returns are constant at zero fees. Trading fees introduce dispersion.
            self.assertTrue(pd.isna(market_ir.loc[0]))
            self.assertTrue(market_ir.loc[[5, 10, 25]].lt(0).all())

    def test_formal_plan_replay_isolates_weights_and_policies(self):
        engine = StrictPath(StrictEngine(market(), {}))
        scores = pd.MultiIndex.from_product([SCHEDULE.signal_date, [1, 2, 3]],
                                            names=["signal_date", "permno"]).to_frame(index=False)
        scores["prediction"] = -scores.permno
        pools = {"full": scores[["signal_date", "permno"]]}
        hashes = {"predictions_sha256": "1" * 64, "market_sha256": "2" * 64, "settlement_sha256": "3" * 64}
        with TemporaryDirectory() as directory:
            for mode, scenario, digest in (("strict_v1", "strict", "4"), ("research_v2", "base", "5")):
                plan = [f"runs/M1/{fee}bps/{scenario}" for fee in (0, 5, 10, 25)]
                for weighting in ("equal", "rank"):
                    with self.subTest(mode=mode, weighting=weighting):
                        request = {"batch_id": "synthetic", "batch_path": "synthetic", "settlement_mode": mode,
                                   "weighting_scheme": weighting, "settlement_policy_sha256": digest * 64,
                                   "planned_base_paths": plan, **hashes}
                        current = Path(directory) / f"{mode}-{weighting}"
                        targets = {"M1": build_targets(scores, top_n=2, weighting=weighting)}
                        engines = {scenario: engine}
                        paths, records = _ledger_plan(current, request, targets, pools, SCHEDULE, engines, -0.30)
                        self.assertEqual(len(paths), 4)
                        self.assertTrue(all(row[4]["verified_months"] == 2 for row in records))
                        with patch("pre_oos_audit.replay.run_backtest") as replay:
                            self.assertEqual(_ledger_plan(current, request, targets, pools, SCHEDULE, engines, -0.30,
                                                          verify_only=True), (paths, records))
                            replay.assert_not_called()
                        with self.assertRaisesRegex(ValueError, "input or version mismatch"):
                            _ledger_plan(current, request | {"settlement_policy_sha256": "6" * 64},
                                         targets, pools, SCHEDULE, engines, -0.30, verify_only=True)
                        other = "rank" if weighting == "equal" else "equal"
                        other_targets = {"M1": build_targets(scores, top_n=2, weighting=other)}
                        with self.assertRaisesRegex(ValueError, "input or version mismatch"):
                            _ledger_plan(current, request | {"weighting_scheme": other},
                                         other_targets, pools, SCHEDULE, engines, -0.30, verify_only=True)
