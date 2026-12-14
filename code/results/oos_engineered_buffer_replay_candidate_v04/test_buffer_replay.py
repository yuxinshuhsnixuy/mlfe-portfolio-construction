"""Synthetic exercises for authorized Engineered 8 Buffer Zone replay."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from results.oos_engineered_top50_replay_candidate_v04.comparison import MonthlyLedger, load_ledger

from . import replay as entry
from .comparison import compare_buffer_ledgers


MODELS = ("E1", "E2", "E3")
THRESHOLDS = (60, 80)
FEES = (0, 5, 10, 25)
KEY = ["signal_date", "permno"]


def _schedule(months):
    signals = pd.date_range("2020-01-31", periods=months + 1, freq="BME")
    executions = signals + pd.offsets.BDay(1)
    return pd.DataFrame({"signal_date": signals[:-1], "entry_date": executions[:-1],
                         "exit_date": executions[1:]})


def _ordered_stocks(assigned, excluded=()):
    pool = list(range(51, 101)) + list(range(1, 51))
    rest = iter(stock for stock in pool if stock not in assigned.values() and stock not in excluded)
    return [assigned[rank] if rank in assigned else next(rest)
            for rank in range(1, len(pool) - len(excluded) + 1)]


def _forecasts(schedule):
    ordered = [
        list(range(1, 101)),
        _ordered_stocks({52: 1, 60: 2, 80: 3, 81: 4}, excluded=(5,)),
        _ordered_stocks({52: 1, 60: 2, 65: 4, 80: 3, 81: 5}),
    ]
    rows = [(signal, stock, 0.0 if month == 0 else -float(rank))
            for month, (signal, stocks) in enumerate(zip(schedule.signal_date, ordered, strict=True))
            for rank, stock in enumerate(stocks, 1)]
    scores = pd.DataFrame(rows, columns=[*KEY, "prediction"])
    metadata = {"training_scheme": "fixed", "split": "test", "fit_date": pd.Timestamp("2020-01-31")}
    forecasts = pd.concat([scores.assign(model_id=model, **metadata) for model in MODELS], ignore_index=True)
    return forecasts, scores[KEY]


@dataclass(frozen=True)
class Quote:
    return_: float | None = 0.0
    terminal: bool = False
    estimated: bool = False
    reason: str = "synthetic ordinary mark"
    cash: bool = False
    successor: int | None = None
    cash_fraction: float = 0.0


class SyntheticMarket:
    def __init__(self, schedule):
        self.opening = schedule.entry_date.iloc[0]
        self.second_entry = schedule.entry_date.iloc[1]
        self.break_day = schedule.entry_date.iloc[2] + pd.offsets.BDay(1)
        self.drift = self.opening + pd.offsets.BDay(1)
        self.calendar = pd.date_range(self.opening, schedule.exit_date.iloc[-1], freq="B")
        self.benchmark = pd.DataFrame({"rf_ret": 0.0, "sp500_total_ret": 0.0}, index=self.calendar)
        self.benchmark.loc[self.drift, "rf_ret"] = 0.01

    def can_trade(self, permno, date):
        return (permno, date) not in {(1, self.opening), (4, self.second_entry)}

    def realized(self, permno, date, estimate=None):
        if (permno, date) == (2, self.drift):
            return Quote(0.25)
        if (permno, date) == (2, self.break_day):
            return Quote(None, terminal=True, reason="synthetic_missing_successor_mark")
        return Quote()


def _binding():
    return {f"{name}_sha256": sha256(f"synthetic {name}".encode()).hexdigest()
            for name in ("predictions", "market", "settlement", "policy")}


def _ledger(schedule, net, *, cash_fees, half_turn, nav=1.0):
    frame = schedule.assign(net_return=net, entry_nav=nav, exit_nav=nav * (1 + net),
                            nav_valid=True, cost=cash_fees, turnover_half=half_turn)
    return MonthlyLedger(frame)


def _paired_fixture(schedule):
    moves = 0.003 + np.sin(np.arange(len(schedule))) * 0.008
    baseline, buffers = {}, {}
    for model in MODELS:
        for fee in FEES:
            rate = fee / 10_000
            baseline[model, fee] = _ledger(schedule, -0.8 * rate,
                                           cash_fees=0.8 * rate, half_turn=0.4)
            for threshold in THRESHOLDS:
                increment = 0.001 if threshold == 80 else -0.002
                buffers[model, threshold, fee] = _ledger(
                    schedule, moves + increment - 0.4 * rate,
                    cash_fees=0.8 * rate, half_turn=0.2, nav=2.0,
                )
    return buffers, baseline, moves


def _row(frame, model, retain_n, fee):
    return frame.loc[frame.model_id.eq(model) & frame.retain_n.eq(retain_n) & frame.fee_bps.eq(fee)].iloc[0]


class BufferExecutionTests(TestCase):
    def test_rank_input_rejects_unsealed_key_changes_and_nonfinite_predictions(self):
        schedule = _schedule(3)
        forecasts, pool = _forecasts(schedule)
        ranks = entry.ranked_inputs(forecasts, pool, schedule)
        self.assertEqual(set(ranks), set(MODELS))
        self.assertEqual(set(ranks["E1"]), {*KEY, "prediction"})
        first = forecasts.index == 0
        for bad in (
            forecasts.iloc[1:],
            pd.concat([forecasts, forecasts.iloc[:1]], ignore_index=True),
            forecasts.assign(permno=forecasts.permno.mask(first, 10_000)),
            forecasts.assign(prediction=forecasts.prediction.mask(first, np.inf)),
            forecasts.assign(model_id=forecasts.model_id.mask(first, "E9")),
        ):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                entry.ranked_inputs(bad, pool, schedule)

    def test_candidate_paths_use_actual_holdings_and_protect_each_ledger(self):
        schedule = _schedule(3)
        forecasts, pool = _forecasts(schedule)
        original = forecasts.copy(deep=True)
        by_model = entry.ranked_inputs(forecasts.sample(frac=1, random_state=2026), pool, schedule)
        market = SyntheticMarket(schedule)
        request = _binding()
        with TemporaryDirectory() as workspace:
            output = Path(workspace).resolve() / "synthetic"
            strict_seal = output.parent / "strict_read_only"
            strict_seal.write_bytes(b"synthetic sealed baseline\n")
            paths = entry.replay_ledgers(output, by_model, pool, schedule, market, request)
            expected = {(model, retain_n, fee) for model in MODELS for retain_n in THRESHOLDS for fee in FEES}
            self.assertEqual(set(paths), expected)
            self.assertEqual(len(set(paths.values())), 24)
            self.assertEqual(strict_seal.read_bytes(), b"synthetic sealed baseline\n")
            pd.testing.assert_frame_equal(forecasts, original)

            manifests = {}
            for (model, retain_n, fee), folder in paths.items():
                with self.subTest(model=model, retain_n=retain_n, fee=fee):
                    self.assertEqual(folder.relative_to(output).as_posix(),
                                     f"runs/{model}/50_{retain_n}/{fee}bps/base")
                    manifest = json.loads((folder / "manifest.json").read_bytes())
                    independent = entry.bind_buffer_path(
                        model, retain_n, fee, by_model[model], pool, schedule, request,
                    )
                    self.assertEqual(manifest["binding"], independent)
                    entry.verify_path(folder, independent)
                    manifests[model, retain_n, fee] = manifest
                    self._assert_book(folder, schedule, market, retain_n, fee, manifest)

            chosen = ("E1", 80, 5)
            for incorrect in (("E1", 60, 5), ("E1", 80, 10), ("E2", 80, 5)):
                with self.subTest(incorrect=incorrect), self.assertRaises(ValueError):
                    entry.verify_path(paths[chosen], manifests[incorrect]["binding"])
            decision_path = paths[chosen] / "decisions.csv"
            decision_path.write_bytes(decision_path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                entry.verify_path(paths[chosen], manifests[chosen]["binding"])

    def _assert_book(self, folder, schedule, market, retain_n, fee, manifest):
        daily = pd.read_csv(folder / "daily.csv", parse_dates=["date"])
        holdings = pd.read_csv(folder / "holdings.csv", parse_dates=["date"])
        trades = pd.read_csv(folder / "trades_and_events.csv", parse_dates=["date"])
        decisions = pd.read_csv(folder / "decisions.csv", parse_dates=["signal_date"])
        first, second, third = [decisions.loc[decisions.signal_date.eq(date)].set_index("permno")
                                for date in schedule.signal_date]
        for month in (first, second, third):
            selected = month.loc[month.selected]
            self.assertEqual(len(selected), 50)
            np.testing.assert_array_equal(selected.target_weight.to_numpy(), [0.02] * 50)
            self.assertTrue(selected.loc[~selected.held, "rank"].le(50).all())
        self.assertEqual(first.loc[first.selected].index.tolist(), list(range(1, 51)))
        self.assertFalse(first.held.any())
        self.assertFalse(second.loc[1, "held"])  # no opening fill at rank 1
        self.assertFalse(second.loc[1, "selected"])  # rank 52 cannot fill a vacancy
        self.assertEqual(second.loc[2, "rank"], 60)
        self.assertTrue(second.loc[2, "selected"])
        self.assertEqual(second.loc[3, "rank"], 80)
        self.assertEqual(bool(second.loc[3, "selected"]), retain_n == 80)
        self.assertEqual(second.loc[4, "rank"], 81)
        self.assertFalse(second.loc[4, "selected"])
        self.assertTrue(second.loc[5, "held"])
        self.assertTrue(pd.isna(second.loc[5, "rank"]))  # outside eligible pool
        self.assertFalse(second.loc[5, "selected"])
        self.assertGreater(second.loc[2, "holding_value"], second.loc[3, "holding_value"])
        self.assertEqual(third.loc[4, "rank"], 65)
        self.assertTrue(third.loc[4, "held"])  # sale had been blocked
        self.assertEqual(bool(third.loc[4, "selected"]), retain_n == 80)
        self.assertEqual(bool(third.loc[3, "held"]), retain_n == 80)

        unfilled = trades.loc[trades.kind.isin(["unfilled_buy", "unfilled_sell"])]
        blocked = unfilled.loc[unfilled.reason.eq("no_executable_close")]
        self.assertEqual(set(zip(blocked.kind, blocked.permno)),
                         {("unfilled_buy", 1), ("unfilled_sell", 4)})
        self.assertTrue(unfilled.cost.eq(0).all())
        opening = holdings.loc[holdings.date.eq(market.opening)]
        self.assertEqual(int(opening.holding_value.gt(0).sum()), 49)
        self.assertGreater(daily.cash.iloc[0], 0.0)
        self.assertAlmostEqual(daily.cash.iloc[1], daily.cash.iloc[0] * 1.01)
        if fee == 0:
            self.assertAlmostEqual(daily.cash.iloc[0], 0.02)
        filled = trades.loc[trades.kind.isin(["buy", "sell"])]
        np.testing.assert_allclose(filled.cost, filled.amount * fee / 10_000, rtol=1e-12, atol=1e-14)
        verified = daily.loc[daily.nav_valid]
        np.testing.assert_allclose(verified.turnover_half, verified.traded_notional / (2 * verified.pre_trade_nav),
                                   rtol=1e-12, atol=1e-14)
        self.assertAlmostEqual(daily.cost.sum(), filled.cost.sum())
        self.assertEqual(manifest["audit"]["verified_months"], 2)
        self.assertEqual(manifest["audit"]["first_unverified_date"], market.break_day.strftime("%Y-%m-%d"))
        observed = load_ledger(folder, manifest)
        self.assertEqual(observed.first_unverified_reason, "synthetic_missing_successor_mark")
        self.assertEqual(observed.monthly.nav_valid.tolist(), [True, True, False])


class BufferComparisonTests(TestCase):
    def test_strict_break_caps_common_months_but_not_buffer_coverage(self):
        schedule = _schedule(25)
        buffers, baseline, moves = _paired_fixture(schedule)
        failure = schedule.entry_date.iloc[22] + pd.offsets.BDay(1)
        for fee in FEES:
            prior = baseline["E2", fee]
            frame = prior.monthly.copy()
            frame.loc[22, ["nav_valid", "net_return"]] = [False, np.nan]
            baseline["E2", fee] = replace(prior, monthly=frame, first_unverified_date=failure,
                                           first_unverified_reason="synthetic_missing_successor_mark")
        buffer_failure = schedule.entry_date.iloc[1] + pd.offsets.BDay(1)
        e1 = buffers["E1", 60, 10]
        buffers["E1", 60, 10] = replace(e1, first_unverified_date=buffer_failure,
                                         first_unverified_reason="unresolved_successor_mark")
        before = baseline["E2", 5].monthly.copy(deep=True)
        monthly, summary, coverage = compare_buffer_ledgers(buffers, baseline, schedule)
        self.assertEqual(len(summary), 24)
        self.assertEqual(len(monthly), 24 * len(schedule))
        self.assertEqual(len(coverage), 36)
        pd.testing.assert_frame_equal(baseline["E2", 5].monthly, before)
        for threshold in THRESHOLDS:
            for fee in FEES:
                with self.subTest(threshold=threshold, fee=fee):
                    row = _row(summary, "E2", threshold, fee)
                    self.assertEqual(row.baseline_retain_n, 50)
                    self.assertEqual(row.common_months, 22)
                    self.assertEqual(pd.Timestamp(row.common_last_exit), schedule.exit_date.iloc[21])
                    self.assertEqual(pd.Timestamp(row.first_break_signal_date), schedule.signal_date.iloc[22])
                    self.assertIn("synthetic_missing_successor_mark", row.first_break_reason)
                    self.assertEqual(bool(row.primary_comparison), threshold == 80 and fee == 5)
                    self.assertEqual(_row(coverage, "E2", threshold, fee).certified_months, 25)
                    self.assertEqual(_row(coverage, "E2", 50, fee).certified_months, 22)
                    self.assertAlmostEqual(row.mean_half_turnover_difference, -0.2)
                    self.assertAlmostEqual(row.mean_cost_difference, -0.4 * fee / 10_000)
                    net = moves[:22] + (0.001 if threshold == 80 else -0.002) + 0.4 * fee / 10_000
                    self.assertAlmostEqual(row.mean_net_difference, net.mean())
                    self.assertAlmostEqual(row.mean_gross_difference, net.mean() - 0.4 * fee / 10_000)
                    residuals = net - net.mean()
                    variance = residuals @ residuals
                    for lag in (1, 2, 3):
                        variance += 2 * (1 - lag / 4) * (residuals[lag:] @ residuals[:-lag])
                    margin = student_t.ppf(0.975, len(net) - 1) * np.sqrt(variance) / len(net)
                    self.assertAlmostEqual(row.ci95_lower, net.mean() - margin)
                    self.assertAlmostEqual(row.ci95_upper, net.mean() + margin)
        broken = _row(summary, "E1", 60, 10)
        self.assertEqual(broken.common_months, 1)
        self.assertIn("unresolved_successor_mark", broken.first_break_reason)
        self.assertTrue(pd.isna(broken.ci95_lower) and pd.isna(broken.ci95_upper))
        self.assertEqual(_row(summary, "E1", 80, 10).common_months, len(schedule))
        e2_main = monthly.loc[monthly.model_id.eq("E2") & monthly.retain_n.eq(80) & monthly.fee_bps.eq(5)]
        self.assertEqual(e2_main.common_month.tolist(), [True] * 22 + [False] * 3)
        self.assertTrue(e2_main.net_difference.iloc[22:].isna().all())

    def test_incomplete_zero_fee_prefix_does_not_shorten_net_comparison(self):
        schedule = _schedule(7)
        buffers, baseline, _ = _paired_fixture(schedule)
        zero = buffers["E3", 60, 0]
        buffers["E3", 60, 0] = replace(zero, monthly=zero.monthly.drop(index=3))
        _, summary, _ = compare_buffer_ledgers(buffers, baseline, schedule)
        row = _row(summary, "E3", 60, 5)
        self.assertEqual(row.common_months, 7)
        self.assertEqual(row.gross_comparable_months, 3)
        self.assertTrue(pd.isna(row.mean_gross_difference))
        self.assertFalse(pd.isna(row.mean_net_difference))


class BufferAuthorizationTests(TestCase):
    def _authorization_rejection(self, *, action, audit_binding, audit_called):
        output = entry.RELEASE_DIR / "synthetic_buffer"
        approved = {"snapshot": "synthetic"}
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            approval = entry.CANDIDATE_DIR / "approvals" / "synthetic.json"
            review = entry.CANDIDATE_DIR / "reviews" / "synthetic.json"
            (root / approval.parent).mkdir(parents=True)
            (root / review.parent).mkdir(parents=True)
            receipt = entry.expected_record("review_engineered_buffer_replay", "06", "passed", approved)
            receipt_bytes = json.dumps(receipt).encode()
            (root / review).write_bytes(receipt_bytes)
            record = entry.expected_record("authorize_engineered_buffer_replay", "01", "active", approved)
            record.update(actions=[action], approval_id="synthetic-only", output_dir=output.as_posix(),
                          review_sha256=sha256(receipt_bytes).hexdigest())
            authorization = json.dumps(record).encode()
            (root / approval).write_bytes(authorization)
            with (
                patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "synthetic")),
                patch.object(entry, "_audit", return_value=(audit_binding, ((), {}))) as audit,
                patch.object(entry, "replay_ledgers") as simulate,
                self.assertRaises(ValueError),
            ):
                entry.execute(root, output=output, approval=approval, approval_sha256=sha256(authorization).hexdigest(),
                              review=review)
            self.assertEqual(audit.called, audit_called)
            simulate.assert_not_called()
            self.assertFalse((root / output).exists())

    def test_scoring_and_strict_replay_approvals_do_not_allow_buffer(self):
        for action in ("score_fixed", "replay_equal"):
            with self.subTest(action=action):
                self._authorization_rejection(action=action, audit_binding={"snapshot": "synthetic"},
                                                audit_called=False)

    def test_changed_audit_binding_does_not_open_any_replay(self):
        self._authorization_rejection(action="replay_buffer", audit_binding={"snapshot": "changed"},
                                        audit_called=True)

    def test_changed_strict_monthly_bytes_after_preflight_reject_publication(self):
        schedule = _schedule(3)
        forecasts, pool = _forecasts(schedule)
        market = SyntheticMarket(schedule)
        output = entry.RELEASE_DIR / "synthetic_buffer"
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            forecast_path = root / "synthetic_forecasts.csv"
            forecasts.to_csv(forecast_path, index=False)
            binding = {**_binding(), "predictions_sha256": sha256(forecast_path.read_bytes()).hexdigest()}
            control = root / "strict_archive"
            control.mkdir()
            monthly = control / "monthly.csv"
            _ledger(schedule, 0.0, cash_fees=0.0, half_turn=0.0).monthly.to_csv(monthly, index=False)
            sealed = monthly.read_bytes()
            receipt = {
                "artifact_sha256": {"monthly.csv": sha256(sealed).hexdigest()},
                "audit": {"first_unverified_date": None},
            }
            baseline = {("E1", 5): (control, receipt, sha256(b"synthetic receipt").hexdigest())}
            context = ({"e_predictions": forecast_path}, pool, schedule, root, {}, {}, root)
            authorization = {"approval_id": "synthetic-only", "binding": binding}
            stages = []
            replay = entry.replay_ledgers

            def simulate_then_replace_archive(staging, *args, **kwargs):
                stages.append(staging)
                folders = replay(staging, *args, **kwargs)
                self.assertEqual(len(folders), 24)
                self.assertEqual(monthly.read_bytes(), sealed)
                monthly.write_bytes(sealed + b"\n")
                return folders

            with (
                patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "synthetic")),
                patch.object(entry, "_authorization",
                             return_value=(authorization, "synthetic", authorization, "synthetic")),
                patch.object(entry, "_audit", return_value=(binding, (context, baseline))),
                patch.object(entry.strict, "load_market", return_value=market),
                patch.object(entry.strict, "_checked_bundle", return_value=market),
                patch.object(entry.strict, "add_successor_history", return_value=market),
                patch.object(entry.strict, "load_bound_events", return_value={}),
                patch.object(entry.strict, "formal_engine", return_value=market),
                patch.object(entry, "replay_ledgers", side_effect=simulate_then_replace_archive),
                patch.object(entry, "compare_buffer_ledgers") as compare,
                self.assertRaisesRegex(ValueError, "Ledger input differs from its seal"),
            ):
                entry.execute(root, output=output, approval=Path("synthetic.json"),
                              approval_sha256="synthetic", review=Path("synthetic.json"))
            compare.assert_not_called()
            self.assertEqual(len(stages), 1)
            self.assertFalse(stages[0].exists())
            self.assertFalse((root / output).exists())


class BufferPublicationTests(TestCase):
    @contextmanager
    def _synthetic_replay(self):
        schedule = _schedule(3)
        forecasts, pool = _forecasts(schedule)
        market = SyntheticMarket(schedule)
        output = entry.RELEASE_DIR / "synthetic_publication"
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            forecast_path = root / "forecasts.csv"
            forecasts.to_csv(forecast_path, index=False)
            binding = {**_binding(), "predictions_sha256": sha256(forecast_path.read_bytes()).hexdigest()}
            context = ({"e_predictions": forecast_path}, pool, schedule, root, {}, {}, root)
            authorization = {"approval_id": "synthetic-only", "binding": binding}
            baseline = {}
            for model in MODELS:
                for fee in FEES:
                    folder = root / "strict_fixture" / model / str(fee)
                    folder.mkdir(parents=True)
                    monthly = folder / "monthly.csv"
                    _ledger(schedule, 0.0, cash_fees=0.0, half_turn=0.0).monthly.to_csv(monthly, index=False)
                    manifest = {
                        "artifact_sha256": {"monthly.csv": sha256(monthly.read_bytes()).hexdigest()},
                        "audit": {"first_unverified_date": None},
                    }
                    baseline[model, fee] = (folder, manifest, "synthetic")
            original_replay = entry.replay_ledgers
            stages = []

            def record_stage(staging, *args):
                stages.append(staging)
                return original_replay(staging, *args)

            with (
                patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "synthetic")),
                patch.object(entry, "_authorization",
                             return_value=(authorization, "synthetic", authorization, "synthetic")),
                patch.object(entry, "_audit", return_value=(binding, (context, baseline))),
                patch.object(entry.strict, "load_market", return_value=market),
                patch.object(entry.strict, "_checked_bundle", return_value=market),
                patch.object(entry.strict, "add_successor_history", return_value=market),
                patch.object(entry.strict, "load_bound_events", return_value={}),
                patch.object(entry.strict, "formal_engine", return_value=market),
                patch.object(entry, "replay_ledgers", side_effect=record_stage),
            ):
                request = {"output": output, "approval": Path("synthetic.json"),
                           "approval_sha256": "synthetic", "review": Path("synthetic.json")}
                yield root, request, stages

    def test_staged_monthly_change_after_comparison_rejects_publication(self):
        with self._synthetic_replay() as (root, request, stages):
            original_compare = entry.compare_buffer_ledgers
            changes = []

            def compare_then_change(*args):
                result = original_compare(*args)
                monthly = stages[0] / "runs/E1/50_80/5bps/base/monthly.csv"
                lines = monthly.read_bytes().splitlines(keepends=True)
                net_index = lines[0].rstrip(b"\r\n").split(b",").index(b"net_return")
                fields = lines[1].split(b",")
                compared = _row(result[0], "E1", 80, 5).buffer_net_return
                self.assertAlmostEqual(float(fields[net_index]), compared)
                self.assertNotEqual(fields[net_index], b"0.2345")
                fields[net_index] = b"0.2345"
                lines[1] = b",".join(fields)
                monthly.write_bytes(b"".join(lines))
                changes.append(monthly)
                return result

            with (
                patch.object(entry, "compare_buffer_ledgers", side_effect=compare_then_change),
                self.assertRaisesRegex(ValueError, "monthly.csv"),
            ):
                entry.execute(root, **request)
            self.assertEqual(len(changes), 1)
            self.assertEqual(len(stages), 1)
            self.assertFalse(stages[0].exists())
            self.assertFalse((root / request["output"]).exists())

    def test_normal_publication_agrees_with_path_manifests_and_file_bytes(self):
        with self._synthetic_replay() as (root, request, stages):
            receipt = entry.execute(root, **request)
            published = root / request["output"]
            root_manifest_bytes = (published / "manifest.json").read_bytes()
            root_manifest = json.loads(root_manifest_bytes)
            root_artifacts = root_manifest["artifact_sha256"]
            self.assertEqual(receipt["manifest_sha256"], sha256(root_manifest_bytes).hexdigest())
            self.assertEqual(receipt["verified_buffer_paths"], 24)
            self.assertEqual(receipt["read_only_baseline_paths"], 12)
            self.assertEqual(len(stages), 1)
            self.assertFalse(stages[0].exists())
            self.assertEqual(len(root_artifacts), 172)
            self.assertEqual(set(root_artifacts), {
                path.relative_to(published).as_posix() for path in published.rglob("*")
                if path.is_file() and path != published / "manifest.json"
            })
            for relative, digest in root_artifacts.items():
                self.assertEqual(sha256((published / relative).read_bytes()).hexdigest(), digest, relative)
            for model in MODELS:
                for retain_n in THRESHOLDS:
                    for fee in FEES:
                        relative = Path(f"runs/{model}/50_{retain_n}/{fee}bps/base")
                        manifest = json.loads((published / relative / "manifest.json").read_bytes())
                        path_artifacts = manifest["artifact_sha256"]
                        self.assertEqual(set(path_artifacts), {
                            "daily.csv", "monthly.csv", "holdings.csv", "trades_and_events.csv",
                            "settlement.csv", "decisions.csv",
                        })
                        for name, digest in path_artifacts.items():
                            file = relative / name
                            self.assertEqual(root_artifacts[file.as_posix()], digest, file)

    def test_publication_rejects_added_removed_or_changed_path_files(self):
        ledger_name = "runs/E1/50_80/5bps/base/monthly.csv"
        manifest_name = "runs/E1/50_80/5bps/base/manifest.json"
        data = {ledger_name: b"net_return\n0.005\n", manifest_name: b'{"sealed": true}\n'}
        expected = {name: sha256(content).hexdigest() for name, content in data.items()}
        cases = (
            ("extra file", "unexpected.csv", b"unexpected", "inventory differs.*Unexpected.*unexpected.csv"),
            ("missing ledger", ledger_name, None, "inventory differs.*Missing.*monthly.csv"),
            ("changed manifest", manifest_name, b'{"sealed": false}\n', "artifact changed.*manifest.json"),
        )
        for label, name, replacement, message in cases:
            with self.subTest(case=label), TemporaryDirectory() as directory:
                staging = Path(directory).resolve()
                for relative, content in data.items():
                    path = staging / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                changed = staging / name
                if replacement is None:
                    changed.unlink()
                else:
                    changed.write_bytes(replacement)
                with self.assertRaisesRegex(ValueError, message):
                    entry._verify_staged_publication(staging, expected)
