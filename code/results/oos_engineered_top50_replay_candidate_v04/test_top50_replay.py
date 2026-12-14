"""Synthetic tests for the strict Engineered-versus-Raw Top 50 replay candidate."""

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

from portfolio_fe.backtest import run_backtest

from . import replay as entry
from .comparison import FEES, PAIRS, MonthlyLedger, compare_ledgers
from .replay import replay_ledgers, strict_targets


HOLDING = ["signal_date", "entry_date", "exit_date"]
KEYS = ["signal_date", "permno"]
EXPECTED_FEES = (0, 5, 10, 25)
EXPECTED_PAIRS = (("E1", "M1"), ("E2", "M2"), ("E3", "M5"))


def schedule_for(months=7):
    signal = pd.date_range("2020-01-31", periods=months + 1, freq="BME")
    execution = signal + pd.offsets.BDay(1)
    return pd.DataFrame({
        "signal_date": signal[:-1], "entry_date": execution[:-1], "exit_date": execution[1:],
    })


def predictions_for(schedule, permnos=range(56, 0, -1)):
    pool = pd.DataFrame([(signal, permno) for signal in schedule.signal_date for permno in permnos],
                        columns=KEYS)
    arms = []
    first = schedule.signal_date.iloc[0]
    for model, _ in EXPECTED_PAIRS:
        scores = pool.assign(
            model_id=model, split="test", training_scheme="fixed", fit_date=pd.Timestamp("2020-01-31"),
        )
        if model == "E1":
            scores["prediction"] = 2.0
        elif model == "E2":
            scores["prediction"] = scores.permno
        else:
            scores["prediction"] = scores.permno.where(scores.signal_date.eq(first), -scores.permno)
        arms.append(scores)
    return pd.concat(arms, ignore_index=True), pool


@dataclass(frozen=True)
class Quote:
    return_: float | None = 0.0
    terminal: bool = False
    estimated: bool = False
    reason: str = "ordinary"
    cash: bool = False
    successor: int | None = None
    cash_fraction: float = 0.0


class SyntheticMarket:
    def __init__(self, schedule):
        self.first_entry = schedule.entry_date.iloc[0]
        self.drift_date = self.first_entry + pd.offsets.BDay(1)
        self.calendar = pd.date_range(self.first_entry, schedule.exit_date.iloc[-1], freq="B")
        self.benchmark = pd.DataFrame({"rf_ret": 0.0, "sp500_total_ret": 0.0}, index=self.calendar)
        self.benchmark.loc[self.drift_date, "rf_ret"] = 0.01

    def can_trade(self, permno, date):
        return (permno, date) != (1, self.first_entry)

    def realized(self, permno, date, estimate=None):
        return Quote(0.25) if (permno, date) == (2, self.drift_date) else Quote()


def _summary_row(summary, model, fee):
    rows = summary.loc[summary.engineered_model.eq(model) & summary.fee_bps.eq(fee)]
    if len(rows) != 1:
        raise AssertionError(f"Expected one paired summary for {model}/{fee}.")
    return rows.iloc[0]


def _monthly_row_set(monthly, model, fee):
    return monthly.loc[monthly.engineered_model.eq(model) & monthly.fee_bps.eq(fee)].sort_values("signal_date")


def _ledger(schedule, returns, *, cost, turnover):
    monthly = schedule.assign(
        net_return=returns, entry_nav=1.0, exit_nav=1.0 + returns, nav_valid=True,
        cost=cost, turnover_half=turnover,
    )
    return MonthlyLedger(monthly=monthly)


def _paired_inputs(schedule):
    moves = np.asarray([0.010, -0.015, 0.027, -0.008, 0.004, 0.031, -0.023])[:len(schedule)]
    engineered, raw = {}, {}
    for e, r in EXPECTED_PAIRS:
        for fee in EXPECTED_FEES:
            fee_rate = fee / 10_000
            engineered[e, fee] = _ledger(schedule, moves - fee_rate * 0.6, cost=fee_rate * 0.6, turnover=0.3)
            raw[r, fee] = _ledger(schedule, np.zeros(len(schedule)) - fee_rate * 0.2,
                                  cost=fee_rate * 0.2, turnover=0.1)
    return engineered, raw, moves


class StrictTop50Tests(TestCase):
    def test_complete_pool_ties_and_fixed_equal_weights(self):
        schedule = schedule_for(2)
        scores, pool = predictions_for(schedule)
        original = scores.copy(deep=True)
        by_model = strict_targets(scores.sample(frac=1, random_state=7), pool, schedule)
        self.assertEqual(set(by_model), {"E1", "E2", "E3"})
        pd.testing.assert_frame_equal(scores, original)
        for model, frame in by_model.items():
            with self.subTest(model=model):
                self.assertFalse(frame.duplicated(KEYS).any())
                self.assertEqual(frame.groupby("signal_date").size().tolist(), [50, 50])
                np.testing.assert_array_equal(frame.target_weight, np.full(100, 0.02))
                np.testing.assert_allclose(frame.groupby("signal_date").target_weight.sum(), 1.0)
        self.assertEqual(by_model["E1"].groupby("signal_date").permno.apply(list).tolist(),
                         [list(range(1, 51))] * 2)
        self.assertEqual(set(by_model["E2"].permno), set(range(7, 57)))
        self.assertEqual(set(by_model["E3"].loc[by_model["E3"].signal_date.eq(schedule.signal_date.iloc[1]), "permno"]),
                         set(range(1, 51)))

    def test_missing_duplicate_or_inconsistent_forecast_keys_rejected(self):
        schedule = schedule_for(2)
        scores, pool = predictions_for(schedule)
        first = scores.index[0]
        for bad in (
            scores.drop(first),
            pd.concat([scores, scores.iloc[:1]], ignore_index=True),
            scores.assign(permno=scores.permno.mask(scores.index == first, 999)),
            scores.assign(training_scheme="annual"),
            scores.assign(split="train"),
            scores.assign(fit_date=pd.Timestamp("2020-02-01")),
            scores.assign(prediction=scores.prediction.mask(scores.index == first, np.inf)),
        ):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                strict_targets(bad, pool, schedule)

    def test_under_fifty_eligible_securities_rejected(self):
        schedule = schedule_for(2)
        scores, pool = predictions_for(schedule, permnos=range(49, 0, -1))
        with self.assertRaises(ValueError):
            strict_targets(scores, pool, schedule)

    def test_independent_ledgers_across_models_and_all_four_fees(self):
        schedule = schedule_for(2)
        scores, pool = predictions_for(schedule)
        targets = strict_targets(scores, pool, schedule)
        market = SyntheticMarket(schedule)
        binding = {
            "predictions_sha256": sha256(b"synthetic forecasts").hexdigest(),
            "market_sha256": sha256(b"synthetic market").hexdigest(),
            "settlement_sha256": sha256(b"synthetic evidence").hexdigest(),
            "policy_sha256": sha256(b"synthetic policy").hexdigest(),
        }
        e1_opening_cash = []
        with TemporaryDirectory() as workspace:
            output = Path(workspace)
            raw_book = output / "raw_read_only"
            raw_book.mkdir()
            protected = raw_book / "monthly.csv"
            protected.write_bytes(b"archived Synthetic Raw book\n")
            paths = replay_ledgers(output, targets, pool, schedule, market, binding)
            self.assertEqual(set(paths), {(e, fee) for e, _ in EXPECTED_PAIRS for fee in EXPECTED_FEES})
            self.assertEqual(len(set(paths.values())), 12)
            for (model, fee), folder in paths.items():
                with self.subTest(model=model, fee=fee):
                    self.assertTrue(folder.is_relative_to(output / "runs"))
                    self.assertTrue((folder / "manifest.json").is_file())
                    daily = pd.read_csv(folder / "daily.csv", parse_dates=["date"])
                    trades = pd.read_csv(folder / "trades_and_events.csv", parse_dates=["date"])
                    monthly = pd.read_csv(folder / "monthly.csv", parse_dates=HOLDING)
                    holdings = pd.read_csv(folder / "holdings.csv", parse_dates=["date"])
                    selected = pd.read_csv(folder / "targets.csv", parse_dates=["signal_date"])
                    pd.testing.assert_frame_equal(selected, targets[model].reset_index(drop=True))
                    self.assertTrue(monthly.nav_valid.all())
                    settled_trades = trades.loc[trades.kind.isin(["buy", "sell"])]
                    np.testing.assert_allclose(settled_trades.cost, settled_trades.amount * fee / 10_000,
                                               rtol=1e-12, atol=1e-14)
                    np.testing.assert_allclose(monthly.turnover_half, monthly.traded_notional / (2 * monthly.entry_nav),
                                               rtol=1e-12, atol=1e-14)
                    self.assertAlmostEqual(monthly.cost.sum(), settled_trades.cost.sum())
                    if model == "E1":
                        unfilled = trades.loc[trades.kind.eq("unfilled_buy")]
                        self.assertEqual(unfilled.permno.tolist(), [1])
                        first = holdings.loc[holdings.date.eq(market.first_entry)]
                        self.assertEqual(int(first.holding_value.gt(0).sum()), 49)
                        self.assertNotIn(51, settled_trades.permno.tolist())
                        self.assertGreater(daily.cash.iloc[0], 0.0)
                        self.assertAlmostEqual(daily.cash.iloc[1], daily.cash.iloc[0] * 1.01)
                        drift = holdings.loc[holdings.permno.eq(2)]
                        self.assertAlmostEqual(drift.pre_trade_value.iloc[1], drift.holding_value.iloc[0] * 1.25)
                        e1_opening_cash.append((fee, daily.cash.iloc[0]))
                        if fee == 0:
                            self.assertAlmostEqual(daily.cash.iloc[0], 0.02)
                    elif model == "E2":
                        self.assertNotIn(1, trades.permno.tolist())
                        self.assertAlmostEqual(daily.cash.iloc[0], 0.0, places=10)
                        self.assertAlmostEqual(monthly.turnover_half.iloc[1], 0.0, places=10)
                    else:
                        self.assertGreater(monthly.turnover_half.iloc[1], 0.0)
            self.assertEqual(protected.read_bytes(), b"archived Synthetic Raw book\n")
        self.assertGreater(np.ptp([cash for _fee, cash in e1_opening_cash]), 0.0)


class PairedTop50Tests(TestCase):
    def test_all_pairs_and_fees_compare_net_gross_cost_and_turnover(self):
        schedule = schedule_for()
        engineered, raw, moves = _paired_inputs(schedule)
        raw_copy = raw["M1", 5].monthly.copy(deep=True)
        monthly, summary = compare_ledgers(engineered, raw, schedule)
        self.assertEqual(tuple(FEES), EXPECTED_FEES)
        self.assertEqual(tuple(PAIRS), EXPECTED_PAIRS)
        self.assertEqual(len(summary), 12)
        self.assertEqual(len(monthly), 84)
        self.assertTrue(monthly.common_month.all())
        pd.testing.assert_frame_equal(raw["M1", 5].monthly, raw_copy)
        for model, _ in EXPECTED_PAIRS:
            for fee in EXPECTED_FEES:
                with self.subTest(model=model, fee=fee):
                    row = _summary_row(summary, model, fee)
                    extra_cost = fee / 10_000 * 0.4
                    self.assertEqual(row.common_months, 7)
                    self.assertAlmostEqual(row.mean_net_difference, moves.mean() - extra_cost)
                    self.assertAlmostEqual(row.mean_gross_difference, moves.mean())
                    self.assertAlmostEqual(row.mean_cost_difference, extra_cost)
                    self.assertAlmostEqual(row.mean_half_turnover_difference, 0.2)
                    self.assertEqual(pd.Timestamp(row.common_last_exit), schedule.exit_date.iloc[-1])

    def test_first_unverified_month_cuts_the_pair_without_resuming(self):
        schedule = schedule_for()
        left, right, _ = _paired_inputs(schedule)
        current = left["E1", 5]
        frame = current.monthly.copy()
        frame.loc[2, ["nav_valid", "net_return"]] = [False, np.nan]
        left["E1", 5] = replace(current, monthly=frame, first_unverified_date=schedule.exit_date.iloc[2],
                                first_unverified_reason="synthetic_missing_custody_mark")
        monthly, summary = compare_ledgers(left, right, schedule)
        cutoff = _summary_row(summary, "E1", 5)
        by_month = _monthly_row_set(monthly, "E1", 5)
        self.assertEqual(cutoff.common_months, 2)
        self.assertEqual(pd.Timestamp(cutoff.common_last_exit), schedule.exit_date.iloc[1])
        self.assertEqual(pd.Timestamp(cutoff.first_break_signal_date), schedule.signal_date.iloc[2])
        self.assertIn("synthetic_missing_custody_mark", cutoff.first_break_reason)
        self.assertEqual(by_month.common_month.tolist(), [True, True, False, False, False, False, False])
        self.assertTrue(by_month.net_difference.iloc[2:].isna().all())
        self.assertTrue(pd.isna(cutoff.ci95_lower))
        self.assertTrue(pd.isna(cutoff.ci95_upper))
        self.assertEqual(_summary_row(summary, "E1", 0).common_months, 7)

    def test_shifted_windows_and_missing_rows_end_only_the_affected_pair(self):
        schedule = schedule_for()
        left, right, _ = _paired_inputs(schedule)
        raw_m2 = right["M2", 10].monthly.copy()
        raw_m2.loc[2, "entry_date"] += pd.Timedelta(days=1)
        right["M2", 10] = MonthlyLedger(monthly=raw_m2)
        right["M5", 25] = MonthlyLedger(monthly=right["M5", 25].monthly.drop(index=1))
        monthly, summary = compare_ledgers(left, right, schedule)
        shifted = _summary_row(summary, "E2", 10)
        missing = _summary_row(summary, "E3", 25)
        self.assertEqual(shifted.common_months, 2)
        self.assertEqual(pd.Timestamp(shifted.first_break_entry_date), schedule.entry_date.iloc[2])
        self.assertIn("holding_window_mismatch", shifted.first_break_reason)
        self.assertEqual(missing.common_months, 1)
        self.assertIn("missing", missing.first_break_reason)
        self.assertTrue(_monthly_row_set(monthly, "E3", 25).net_difference.iloc[1:].isna().all())
        self.assertEqual(_summary_row(summary, "E2", 5).common_months, 7)

    def test_duplicate_rows_and_missing_fee_ledger_rejected(self):
        schedule = schedule_for()
        left, right, _ = _paired_inputs(schedule)
        frame = right["M1", 10].monthly
        right["M1", 10] = MonthlyLedger(monthly=pd.concat([frame, frame.iloc[:1]], ignore_index=True))
        with self.assertRaises(ValueError):
            compare_ledgers(left, right, schedule)
        del right["M1", 10]
        with self.assertRaises(ValueError):
            compare_ledgers(left, right, schedule)

    def test_hac3_uses_bartlett_weights_and_leaves_degenerate_interval_empty(self):
        schedule = schedule_for()
        left, right, moves = _paired_inputs(schedule)
        constant = np.full(len(schedule), 0.0125)
        left["E3", 25] = _ledger(schedule, constant, cost=0.0, turnover=0.0)
        right["M5", 25] = _ledger(schedule, np.zeros(len(schedule)), cost=0.0, turnover=0.0)
        summary = compare_ledgers(left, right, schedule)[1]
        row = _summary_row(summary, "E1", 5)
        delta = moves - 5 / 10_000 * 0.4
        residual = delta - delta.mean()
        var = np.dot(residual, residual)
        for lag in (1, 2, 3):
            var += 2 * (1 - lag / 4) * np.dot(residual[lag:], residual[:-lag])
        half_width = student_t.ppf(0.975, len(delta) - 1) * np.sqrt(var) / len(delta)
        self.assertAlmostEqual(row.ci95_lower, delta.mean() - half_width)
        self.assertAlmostEqual(row.ci95_upper, delta.mean() + half_width)
        invalid = _summary_row(summary, "E3", 25)
        self.assertEqual(invalid.common_months, 7)
        self.assertAlmostEqual(invalid.mean_net_difference, 0.0125)
        self.assertTrue(pd.isna(invalid.ci95_lower))
        self.assertTrue(pd.isna(invalid.ci95_upper))


class ReplayAuthorizationTests(TestCase):
    def _assert_rejected(self, *, action, audited_binding, audit_called):
        output = entry.RELEASE_DIR / "synthetic_replay"
        approved_binding = {"snapshot": "test"}
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            approval = entry.CANDIDATE_DIR / "approvals" / "synthetic.json"
            review = entry.CANDIDATE_DIR / "reviews" / "synthetic.json"
            (root / approval.parent).mkdir(parents=True)
            (root / review.parent).mkdir(parents=True)
            reviewed = entry.expected_record("review_engineered_top50_equal_replay", "06", "passed", approved_binding)
            receipt = json.dumps(reviewed).encode()
            (root / review).write_bytes(receipt)
            approved = entry.expected_record("authorize_engineered_top50_equal_replay", "01", "active", approved_binding)
            approved.update({
                "actions": [action], "approval_id": "synthetic-only", "output_dir": output.as_posix(),
                "review_sha256": sha256(receipt).hexdigest(),
            })
            payload = json.dumps(approved).encode()
            (root / approval).write_bytes(payload)
            with (
                patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "test")),
                patch.object(entry, "_audit", return_value=(audited_binding, None)) as audit,
                patch.object(entry, "replay_ledgers") as simulate,
                self.assertRaises(ValueError),
            ):
                entry.execute(root, output=output, approval=approval, review=review,
                              approval_sha256=sha256(payload).hexdigest())
            self.assertEqual(audit.called, audit_called)
            simulate.assert_not_called()
            self.assertFalse((root / output).exists())

    def test_score_authorization_cannot_start_replay(self):
        self._assert_rejected(action="score_fixed", audited_binding={"snapshot": "test"}, audit_called=False)

    def test_mismatched_reviewed_binding_cannot_start_replay(self):
        self._assert_rejected(action="replay_equal", audited_binding={"snapshot": "changed"}, audit_called=True)

    def test_changed_score_after_preflight_is_rejected_and_staging_is_removed(self):
        class MarginalStockMarket(SyntheticMarket):
            def can_trade(self, permno, date):
                return True

            def realized(self, permno, date, estimate=None):
                return Quote(0.25) if (permno, date) == (51, self.drift_date) else Quote()

        schedule = schedule_for(2)
        scores, pool = predictions_for(schedule, permnos=range(51, 0, -1))
        revised = scores.copy()
        first_signal = schedule.signal_date.iloc[0]
        marginal = revised.model_id.eq("E1") & revised.permno.eq(51) & revised.signal_date.eq(first_signal)
        self.assertEqual(int(marginal.sum()), 1)
        revised.loc[marginal, "prediction"] = 3.0
        pd.testing.assert_frame_equal(scores.drop(columns="prediction"), revised.drop(columns="prediction"))

        # Demonstrate that the one score edit changes the E1 portfolio despite identical keys.
        for forecasts, expected in ((scores, 0.0), (revised, 0.005)):
            targets = strict_targets(forecasts, pool, schedule)["E1"]
            result = run_backtest(targets, schedule, MarginalStockMarket(schedule), cost_bps=0)
            self.assertAlmostEqual(result.monthly.net_return.iloc[0], expected)

        output = entry.RELEASE_DIR / "synthetic_replay"
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            forecast_path = root / "predictions.csv"
            scores.to_csv(forecast_path, index=False)
            audited_digest = sha256(forecast_path.read_bytes()).hexdigest()
            binding = {"predictions_sha256": audited_digest}
            context = ({"e_predictions": forecast_path}, pool, schedule, root, {}, {}, root, root, {})

            def preflight(*args):
                self.assertEqual(sha256(forecast_path.read_bytes()).hexdigest(), audited_digest)
                revised.to_csv(forecast_path, index=False)
                self.assertNotEqual(sha256(forecast_path.read_bytes()).hexdigest(), audited_digest)
                return binding, context

            record = {"binding": binding, "approval_id": "synthetic-only"}
            with (
                patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "test")),
                patch.object(entry, "_authorization", return_value=(record, "test", record, "test")),
                patch.object(entry, "_audit", side_effect=preflight),
                patch.object(entry, "strict_targets", wraps=strict_targets) as build,
                self.assertRaisesRegex(ValueError, "(?i)predict"),
            ):
                entry.execute(root, output=output, approval=Path("synthetic.json"),
                              approval_sha256="test", review=Path("synthetic.json"))
            build.assert_not_called()
            self.assertFalse((root / output).exists())
            self.assertEqual(list((root / output.parent).glob("*")), [])


class ReplayInputBindingTests(TestCase):
    def test_forecast_parser_uses_the_exact_bytes_it_verified(self):
        forecasts, _ = predictions_for(schedule_for(1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            forecasts.to_csv(path, index=False)
            expected = sha256(path.read_bytes()).hexdigest()
            parse_csv = pd.read_csv

            def consume(source, **kwargs):
                forecasts.assign(prediction=-999).to_csv(path, index=False)
                return parse_csv(source, **kwargs)

            with patch.object(entry.pd, "read_csv", side_effect=consume):
                observed = entry._read_forecasts(path, expected_sha256=expected)
            np.testing.assert_array_equal(observed.prediction, forecasts.prediction)

    def _market_fixture(self, root):
        directory = root / "market"
        staging = root / "staging"
        directory.mkdir()
        staging.mkdir()
        paths, digests, payloads = {}, {}, {}
        for name in ("universe_monthly", "daily_market", "delisting_events", "benchmark_daily"):
            path = directory / f"{name}.csv.gz"
            data = name.encode()
            path.write_bytes(data)
            paths[name] = path.relative_to(root).as_posix()
            digests[name] = sha256(data).hexdigest()
            payloads[path.name] = data
        return directory, staging, {"market_paths": paths, "market_sha256": digests}, payloads

    def test_market_change_is_rejected_before_loading_and_snapshot_is_removed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            market, staging, binding, _ = self._market_fixture(root)
            (market / "daily_market.csv.gz").write_bytes(b"replacement,")
            with (
                patch.object(entry, "_core_load_market") as parse,
                self.assertRaisesRegex(ValueError, "(?i)daily_market"),
            ):
                entry.load_market(market, root=root, binding=binding, staging=staging)
            parse.assert_not_called()
            self.assertEqual(list(staging.iterdir()), [])

    def test_market_parser_consumes_verified_snapshot_if_original_is_later_replaced(self):
        @dataclass(frozen=True)
        class ParsedMarket:
            paths: dict
            data: dict

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            market, staging, binding, expected = self._market_fixture(root)

            def consume(snapshot):
                self.assertNotEqual(snapshot, market)
                (market / "daily_market.csv.gz").write_bytes(b"changed after verification")
                files = {path.name: path.read_bytes() for path in snapshot.iterdir()}
                return ParsedMarket({}, files)

            with patch.object(entry, "_core_load_market", side_effect=consume):
                observed = entry.load_market(market, root=root, binding=binding, staging=staging)
            self.assertEqual(observed.data, expected)
            self.assertEqual(observed.paths, {name: root / path for name, path in binding["market_paths"].items()})
            self.assertEqual(list(staging.iterdir()), [])

    def test_successor_parser_reads_the_same_verified_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "successor.csv"
            original = b"approved successor observations"
            path.write_bytes(original)
            commitment = {"successor.csv": sha256(original).hexdigest()}

            def consume(market, stream):
                path.write_bytes(b"unapproved successor observations")
                return stream.read()

            with patch.object(entry, "_core_add_successor_history", side_effect=consume) as parse:
                source = entry.SealedFile(root, path, commitment)
                self.assertEqual(entry.add_successor_history(None, source), original)
                with self.assertRaisesRegex(ValueError, "(?i)successor"):
                    entry.add_successor_history(None, source)
            self.assertEqual(parse.call_count, 1)

    def test_changed_evidence_cannot_reauthorize_itself_with_an_updated_delivery_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            names = {
                "overlay": "overlay.csv", "reconciliation": "events.csv", "historical_overlay": "history.csv",
                "source_register": "sources.csv", "verification_manifest": "delivery.json",
            }
            paths = {key: root / name for key, name in names.items()}
            for name in ("overlay", "reconciliation", "historical_overlay", "source_register"):
                paths[name].write_bytes(name.encode())

            def digest(key):
                return sha256(paths[key].read_bytes()).hexdigest()

            def write_delivery():
                record = {
                    "outputs_sha256": {
                        names[key]: digest(key) for key in ("overlay", "reconciliation", "source_register")
                    },
                    "protected_source_sha256_unchanged": {
                        f"results/evidence_reconciliation_v04/{names['historical_overlay']}":
                        digest("historical_overlay"),
                    },
                }
                paths["verification_manifest"].write_text(json.dumps(record), encoding="utf-8")

            write_delivery()
            approved = {name: digest(key) for key, name in names.items()}
            paths["overlay"].write_bytes(b"unapproved replacement evidence")
            write_delivery()
            with self.assertRaisesRegex(ValueError, "Evidence digest differs from candidate binding"):
                entry.load_bound_events(paths, root=root, hashes=approved)


class ReplayPublicationTests(TestCase):
    output = entry.RELEASE_DIR / "synthetic_release"

    def _execute(self, root, staged_folders, after_pair=None):
        schedule = schedule_for(3)
        forecasts, pool = predictions_for(schedule)
        forecast_path = root / "predictions.csv"
        forecasts.to_csv(forecast_path, index=False)
        binding = {
            "predictions_sha256": entry.digest_file(forecast_path),
            **{f"{key}_sha256": sha256(key.encode()).hexdigest() for key in ("market", "settlement", "policy")},
        }
        raw_root = root / "sealed_raw"
        raw_manifests = {}
        _, raw_ledgers, _ = _paired_inputs(schedule)
        for (model, fee), ledger in raw_ledgers.items():
            folder = raw_root / "runs" / model / f"{fee}bps" / entry.SCENARIO
            folder.mkdir(parents=True)
            monthly = folder / "monthly.csv"
            ledger.monthly.to_csv(monthly, index=False)
            raw_manifests[model, fee] = {
                "audit": {"first_unverified_date": None},
                "artifact_sha256": {"monthly.csv": entry.digest_file(monthly)},
            }
        context = ({"e_predictions": forecast_path}, pool, schedule, root, {}, {}, root, raw_root, raw_manifests)
        market = SyntheticMarket(schedule)
        record = {"binding": binding, "approval_id": "synthetic-only"}

        def replay(staging, *args):
            staged_folders.append(staging)
            return replay_ledgers(staging, *args)

        def compare(*args):
            paired = compare_ledgers(*args)
            if after_pair is not None:
                after_pair(staged_folders[0], paired)
            return paired

        with (
            patch.object(entry, "specification", return_value=({"output_dir": self.output.as_posix()}, "synthetic")),
            patch.object(entry, "_authorization", return_value=(record, "synthetic", record, "synthetic")),
            patch.object(entry, "_audit", return_value=(binding, context)),
            patch.object(entry, "load_market", return_value=market),
            patch.object(entry, "_checked_bundle", return_value=market),
            patch.object(entry, "add_successor_history", return_value=market),
            patch.object(entry, "load_bound_events", return_value={}),
            patch.object(entry, "formal_engine", return_value=market),
            patch.object(entry, "replay_ledgers", side_effect=replay),
            patch.object(entry, "compare_ledgers", side_effect=compare),
        ):
            return entry.execute(root, output=self.output, approval=Path("synthetic.json"),
                                 approval_sha256="synthetic", review=Path("synthetic.json"))

    def test_changed_monthly_return_after_pairing_aborts_atomic_publication(self):
        relative = "runs/E1/5bps/base/monthly.csv"

        def change_after_pair(staging, paired):
            path = staging / relative
            original = entry.digest_file(path)
            frame = pd.read_csv(path, float_precision="round_trip")
            paired_first = _monthly_row_set(paired[0], "E1", 5).iloc[0]
            self.assertEqual(frame.loc[0, "net_return"], paired_first.engineered_net_return)
            frame.loc[0, "net_return"] = 0.2345
            frame.to_csv(path, index=False)
            self.assertNotEqual(entry.digest_file(path), original)

        with TemporaryDirectory() as temporary:
            root, staging = Path(temporary).resolve(), []
            with self.assertRaisesRegex(ValueError, relative):
                self._execute(root, staging, after_pair=change_after_pair)
            self.assertEqual(len(staging), 1)
            self.assertFalse(staging[0].exists())
            self.assertFalse((root / self.output).exists())

    def test_untampered_publication_uses_the_validated_path_artifact_digests(self):
        with TemporaryDirectory() as temporary:
            root, staging = Path(temporary).resolve(), []
            receipt = self._execute(root, staging)
            output = root / self.output
            manifest, actual_sha256 = entry.read_record(output / "manifest.json")
            self.assertEqual(receipt["manifest_sha256"], actual_sha256)
            self.assertEqual(receipt["verified_ledger_paths"], 12)
            self.assertTrue(all(not folder.exists() for folder in staging))
            artifacts = manifest["artifact_sha256"]
            self.assertEqual(len(artifacts), 87)
            actual = {path.relative_to(output).as_posix(): entry.digest_file(path)
                      for path in output.rglob("*") if path.is_file()}
            del actual["manifest.json"]
            self.assertEqual(artifacts, actual)
            for relative in artifacts:
                if not relative.endswith("/manifest.json"):
                    continue
                path = output / relative
                path_manifest, _ = entry.read_record(path, artifacts[relative])
                for name, pin in path_manifest["artifact_sha256"].items():
                    self.assertEqual(artifacts[(path.parent / name).relative_to(output).as_posix()], pin)

    def test_staging_verifier_rejects_missing_extra_and_rewritten_entries(self):
        for change in ("missing", "extra", "rewritten"):
            with self.subTest(change=change), TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                manifest = root / "runs" / "manifest.json"
                manifest.parent.mkdir()
                manifest.write_bytes(b"original")
                expected = {"runs/manifest.json": entry.digest_file(manifest)}
                entry._verify_staged_publication(root, expected)
                if change == "missing":
                    manifest.unlink()
                elif change == "extra":
                    (root / "unexpected.csv").write_bytes(b"new")
                else:
                    manifest.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "Staged Top 50"):
                    entry._verify_staged_publication(root, expected)
