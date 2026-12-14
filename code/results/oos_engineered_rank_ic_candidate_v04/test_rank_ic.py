"""Synthetic checks for the full-pool Engineered 8 Rank IC candidate."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

from portfolio_fe.metrics import FORECAST_KEYS
from portfolio_fe.models import PREDICTION_COLUMNS
from portfolio_fe.oos_evaluation import formal_rank_ic
from pre_oos_audit.leakage import LABEL_COLUMNS
from pre_oos_audit.score_fixed import _outcome_panel

from . import rank_ic


PAIR_IDS = (("E1", "M1"), ("E2", "M2"), ("E3", "M5"))
CUTOFF = pd.Timestamp("2025-12-31")
FIT_DATE = pd.Timestamp("2020-01-31")


class EngineeredRankICFixture:
    """Provision matching synthetic keys, forecasts and independently generated Raw IC."""

    def __init__(self):
        signals = pd.date_range("2020-01-31", periods=9, freq="ME")
        entries = signals + pd.offsets.BusinessDay()
        self.schedule = pd.DataFrame({
            "signal_date": signals[:-1], "entry_date": entries[:-1], "exit_date": entries[1:],
        })
        securities = pd.DataFrame({"permno": [10001, 10002, 10003, 10004, 10005]})
        universe = self.schedule.merge(securities, how="cross")
        self.pool = universe.assign(eligible=True)
        positions = universe.groupby("signal_date").cumcount()
        self.labels = universe.assign(
            target_rank=positions / (len(securities) - 1),
            forward_return=(positions - 2) / 100,
            holding_return=99.0,
            label_known_date=universe.exit_date,
            rank_known_date=universe.exit_date,
            entry_executable=True,
            exit_executable=True,
            label_status="verified",
        )[[*FORECAST_KEYS, *LABEL_COLUMNS, "label_status"]]
        # Ties in the first engineered month are deliberate. Later months vary
        # so that a paired HAC interval can be checked against an independent calculation.
        profile = np.asarray([
            [1, 2, 2, 4, 5], [1, 3, 2, 4, 5], [2, 1, 3, 5, 4], [1, 2, 5, 4, 3],
            [2, 1, 5, 3, 4], [4, 2, 3, 1, 5], [4, 3, 2, 1, 5], [3, 4, 2, 1, 5],
        ], dtype=float).ravel()
        self.engineered = self._forecasts(universe, {e: profile for e, _ in PAIR_IDS})
        self.raw = self._forecasts(universe, {m: (positions + 1) for _, m in PAIR_IDS})

    @staticmethod
    def _forecasts(universe, models):
        return pd.concat([
            universe.loc[:, FORECAST_KEYS].assign(
                model_id=model, training_scheme="fixed", prediction=np.asarray(values, dtype=float),
                split="test", fit_date=FIT_DATE,
            ).loc[:, PREDICTION_COLUMNS]
            for model, values in models.items()
        ], ignore_index=True)

    def raw_monthly(self):
        pool = _outcome_panel(self.pool, self.labels, CUTOFF)
        monthly, _ = formal_rank_ic(self.raw, pool, self.schedule, lags=3)
        return monthly.assign(pool="full")

    def late_rank(self, month, days):
        rows = self.labels.signal_date.eq(month)
        latest = CUTOFF + pd.Timedelta(days=days)
        self.labels.loc[rows, "rank_known_date"] = latest
        self.labels.loc[rows & self.labels.permno.eq(10005), "label_known_date"] = latest

    @staticmethod
    def omit_month(frame, month):
        return frame.loc[frame.signal_date.ne(month)].copy()



class EngineeredRankICTests(TestCase):
    def setUp(self):
        self.fixture = EngineeredRankICFixture()
        self.expected = {"prediction_rows": 40, "mature_labels": 40, "excluded_labels": 0, "valid_months": 8}

    def run_evaluation(self, **overrides):
        f = self.fixture
        frames = {
            "engineered": f.engineered,
            "raw": f.raw,
            "pool": f.pool,
            "outcomes": f.labels,
            "schedule": f.schedule,
        }
        archive = overrides.pop("raw_archive", None)
        if archive is None:
            archive = f.raw_monthly()
        frames.update(overrides)
        return rank_ic.evaluate_frames(
            **frames, raw_archive=archive, cutoff=CUTOFF, expected=self.expected,
        )

    def test_ties_use_average_rank_and_mean_is_unweighted_across_monthly_ics(self):
        f = self.fixture
        month = f.schedule.signal_date.iloc[0]
        unranked = f.labels.signal_date.eq(month) & f.labels.permno.eq(10005)
        f.labels.loc[unranked, "target_rank"] = np.nan
        f.labels.loc[unranked, "rank_known_date"] = pd.NaT
        self.expected.update(mature_labels=39, excluded_labels=1)
        outputs = self.run_evaluation()
        monthly = outputs["monthly_rank_ic.csv"]
        expected_ic = []
        for signal, group in f.engineered.query('model_id == "E1"').groupby("signal_date"):
            outcomes = f.labels.loc[f.labels.signal_date.eq(signal)]
            cases = group.merge(outcomes, on=FORECAST_KEYS, validate="one_to_one")
            cases = cases.loc[cases.target_rank.notna()]
            expected_ic.append(spearmanr(cases.prediction, cases.forward_return).statistic)
        summary = outputs["model_rank_ic_summary.csv"].set_index("model_id")
        np.testing.assert_allclose(
            monthly.loc[monthly.model_id.eq("E1")].sort_values("signal_date").rank_ic,
            expected_ic,
        )
        self.assertAlmostEqual(summary.at["E1", "rank_ic_mean"], np.mean(expected_ic))
        self.assertNotAlmostEqual(summary.at["E1", "rank_ic_mean"], np.average(expected_ic, weights=[4] + [5] * 7))
        np.testing.assert_allclose(summary.rank_ic_mean, np.mean(expected_ic))
        self.assertTrue(summary.label_rows.eq(39).all())
        self.assertTrue(summary.excluded_rows.eq(1).all())
        self.assertTrue(summary.rank_ic_months.eq(8).all())
        self.assertEqual(set(summary.index), {"E1", "E2", "E3"})
        pairs = outputs["paired_rank_ic_monthly.csv"]
        self.assertEqual(len(pairs), 24)
        self.assertEqual(set(pairs[["engineered_model", "raw_model"]].itertuples(index=False, name=None)), set(PAIR_IDS))
        differences = pairs.query('engineered_model == "E1"').sort_values("signal_date").rank_ic_difference
        np.testing.assert_allclose(differences, np.asarray(expected_ic) - 1)

    def test_equality_at_cutoff_is_admitted_and_late_rank_blocks_earlier_security_labels(self):
        f = self.fixture
        equality_month, late_month = f.schedule.signal_date.iloc[:2]
        f.late_rank(equality_month, days=0)
        f.late_rank(late_month, days=1)
        self.expected.update(mature_labels=35, excluded_labels=5, valid_months=7)
        outputs = self.run_evaluation()
        result = outputs["monthly_rank_ic.csv"].query('model_id == "E1"').set_index("signal_date")
        self.assertEqual(result.at[equality_month, "rank_ic_observations"], 5)
        self.assertEqual(result.at[equality_month, "status"], "ok")
        self.assertEqual(result.at[late_month, "rank_ic_observations"], 0)
        self.assertEqual(result.at[late_month, "status"], "insufficient_pairs")
        self.assertTrue(np.isnan(result.at[late_month, "rank_ic"]))
        self.assertTrue(outputs["model_rank_ic_summary.csv"].label_rows.eq(35).all())
        self.assertTrue(outputs["model_rank_ic_summary.csv"].excluded_rows.eq(5).all())
        self.assertTrue(outputs["paired_rank_ic_summary.csv"].common_months.eq(7).all())

    def test_missing_rank_excludes_security_even_if_return_is_present(self):
        f = self.fixture
        month = f.schedule.signal_date.iloc[0]
        unranked = f.labels.signal_date.eq(month) & f.labels.permno.eq(10001)
        f.labels.loc[unranked, "target_rank"] = np.nan
        f.labels.loc[unranked, "rank_known_date"] = pd.NaT
        f.labels.loc[unranked, "label_status"] = "synthetic_rank_unavailable"
        self.expected.update(mature_labels=39, excluded_labels=1)
        outputs = self.run_evaluation()
        result = outputs["monthly_rank_ic.csv"].query('model_id == "E1"').set_index("signal_date")
        self.assertEqual(result.at[month, "prediction_rows"], 5)
        self.assertEqual(result.at[month, "rank_ic_observations"], 4)
        self.assertTrue(outputs["model_rank_ic_summary.csv"].excluded_rows.eq(1).all())

    def test_scheduled_exit_after_cutoff_excludes_every_security_in_that_month(self):
        f = self.fixture
        month = f.schedule.signal_date.iloc[-1]
        after_cutoff = CUTOFF + pd.Timedelta(days=1)
        for frame in (f.schedule, f.pool):
            frame.loc[frame.signal_date.eq(month), "exit_date"] = after_cutoff
        f.labels.loc[f.labels.signal_date.eq(month), ["label_known_date", "rank_known_date"]] = after_cutoff
        self.expected.update(mature_labels=35, excluded_labels=5, valid_months=7)
        outputs = self.run_evaluation()
        e_monthly = outputs["monthly_rank_ic.csv"]
        last_month = e_monthly.loc[e_monthly.signal_date.eq(month)]
        self.assertTrue(last_month.rank_ic_observations.eq(0).all())
        self.assertTrue(last_month.rank_ic.isna().all())
        self.assertTrue(outputs["label_exclusions.csv"].exclusion_reason.eq("exit_after_cutoff").all())

    def test_constant_prediction_month_is_undefined_and_only_drops_that_pair_month(self):
        f = self.fixture
        month = f.schedule.signal_date.iloc[3]
        f.engineered.loc[f.engineered.model_id.eq("E2") & f.engineered.signal_date.eq(month), "prediction"] = 3.0
        outputs = self.run_evaluation()
        month_rows = outputs["paired_rank_ic_monthly.csv"].query('engineered_model == "E2"')
        comparison = month_rows.set_index("signal_date").loc[month]
        self.assertEqual(comparison.engineered_status, "constant_prediction")
        self.assertEqual(comparison.raw_status, "ok")
        self.assertFalse(comparison.common_month)
        self.assertTrue(np.isnan(comparison.rank_ic_difference))
        summary = outputs["paired_rank_ic_summary.csv"].set_index("engineered_model")
        self.assertEqual(summary.common_months.to_dict(), {"E1": 8, "E2": 7, "E3": 8})
        self.assertTrue(outputs["model_rank_ic_summary.csv"].label_rows.eq(40).all())

    def test_forecast_duplicates_in_either_model_family_are_rejected(self):
        for arm in ("engineered", "raw"):
            with self.subTest(arm=arm):
                forecasts = getattr(self.fixture, arm)
                duplicate = pd.concat([forecasts, forecasts.iloc[[0]]], ignore_index=True)
                with self.assertRaises(ValueError):
                    self.run_evaluation(**{arm: duplicate})

    def test_equal_size_but_inconsistent_stock_month_keys_are_rejected(self):
        for arm in ("engineered", "raw"):
            with self.subTest(arm=arm):
                forecasts = getattr(self.fixture, arm).copy()
                forecasts.loc[0, "permno"] = 10099
                with self.assertRaises(ValueError):
                    self.run_evaluation(**{arm: forecasts})

    def test_duplicate_outcomes_and_missing_outcome_key_are_rejected(self):
        labels = self.fixture.labels
        for outcomes in (pd.concat([labels, labels.iloc[[0]]], ignore_index=True), labels.iloc[1:]):
            with self.subTest(rows=len(outcomes)), self.assertRaises(ValueError):
                self.run_evaluation(outcomes=outcomes)

    def test_entire_missing_forecast_month_is_rejected_in_the_sealed_universe(self):
        f = self.fixture
        missing_month = f.schedule.signal_date.iloc[2]
        with self.assertRaises(ValueError):
            self.run_evaluation(engineered=f.omit_month(f.engineered, missing_month))

    def test_raw_archive_checks_correlation_maturity_fingerprint_and_month_coverage(self):
        f = self.fixture
        archive = f.raw_monthly()
        wrong_score = archive.copy()
        wrong_score.loc[0, "rank_ic"] = 0.5
        wrong_sample = archive.copy()
        wrong_sample.loc[0, "mature_sample_sha256"] = "f" * 64
        missing_month = archive.drop(index=0)
        for tag, candidate in (("score", wrong_score), ("sample", wrong_sample), ("month", missing_month)):
            with self.subTest(change=tag), self.assertRaises(ValueError):
                self.run_evaluation(raw_archive=candidate)

    def test_maturity_date_changes_disagree_with_archive_even_if_counts_and_ic_match(self):
        f = self.fixture
        archive = f.raw_monthly()
        month = f.schedule.signal_date.iloc[1]
        f.late_rank(month, days=0)
        current = f.raw_monthly()
        np.testing.assert_allclose(archive.rank_ic, current.rank_ic)
        self.assertEqual(archive.label_rows.tolist(), current.label_rows.tolist())
        self.assertFalse(archive.mature_sample_sha256.equals(current.mature_sample_sha256))
        with self.assertRaises(ValueError):
            self.run_evaluation(raw_archive=archive)

    def test_non_synchronous_rank_maturity_is_rejected(self):
        f = self.fixture
        archive = f.raw_monthly()
        f.labels.loc[0, "rank_known_date"] += pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            self.run_evaluation(raw_archive=archive)

    def test_pairing_preserves_calendar_gaps_and_matches_an_independent_hac3_interval(self):
        f = self.fixture
        monthly = self.run_evaluation()["monthly_rank_ic.csv"]
        raw_monthly = f.raw_monthly()
        missed_e, missed_raw = f.schedule.signal_date.iloc[[1, 4]]
        monthly = monthly.loc[~(monthly.model_id.eq("E1") & monthly.signal_date.eq(missed_e))]
        raw_monthly = raw_monthly.loc[~(raw_monthly.model_id.eq("M1") & raw_monthly.signal_date.eq(missed_raw))]
        episode, summary = rank_ic.pair_months(monthly, raw_monthly, f.schedule)
        pair = episode.query('engineered_model == "E1"').sort_values("signal_date")
        self.assertEqual(pair.common_month.tolist(), [True, False, True, True, False, True, True, True])
        self.assertEqual(pair.set_index("signal_date").at[missed_e, "engineered_status"], "missing_month")
        self.assertEqual(pair.set_index("signal_date").at[missed_raw, "raw_status"], "missing_month")
        self.assertTrue(pair.loc[~pair.common_month, "rank_ic_difference"].isna().all())

        observed = pair.loc[pair.common_month, "rank_ic_difference"].to_numpy()
        positions = np.flatnonzero(pair.common_month.to_numpy())
        mean = observed.mean()
        residual = dict(zip(positions, observed - mean))
        sum_squares = sum(x * x for x in residual.values())
        for i, left in residual.items():
            for j, right in residual.items():
                lag = j - i
                if 1 <= lag <= 3:
                    sum_squares += 2 * (1 - lag / 4) * left * right
        expected_se = np.sqrt(sum_squares) / len(observed)
        width = student_t.ppf(0.975, len(observed) - 1) * expected_se
        stats = summary.set_index("engineered_model").loc["E1"]
        self.assertEqual(stats.common_months, len(observed))
        self.assertAlmostEqual(stats.mean_difference, mean)
        self.assertAlmostEqual(stats.hac_se, expected_se)
        self.assertAlmostEqual(stats.ci95_lower, mean - width)
        self.assertAlmostEqual(stats.ci95_upper, mean + width)



class EngineeredRankICApprovalTests(TestCase):
    """Run the authorization gate without opening any project input."""

    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.output = rank_ic.RELEASE_DIR / "e_01_forecast_evaluation"
        self.approval = rank_ic.CANDIDATE_DIR / "approvals" / "synthetic.json"
        self.review = rank_ic.CANDIDATE_DIR / "reviews" / "synthetic.json"
        for path in (self.approval, self.review):
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        self.binding = {"outcome_panel": "synthetic", "output_dir": self.output.as_posix()}
        self.spec = {"output_dir": self.output.as_posix(), "outcome_cutoff": CUTOFF.date().isoformat()}
        spec_patch = patch.object(rank_ic, "specification", return_value=(self.spec, "synthetic"))
        spec_patch.start()
        self.addCleanup(spec_patch.stop)

    def issue_records(self, *, action="score_fixed"):
        review = rank_ic.expected_record("review_engineered_fixed_rank_ic", "06", "passed", self.binding)
        authorized = rank_ic.expected_record("authorize_engineered_fixed_rank_ic", "01", "active", self.binding)
        authorized["actions"] = [action]
        self.write_record(self.review, review)
        authorized.update(
            approval_id="synthetic-only",
            output_dir=self.output.as_posix(),
            review_sha256=self.digest(self.root / self.review),
        )
        self.write_record(self.approval, authorized)
        return self.digest(self.root / self.approval)

    def write_record(self, path, value):
        (self.root / path).write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    def execute(self, digest):
        return rank_ic.execute(
            self.root, output=self.output, approval=self.approval, approval_sha256=digest, review=self.review,
        )

    def test_prediction_authorization_cannot_open_score_inputs(self):
        digest = self.issue_records(action="predict_fixed")
        with patch.object(rank_ic, "_audit") as audit, patch.object(rank_ic, "_read_inputs") as read_inputs:
            with self.assertRaisesRegex(ValueError, "scoring action"):
                self.execute(digest)
        audit.assert_not_called()
        read_inputs.assert_not_called()
        self.assertFalse((self.root / self.output).exists())

    def test_mismatched_scoring_binding_cannot_open_score_inputs(self):
        digest = self.issue_records()
        with patch.object(rank_ic, "_audit", return_value={"outcome_panel": "wrong"}):
            with patch.object(rank_ic, "_read_inputs") as read_inputs:
                with self.assertRaisesRegex(ValueError, "scoring binding"):
                    self.execute(digest)
        read_inputs.assert_not_called()
        self.assertFalse((self.root / self.output).exists())

    def test_authorized_synthetic_cli_seals_only_score_outputs(self):
        digest = self.issue_records()
        f = EngineeredRankICFixture()
        frames = (f.engineered, f.raw, f.pool, f.labels, f.schedule, f.raw_monthly())
        with (
            patch.object(rank_ic, "ROOT", self.root),
            patch.object(rank_ic, "_audit", return_value=self.binding),
            patch.object(rank_ic, "_read_inputs", return_value=frames) as read_inputs,
            patch.object(rank_ic, "_verify_input_files"),
            redirect_stdout(StringIO()) as stdout,
        ):
            rank_ic.main([
                "evaluate-forecasts", "--output", str(self.output),
                "--approval", str(self.approval), "--approval-sha256", digest, "--review", str(self.review),
            ])
        read_inputs.assert_called_once_with(self.root, self.spec)
        result = json.loads(stdout.getvalue())
        run = self.root / self.output
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(result["manifest_sha256"], self.digest(run / "manifest.json"))
        self.assertEqual(set(manifest["artifact_sha256"]), {
            "monthly_rank_ic.csv", "model_rank_ic_summary.csv", "paired_rank_ic_monthly.csv",
            "paired_rank_ic_summary.csv", "label_reconciliation.csv", "label_exclusions.csv",
        })
        self.assertEqual(result["artifact_sha256"], manifest["artifact_sha256"])
        self.assertEqual({path.name for path in run.iterdir()}, set(manifest["artifact_sha256"]) | {"manifest.json"})
        for name, digest in manifest["artifact_sha256"].items():
            self.assertEqual(digest, self.digest(run / name))
        summary = pd.read_csv(run / "model_rank_ic_summary.csv")
        self.assertEqual(set(summary.model_id), {"E1", "E2", "E3"})
        self.assertTrue(summary.rank_ic_months.eq(8).all())
        self.assertTrue(summary.delta_mature_labels.eq(40 - rank_ic.EXPECTED["mature_labels"]).all())

