"""Only synthetic inputs exercise the Phase 14 fixed execution path."""

import contextlib
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES
from portfolio_fe.models import MODEL_GRIDS
from portfolio_fe.pipeline import read_json
from portfolio_fe.synthetic import demo_config

from pre_oos_audit.fixed_batch import (
    FEATURE_META,
    KEY,
    WORKFLOW_MODELS,
    FixedBatch,
    _features,
    _forecast_panel,
    fit_model,
    main,
    read_raw_training,
)
from pre_oos_audit.score_fixed import _outcome_panel, score
from pre_oos_audit.tests.test_authorization_14b import SyntheticReview


def synthetic_panel(config):
    rng = np.random.default_rng(config.seed)
    schedule = pd.DataFrame({
        "signal_date": pd.date_range(config.train_start, "2021-05-01", freq="BME"),
    })
    schedule["entry_date"] = schedule.signal_date + pd.offsets.BDay()
    schedule["exit_date"] = schedule.entry_date.shift(-1)
    panel = schedule.iloc[:-1].merge(pd.DataFrame({"permno": [10001, 10002, 10003, 10004]}), how="cross")
    panel["eligible"] = True
    panel["label_known_date"] = panel.exit_date
    panel["rank_known_date"] = panel.exit_date
    panel["forward_return"] = panel.permno.mod(10).div(100)
    panel["target_rank"] = panel.permno.mod(10).sub(1).div(3)
    panel["holding_return"] = panel.forward_return
    panel["entry_executable"] = True
    panel["exit_executable"] = True
    factors = [*FEATURES, "bm_z", "ep_z"]
    panel[factors] = rng.normal(size=(len(panel), len(factors)))
    return panel, schedule


class FixedBatchTests(unittest.TestCase):
    def test_live_cli_rejects_absent_approval_before_any_run(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "attempt"
            with self.assertRaisesRegex(FileNotFoundError, "01 approval"):
                main(["fit_fixed", "--authorization", str(path / "approval.json"), "--run", str(path)])
            self.assertFalse(path.exists())

    def test_review_receipt_binds_sources_results_and_action(self):
        with TemporaryDirectory() as temp:
            fixture = SyntheticReview(Path(temp))
            fixture.receipt["technical_readiness"]["replay"] = "BLOCKED"
            fixture.grant("fit_fixed", "replay")
            fixture.authorize()
            with self.assertRaisesRegex(ValueError, "does not designate"):
                fixture.authorize("replay")
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                fixture.authorize("predict_fixed")
            original = fixture.evidence.read_bytes()
            fixture.evidence.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "review artifact changed"):
                fixture.authorize()
            fixture.evidence.write_bytes(original)
            fixture.source.write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reviewed source changed"):
                fixture.authorize()

    def test_bounded_loader_includes_initial_gap_and_excludes_later_outcomes(self):
        config = demo_config()
        panel, _ = synthetic_panel(config)
        columns = ["permno", "signal_date", *[name for name in panel if name not in KEY]]
        panel = panel.loc[:, columns].copy()
        panel["target_rank"] = panel.target_rank.astype(object)
        panel.loc[panel.signal_date.dt.to_period("M").gt(config.validation_end), "target_rank"] = (
            "this-OOS-label-must-not-be-parsed"
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "panel.csv"
            panel.to_csv(path, index=False)
            train = read_raw_training(path, config)
        self.assertTrue(train.target_rank.between(0, 1).all())
        self.assertEqual(train.signal_date.max().strftime("%Y-%m"), config.validation_end)
        self.assertIn("2019-03", set(train.signal_date.dt.strftime("%Y-%m")))
        self.assertNotIn("2019-12", set(train.signal_date.dt.strftime("%Y-%m")))

    def test_fit_rejects_out_of_window_rows_before_fitting(self):
        config = demo_config()
        panel, _ = synthetic_panel(config)
        with self.assertRaisesRegex(ValueError, "inadmissible signal month"):
            fit_model(panel, "M3", {"lambda": 0.001}, config)

    def test_scoring_keeps_keys_and_waits_for_entire_monthly_rank(self):
        panel, _ = synthetic_panel(demo_config())
        selected = panel.loc[panel.signal_date.eq(panel.signal_date.min())].copy()
        cutoff = selected.exit_date.iloc[0]
        index = selected.index[-1]
        selected.loc[index, "label_known_date"] = cutoff + pd.Timedelta(days=1)
        selected["rank_known_date"] = selected.label_known_date.max()
        selected["holding_return"] = selected.forward_return
        selected["entry_executable"] = True
        selected["exit_executable"] = True
        selected.loc[index, "holding_return"] = np.nan
        result = _outcome_panel(selected[FEATURE_META], selected, cutoff)
        self.assertEqual(len(result), len(selected))
        self.assertTrue(result.forward_return.isna().all())
        self.assertEqual(result.holding_return.notna().sum(), len(selected) - 1)

    def test_synthetic_fixed_fit_predict_resume_and_corrupt_checkpoint(self):
        config = demo_config()
        panel, schedule = synthetic_panel(config)
        train = panel.loc[panel.signal_date.dt.to_period("M").le(config.validation_end)].copy()
        test = panel.loc[panel.signal_date.dt.to_period("M").between(config.test_start, config.test_end)].copy()
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(StringIO()):
            root = Path(temp)
            prepared = root / "prepared"
            prepared.mkdir()
            columns = ["permno", "signal_date", *[name for name in panel if name not in KEY]]
            panel.loc[:, columns].to_csv(prepared / "panel_full.csv", index=False)
            schedule.to_csv(prepared / "schedule.csv", index=False)
            calendar = pd.bdate_range(config.train_start, "2021-05-07")
            benchmark = root / "benchmark_daily.csv"
            pd.DataFrame({
                "date": calendar, "rf_ret": 0.0001, "sp500_total_ret": 0.0003,
                "mkt_total_ret": 0.0003, "mkt_excess_ret": 0.0002,
            }).to_csv(benchmark, index=False)
            batch = FixedBatch(root / "run", {
                "review_receipt_sha256": "synthetic-review", "authorization_sha256": "synthetic-approval",
            }, root=root)
            batch.__dict__["workflows"] = {
                name: SimpleNamespace(
                    config=config, prepared=prepared, prepared_sha256=f"{name}-prepared",
                    selection_sha256=f"{name}-selection",
                    input_sha256={"benchmark_daily": "synthetic"},
                    params={model: MODEL_GRIDS[EXPERIMENTS[model].model_kind][0] for model in models},
                )
                for name, models in WORKFLOW_MODELS.items()
            }
            batch.__dict__["raw_training"] = train
            batch.__dict__["valuation_training"] = train
            batch.__dict__["sources"] = (None, benchmark, {"raw_panel_sha256": "synthetic"})
            batch.__dict__["schedule"] = schedule
            full = _forecast_panel(test, config, schedule, FEATURES)
            valuation = _forecast_panel(test, config, schedule, _features("V4"))
            batch._test_features = lambda: {"full": full, "valuation": valuation}
            batch.fit_fixed()
            model_pca = pd.read_csv(batch.run / "fits/M3/pca_diagnostics.csv")
            self.assertGreaterEqual(model_pca.loc[model_pca.retained, "cumulative_variance_ratio"].max(), 0.9)
            checked = batch._fit_artifacts()
            self.assertEqual(len(checked), 12)
            fit_hashes = {name: file_sha256(path / "manifest.json") for name, path in checked.items()}
            batch.fit_fixed()
            self.assertEqual(fit_hashes, {name: file_sha256(path / "manifest.json") for name, path in checked.items()})
            batch.predict_fixed()
            prediction_dir = batch.run / "predictions"
            manifest = read_json(prediction_dir / "manifest.json")
            forecasts = pd.read_csv(prediction_dir / "predictions.csv")
            self.assertEqual(set(forecasts.model_id), set(EXPERIMENTS))
            self.assertEqual(len(forecasts), 12 * len(test))
            self.assertEqual(list(pd.read_csv(prediction_dir / "valuation_pool.csv")), FEATURE_META)
            self.assertTrue(forecasts.split.eq("test").all())
            self.assertEqual(manifest["predictions_sha256"], file_sha256(prediction_dir / "predictions.csv"))
            batch.predict_fixed()
            self.assertEqual(manifest, read_json(prediction_dir / "manifest.json"))
            score(batch)
            assessment = batch.run / "forecast_evaluation"
            self.assertEqual(len(pd.read_csv(assessment / "prediction_summary.csv")), 12)
            self.assertEqual(len(pd.read_csv(assessment / "paired_rank_ic_summary.csv")), 6)
            for path in assessment.glob("*.csv"):
                with path.open(newline="", encoding="utf-8") as source:
                    header = next(csv.reader(source))
                self.assertEqual(len(header), len(set(header)), path.name)
            prior = pd.read_csv(assessment / "paired_rank_ic_monthly.csv")
            registered = pd.read_csv(assessment / "preregistered_rank_ic_monthly.csv")
            columns = ["candidate", "baseline", "candidate_id", "baseline_id", "difference"]
            pd.testing.assert_frame_equal(
                prior.rename(columns={"rank_ic_difference": "difference"})[columns],
                registered.loc[registered.family.isin(["H2", "H3"]), columns].reset_index(drop=True),
                check_exact=True,
            )
            score_hash = file_sha256(assessment / "manifest.json")
            score(batch)
            self.assertEqual(score_hash, file_sha256(assessment / "manifest.json"))
            (batch.run / "fits/M1/model.joblib").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Artifact changed"):
                batch.predict_fixed()


if __name__ == "__main__":
    unittest.main()
