"""Exercise M1–M6 authorization and execution wiring on synthetic inputs only."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from portfolio_fe.backtest import run_backtest
from portfolio_fe.config import EXPERIMENTS, assign_split
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES
from portfolio_fe.models import MODEL_GRIDS
from portfolio_fe.oos_evaluation import IC_FINGERPRINTS
from portfolio_fe.pipeline import read_json, write_json
from portfolio_fe.synthetic import demo_config
from portfolio_fe.settlement_v2 import formal_engine

from pre_oos_audit.authorization import ACTIONS, fixed_models, frozen_input_paths, reviewed_source_paths
from pre_oos_audit.fixed_batch import KEY, FixedBatch, _forecast_panel
from pre_oos_audit.replay import built_passive, validated_targets
from pre_oos_audit.replay_reporting import write_formal_summary
from pre_oos_audit.score_fixed import score
from pre_oos_audit.tests.test_authorization_14b import SyntheticReview
from pre_oos_audit.tests.test_fixed_batch import synthetic_panel
from pre_oos_audit.tests.test_replay import DATES, SCHEDULE, market


CORE = ("M1", "M2", "M3", "M4", "M5", "M6")


class CoreScopeTests(unittest.TestCase):
    def test_parallel_snapshot_source_is_not_part_of_formal_runtime_or_lineage(self):
        with TemporaryDirectory() as tmp:
            fixture = SyntheticReview(Path(tmp))
            snapshot = fixture.source.with_name("snapshot_pit_independent.py")
            snapshot.write_text("# independent line\n", encoding="utf-8")
            fixture.grant("fit_fixed")
            first = fixture.authorize()["forecast_lineage_sha256"]
            self.assertNotIn(snapshot, reviewed_source_paths(fixture.root))
            snapshot.write_text("# unrelated update\n", encoding="utf-8")
            self.assertEqual(fixture.authorize()["forecast_lineage_sha256"], first)
            runtime = FixedBatch(fixture.run, fixture.authorize()).current_runtime["source_sha256"]
            self.assertIn("pipeline.py", runtime)
            self.assertTrue(all(not name.startswith("snapshot_pit_") for name in runtime))

    def test_core_approval_checks_exact_actions_scope_and_independent_review(self):
        self.assertEqual(fixed_models("core_only"), CORE)
        with TemporaryDirectory() as tmp:
            fixture = SyntheticReview(Path(tmp))
            base_request = fixture.request
            fixture.request = lambda action: {
                **base_request(action), "model_scope": "core_only",
                "models": base_request(action)["models"] if action in {"annual", "replay_rank_weight"} else CORE,
            }
            fixture.approval["model_scope"] = "core_only"
            fixture.receipt["input_sha256"] = fixture.hashes([*frozen_input_paths(fixture.root, "core_only"), fixture.overlay])
            self.assertSetEqual(set(frozen_input_paths(fixture.root)) - set(frozen_input_paths(fixture.root, "core_only")),
                                {path for path in frozen_input_paths(fixture.root)
                                 if any(name in path.as_posix() for name in ("valuation_validation_v04", "fundamental_features_v04"))})
            fixture.grant(*sorted(ACTIONS))
            with self.assertRaisesRegex(ValueError, "independent receipt"):
                fixture.authorize()
            fixture.receipt["model_scopes"] = {action: ["core_only"] for action in ACTIONS}
            fixture.seal()
            lineages = {fixture.authorize(action)["forecast_lineage_sha256"] for action in ACTIONS}
            self.assertEqual(len(lineages), 1)
            with self.assertRaisesRegex(ValueError, "approved batch model scope"):
                fixture.authorize(model_scope="full", models=tuple(EXPERIMENTS))
            for models in (CORE[:-1], (*CORE, "V1"), tuple(EXPERIMENTS)):
                with self.subTest(models=models), self.assertRaisesRegex(ValueError, "approved and frozen"):
                    fixture.authorize(models=models)
            fixture.approval["model_scope"] = "full"
            fixture.approval["action_scopes"]["fit_fixed"]["models"] = list(EXPERIMENTS)
            fixture.seal()
            with self.assertRaisesRegex(ValueError, "independent receipt"):
                fixture.authorize(model_scope="full", models=tuple(EXPERIMENTS))

    def test_synthetic_core_fit_forecast_score_resume_without_ordinary_sources(self):
        cfg = demo_config()
        panel, schedule = synthetic_panel(cfg)
        panel["split"] = assign_split(panel.signal_date, cfg)
        months = panel.signal_date.dt.to_period("M")
        train = panel.loc[months.le(cfg.validation_end)].copy()
        test = panel.loc[months.between(cfg.test_start, cfg.test_end)].copy()
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            prepared = root / "prepared"
            prepared.mkdir()
            panel.loc[:, ["permno", "signal_date", *[name for name in panel if name not in KEY]]].to_csv(
                prepared / "panel_full.csv", index=False,
            )
            schedule.to_csv(prepared / "schedule.csv", index=False)
            benchmark = root / "benchmark_daily.csv"
            pd.DataFrame({"date": pd.bdate_range(cfg.train_start, "2021-05-07"), "rf_ret": .0001,
                          "sp500_total_ret": .0003, "mkt_total_ret": .0003, "mkt_excess_ret": .0002}).to_csv(
                benchmark, index=False,
            )
            approved = {"model_scope": "core_only", "review_receipt_sha256": "synthetic-review",
                        "authorization_sha256": "synthetic-approval"}
            batch = FixedBatch(root / "run", approved, root=root)
            batch.__dict__["workflows"] = {name: SimpleNamespace(
                config=cfg, prepared=prepared, prepared_sha256=f"{name}-prepared",
                selection_sha256=f"{name}-selection", input_sha256={"benchmark_daily": "synthetic"},
                params={model: MODEL_GRIDS[EXPERIMENTS[model].model_kind][0] for model in models},
            ) for name, models in batch.workflow_models.items()}
            batch.__dict__["raw_training"] = train
            batch.__dict__["sources"] = (None, benchmark, {"raw_panel_sha256": "synthetic"})
            batch.__dict__["schedule"] = schedule
            with patch("pre_oos_audit.leakage.load_ordinary_test_features", side_effect=AssertionError("read V")):
                self.assertEqual(set(batch._test_features()), {"full"})
                batch.fit_fixed()
                batch.predict_fixed()
                score(batch)
            self.assertEqual(set(batch._fit_artifacts()), set(CORE))
            forecast = batch.run / "predictions"
            self.assertEqual({file.name for file in forecast.iterdir()}, {"manifest.json", "predictions.csv"})
            manifest = read_json(forecast / "manifest.json")
            self.assertEqual(manifest["model_scope"], "core_only")
            self.assertEqual(set(manifest["workflows"]), {"rui_raw", "xinshu_pca"})
            self.assertEqual(len(pd.read_csv(forecast / "predictions.csv")), len(CORE) * len(test))
            scored = batch.run / "forecast_evaluation" / "preregistered_rank_ic_summary.csv"
            pairs = pd.read_csv(scored)
            self.assertEqual(pairs.availability_status.value_counts().to_dict(),
                             {"in_scope": 9, "deferred_model_cohort": 9})
            self.assertTrue(pairs.holm_pooled_p.isna().all())
            before = file_sha256(scored)
            batch.fit_fixed()
            batch.predict_fixed()
            score(batch)
            self.assertEqual(file_sha256(scored), before)
            (forecast / "valuation_pool.csv").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint files"):
                batch.predict_fixed()
            with self.assertRaisesRegex(ValueError, "separate batch"):
                FixedBatch(batch.run, {**approved, "model_scope": "full"}, root=root)._check_fit_scope()

    def test_core_replay_targets_keep_only_full_pool_and_rank_appendix_models(self):
        pool = pd.MultiIndex.from_product([SCHEDULE.signal_date, range(1, 56)],
                                          names=KEY).to_frame(index=False)
        forecasts = pd.concat([pool.assign(model_id=model, split="test", training_scheme="fixed",
                                            fit_date=DATES[0], prediction=0.0) for model in CORE], ignore_index=True)
        equal = validated_targets(forecasts, pool, None, SCHEDULE, DATES[0], model_scope="core_only")
        rank = validated_targets(forecasts, pool, None, SCHEDULE, DATES[0], model_scope="core_only", weighting_scheme="rank")
        self.assertEqual(set(equal), {*CORE, "EW"})
        self.assertEqual(set(rank), {"M1", "M2", "M5"})
        for model, targets in rank.items():
            pd.testing.assert_frame_equal(targets[KEY], equal[model][KEY])
            self.assertEqual(targets.loc[targets.signal_date.eq(DATES[0]), "permno"].tolist(), list(range(1, 51)))
        with self.assertRaisesRegex(ValueError, "valuation pool"):
            validated_targets(forecasts, pool, pool, SCHEDULE, DATES[0], model_scope="core_only")
        with self.assertRaisesRegex(ValueError, "model IDs"):
            validated_targets(forecasts.assign(model_id="V1"), pool, None, SCHEDULE, DATES[0], model_scope="core_only")

    def test_core_replay_report_retains_deferred_pairs_and_skips_valuation_paths(self):
        raw_market = market()
        daily_template = raw_market.daily.loc[raw_market.daily.permno.eq(1)].drop(columns="permno")
        raw_market.daily = pd.concat([daily_template.assign(permno=p) for p in range(1, 56)], ignore_index=True)
        pool = pd.MultiIndex.from_product([SCHEDULE.signal_date, range(1, 56)], names=KEY).to_frame(index=False)
        forecasts = pd.concat([pool.assign(model_id=m, split="test", training_scheme="fixed",
                                           fit_date=DATES[0], prediction=pool.permno) for m in CORE], ignore_index=True)
        targets = validated_targets(forecasts, pool, None, SCHEDULE, DATES[0], model_scope="core_only")
        engine = formal_engine(raw_market, {"policy_version": "phase14b_settlement_v2", "event_controls": [],
                                            "approved_generic_estimates": []}, mode="strict_v1")
        rank_ic = pd.concat([SCHEDULE.assign(model_id=m, rank_ic=.1, status="ok",
                                           **{key: "synthetic-full" for key in IC_FINGERPRINTS}) for m in CORE])
        exposures = pool.assign(ff12="synthetic", signal_market_cap_usd=100_000, raw_beta_252d=1.0)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            records = []
            for model, target in targets.items():
                result = run_backtest(target, SCHEDULE, engine, cost_bps=5)
                folder = out / model
                folder.mkdir()
                for name, frame in (("daily", result.daily), ("monthly", result.monthly), ("holdings", result.holdings),
                                    ("trades_and_events", result.ledger), ("targets", target)):
                    frame.to_csv(folder / f"{name}.csv", index=False)
                records.append((model, 5, "strict", folder, {"verified_months": 2}))
            write_formal_summary(out, records, *built_passive(raw_market.benchmark, SCHEDULE),
                                 SimpleNamespace(annual_days=252, fallback_delret=-0.3), mode="strict_v1",
                                 weighting="equal", forecasts=forecasts, rank_ic=rank_ic, engine=engine,
                                 equal_records=[], covariates=exposures, model_scope="core_only")
            pairs = pd.read_csv(out / "paired_summary.csv")
            self.assertEqual(pairs.groupby(["endpoint", "availability_status"]).size().tolist(), [9] * 6)
            self.assertTrue(pairs.holm_pooled_p.isna().all())
            metrics = pd.read_csv(out / "verified_prefix_performance.csv")
            self.assertEqual(set(metrics.model_id), {*CORE, "EW", "RF", "SP500_TR"})


if __name__ == "__main__":
    unittest.main()
