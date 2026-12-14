"""Exercise the public stage boundaries with synthetic files on disk."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from portfolio_fe.data import load_market
from portfolio_fe.pipeline import predict, prepare, read_frame, read_json, tune
from portfolio_fe.replay import replay
from portfolio_fe.returns import attach_labels
from portfolio_fe.synthetic import demo_config, write_synthetic_handoff


class PipelineTest(unittest.TestCase):
    def test_synthetic_disk_round_trip(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, ready, tuned, forecast = (root / name for name in ("data", "ready", "tuned", "forecast"))
            write_synthetic_handoff(inputs)
            market = load_market(inputs)
            self.assertEqual(market.universe.siccd.iloc[0], "0100")
            self.assertIn("NA", market.daily.ret_missing_flag.unique())
            prepare(inputs, ready, demo_config(), origin="synthetic")
            full = read_frame(ready / "panel_full.csv")
            valuation = read_frame(ready / "panel_valuation.csv")
            self.assertTrue(valuation.loc[valuation.eligible, "gvkey"].str.len().eq(6).all())
            self.assertTrue(valuation.eligible.le(full.eligible).all())
            failed_entry = full.loc[full.signal_date.eq("2020-01-31") & full.permno.eq(10080)].iloc[0]
            self.assertTrue(failed_entry.eligible)
            self.assertTrue(pd.isna(failed_entry.target_rank))
            tune(ready, tuned, ["M1", "M2", "M3", "V1", "V4"])
            candidates = read_frame(tuned / "validation_scores.csv")
            self.assertTrue(candidates.groupby("model_id").size().eq(8).all())
            self.assertEqual(read_json(tuned / "manifest.json")["repeat_max_abs_diff"]["M2"], 0.0)
            fits = read_frame(tuned / "fit_audit.csv").set_index("model_id")
            self.assertEqual(fits.loc["M1", "sample_sha256"], fits.loc["M3", "sample_sha256"])
            self.assertEqual(fits.loc["V1", "sample_sha256"], fits.loc["V4", "sample_sha256"])

            predict(ready, tuned, forecast, annual=True)
            scores = read_frame(forecast / "predictions.csv")
            self.assertFalse(scores.duplicated(["model_id", "training_scheme", "signal_date", "permno"]).any())
            self.assertEqual(scores.loc[scores.signal_date.eq("2020-01-31") & scores.permno.eq(10080)
                                        & scores.model_id.isin(["M1", "M2"])].shape[0], 4)
            destination = root / "replay"
            replay(ready, forecast, destination, costs=(5,), ranked=True)
            annual = read_frame(destination / "annual_first_year_checks.csv")
            self.assertTrue(annual.holdings_match.all())
            overview = read_frame(destination / "performance.csv")
            self.assertTrue(overview.loc[overview.model_id.eq("EW"), "estimated_delistings"].ge(1).all())
            self.assertEqual(set(overview.loc[overview.model_id.eq("EW"), "fallback_delret"]), {-1, -0.3, -0.1})
            comparisons = read_frame(destination / "paired.csv")
            self.assertEqual(set(comparisons.fallback_delret), {-1, -0.3, -0.1})
            ew_folder = destination / "runs" / "EW" / "fixed" / "equal" / "5bps" / "delret_-0.3"
            ledger = pd.read_csv(ew_folder / "trades_and_events.csv")
            self.assertTrue(ledger.kind.eq("unfilled_buy").any())
            self.assertEqual(ledger.kind.eq("estimated_delisting").sum(), 1)
            monthly_ew = read_frame(ew_folder / "monthly.csv")
            monthly_sp = read_frame(destination / "SP500_TR_monthly.csv")
            pd.testing.assert_frame_equal(monthly_ew[["signal_date", "entry_date", "exit_date"]],
                                          monthly_sp[["signal_date", "entry_date", "exit_date"]])
            original = (forecast / "predictions.csv").read_bytes()
            replay(ready, forecast, root / "another_fee", costs=(10,))
            self.assertEqual((forecast / "predictions.csv").read_bytes(), original)
            (forecast / "predictions.csv").write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "stored prediction file has changed"):
                replay(ready, forecast, root / "changed_forecast")

    def test_duplicate_handoff_key_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            write_synthetic_handoff(root)
            file = root / "universe_monthly.csv"
            frame = pd.read_csv(file, dtype={"siccd": "string"})
            pd.concat([frame, frame.iloc[:1]]).to_csv(file, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate primary keys"):
                load_market(root)

    def test_prepare_does_not_seal_a_disordered_panel(self):
        def date_out_of_order(feature_panel, schedule, engine):
            frame = attach_labels(feature_panel, schedule, engine)
            return pd.concat([frame.iloc[1:], frame.iloc[:1]], ignore_index=True)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, destination = root / "inputs", root / "ready"
            write_synthetic_handoff(inputs)
            with patch("portfolio_fe.pipeline.attach_labels", side_effect=date_out_of_order):
                with self.assertRaisesRegex(ValueError, "no longer ordered by signal date"):
                    prepare(inputs, destination, demo_config(), origin="synthetic")
            self.assertFalse(destination.exists())
            self.assertEqual(list(root.glob(".ready-*")), [])
