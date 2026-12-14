import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256
from portfolio_fe.features import FEATURES, _daily_features
from portfolio_fe.pipeline import _valuation_panel, write_json
from pre_oos_audit.leakage import (
    COLUMNS, KEYS, PROXY_FILE, PROXY_POOL, attach_ordinary_outcomes,
    load_ordinary_final_training, read_panel, valuation_features,
)


class TestPreOosLeakage(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2015-10-01", "2016-02-01")
        self.signal = pd.Timestamp("2015-12-31")
        self.config = StudyConfig()
        self.raw = pd.DataFrame({
            "signal_date": [self.signal] * 4, "permno": [10, 20, 30, 40],
            "entry_date": [pd.Timestamp("2016-01-04")] * 4, "exit_date": [pd.Timestamp("2016-02-01")] * 4,
            "eligible": [True, True, True, False],
            **{f"raw_{name}": [1.0, 2.0, 30.0, 1000.0] for name in FEATURES},
        })
        self.valuation = self.raw[KEYS].assign(
            gvkey="000123", fiscal_period_end=pd.Timestamp("2015-09-30"),
            public_date=pd.Timestamp("2015-12-28"), available_date=pd.Timestamp("2015-12-29"),
            bm=[1.0, 2.0, 9.0, 4.0], ep=[1.0, 3.0, np.nan, 5.0],
        )
        self.outcomes = self.raw[KEYS].assign(
            forward_return=[0.10, 0.20, 0.30, 0.90], holding_return=[0.10, 0.10, 0.20, 0.90],
            label_known_date=pd.to_datetime(["2016-02-01", "2016-02-03", "2016-02-10", "2016-02-12"]),
            entry_executable=True, exit_executable=True,
        )

    def test_valuation_adapter_matches_development_scaling_and_rank_maturity(self):
        features = valuation_features(self.raw, self.valuation, self.calendar, self.config)
        self.assertEqual(features.eligible.tolist(), [True, True, False, False])
        with self.assertRaises(KeyError):
            features["forward_return"]
        actual = attach_ordinary_outcomes(features, self.outcomes)
        expected, _ = _valuation_panel(
            self.raw.merge(self.outcomes, on=KEYS),
            SimpleNamespace(valuation=self.valuation, benchmark=pd.DataFrame({"date": self.calendar})),
            self.config,
        )
        columns = [*COLUMNS, "eligible", "target_rank", "rank_known_date"]
        pd.testing.assert_frame_equal(actual[columns], expected[columns], check_exact=True)
        self.assertEqual(actual.target_rank.iloc[:2].tolist(), [0.0, 1.0])
        self.assertTrue(actual.rank_known_date.iloc[:2].eq("2016-02-03").all())

    def test_valuation_adapter_rejects_post_signal_and_wrong_next_session(self):
        for public, available in (("2015-12-31", "2016-01-01"), ("2015-12-28", "2015-12-30")):
            with self.subTest(public=public, available=available):
                late = self.valuation.copy()
                late.loc[0, ["public_date", "available_date"]] = [pd.Timestamp(public), pd.Timestamp(available)]
                with self.assertRaisesRegex(ValueError, "invalid availability"):
                    valuation_features(self.raw, late, self.calendar, self.config)

    def test_window_reader_does_not_parse_future_outcome_cells(self):
        with tempfile.TemporaryDirectory() as scratch:
            panel = Path(scratch) / "panel.csv"
            panel.write_text(
                "permno,signal_date,eligible,label_known_date\n"
                "10,2019-11-29,True,2020-01-02\n"
                "10,2020-01-31,True,opaque-and-intentionally-unparseable\n",
                encoding="utf-8",
            )
            train = read_panel(panel, KEYS + ["label_known_date"], last_signal_month="2019-11")
            self.assertEqual(len(train), 1)
            self.assertEqual(train.label_known_date.item(), pd.Timestamp("2020-01-02"))
            features = read_panel(panel, KEYS + ["eligible"])
            self.assertEqual(len(features), 2)
            self.assertNotIn("label_known_date", features)

    def test_bounded_reader_rejects_disordered_dates_after_the_requested_prefix(self):
        with tempfile.TemporaryDirectory() as scratch:
            panel = Path(scratch) / "panel.csv"
            beginning = "permno,signal_date,label_known_date\n10,2019-11-29,2020-01-02\n10,2020-02-28,opaque\n"
            for date, message in (("2019-11-29", "no longer ordered by signal date"),
                                  ("2020-01-31", "no longer ordered by signal date"),
                                  ("2020-02-30", "Invalid signal date")):
                with self.subTest(date=date):
                    panel.write_text(beginning + f"20,{date},opaque\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_panel(panel, KEYS + ["label_known_date"], last_signal_month="2019-11")

    def test_final_ordinary_rebuild_recovers_only_the_first_embargo_month(self):
        config = StudyConfig(train_start="2015-11", initial_train_end="2015-11", validation_start="2016-01",
                             validation_end="2016-01", test_start="2016-03", test_end="2016-03",
                             initial_fit_date="2016-01-29", final_fit_date="2016-03-31")
        dates = pd.to_datetime(["2015-11-30", "2015-12-31", "2016-01-29", "2016-02-29", "2016-03-31"])
        splits = ["train", "embargo", "validation", "embargo", "test"]
        frames, proxies = [], []
        calendar = pd.DataFrame({"date": pd.bdate_range("2015-08-01", "2016-04-30")})
        for date, split in zip(dates, splits, strict=True):
            stock = self.raw.merge(self.outcomes, on=KEYS).iloc[:2].copy()
            stock = stock.assign(signal_date=date, entry_date=date + pd.offsets.BDay(1), exit_date=date + pd.offsets.BDay(20),
                                 label_known_date=date + pd.offsets.BDay(20), rank_known_date=date + pd.offsets.BDay(20),
                                 target_rank=[0.0, 1.0], split=split)
            stock[list(FEATURES)] = 0.0
            accounting = self.valuation.iloc[:2].copy().assign(signal_date=date, fiscal_period_end=date - pd.Timedelta(days=75),
                                                              public_date=date - pd.offsets.BDay(4),
                                                              available_date=date - pd.offsets.BDay(3), valuation_status="available")
            frames.append(stock)
            proxies.append(accounting)
        full = pd.concat(frames, ignore_index=True)
        valuation = pd.concat(proxies, ignore_index=True)
        archived, _ = _valuation_panel(full.loc[full.split.isin(["train", "validation"])],
                                       SimpleNamespace(valuation=valuation, benchmark=calendar), config)
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            r1_dir, v_dir = root / "r1", root / "v"
            r1_dir.mkdir()
            v_dir.mkdir()
            full = full[["permno", "signal_date", *full.columns.drop(KEYS)]]
            full["forward_return"] = full["forward_return"].astype(object)
            full.loc[full.split.eq("test"), "forward_return"] = "must-not-parse"
            full.to_csv(r1_dir / "panel_full.csv", index=False)
            archived[["permno", "signal_date", *archived.columns.drop(KEYS)]].to_csv(
                v_dir / "panel_valuation.csv", index=False)
            valuation.to_csv(root / PROXY_FILE, index=False)
            calendar.to_csv(root / "calendar.csv", index=False)
            write_json(r1_dir / "manifest.json", {"stage": "prepare"})
            write_json(v_dir / "manifest.json", {
                "source": PROXY_POOL, "validation_only": True,
                "upstream_sha256": {"r1_manifest": file_sha256(r1_dir / "manifest.json"),
                                    "panel_full.csv": file_sha256(r1_dir / "panel_full.csv"),
                                    PROXY_FILE: file_sha256(root / PROXY_FILE)},
                "input_sha256": {"benchmark_daily": file_sha256(root / "calendar.csv")},
                "artifact_sha256": {"panel_valuation.csv": file_sha256(v_dir / "panel_valuation.csv")},
            })
            actual = load_ordinary_final_training(r1_dir, v_dir, root / PROXY_FILE, root / "calendar.csv", config)
        self.assertEqual(actual.signal_date.drop_duplicates().tolist(), list(dates[:3]))
        restored = actual.loc[actual.split.eq("embargo")]
        self.assertEqual(restored.target_rank.tolist(), [0.0, 1.0])
        self.assertTrue(restored.rank_known_date.le(config.final_fit_date).all())

    def test_trailing_market_features_ignore_post_signal_shocks(self):
        days = pd.bdate_range("2015-01-01", periods=300)
        time = np.arange(len(days))
        close = 20 + np.sin(time / 5)
        market = pd.DataFrame({"rf_ret": 0.00001, "mkt_excess_ret": 0.002 * np.sin(time / 5)}, index=days)
        stock = pd.DataFrame({
            "price_usd": close, "price_flag": "TR", "ret_total": 0.002 * np.sin(time / 7),
            "volume_shares": 10_000 + time, "shares_out_thousands": 20_000 + time,
            "cum_price_factor": 1.0, "cum_share_factor": 1.0,
        }, index=days)
        limit = days[270]
        initial = _daily_features(stock, market)
        stock.loc[stock.index > limit, ["price_usd", "ret_total", "volume_shares"]] = [1e6, -1, 1e8]
        market.loc[market.index > limit, ["rf_ret", "mkt_excess_ret"]] = [1.5, -1.0]
        shocked = _daily_features(stock, market)
        self.assertTrue(initial.loc[limit].notna().all())
        pd.testing.assert_frame_equal(initial.loc[:limit], shocked.loc[:limit], check_exact=True)


if __name__ == "__main__":
    unittest.main()
