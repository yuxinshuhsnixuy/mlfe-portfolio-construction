from dataclasses import dataclass
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from portfolio_fe.features import FEATURES, build_features, standardize_cross_section


@dataclass
class FeatureSettings:
    minimum_peers: int = 3
    winsor_limits: tuple[float, float] = (0.01, 0.99)


def feature_fixture() -> SimpleNamespace:
    dates = pd.bdate_range("2019-01-01", periods=330)
    signals = dates[[271, 293]]
    time = np.arange(len(dates))
    market = 0.0002 + 0.01 * np.sin(time / 8)
    benchmark = pd.DataFrame({"date": dates, "mkt_excess_ret": market, "rf_ret": 0.0001})
    securities = []
    for permno in range(1, 6):
        securities.append(
            pd.DataFrame(
                {
                    "permno": permno,
                    "date": dates,
                    "price_usd": 25.0 + (time / 30) + permno * np.cos(time / 19),
                    "price_flag": "TR",
                    "ret_total": permno * 0.00015 + 0.0001 + market * permno / 3,
                    "volume_shares": 100_000.0 + time * permno,
                    "shares_out_thousands": 20_000,
                    "cum_price_factor": 1.0,
                    "cum_share_factor": 1.0,
                    "delist_flag": "N",
                    "delactiontype": "MER",
                }
            )
        )
    universe = (
        pd.MultiIndex.from_product([signals, range(1, 6)], names=["signal_date", "permno"])
        .to_frame(index=False)
        .assign(ff12=1, signal_status="active")
    )
    return SimpleNamespace(universe=universe, daily=pd.concat(securities), benchmark=benchmark)


class FeatureTests(TestCase):
    def test_formula_windows_and_leave_one_out_peers(self):
        data = feature_fixture()
        signal = data.universe["signal_date"].min()
        row = data.universe["permno"].eq(5) & data.universe["signal_date"].eq(signal)
        data.universe.loc[row, "signal_status"] = "delisting_only_confirmed"
        panel, coverage = build_features(data, FeatureSettings())
        first_signal = panel.loc[panel["signal_date"].eq(signal)].set_index("permno")
        first = first_signal.loc[1]
        daily = data.daily.loc[data.daily["permno"].eq(1) & data.daily["date"].le(signal)]
        returns = daily["ret_total"]
        self.assertAlmostEqual(first["raw_mom_3m"], (1 + returns.iloc[-63:]).prod() - 1)
        self.assertAlmostEqual(first["raw_mom_6m"], (1 + returns.iloc[-126:]).prod() - 1)
        self.assertAlmostEqual(first["raw_mom_12_1"], (1 + returns.iloc[-252:-21]).prod() - 1)
        self.assertAlmostEqual(first["raw_vol_252d"], returns.iloc[-252:].std(ddof=1))
        self.assertAlmostEqual(first["raw_beta_252d"], 1 / 3)
        self.assertAlmostEqual(first["raw_idio_vol_252d"], 0.0)
        price = daily["price_usd"]
        volume = daily["volume_shares"]
        self.assertAlmostEqual(first["raw_ma20_60"], price.iloc[-20:].mean() / price.iloc[-60:].mean() - 1)
        self.assertAlmostEqual(first["raw_ma50_200"], price.iloc[-50:].mean() / price.iloc[-200:].mean() - 1)
        self.assertAlmostEqual(
            first["raw_avg_dollar_volume_21d"], np.log1p((price * volume).iloc[-21:].mean())
        )
        self.assertAlmostEqual(
            first["raw_relative_volume"], volume.iloc[-21:].mean() / volume.iloc[-84:-21].mean()
        )
        self.assertAlmostEqual(first["signal_market_cap_usd"], price.iloc[-1] * 20_000_000, places=3)
        peers = first_signal.loc[[2, 3, 4], "raw_mom_6m"].mean()
        self.assertAlmostEqual(first["raw_sector_relative_6m"], first["raw_mom_6m"] - peers)
        self.assertEqual(first_signal.loc[5, "exclusion_reason"], "delisting_only_confirmed")
        self.assertEqual(coverage.iloc[0]["eligible_count"], 4)
        self.assertTrue(first_signal.loc[5, list(FEATURES)].isna().all())

    def test_future_data_and_retrospective_status_do_not_change_past_signal(self):
        data = feature_fixture()
        panel, coverage = build_features(data, FeatureSettings())
        signal = data.universe["signal_date"].min()
        future_rows = data.daily["date"].gt(signal)
        data.daily.loc[future_rows, "ret_total"] = -1
        data.daily.loc[future_rows, "price_usd"] *= 11
        data.daily.loc[future_rows, "volume_shares"] *= 9
        data.daily.loc[future_rows, "delist_flag"] = "Y"
        historical_row = data.daily["date"].eq(signal) & data.daily["permno"].eq(5)
        data.daily.loc[historical_row, "delist_flag"] = "Y"
        data.benchmark.loc[data.benchmark["date"].gt(signal), "rf_ret"] *= 2
        changed, changed_coverage = build_features(data, FeatureSettings())
        assert_frame_equal(panel.loc[panel["signal_date"].eq(signal)], changed.loc[changed["signal_date"].eq(signal)])
        assert_frame_equal(coverage.iloc[:1], changed_coverage.iloc[:1])
        self.assertTrue(changed.loc[changed["signal_date"].eq(signal), "eligible"].all())

    def test_real_handoff_delisting_status_uses_same_day_evidence(self):
        data = feature_fixture()
        first, second = sorted(data.universe["signal_date"].unique())
        security = data.universe["permno"].eq(5)
        data.universe.loc[security & data.universe["signal_date"].eq(first), "signal_status"] = (
            "delisting_return_row"
        )
        data.universe.loc[security & data.universe["signal_date"].eq(second), "signal_status"] = (
            "may_delist_later"
        )
        panel, coverage = build_features(data, FeatureSettings())
        row = panel.loc[panel["permno"].eq(5)].sort_values("signal_date")
        self.assertEqual(row["eligible"].tolist(), [False, True])
        self.assertEqual(row["exclusion_reason"].iloc[0], "delisting_only_confirmed")
        self.assertEqual(coverage["confirmed_delisting_count"].tolist(), [1, 0])

    def test_missing_market_day_cannot_be_replaced_by_an_earlier_stock_row(self):
        data = feature_fixture()
        signal = data.universe["signal_date"].min()
        gap = data.benchmark.loc[data.benchmark["date"].lt(signal), "date"].iloc[-9]
        data.daily = data.daily.loc[~(data.daily["date"].eq(gap) & data.daily["permno"].eq(1))]
        panel, _ = build_features(data, FeatureSettings())
        row = panel.loc[panel["signal_date"].eq(signal) & panel["permno"].eq(1)].iloc[0]
        self.assertFalse(row["eligible"])
        self.assertTrue(pd.isna(row["raw_mom_3m"]))
        self.assertTrue(pd.notna(row["raw_mom_12_1"]))
        self.assertIn("beta_252d", row["exclusion_reason"])

    def test_stock_split_ratios_and_total_loss_remain_valid(self):
        data = feature_fixture()
        baseline, _ = build_features(data, FeatureSettings())
        signal = data.universe["signal_date"].min()
        split = data.benchmark.loc[data.benchmark["date"].lt(signal), "date"].iloc[-9]
        pre_split = data.daily["date"].lt(split) & data.daily["permno"].eq(1)
        data.daily.loc[pre_split, "price_usd"] *= 2
        data.daily.loc[pre_split, "cum_price_factor"] *= 2
        data.daily.loc[pre_split, "volume_shares"] *= 0.5
        data.daily.loc[pre_split, "cum_share_factor"] *= 2
        data.daily.loc[data.daily["date"].eq(split) & data.daily["permno"].eq(1), "ret_total"] = -1
        updated, _ = build_features(data, FeatureSettings())
        eligible = updated["signal_date"].eq(signal) & updated["permno"].eq(1)
        unchanged = ["raw_ma20_60", "raw_ma50_200", "raw_relative_volume", "raw_avg_dollar_volume_21d"]
        assert_frame_equal(baseline.loc[eligible, unchanged], updated.loc[eligible, unchanged])
        self.assertEqual(updated.loc[eligible, "raw_mom_3m"].item(), -1.0)

    def test_winsorization_constants_and_all_ineligible_month(self):
        dates = pd.Series(pd.to_datetime(["2019-01-31"] * 5))
        series = pd.Series([0.0, 1.0, 2.0, 3.0, 200.0])
        values = pd.DataFrame({"variable": series, "constant": 4.0})
        transformed, constants = standardize_cross_section(values, dates, (0.01, 0.99))
        clipped = series.clip(series.quantile(0.01), series.quantile(0.99))
        expected = (clipped - clipped.mean()) / clipped.std(ddof=0)
        np.testing.assert_allclose(transformed["variable"], expected)
        self.assertTrue(transformed["constant"].eq(0).all())
        self.assertEqual(constants["feature"].tolist(), ["constant"])
        data = feature_fixture()
        data.universe = data.universe.loc[data.universe["permno"].le(3)]
        panel, coverage = build_features(data, FeatureSettings())
        self.assertFalse(panel["eligible"].any())
        self.assertTrue(coverage["eligible_fraction"].eq(0).all())
