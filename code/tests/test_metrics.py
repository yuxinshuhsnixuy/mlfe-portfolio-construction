import unittest
from math import sqrt

import numpy as np
import pandas as pd

from portfolio_fe.metrics import (
    hac_mean,
    monthly_rank_ic,
    paired_comparisons,
    performance_deltas,
    performance_metrics,
    prediction_metrics,
    slice_performance_window,
)


class MetricsTests(unittest.TestCase):
    def test_hac_preserves_calendar_gaps(self):
        adjacent = hac_mean([1, 3], pd.to_datetime(["2020-01-31", "2020-02-28"]), lags=1)
        gap = hac_mean([1, 3], pd.to_datetime(["2020-01-31", "2020-03-31"]), lags=1)
        self.assertAlmostEqual(adjacent["hac_se"], 0.5)
        self.assertAlmostEqual(gap["hac_se"], sqrt(2) / 2)
        self.assertEqual(gap["observations"], 2)
        self.assertAlmostEqual(gap["mean"], 2)
        self.assertTrue(np.isnan(hac_mean([1])["t_stat"]))

    def test_rank_ic_shared_date_grid_and_constant_cases(self):
        first, second, third, fourth = pd.date_range("2020-01-31", periods=4, freq="ME")
        scored = pd.DataFrame({
            "signal_date": [first, first, first, second, second, third, third],
            "prediction": [1, 2, 3, 1, 1, 1, 2],
            "forward_return": [2, 4, 6, 0, 1, 2, 2],
        })
        result = monthly_rank_ic(scored, [first, second, third, fourth])
        self.assertEqual(result["status"].tolist(),
                         ["ok", "constant_prediction", "constant_return", "no_predictions"])
        self.assertEqual(result["rank_ic_observations"].tolist(), [3, 2, 2, 0])
        self.assertAlmostEqual(result["rank_ic"].iloc[0], 1)
        self.assertEqual(result["rank_ic"].count(), 1)

    def test_deciles_tie_break_before_verification_and_earn_rf_on_unfilled_entry(self):
        date = pd.Timestamp("2020-01-31")
        panel = pd.DataFrame({
            "signal_date": date,
            "permno": range(1, 21),
            "eligible": True,
            "entry_executable": True,
            "forward_return": np.arange(1, 21) / 100,
            "holding_return": np.arange(1, 21) / 100,
        })
        panel.loc[0, ["forward_return", "holding_return"]] = np.nan
        panel.loc[0, "entry_executable"] = False
        preds = panel[["permno", "signal_date"]].assign(model_id="M1", training_scheme="fixed", prediction=1.0)
        rf = pd.DataFrame({"signal_date": [date], "rf_return": [0.001]})
        monthly, summary = prediction_metrics(preds, panel, rf_monthly=rf)
        self.assertAlmostEqual(monthly.at[0, "decile_spread"], (0.001 + 0.02 - 0.19 - 0.20) / 2)
        self.assertEqual(monthly.at[0, "status"], "constant_prediction")
        self.assertEqual(monthly.at[0, "rank_ic_observations"], 19)
        self.assertEqual(summary.at[0, "decile_coverage"], 1)
        panel.loc[1, "holding_return"] = np.nan
        monthly, summary = prediction_metrics(preds, panel, rf_monthly=rf)
        self.assertTrue(np.isnan(monthly.at[0, "decile_spread"]))
        self.assertEqual(monthly.at[0, "decile_status"], "unverified_outcomes")
        self.assertEqual(summary.at[0, "decile_coverage"], 0.75)

    def test_pairing_reports_missing_intervals_and_rejects_execution_mismatch(self):
        dates = pd.date_range("2020-01-31", periods=4, freq="ME")
        frame = pd.DataFrame({"signal_date": dates, "entry_date": dates + pd.Timedelta(days=3),
                              "exit_date": dates + pd.Timedelta(days=33)})
        raw = frame.assign(net_return=[0.01, 0.02, 0.03, 0.04])
        boosted = frame.assign(net_return=[0.03, 0.04, 0.02, 0.08]).drop(index=[1, 2])
        ew = frame.assign(net_return=0.01).drop(index=2)
        result = paired_comparisons({"M1": raw, "M2": boosted}, {"full": ew}, date_grid=dates)
        self.assertEqual(result.at[0, "candidate"], "M2")
        self.assertEqual(result.at[0, "baseline"], "M1")
        self.assertEqual(result.at[0, "missing_months"], "2020-02,2020-03")
        self.assertEqual(result.at[0, "observations"], 2)
        self.assertAlmostEqual(result.at[0, "mean"], 0.03)
        boosted.loc[0, "exit_date"] += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "different execution windows"):
            paired_comparisons({"M1": raw, "M2": boosted}, {"full": ew})

    @staticmethod
    def fee_fixture():
        dates = pd.to_datetime(["2020-02-03", "2020-02-04", "2020-03-02", "2020-04-01"])
        signals = pd.to_datetime(["2020-01-31", "2020-02-28"])
        nav = np.array([0.99, 1.089, 1.069, 1.1759])
        daily = pd.DataFrame({
            "date": dates,
            "nav": nav,
            "nav_valid": True,
            "pre_trade_nav": [1.0, 1.089, 1.089, nav[-1]],
            "net_return": nav / [1.0, *nav[:-1]] - 1,
            "rf_ret": [0, 0.001, 0.001, 0.001],
            "sp500_total_ret": [0, 0.005, 0.005, 0.005],
            "turnover_half": [0.5, 0, 0.3, 0],
            "traded_notional": [1.0, 0, 0.6, 0],
            "cost": [0.01, 0, 0.02, 0],
        })
        monthly = pd.DataFrame({
            "signal_date": signals, "entry_date": dates[[0, 2]], "exit_date": dates[[2, 3]],
            "net_return": [0.089, nav[-1] / 1.089 - 1],
            "turnover_half": [0.5, 0.3],
            "cost": [0.01, 0.02],
        })
        gross = daily.assign(net_return=[0.0, 0.1, 0, 0.1], nav=[1, 1.1, 1.1, 1.21])
        return daily, monthly, gross

    def test_daily_performance_includes_opening_fees_and_aligned_rf(self):
        daily, monthly, gross = self.fee_fixture()
        result = performance_metrics(daily, monthly, {"ew": gross}, gross_daily=gross)
        expected_return = daily.at[3, "nav"] - 1
        self.assertAlmostEqual(result["net_cumulative_return"], expected_return)
        self.assertAlmostEqual(result["gross_cumulative_return"], 0.21)
        self.assertAlmostEqual(result["max_drawdown"], 1.069 / 1.089 - 1)
        held = np.array([0.99 * 1.1 - 1, 1.069 / 1.089 - 1, 0.1])
        excess = held - 0.001
        self.assertAlmostEqual(result["sharpe"], excess.mean() / excess.std(ddof=1) * sqrt(252))
        active = held - [0.1, 0, 0.1]
        self.assertAlmostEqual(result["ir_ew"], active.mean() / active.std(ddof=1) * sqrt(252))
        self.assertAlmostEqual(result["mean_monthly_turnover_half"], 0.4)
        with self.assertRaisesRegex(ValueError, "daily performance dates differ"):
            performance_metrics(daily, monthly, {"ew": gross.iloc[1:]})

    def test_passive_self_comparisons_with_rounded_terminal_marks_are_undefined(self):
        from pre_oos_audit.replay import passive_result

        dates = pd.date_range("2019-12-30", periods=4)
        daily = pd.DataFrame({"date": dates, "sp500_total_ret": [0, .01, .02, -.01],
                              "rf_ret": [0, .001, .002, .003]})
        monthly = pd.DataFrame({"signal_date": [pd.Timestamp("2019-12-27")],
                                "entry_date": [dates[0]], "exit_date": [dates[-1]],
                                "sp500_return": [1.01 * 1.02 * .99 - 1],
                                "rf_return": [1.001 * 1.002 * 1.003 - 1]})
        for source, month_column, metric in (("sp500_total_ret", "sp500_return", "ir_sp500"),
                                              ("rf_ret", "rf_return", "sharpe")):
            with self.subTest(metric=metric):
                path, periods = passive_result(daily, monthly, source, month_column)
                held, periods = slice_performance_window(path, periods)
                self.assertNotEqual(held.net_return.iloc[-1], held[source].iloc[-1])
                self.assertTrue(np.isnan(performance_metrics(held, periods)[metric]))
                held.loc[held.index[-1], "net_return"] += 1e-10
                self.assertTrue(np.isfinite(performance_metrics(held, periods)[metric]))

    def test_subperiod_assigns_each_boundary_cost_to_its_own_period(self):
        daily, monthly, _ = self.fee_fixture()
        prior, prior_months = slice_performance_window(daily, monthly, last_signal="2020-01-31")
        later, later_months = slice_performance_window(daily, monthly, first_signal="2020-02-01")
        early_perf = performance_metrics(prior, prior_months)
        late_perf = performance_metrics(later, later_months)
        self.assertAlmostEqual(early_perf["net_cumulative_return"], monthly.at[0, "net_return"])
        self.assertAlmostEqual(late_perf["net_cumulative_return"], monthly.at[1, "net_return"])
        self.assertAlmostEqual(early_perf["max_drawdown"], -0.01)
        self.assertAlmostEqual(late_perf["max_drawdown"], 1.069 / 1.089 - 1)
        self.assertEqual(later.at[0, "sp500_total_ret"], 0)
        self.assertEqual(prior.iloc[-1]["cost"], 0)
        self.assertEqual(performance_deltas(late_perf, late_perf)["delta_net_cagr"], 0)

    def test_invalid_daily_marks_produce_missing_headline_metric(self):
        daily, monthly, _ = self.fee_fixture()
        daily.loc[2, "nav_valid"] = False
        result = performance_metrics(daily, monthly)
        self.assertEqual(result["valid_daily_marks"], 3)
        self.assertTrue(np.isnan(result["net_cagr"]))


if __name__ == "__main__":
    unittest.main()
