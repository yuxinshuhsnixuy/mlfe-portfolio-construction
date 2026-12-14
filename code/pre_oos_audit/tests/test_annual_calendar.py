"""Synthetic spy verifies the fixed and annual fit boundaries without a real estimator."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from portfolio_fe.config import StudyConfig
from portfolio_fe.models import predict_experiment
from pre_oos_audit.annual import annual_windows


class FitSpy:
    def __init__(self, fits):
        self.fits = fits

    def fit(self, inputs, target):
        self.fits.append((set(inputs["marker"].astype(int)), set(target)))

    def predict(self, inputs):
        return np.zeros(len(inputs))


class AnnualCalendarTest(unittest.TestCase):
    def test_annual_adapter_binds_exact_months_and_january_closes(self):
        config = StudyConfig()
        months = pd.period_range(config.test_start, config.test_end, freq="M")
        signals = pd.DataFrame({
            "signal_date": [pd.offsets.BMonthEnd().rollback(month.end_time.normalize()) for month in months],
        })
        windows = list(annual_windows(signals, config))
        self.assertEqual([year for year, _, _ in windows], list(range(2021, 2026)))
        self.assertEqual([limit for _, _, limit in windows], [f"{year}-12" for year in range(2020, 2025)])
        self.assertEqual(windows[0][1], pd.Timestamp("2021-01-29"))
        with self.assertRaisesRegex(ValueError, "complete frozen"):
            list(annual_windows(signals.drop(12), config))

    def test_each_january_obeys_maturity_and_reuses_fixed_first_year(self):
        calendar = pd.bdate_range("2006-01-01", "2025-12-10")
        windows = pd.DataFrame({"signal": calendar})
        month_ends = windows.groupby(windows.signal.dt.to_period("M")).signal.last()
        signals = [month_ends[pd.Period(month)] for month in (
            "2006-01", "2015-12", "2019-11", "2019-12",
            "2020-01", "2020-11", "2020-12", "2021-01", "2021-11", "2021-12",
            "2022-01", "2022-11", "2022-12", "2023-01", "2023-11", "2023-12",
            "2024-01", "2024-11", "2024-12", "2025-01", "2025-10",
        )]
        panel = pd.DataFrame([
            {
                "signal_date": signal,
                "entry_date": calendar[calendar.searchsorted(signal, side="right")],
                "exit_date": exit_date,
                "label_known_date": exit_date,
                "rank_known_date": exit_date,
                "eligible": True,
                "permno": 101 + index,
                "target_rank": float(index),
                "forward_return": float(index) / 100,
                "marker": signal.year * 100 + signal.month,
            }
            for signal in signals
            for exit_date in [calendar[calendar.searchsorted(month_ends[signal.to_period("M") + 1], side="right")]]
            for index in range(2)
        ])
        calls = []
        with patch("portfolio_fe.models.make_estimator", side_effect=lambda *args: FitSpy(calls)):
            result = predict_experiment(
                panel, {"lambda": 1}, model_id="M1", model_kind="ridge", features=("marker",),
                config=StudyConfig(), annual=True, approved_features=("marker",),
            )

        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[0][0], {200601, 201512, 201911})
        for year, (months, targets) in zip(range(2021, 2026), calls[1:], strict=True):
            self.assertIn((year - 1) * 100 + 11, months)
            self.assertNotIn((year - 1) * 100 + 12, months)
            self.assertLess(max(months), year * 100 + 1)
            self.assertEqual(targets, {0.0, 1.0})
        first = result.predictions.loc[result.predictions.signal_date.dt.year.eq(2020)]
        fixed = first.loc[first.training_scheme.eq("fixed")].drop(columns="training_scheme")
        annual = first.loc[first.training_scheme.eq("annual")].drop(columns="training_scheme")
        pd.testing.assert_frame_equal(fixed.reset_index(drop=True), annual.reset_index(drop=True))
        self.assertEqual(list(result.fit_audit.phase), ["final", *["annual"] * 5])


if __name__ == "__main__":
    unittest.main()
