import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio_fe.models import (
    MODEL_GRIDS, fit_experiment, make_estimator, predict_experiment, tune_experiment,
)


FEATURES = ("signal_1", "signal_2", "signal_3")


def synthetic_model_panel():
    config = SimpleNamespace(
        train_start="2018-01", initial_train_end="2018-11",
        validation_start="2019-01", validation_end="2019-11",
        test_start="2020-01", test_end="2021-03",
        initial_fit_date="2019-01-31", final_fit_date="2020-01-31",
        seed=42, candidate_budget=8, pca_variance=0.90, lightgbm_threads=4,
    )
    rng = np.random.default_rng(824)
    rows = []
    dates = pd.date_range("2018-01-01", "2021-03-31", freq="BME")
    for signal in dates:
        entry = signal + pd.offsets.BDay(1)
        exit_date = signal + pd.offsets.BMonthEnd(1) + pd.offsets.BDay(1)
        features = rng.normal(size=(45, len(FEATURES)))
        y = features[:, 0] * 0.1 + rng.normal(0, 0.03, len(features))
        returns = pd.Series(y)
        ranks = (returns.rank() - 1) / (len(y) - 1)
        for permno, values in enumerate(features, start=10001):
            index = permno - 10001
            rows.append({
                "permno": permno, "signal_date": signal, "entry_date": entry, "exit_date": exit_date,
                "eligible": True, "forward_return": y[index], "target_rank": ranks.iloc[index],
                "label_known_date": exit_date, "rank_known_date": exit_date,
                **dict(zip(FEATURES, values, strict=True)),
            })
    return pd.DataFrame(rows), config


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.config = synthetic_model_panel()
        self.options = dict(
            model_id="M1", model_kind="ridge", config=self.config,
            features=FEATURES, approved_features=FEATURES,
        )

    def delay_cross_section(self, signal_date, maturity):
        month = self.panel.signal_date.eq(pd.Timestamp(signal_date))
        row = month & self.panel.permno.eq(10001)
        self.panel.loc[row, "label_known_date"] = pd.Timestamp(maturity)
        self.panel.loc[month, "rank_known_date"] = pd.Timestamp(maturity)

    def test_grid_budget_and_ridge_normalization(self):
        self.assertEqual([len(grid) for grid in MODEL_GRIDS.values()], [8, 8, 8])
        fixture = make_estimator("ridge", {"lambda": 0.03}, 200, self.config)
        self.assertEqual(fixture.alpha, 6.0)
        self.assertTrue(fixture.fit_intercept)

    def test_fit_maturity_uses_entire_cross_section_and_scores_common_months(self):
        self.delay_cross_section("2018-10-31", "2019-02-04")
        self.delay_cross_section("2019-11-29", "2020-02-03")
        result = fit_experiment(self.panel, **self.options)
        initial, final = result.fit_audit.itertuples(index=False)
        self.assertEqual(initial.excluded_immature_rows, 45)
        self.assertEqual(initial.excluded_immature_months, 1)
        self.assertEqual(initial.training_months, 10)
        self.assertEqual(final.excluded_immature_rows, 45)
        self.assertEqual(final.training_months, 22)
        self.assertLessEqual(pd.Timestamp(initial.max_rank_known_date), initial.fit_date)
        self.assertLessEqual(pd.Timestamp(final.max_label_known_date), final.fit_date)
        self.assertEqual(list(result.validation_scores.scoring_months), [10] * 8)
        self.assertEqual(len(result.validation_predictions), 11 * 45)
        self.assertEqual(len(result.predictions), 15 * 45)
        self.assertEqual(set(result.ridge_diagnostics.phase), {"initial", "final"})
        self.assertEqual(len(result.ridge_diagnostics), 2 * len(FEATURES) * 8)
        self.assertTrue(result.ridge_diagnostics.shrinkage.between(0, 1).all())

    def test_fixed_selection_and_pca_are_unaffected_by_later_features_and_labels(self):
        tune = tune_experiment(self.panel, pca=True, **self.options)
        base = predict_experiment(self.panel, tune, pca=True, **self.options)
        changed = self.panel.copy()
        future = changed.signal_date.gt("2020-01-31")
        changed.loc[future, list(FEATURES)] *= -1000
        changed.loc[future, "target_rank"] = 1 - changed.loc[future, "target_rank"]
        changed.loc[future, "forward_return"] *= -1
        invalid = changed.signal_date.eq("2020-02-28") & changed.permno.eq(10001)
        changed.loc[invalid, ["target_rank", "forward_return"]] = np.nan
        changed.loc[invalid, ["label_known_date", "rank_known_date"]] = pd.NaT
        repeated = fit_experiment(changed, pca=True, **self.options)
        self.assertEqual(base.selected_params, repeated.selected_params)
        pd.testing.assert_frame_equal(base.pca_loadings, repeated.pca_loadings)
        pd.testing.assert_frame_equal(base.fit_audit, repeated.fit_audit)
        pd.testing.assert_frame_equal(base.validation_scores, repeated.validation_scores)
        january = base.predictions.signal_date.eq("2020-01-31")
        pd.testing.assert_frame_equal(base.predictions.loc[january], repeated.predictions.loc[january])
        pd.testing.assert_frame_equal(
            base.predictions[["signal_date", "permno"]], repeated.predictions[["signal_date", "permno"]]
        )

    def test_annual_path_reuses_first_year_and_refits_at_january_close(self):
        result = fit_experiment(self.panel, annual=True, **self.options)
        predictions = result.predictions
        fixed = predictions.loc[predictions.training_scheme.eq("fixed")].drop(columns="training_scheme")
        annual = predictions.loc[predictions.training_scheme.eq("annual")].drop(columns="training_scheme")
        fixed_first = fixed.loc[fixed.signal_date.dt.year.eq(2020)].reset_index(drop=True)
        annual_first = annual.loc[annual.signal_date.dt.year.eq(2020)].reset_index(drop=True)
        pd.testing.assert_frame_equal(fixed_first, annual_first)
        annual_fit = result.fit_audit.loc[result.fit_audit.phase.eq("annual")].iloc[0]
        self.assertEqual(annual_fit.fit_date, pd.Timestamp("2021-01-29"))
        self.assertEqual(annual_fit.last_signal_date, pd.Timestamp("2020-11-30"))
        self.assertEqual(annual_fit.excluded_immature_months, 1)
        self.assertTrue(annual.loc[annual.signal_date.dt.year.eq(2021), "fit_date"].eq(annual_fit.fit_date).all())

    def test_lightgbm_uses_all_candidates_and_reproduces_validation_predictions(self):
        result = fit_experiment(
            self.panel, model_id="M2", model_kind="lightgbm", config=self.config,
            features=FEATURES, approved_features=FEATURES,
            check_repeat=True,
        )
        self.assertEqual(len(result.validation_scores), 8)
        self.assertEqual(result.validation_scores.scoring_months.nunique(), 1)
        self.assertTrue(result.validation_scores.constant_prediction_months.gt(0).any())
        self.assertEqual(result.repeat_max_abs_diff, 0.0)
        self.assertTrue(np.isfinite(result.predictions.prediction).all())

    def test_forest_keeps_first_grid_candidate_when_all_scores_tie(self):
        small = self.panel.loc[self.panel.permno.lt(10010)]
        result = tune_experiment(
            small, model_id="M5", model_kind="random_forest", config=self.config,
            features=FEATURES, approved_features=FEATURES,
        )
        self.assertTrue(result.validation_scores.mean_rank_ic.eq(0).all())
        self.assertTrue(result.validation_scores.constant_prediction_months.eq(11).all())
        self.assertEqual(result.selected_params, MODEL_GRIDS["random_forest"][0])

    def test_validation_diagnostics_use_existing_candidate_fits(self):
        for model_id, kind in (("M1", "ridge"), ("M2", "lightgbm"), ("M5", "random_forest")):
            with self.subTest(model=model_id):
                result = tune_experiment(
                    self.panel, model_id=model_id, model_kind=kind, config=self.config,
                    features=FEATURES, approved_features=FEATURES, capture_diagnostics=True,
                )
                self.assertEqual(len(result.estimator_parameters), 8)
                self.assertTrue(result.validation_scores.fit_seconds.ge(0).all())
                self.assertEqual(result.validation_scores.selected.sum(), 1)
                self.assertEqual(result.fit_audit.iloc[0].validation_scoring_rows, 495)
                if kind == "ridge":
                    self.assertEqual(len(result.ridge_coefficients), 8 * len(FEATURES))
                    self.assertEqual(result.ridge_coefficients.selected.sum(), len(FEATURES))
                else:
                    types = {"gain", "split"} if kind == "lightgbm" else {"mdi"}
                    self.assertEqual(set(result.tree_feature_importance.importance_type), types)
                    self.assertEqual(result.tree_feature_importance.selected.sum(), len(types) * len(FEATURES))

    def test_fixed_forecasts_do_not_require_test_labels(self):
        tune = tune_experiment(self.panel, **self.options)
        base = predict_experiment(self.panel, tune, **self.options)
        changed = self.panel.copy()
        test = changed.signal_date.ge("2020-01-31")
        changed.loc[test, ["label_known_date", "rank_known_date"]] = pd.NaT
        changed.loc[test, ["target_rank", "forward_return"]] = np.nan
        repeated = predict_experiment(changed, tune, **self.options)
        pd.testing.assert_frame_equal(base.predictions, repeated.predictions)

    def test_rejects_ranking_with_improper_maturity(self):
        self.delay_cross_section("2018-10-31", "2019-02-04")
        broken = self.panel.signal_date.eq("2018-10-31") & self.panel.permno.eq(10002)
        self.panel.loc[broken, "rank_known_date"] = pd.Timestamp("2018-12-03")
        with self.assertRaisesRegex(ValueError, "ranks must mature together"):
            tune_experiment(self.panel, **self.options)


if __name__ == "__main__":
    unittest.main()
