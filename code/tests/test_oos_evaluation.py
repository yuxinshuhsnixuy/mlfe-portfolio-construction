"""Independent synthetic checks of the Phase 14 preregistered evaluation."""

from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from portfolio_fe.config import EXPERIMENTS
from portfolio_fe.oos_evaluation import (
    FORMAL_PAIRS, PRIMARY_FAMILIES, compare_monthly, formal_decile_metrics,
    formal_pair_evaluation, formal_rank_ic, hac_t, verified_months,
)
from portfolio_fe.returns import DailyOutcome


def grid(months=8):
    dates = pd.date_range("2018-01-31", periods=months + 1, freq="ME")
    entries = dates + pd.offsets.BusinessDay()
    return pd.DataFrame({"signal_date": dates[:-1], "entry_date": entries[:-1], "exit_date": entries[1:]})


def nav_path(schedule, values):
    return schedule.assign(net_return=values, nav_valid=True, entry_nav=1.0,
                           exit_nav=lambda frame: 1 + frame.net_return)


def rank_path(schedule, model, values):
    return schedule.assign(
        model_id=model, rank_ic=values, status="ok",
        eligible_key_sha256="keys", mature_sample_sha256="mature",
    )


class OfficialStatisticalTests(TestCase):
    def test_calendar_gaps_are_preserved_and_t_interval_has_t_minus_one_df(self):
        date = pd.to_datetime(["2016-01-31", "2016-03-31", "2016-04-30", "2016-07-31", "2016-08-31"])
        values = np.array([0.15, 0.40, -0.18, 0.66, 0.16])
        residuals = dict(zip([0, 2, 3, 6, 7], values - values.mean()))
        variance = sum(x * x for x in residuals.values())
        for i, left in residuals.items():
            for j, right in residuals.items():
                lag = j - i
                if 1 <= lag <= 3:
                    variance += 2 * (1 - lag / 4) * left * right
        se = np.sqrt(variance) / len(values)
        result = hac_t(values, date)
        self.assertAlmostEqual(result["hac_se"], se)
        self.assertEqual(result["df"], len(values) - 1)
        self.assertAlmostEqual(result["ci95_upper"], values.mean() + student_t.ppf(.975, 4) * se)
        self.assertAlmostEqual(result["p_value"], 2 * student_t.sf(abs(values.mean() / se), 4))
        self.assertNotAlmostEqual(se, hac_t(values, grid(5).signal_date)["hac_se"])

    def test_short_or_constant_series_retains_point_estimate_but_no_inference(self):
        for values in ([1.0, 2, 3, 4], [0.125] * 7):
            result = hac_t(values, grid(len(values)).signal_date)
            self.assertAlmostEqual(result["mean"], np.mean(values))
            self.assertTrue(np.isnan(result["p_value"]))
            self.assertTrue(np.isnan(result["ci95_lower"]))
            self.assertTrue(np.isnan(result["t_stat"]))

    def test_finite_provisional_and_zero_denominator_never_enter_pair(self):
        schedule = grid()
        left = nav_path(schedule, np.linspace(-.09, .11, len(schedule)))
        left.loc[1, "nav_valid"] = False
        left.loc[2, "entry_nav"] = 0
        left.loc[3, ["net_return", "exit_nav"]] = [-1, 0]
        right = nav_path(schedule, -.01)
        ew = nav_path(schedule, .01)
        ew.loc[4, "nav_valid"] = False
        two = compare_monthly(left, right, schedule=schedule)
        three = compare_monthly(left, right, schedule=schedule, benchmark=ew)
        self.assertEqual(two.common_month.tolist(), [True, False, False, True, True, True, True, True])
        self.assertEqual(three.common_month.sum(), two.common_month.sum() - 1)
        self.assertTrue(np.isnan(three.difference.iloc[4]))
        self.assertTrue(verified_months(left).index.isin([0, 3, 4, 5, 6, 7]).all())
        self.assertEqual(three.candidate_status.iloc[2], "nonpositive_or_missing_entry_nav")
        self.assertAlmostEqual(two.difference.iloc[3], -.99)

    def test_mismatched_calendar_or_score_population_fails_closed(self):
        schedule = grid()
        correct = nav_path(schedule, .01)
        changed = correct.copy()
        changed.loc[2, "exit_date"] += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "Unexpected holding window"):
            compare_monthly(correct, changed, schedule=schedule)
        with self.assertRaisesRegex(ValueError, "certified entry and exit NAV"):
            compare_monthly(correct.drop(columns="entry_nav"), correct, schedule=schedule)
        left = rank_path(schedule, "M2", .04)
        right = rank_path(schedule, "M1", .02)
        right.loc[2, "mature_sample_sha256"] = "different labels"
        with self.assertRaisesRegex(ValueError, "mature_sample_sha256"):
            compare_monthly(left, right, schedule=schedule, candidate_value="rank_ic", baseline_value="rank_ic")

    def test_all_registered_pairs_and_planned_holm_family_sizes(self):
        schedule = grid()
        profile = np.array([.015, .03, .021, .024, .017, .026, .014, .018])
        realms = list(EXPERIMENTS)
        net = {model: nav_path(schedule, index * profile / 10) for index, model in enumerate(realms)}
        scores = [rank_path(schedule, model, index * profile) for index, model in enumerate(realms)]
        # Unavailable primary contrasts remain in the planning denominator.
        net["M3"].loc[4:, "nav_valid"] = False
        scores[realms.index("V6")].loc[:, "rank_ic"] = np.nan
        scores[realms.index("V6")].loc[:, "status"] = "constant_prediction"
        ew = {pool: nav_path(schedule, 0) for pool in ("full", "valuation")}
        ew["valuation"].loc[0, "nav_valid"] = False
        monthly, table = formal_pair_evaluation(
            schedule, rank_ic=pd.concat(scores), net_by_model=net, ew_by_pool=ew,
        )
        self.assertEqual(len(FORMAL_PAIRS), 18)
        self.assertEqual(len(set(FORMAL_PAIRS)), 18)
        self.assertEqual(len(table), 54)
        self.assertEqual(len(monthly), 54 * len(schedule))
        primary = table[table.family.ne("descriptive")]
        self.assertEqual(len(primary), 16)
        for (family, _), group in primary.groupby(["family", "endpoint"]):
            self.assertEqual(len(group), len(PRIMARY_FAMILIES[family]))
            minimum = group.loc[group.p_value.idxmin()]
            self.assertAlmostEqual(minimum.holm_family_p, min(1, minimum.p_value * len(group)))
        minimum = primary.loc[primary.p_value.idxmin()]
        self.assertAlmostEqual(minimum.holm_pooled_p, min(1, minimum.p_value * 16))
        for candidate, baseline, endpoint in (("M3", "M1", "net_return_5bps"), ("V6", "V3", "rank_ic")):
            row = primary.loc[primary.candidate_id.eq(candidate) & primary.baseline_id.eq(baseline)
                              & primary.endpoint.eq(endpoint)].iloc[0]
            self.assertTrue(np.isnan(row.holm_pooled_p))
        desc = table.loc[table.family.eq("descriptive")]
        self.assertTrue(desc.p_value.isna().all())
        valued_active = table.loc[table.endpoint.eq("ew_active_difference_5bps") & table.pool.eq("valuation")]
        self.assertTrue(valued_active.observations.eq(7).all())

    def test_core_batch_keeps_registered_pairs_and_defers_pooled_holm(self):
        schedule = grid()
        profile = np.array([.015, .03, .021, .024, .017, .026, .014, .018])
        model_ids = sorted(EXPERIMENTS)
        net = {model: nav_path(schedule, index * profile / 10) for index, model in enumerate(model_ids)}
        scores = pd.concat([rank_path(schedule, model, index * profile) for index, model in enumerate(model_ids)])
        ew = {pool: nav_path(schedule, 0) for pool in ("full", "valuation")}
        core = {model: path for model, path in net.items() if EXPERIMENTS[model].pool == "full"}
        months, limited = formal_pair_evaluation(
            schedule, rank_ic=scores.loc[scores.model_id.isin(core)], net_by_model=core,
            ew_by_pool={"full": ew["full"]}, model_scope="core_only",
        )
        _, full = formal_pair_evaluation(schedule, rank_ic=scores, net_by_model=net, ew_by_pool=ew)
        self.assertEqual(len(limited), 54)
        self.assertEqual(len(months), 54 * len(schedule))
        self.assertTrue(limited.model_scope.eq("core_only").all())
        active = limited.availability_status.eq("in_scope")
        cases = limited.loc[active].groupby("endpoint").size().to_dict()
        self.assertEqual(cases, {"ew_active_difference_5bps": 9, "net_return_5bps": 9, "rank_ic": 9})
        pending = limited.loc[~active]
        self.assertTrue(pending.observations.eq(0).all())
        self.assertTrue(pending[["mean", "p_value", "holm_family_p", "holm_pooled_p"]].isna().all().all())
        self.assertTrue(pending.inference_status.eq("deferred_model_cohort").all())
        monthly_pending = months.loc[months.availability_status.eq("deferred_model_cohort")]
        self.assertTrue(monthly_pending.candidate_status.eq("deferred_model_cohort").all())
        self.assertFalse(monthly_pending.common_month.any())
        self.assertTrue(limited.holm_pooled_p.isna().all())
        self.assertTrue(limited.loc[limited.family.ne("descriptive"), "holm_pooled_status"]
                        .eq("pending_full_model_scope").all())
        indices = ["endpoint", "candidate_id", "baseline_id"]
        columns = ["mean", "p_value", "holm_family_p"]
        compare = limited.loc[active].set_index(indices)[columns]
        pd.testing.assert_frame_equal(compare, full.set_index(indices).loc[compare.index, columns])
        self.assertTrue(full.loc[full.family.ne("descriptive"), "holm_pooled_p"].notna().all())

    def test_core_batch_rejects_inexact_cohorts_and_rank_weight_inputs(self):
        schedule = grid()
        net = {model: nav_path(schedule, .01) for model, spec in EXPERIMENTS.items() if spec.pool == "full"}
        with self.assertRaisesRegex(ValueError, "specified scope"):
            formal_pair_evaluation(schedule, net_by_model=net)
        with self.assertRaisesRegex(ValueError, "specified scope"):
            formal_pair_evaluation(schedule, net_by_model={**net, "V1": net["M1"]}, model_scope="core_only")
        with self.assertRaisesRegex(ValueError, "same-pool EW paths"):
            formal_pair_evaluation(schedule, net_by_model=net, ew_by_pool={"valuation": net["M1"]},
                                   model_scope="core_only")
        net["M1"] = net["M1"].assign(weighting_scheme="rank")
        with self.assertRaisesRegex(ValueError, "Equal Weight"):
            formal_pair_evaluation(schedule, net_by_model=net, model_scope="core_only")

    def test_formal_scores_take_mature_return_but_never_frozen_provisional_holding(self):
        schedule = grid(1)
        rows = schedule.loc[schedule.index.repeat(3)].reset_index(drop=True)
        panel = rows.assign(
            permno=[1, 2, 3], eligible=True, target_rank=[.2, .8, 1.], forward_return=[.01, .06, np.nan],
            holding_return=0.99, label_known_date=rows.exit_date, rank_known_date=rows.exit_date,
        )
        forecast = panel[["signal_date", "permno"]].assign(
            prediction=[1, 2, 100], model_id="M1", training_scheme="fixed",
        )
        month, summary = formal_rank_ic(forecast, panel, schedule)
        self.assertAlmostEqual(month.rank_ic.iloc[0], 1)
        self.assertEqual(month.rank_ic_observations.iloc[0], 2)
        self.assertEqual(month.decile_status.iloc[0], "requires_policy_replay")
        self.assertTrue(summary.decile_spread_mean.isna().all())
        with self.assertRaisesRegex(ValueError, "keys differ"):
            formal_rank_ic(forecast.iloc[:2], panel, schedule)


class OnePeriodMarket:
    def __init__(self, period, blocked=(), unknown=()):
        self.entry = period.entry_date.iloc[0]
        self.exit = period.exit_date.iloc[0]
        self.calendar = pd.DatetimeIndex([self.entry, self.exit])
        self.benchmark = pd.DataFrame({"rf_ret": [0., .02], "sp500_total_ret": 0.}, index=self.calendar)
        self.blocked = blocked
        self.unknown = unknown

    def can_trade(self, permno, date):
        return permno not in self.blocked

    def realized(self, permno, date, estimate):
        if permno in self.unknown:
            return DailyOutcome(None, terminal=True, reason="unverified")
        return DailyOutcome(permno / 100)


class OfficialDecileTests(TestCase):
    def setUp(self):
        self.period = grid(1)
        self.forecast = pd.DataFrame({
            "signal_date": self.period.signal_date.iloc[0], "model_id": "M1", "permno": np.arange(1, 22),
            "prediction": 1.,
        })
        self.forecast["holding_return"] = 5.0  # Decile replay must ignore panel payoff fields.

    def test_uses_fixed_deciles_and_rf_for_unfilled_buy(self):
        market = OnePeriodMarket(self.period, blocked=(1,))
        row = formal_decile_metrics(self.forecast.sample(frac=1, random_state=42), self.period, market).iloc[0]
        self.assertEqual(row.decile_size, 2)
        self.assertAlmostEqual(row.top_decile_gross, .02)
        self.assertAlmostEqual(row.bottom_decile_gross, (.20 + .21) / 2)
        self.assertAlmostEqual(row.decile_spread, .02 - .205)
        self.assertAlmostEqual(row.top_decile_minus_ew, .02 - (np.arange(1, 22).sum() / 100 + .01) / 21)

    def test_unknown_inside_selected_decile_stays_missing_without_refill(self):
        market = OnePeriodMarket(self.period, unknown=(2,))
        row = formal_decile_metrics(self.forecast, self.period, market).iloc[0]
        self.assertEqual(row.top_decile_status, "unverified_nav")
        self.assertAlmostEqual(row.bottom_decile_gross, .205)
        self.assertTrue(np.isnan(row.decile_spread))
        self.assertTrue(np.isnan(row.top_decile_minus_ew))

    def test_unresolved_in_middle_only_blocks_same_pool_ew(self):
        market = OnePeriodMarket(self.period, unknown=(8,))
        row = formal_decile_metrics(self.forecast, self.period, market).iloc[0]
        self.assertEqual(row.same_pool_ew_status, "unverified_nav")
        self.assertAlmostEqual(row.decile_spread, .015 - .205)
        self.assertTrue(np.isnan(row.top_decile_minus_ew))


class FormalPerformanceMetricTests(TestCase):
    def test_extended_risk_and_cost_fields_keep_shared_performance_convention(self):
        from portfolio_fe.oos_evaluation import formal_performance_metrics

        schedule = grid(2)
        dates = schedule.entry_date.tolist() + [schedule.exit_date.iloc[-1]]
        daily = pd.DataFrame({
            "date": dates, "net_return": [-0.01, .05, -.06], "nav_valid": True,
            "rf_ret": [0., .005, .005], "sp500_total_ret": [0., .02, -.03],
        })
        monthly = nav_path(schedule, [0.99 * 1.05 - 1, -.06]).assign(turnover_half=[.5, .4], cost=[.01, .0])
        measures = formal_performance_metrics(daily, monthly)
        excess = np.array([.99 * 1.05 - 1.005, -.065])
        active = np.array([.99 * 1.05 - 1.02, -.03])
        self.assertAlmostEqual(measures["sortino"], excess.mean() / np.sqrt((excess[1] ** 2) / 2) * np.sqrt(252))
        self.assertAlmostEqual(measures["calmar"], measures["net_cagr"] / abs(measures["max_drawdown"]))
        self.assertAlmostEqual(measures["tracking_error_sp500"], active.std(ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(measures["annualized_excess_return_sp500"], active.mean() * 252)
        self.assertAlmostEqual(measures["annualized_turnover_half"], 12 * .45)
        self.assertAlmostEqual(measures["monthly_win_rate"], .5)
        self.assertAlmostEqual(measures["transaction_cost"], .01)
