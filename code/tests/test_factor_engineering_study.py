"""Tests for the independent experiment's sample, timing, and selection contract."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from portfolio_fe.factor_engineering_protocol import CANDIDATES, OPTIONAL, TRAIN_BLOCKS
from portfolio_fe.factor_engineering_study import PANEL_FIELDS, choose_features, load_r1_window, scoreable_panel


class StudyProtocolTests(unittest.TestCase):
    def test_training_loader_never_parses_validation_or_test_outcomes(self):
        keys = ["permno", "signal_date"]
        fields = [*keys, *[name for name in PANEL_FIELDS if name not in keys]]
        train = dict.fromkeys(fields, 0.0)
        train.update(permno=1, signal_date="2015-11-30", split="train", eligible=True,
                     label_known_date="2016-01-04", rank_known_date="2016-01-04",
                     entry_date="2015-12-01", exit_date="2016-01-04", forward_return=0.10)
        validation = {**train, "signal_date": "2016-01-29", "split": "validation", "label_known_date": "sentinel"}
        test = {**train, "signal_date": "2020-01-31", "split": "test", "rank_known_date": "sentinel"}
        with TemporaryDirectory() as work:
            path = Path(work) / "panel.csv"
            pd.DataFrame([train, validation, test], columns=fields).to_csv(path, index=False)
            result = load_r1_window(path, "2015-11", "2015-11", "train")
        self.assertEqual([0.1], result.forward_return.tolist())

    def test_maturity_and_unresolved_holding_do_not_clip_signal_eligibility(self):
        dates = pd.to_datetime(["2016-01-04", "2016-01-04", "2016-02-01"])
        rows = pd.DataFrame({"eligible": [True, True, True], "label_known_date": dates,
                             "rank_known_date": dates, "exit_date": [pd.Timestamp("2016-01-04")] * 3,
                             "target_rank": [0.0, 0.5, 1.0], "forward_return": [0.04, 0.05, 0.06],
                             "holding_return": [np.nan, 0.05, 0.06]})
        scored = scoreable_panel(rows, pd.Timestamp("2016-01-29"))
        self.assertTrue(scored.eligible.all())
        self.assertEqual([0.04, 0.05], scored.forward_return.dropna().tolist())
        self.assertEqual([0.05], scored.holding_return.dropna().tolist())

    def test_optional_gate_requires_distinctness_increment_and_time_stability(self):
        months = 119
        coverage = pd.DataFrame({"feature": CANDIDATES, "coverage": 1.0, "min_monthly_coverage": 1.0})
        common = pd.DataFrame({"feature": CANDIDATES, "measure": "rank_ic", "mean_ic": -0.02, "hac_t": -0.5,
                               "p_value_bh_fdr": 0.9, "valid_months": months})
        optionals = pd.DataFrame({"feature": OPTIONAL, "measure": "partial_rank_ic", "mean_ic": -0.02, "hac_t": -1.3,
                                  "p_value_bh_fdr": 0.7, "valid_months": months})
        optionals.loc[optionals.feature.eq("ma50_200_resid"), "hac_t"] = 0.4
        blocks = pd.DataFrame([(name, block[0], "partial_rank_ic", 0.02 if name == "high52w_distance" else -0.02)
                               for name in OPTIONAL for block in TRAIN_BLOCKS],
                              columns=["feature", "block", "measure", "mean_ic"])
        correlations = pd.DataFrame([(left, right, 0.77 if {left, right} == {"amihud_21d", "log_market_cap"} else 0.30)
                                     for left, right in combinations(CANDIDATES, 2)],
                                    columns=["feature_a", "feature_b", "mean_spearman"])
        chosen, outcomes = choose_features({"coverage_summary": coverage, "ic_summary": pd.concat([common,optionals]),
                                            "ic_blocks": blocks, "correlations": correlations}, months)
        self.assertEqual(9, len(chosen))
        self.assertEqual("downside_vol_63d", chosen[-1])
        self.assertTrue(outcomes.set_index("feature").at["rev_21d", "selected"])
        self.assertIn("redundancy_gate", outcomes.set_index("feature").at["amihud_21d", "reason"])
        self.assertIn("initial_block_stability_gate", outcomes.set_index("feature").at["high52w_distance", "reason"])


if __name__ == "__main__":
    unittest.main()
