from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from portfolio_fe.settlement_ledger import _last_trade, _successor_anchor_mark, _verified_holding


class SettlementLedgerTests(unittest.TestCase):
    def test_last_trade_ignores_dedicated_row_and_rows_after_exit(self):
        daily = pd.DataFrame({
            "permno": [1, 1, 1, 2],
            "date": pd.to_datetime(["2019-01-02", "2019-01-03", "2019-01-04", "2019-01-03"]),
            "price_flag": ["TR", "TR", "TR", "DP"],
            "close_usd": [2.0, 2.0, 2.5, 1.0],
            "trading_status": ["A", "A", "A", "A"],
            "delist_flag": ["N", "Y", "N", "N"],
        })
        cases = pd.DataFrame({"permno": [1, 2], "delistingdt": pd.to_datetime(["2019-01-03"] * 2)})
        result = _last_trade(daily, cases)
        self.assertEqual(result.iat[0], pd.Timestamp("2019-01-02"))
        self.assertTrue(pd.isna(result.iat[1]))

    def test_successor_anchor_and_holding_return_use_different_inputs(self):
        days = pd.to_datetime(["2019-01-02", "2019-01-03"])
        daily = pd.DataFrame({
            "permno": [2, 2], "date": days, "price_flag": ["TR", "DP"], "close_usd": [7.0, 9.0],
            "trading_status": ["A", "A"], "delist_flag": ["N", "N"],
        })
        cases = pd.DataFrame({"delpermno": [2, 2], "delamtdt": days, "deldlydt": days})
        anchors = _successor_anchor_mark(daily, cases)
        self.assertEqual(anchors.iat[0], 7.0)
        self.assertTrue(np.isnan(anchors.iat[1]))
        old_security = SimpleNamespace(permno=1, entry_date=days[0], exit_date=days[1])
        engine = SimpleNamespace(label=lambda *args: (0.1, 0.2, None, "verified"))
        self.assertEqual(_verified_holding(old_security, engine), 0.2)
        self.assertTrue(np.isnan(_verified_holding(old_security, None)))


if __name__ == "__main__":
    unittest.main()
