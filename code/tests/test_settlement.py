"""Validation of additive settlement evidence and original-data protections."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from portfolio_fe.data import MarketData
from portfolio_fe.settlement import add_successor_history, read_settlements


class SettlementTests(TestCase):
    def test_match_reviewed_legs_to_original_key(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settlements.csv"
            event = pd.DataFrame({"permno": [10], "deldlydt": [pd.Timestamp("2018-06-01")]})
            terms = pd.DataFrame([{
                "permno": 10, "deldlydt": "2018-06-01", "settlement_type": "mixed",
                "cash_fraction": 0.25, "successor_permno": 20, "cash_available_date": "2018-06-05",
                "stock_available_date": "2018-06-01", "source": "issuer filing",
            }])
            terms.to_csv(path, index=False)
            result = read_settlements(path, event)[(10, pd.Timestamp("2018-06-01"))]
            self.assertEqual(result.successor, 20)
            self.assertEqual(result.cash_available_date, pd.Timestamp("2018-06-05"))
            terms.assign(successor_permno=10).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Invalid successor"):
                read_settlements(path, event)
            terms.assign(permno=11).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "original event"):
                read_settlements(path, event)

    def test_successor_history_cannot_overwrite_original_or_fill_unknown_return_as_zero(self):
        day = pd.Timestamp("2018-06-01")
        market = MarketData(pd.DataFrame(), pd.DataFrame({"permno": [1], "date": [day]}),
                            pd.DataFrame(), pd.DataFrame({"date": [day]}), None, {})
        quotes = pd.DataFrame([{
            "permno": 2, "date": "2018-06-01", "price_usd": 11.0, "close_usd": 11.0,
            "ret_total": 0.1, "price_flag": "TR", "trading_status": "A", "delist_flag": "N",
            "source": "exchange close and issuer distributions",
        }])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "quotes.csv"
            quotes.to_csv(path, index=False)
            merged = add_successor_history(market, path)
            self.assertEqual(len(market.daily), 1)
            self.assertAlmostEqual(merged.daily.loc[merged.daily.permno.eq(2), "ret_total"].item(), 0.1)
            quotes.assign(permno=1).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                add_successor_history(market, path)
            quotes.assign(ret_total=None).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "invalid"):
                add_successor_history(market, path)
