"""Two negatives must never look like a good score. Run with: python -m unittest discover tests"""
import os
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cash_quality
import dupont


def run_dupont(income, equity, prev_income=5, prev_equity=50):
    row = lambda y, i, e: pd.Series({"year": y, "net_income": i, "total_revenue": 100.0, "total_assets": 200.0, "total_equity": e})
    with patch.object(dupont, "get_dupont_data", return_value=(row(2025, income, equity), row(2024, prev_income, prev_equity))):
        return dupont.calculate_dupont("TEST", 2025)


def run_cash(income, ocf, capex, prev=(10, 12, 2)):
    row = lambda y, i, o, c: pd.Series({"year": y, "net_income": i, "operating_cash_flow": o, "capital_expenditure": c})
    with patch.object(cash_quality, "get_cash_quality_data", return_value=(row(2025, income, ocf, capex), row(2024, *prev))):
        return cash_quality.calculate_cash_quality("TEST", 2025)


class NegativeRatios(unittest.TestCase):
    def test_loss_with_negative_equity_is_not_a_return(self):
        r = run_dupont(-13, -47, -8, -42)
        self.assertIsNone(r["roe"])
        self.assertIsNone(r["trend"]["previous_roe"])
        self.assertEqual(r["classification"], "Negative Equity")

    def test_equity_turning_negative_has_no_change(self):
        r = run_dupont(-13, -47)
        self.assertAlmostEqual(r["trend"]["previous_roe"], 0.1)
        self.assertIsNone(r["trend"]["roe_change"])

    def test_normal_return_is_unchanged(self):
        self.assertAlmostEqual(run_dupont(10, 50)["roe"], 0.2)
        self.assertAlmostEqual(run_dupont(-10, 50)["roe"], -0.2)

    def test_burning_cash_during_a_loss_is_weak(self):
        r = run_cash(-632, -120, 246, (-353, -51, 245))
        self.assertIsNone(r["fcf_conversion_ratio"])
        self.assertEqual((r["overall_cash_quality"], r["fcf_trend"]), ("Weak", "Declining"))

    def test_profit_after_a_loss_can_be_strong(self):
        self.assertEqual(run_cash(10, 12, 2, (-10, -20, 5))["overall_cash_quality"], "Strong")


if __name__ == "__main__":
    unittest.main()
