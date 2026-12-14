"""Rebuild the core model and PCA risk comparisons on each matched 5 bps window."""

import argparse
from pathlib import Path

import pandas as pd

from core.recompute_core_06 import nav_path, risk_stats, valid_months


PAIRS = (("H1", "M2", "M1"), ("H1", "M5", "M1"), ("H2", "M3", "M1"),
         ("H2", "M4", "M2"), ("H2", "M6", "M5"))
KEYS = ["signal_date", "entry_date", "exit_date"]
METRICS = ("net_cagr", "annualized_volatility", "sharpe", "max_drawdown", "ir_sp500")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--root", type=Path, default=script.parents[2])
    parser.add_argument("--out", type=Path, default=script.parent / "Core_Matched_Model_Risk_5bps.csv")
    options = parser.parse_args()
    root = options.root / "results/formal_oos_v04/core_03/replay_research_v2_equal"
    month = {}
    daily = {}
    for model in sorted({model for _, a, b in PAIRS for model in (a, b)}):
        path = root / "runs" / model / "5bps/base"
        month[model] = valid_months(pd.read_csv(path / "monthly.csv", parse_dates=KEYS)).set_index(KEYS)
        daily[model] = pd.read_csv(path / "daily.csv", parse_dates=["date"])
    market = pd.read_csv(root / "summary/SP500_TR_RF_daily.csv", parse_dates=["date"]).set_index("date")
    rows = []
    for family, candidate, baseline in PAIRS:
        common = month[candidate].index.intersection(month[baseline].index)
        if not common.equals(month[candidate].index[:len(common)]) or not common.equals(month[baseline].index[:len(common)]):
            raise ValueError(f"{candidate}/{baseline} has a noncontinuous verified overlap")
        row = dict(family=family, candidate=candidate, baseline=baseline, verified_months=len(common),
                   entry_date=common[0][1].date(), exit_date=common[-1][2].date())
        returns = {}
        for model in (candidate, baseline):
            returns[model], rf = nav_path(daily[model], month[model].loc[common].reset_index())
            if not rf.equals(market.loc[rf.index, "rf_ret"]):
                raise ValueError(f"{model} uses a different RF calendar")
        if not returns[candidate].index.equals(returns[baseline].index):
            raise ValueError(f"{candidate}/{baseline} daily calendars disagree")
        benchmark = market.loc[rf.index, "sp500_total_ret"].copy()
        if benchmark.iloc[0] != 0:
            raise ValueError("Market returns must begin after the initial execution close")
        market_risk = risk_stats(benchmark, rf)[0]
        for role, model in (("candidate", candidate), ("baseline", baseline)):
            stats = risk_stats(returns[model], rf, benchmark)[0]
            row.update({f"{role}_{metric}": stats[metric] for metric in METRICS})
        row.update({f"sp500_{metric}": market_risk.get(metric) for metric in METRICS})
        rows.append(row)
    pd.DataFrame(rows).to_csv(options.out, index=False)
    print(f"matched risk rebuilt for {len(rows)} H1/H2 pairs")


if __name__ == "__main__":
    main()
