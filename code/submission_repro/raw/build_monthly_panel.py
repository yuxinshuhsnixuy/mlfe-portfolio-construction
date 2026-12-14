"""从两份 WRDS 原始文件建立月末选股底表。运行需要 Python 和 pandas。"""

import argparse
from pathlib import Path

import pandas as pd

from .paths import OUTPUT, RAW


def month_end_members(raw_root):
    # 先找整个市场这个月的最后一个交易日，再保留当天实际在指数里的股票。
    path = raw_root / "01_历史成分" / "sp500_constituents_daily_2004_2025.csv.gz"
    members = pd.read_csv(path, usecols=["permno", "dlycaldt"], parse_dates=["dlycaldt"])
    calendar = members["dlycaldt"].drop_duplicates()
    last_dates = calendar.groupby(calendar.dt.to_period("M")).max()
    pool = members.loc[members["dlycaldt"].isin(last_dates)].copy()
    pool = pool.rename(columns={"dlycaldt": "signal_date"})
    pool["month"] = pool["signal_date"].dt.to_period("M")
    if pool.duplicated(["permno", "month"]).any():
        raise ValueError("同一只股票在同一月末出现了多行，请检查原始成分表。")
    return pool


def monthly_quotes(raw_root):
    path = raw_root / "02_股票行情" / "crsp_stock_monthly_2004_2025.csv.gz"
    columns = {
        "PERMNO": "permno",
        "MthCalDt": "quote_date",
        "MthRet": "ret_this_month",
        "MthPrc": "price_usd",
        "MthVol": "volume_shares",
        "ShrOut": "shares_out_thousands",
        "MthCap": "security_cap_thousand_usd",
    }
    quotes = pd.read_csv(path, usecols=list(columns), parse_dates=["MthCalDt"])
    # 名称等描述可能造成重复行。只对所选行情字段完全相同的记录去重。
    quotes = quotes.rename(columns=columns).drop_duplicates()
    quotes["month"] = quotes["quote_date"].dt.to_period("M")
    if quotes.duplicated(["permno", "month"]).any():
        raise ValueError("同一证券月份有不同的行情值，需要核对。")
    return quotes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUTPUT / "monthly_panel_base.csv")
    args = parser.parse_args(argv)
    pool = month_end_members(args.raw_root)
    quotes = monthly_quotes(args.raw_root)
    panel = pool.merge(quotes, on=["permno", "month"], how="left", validate="one_to_one")
    if not panel["quote_date"].eq(panel["signal_date"]).all():
        raise ValueError("部分成分的月行情缺失或日期与市场月末不符。")
    panel = panel.drop(columns="quote_date")

    # 在完整行情中查同一只股票下一个自然月的收益。下个月退出指数的股票也要查。
    panel["target_month"] = panel["month"] + 1
    labels = quotes[["permno", "month", "ret_this_month"]].rename(
        columns={"month": "target_month", "ret_this_month": "ret_next_month"}
    )
    panel = panel.merge(
        labels, on=["permno", "target_month"], how="left",
        validate="one_to_one", indicator="label_match",
    )
    panel["label_status"] = "available"
    panel.loc[panel["ret_next_month"].isna(), "label_status"] = "missing_return"
    panel.loc[panel["label_match"].eq("left_only"), "label_status"] = "no_next_month_quote"
    panel.loc[panel["target_month"] > quotes["month"].max(), "label_status"] = "beyond_sample"
    panel = panel.drop(columns="label_match").sort_values(["signal_date", "permno"])
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    # The frozen monthly table was written with LF records.
    with output.open("x", encoding="utf-8", newline="") as target:
        panel.to_csv(target, index=False, lineterminator="\n")
    print(f"{panel['month'].nunique()} 个月，{len(panel):,} 行，已保存至 {output}")
    print(panel["label_status"].value_counts())


if __name__ == "__main__":
    main()
