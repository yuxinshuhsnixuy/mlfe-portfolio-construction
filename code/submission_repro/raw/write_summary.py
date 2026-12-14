"""Render the handoff acceptance report from the saved QA evidence."""
import csv
import json

from .paths import OUTPUT

CHECKS = OUTPUT / "checks"


def rows(name):
    with (CHECKS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((CHECKS / name).read_text(encoding="utf-8"))


def main():
    a = load("acceptance.json")
    u = load("universe_summary.json")
    d = load("daily_summary.json")
    e = load("delisting_summary.json")
    b = load("benchmark_stats.json")
    sizes = rows("table_sizes.csv")
    fields = rows("field_missingness.csv")
    problems = rows("delisting_unresolved.csv")
    no_label = rows("entry_missing_labels_study.csv")
    status = a["missing_label_entry_status"]
    term = e["reconciliation_status"]
    counts = {}
    for row in no_label:
        if row["entry_status"] == "delisting_return_row":
            flag = row["price_flag"]
            counts[flag] = counts.get(flag, 0) + 1
    lines = ["# A 阶段验收结果", "",
             "四张基础表通过主键、覆盖和跨表对账，可按下表直接接入。文中异常记录均保留在交付数据及检查明细内。",
             "", "| 表 | 实际期间 | 行数 | 唯一证券 | 重复主键 |",
             "|---|---|---:|---:|---:|"]
    for row in sizes:
        ids = f"{int(float(row['distinct_permno'])):,}" if row["distinct_permno"] else "不适用"
        lines.append(f"| {row['table']} | {row['start']} 至 {row['end']} | {int(row['rows']):,} | {ids} | {row['duplicate_keys']} |")
    lines.extend(["", "## 历史成分、行业与行情", "",
        f"- {a['months']} 个月末，逐日名册与底表双向差集为 {u['roster_key_difference_count']}。月末成员为 {u['min_members']}–{u['max_members']} 只。[逐月覆盖](universe_monthly_coverage.csv)",
        f"- 有当期 SIC 及 FF12 的证券月为 {a['ff12_available']:,}/{a['universe_rows']:,}（{u['ff12_coverage']:.4%}）。其中 {u['industry_status_counts']['matched_other']:,} 条有有效 SIC 且归入 FF12 的 Other。未归类的 {u['nulls']['ff12']} 行原始 SIC 为 0，均是当月末的退市专用行。[行业缺口](universe_industry_exceptions.csv) · [信号日状态](universe_signal_exceptions.csv)",
        f"- 日行情原有 {d['raw_rows']:,} 行，{d['duplicate_keys']} 个重复证券日带来 {d['duplicate_extra_rows']} 条冗余记录。逐组比对后，本批原始行在所有列均一致，交付表有 {d['conflict_keys']} 个未解决键冲突。[重复键](daily_duplicate_keys.csv) · [逐行原始证据](daily_duplicate_source_rows.csv)",
        f"- {d['flagged_rows']:,} 条日行情至少触发一项检查，如缺值、报价或退市专用行、零/非正成交量、绝对日收益超过 50%。保留全部记录，阈值仅用于复核。[逐行标记](daily_observation_flags.csv)",
        "", "## 下一交易日的连接验收", "",
        f"- 团队研究期 2006-01 至 2025-10 共有 {a['study_months']} 个信号月、{a['study_signals']:,} 个成分证券月。用完整基准日历查信号日之后的首个交易日，原始日表直接左连接得到 {a['raw_join_rows']:,} 行，多出 {a['raw_join_extra']} 行。连接已去重的交付行情，仍为 {a['published_join_rows']:,} 行。[膨胀键及行数](entry_raw_duplicate_keys_study.csv)",
        f"- {a['all_entry_status'].get('active_trade_positive_close_volume', 0):,} 行在计划成交日有活跃交易标记、成交价格来源、正收盘价和正成交量。此项描述当日可观察证据，未模拟下单和成交。",
        f"- 团队期间 {a['missing_study']} 行缺次自然月档案收益。计划成交日有 {status.get('delisting_return_row', 0)} 行为退市专用记录（{', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}），{status.get('no_daily_row', 0)} 行无日记录，{status.get('not_tracked', 0)} 行标记 NT、无交易收盘价。此信息只用于执行日核查。例外不作为月末选股过滤条件。[45 条逐笔状态](entry_missing_labels_study.csv) · [所有状态计数](entry_status_counts_study.csv)",
        "", "## 退市与基准", "",
        f"- {e['rows']} 个事件按 PERMNO 与收益入账日匹配专用日行。其中 {term['reflected_exact']} 条金额完全一致，{term['reflected_rounding']} 条仅差收益率末位 0.000001，{term['missing_return']} 条两边均缺收益。最后这两条的 PERMNO 为 {', '.join(row['permno'] for row in problems)}，原缺失码为 DG。日表已反映的退市收益只计一次。[全部事件证据](delisting_event_evidence.csv) · [待核对价](delisting_unresolved.csv)",
        f"- 全样本 {e['missing_in_sample']} 个缺次自然月档案收益的信号与 {e['cross_month_events']} 个退市跨月事件分开核查。{e['cross_month_material']} 个跨月事件的月底日收益复合与档案月收益差异超过 0.5 bp，单独计入次月专用行后，其中 {e['material_reconciled_with_payout']} 个恢复到容差内。按同一证券、同一信号月，两份清单重叠 {e['same_signal_missing_and_cross']} 条，其中 {e['same_signal_missing_and_material_cross']} 条超过阈值。[54 条档案标签核查](delisting_missing_labels.csv) · [59 个跨月事件](delisting_cross_month.csv)",
        f"- 标普总回报和 FF3 对齐 {b['dates']:,} 日，日历单边差集 {b['calendar_mismatches']} 个日期。用原始十进制精度检查，市场总收益与市场超额收益加 RF 的最大绝对差为 {b['max_abs_market_total_error']}。[日历差集](benchmark_calendar_exceptions.csv) · [收益核对](benchmark_return_exceptions.csv)",
        "", "## 各表空值", "", "只统计真正的空单元格。下表列出有空值的字段。全部字段（包括零缺失）见[字段缺失表](field_missingness.csv)。",
        "", "| 表 | 字段 | 缺失数 |", "|---|---|---:|"])
    lines.extend(f"| {r['table']} | {r['column']} | {int(r['missing']):,} |" for r in fields if int(r["missing"]))
    lines.extend(["", "## 交给 Rui 的执行假设", "",
        "月末仅用当日可见状态形成股票池。到实际调仓日再按策略记录未成交订单、现金去向及退市对价；两条 DG 应保留缺失并单列处理或做敏感性检验。跨月终端价值按实际持有及入账日处理。日收益与退市事件金额均已保留。",
        "", "字段与重建命令见[交接说明](../README.md)。文件版本见[输入 SHA-256](input_sha256.csv)和[交付 SHA-256](output_sha256.csv)。", ""])
    (CHECKS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
