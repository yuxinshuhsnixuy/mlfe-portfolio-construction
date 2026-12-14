"""Build the Stage 12 validation report from audited project outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_v2_analysis import BACKTEST, VALIDATION
from .pipeline import read_json


COHORT_LABELS = {
    "full": "r1 全池", "ordinary": "普通 BM/EP", "snapshot_ep": "Snapshot BM/EP",
    "vintage": "两源 BM/EP 共同池", "vintage_same_quarters": "两源同财季与市值共同池",
    "snapshot_triple": "Snapshot BM/EP/GP", "snapshot_gp": "Snapshot BM/GP",
}
MODELS = {"ridge": "Ridge", "random_forest": "Random Forest", "lightgbm": "LightGBM"}


def _format(value, places=5, *, sign=False):
    if pd.isna(value):
        return "—"
    formatted = f"{value:+.{places}f}" if sign else f"{value:.{places}f}"
    return formatted.replace("-", "−")


def _int(value):
    return f"{int(value):,}" if pd.notna(value) else "—"


def _table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)]) + "\n"


def _coverage_table(path):
    frame = pd.read_csv(path).set_index(["cohort", "window", "sample"], verify_integrity=True)
    rows = []
    for cohort, label in COHORT_LABELS.items():
        if cohort not in frame.index.get_level_values("cohort"):
            continue
        train = frame.loc[(cohort, "train", "mature")]
        eligible = frame.loc[(cohort, "train", "eligible")]
        validation = frame.loc[(cohort, "validation", "mature")]
        forecast = frame.loc[(cohort, "validation", "eligible")]
        rows.append([label, _int(eligible.rows), _int(train.rows), _int(train.months), _int(forecast.rows),
                     _int(validation.rows), _int(validation.months), _int(forecast.min_per_month)])
    return _table(["股票池", "初训合格", "初训成熟", "初训成熟月", "验证合格", "验证成熟", "验证成熟月", "最少每月预测"], rows)


def _selected_models(levels):
    target = levels.loc[levels.role.eq("target")].sort_values("model_id")
    rows = []
    for row in target.itertuples():
        interval = f"[{_format(row.ci_lower_95)}, {_format(row.ci_upper_95)}]"
        spread = "—" if pd.isna(getattr(row, "d10_minus_d1_gross_spread", float("nan"))) else (
            f"{row.d10_minus_d1_gross_spread:+.2%} ({int(row.verified_decile_months)} 月)"
        )
        top50 = "—" if pd.isna(getattr(row, "top50_mean_gross_return", float("nan"))) else (
            f"{row.top50_mean_gross_return:+.2%} ({int(row.verified_top50_months)} 月)"
        )
        rows.append([row.model_id, MODELS[row.model_kind], _int(row.candidate), _int(row.n_months),
                     _format(row.mean_rank_ic), _format(row.rank_ic_std, 4), _format(row.icir, 3),
                     _format(row.hac_t, 2), interval, f"{row.positive_ic_ratio:.1%}", spread, top50])
    return _table(["模型", "算法", "候选编号", "IC 月数", "Rank IC", "IC 标准差", "ICIR", "HAC t",
                   "95% 区间", "IC 正值月", "D10−D1 月均毛收益", "Top 50 月均毛收益"], rows)


def _paired_table(pairs, scale=1):
    def number(value, sign=False):
        return _format(scale * value, 5 if scale == 1 else 2, sign=sign)

    rows = [
        [f"{row.left_id} − {row.right_id}", COHORT_LABELS[row.cohort], MODELS[row.model_kind],
         _int(row.n_months), number(row.mean_difference, sign=True), _format(row.hac_t, 2),
         f"[{number(row.ci_lower_95)}, {number(row.ci_upper_95)}]", _format(row.p_value, 4),
         _format(row.p_holm, 4), f"{row.positive_years}/{row.available_years}"]
        for row in pairs.itertuples()
    ]
    return _table(["配对方向", "共同股票池", "算法", "共同月", "月均差", "HAC t", "95% 区间",
                   "双侧 p", "Holm p", "正差年度"], rows)


def _source_table(validation):
    source_path = validation / "vintage_source_diagnostics.csv"
    if not source_path.is_file():
        return ""
    frame = pd.read_csv(source_path)
    labels = {"pipeline_overlap": "两源实际管线", "same_fiscal": "严格同财季", "nonmatching_fiscal": "其余共同样本"}
    rows = [[labels[row.pool], row.factor.upper(), _int(row.stock_months),
             f"{row.fraction_near_identical:.2%}", _format(row.mean_monthly_spearman),
             _format(row.mean_factor_top50_overlap, 2), _int(row.valid_top50_months)]
            for row in frame.loc[frame.window.eq("validation")].itertuples()]
    return _table(["源级比较", "因子", "股票月", "近似相同原值占比", "月均秩相关", "因子 Top 50 平均重合只数",
                   "有效重合月"], rows)


def _pool_composition(validation):
    path = validation / "prepared/monthly_industry_size_coverage.csv"
    frame = pd.read_csv(path)
    sample = frame.loc[frame.split.eq("validation")]
    rows = []
    for cohort, group in sample.groupby("cohort", sort=False):
        sector = group.loc[group.basis.eq("ff12")]
        size = group.loc[group.basis.eq("size_quintile")]
        finance = sector.loc[sector.bucket.eq(11), "eligible_rows"].sum() / sector.eligible_rows.sum()
        min_cap = size.loc[size.bucket.eq(1), "eligible_rows"].sum() / size.eligible_rows.sum()
        max_cap = size.loc[size.bucket.eq(5), "eligible_rows"].sum() / size.eligible_rows.sum()
        rows.append([COHORT_LABELS[cohort], f"{finance:.2%}", f"{min_cap:.2%}", f"{max_cap:.2%}"])
    return _table(["验证期股票池", "FF12 金融", "最低市值五分组", "最高市值五分组"], rows)


def _effects(contrasts, metrics):
    ordered = contrasts.set_index("model_kind").reindex(MODELS)
    if metrics == "IC":
        values = [_format(value, sign=True) for value in ordered.mean_difference]
    else:
        values = [f"{_format(10_000 * value, 2, sign=True)} bps" for value in ordered.mean_difference]
    return "、".join(values)


def _findings(ic, net):
    descriptions = {
        "core_minus_engineered": "Core V2 相对 Engineered 8",
        "ordinary_increment": "普通 BM/EP 相对同池 Core",
        "snapshot_ep_increment": "Snapshot BM/EP 相对同池 Core",
        "snapshot_gp_increment": "Snapshot BM/GP 相对同池 Core",
        "snapshot_minus_ordinary": "两源实际规则下 Snapshot 相对普通 BM/EP",
        "gp_minus_ep": "同源同池 GP 替代 EP",
        "same_quarter_vintage": "严格同财季 Snapshot 相对普通 BM/EP",
    }
    result = []
    for key, label in descriptions.items():
        changes = ic.loc[ic.comparison_id.eq(key)]
        if changes.empty:
            continue
        text = f"- **{label}。** Ridge、Random Forest、LightGBM 的 IC 月均差依次为 {_effects(changes, 'IC')}。"
        if net is not None:
            profits = net.loc[net.comparison_id.eq(key)]
            text += f"5 bps 月均净收益差依次为 {_effects(profits, '月净收益')}。"
        result.append(text)
    return result


def _ridge_spectrum(validation, levels):
    ids = ("FULL_RAW1", "FULL_ENG1", "A1")
    path = validation / "tune/full/ridge_diagnostics.csv"
    design = pd.read_csv(validation / "analysis/model_training_design.csv").set_index("model_id")
    values = pd.read_csv(path).drop_duplicates(["model_id", "direction"]).groupby("model_id").eigenvalue if path.is_file() else None
    rows = []
    for model in ids:
        if model not in design.index or model not in levels.index:
            continue
        measure = design.loc[model]
        maximum, minimum = measure.centered_gram_max_eigenvalue, measure.centered_gram_min_eigenvalue
        if values is not None and model in values.groups:
            archive = values.get_group(model)
            np.testing.assert_allclose([archive.max(), archive.min()], [maximum, minimum], atol=2e-12, rtol=0)
        rows.append([model, _format(maximum, 5), _format(minimum, 5),
                     _format(measure.centered_gram_eigenvalue_ratio, 2), _format(measure.mean_absolute_correlation, 4),
                     _format(levels.loc[model, "mean_rank_ic"], sign=True)])
    if not rows:
        return ""
    return _table(["Ridge · r1 全池", "最大特征值", "最小特征值", "最大／最小", "平均绝对相关", "验证 Rank IC"], rows)


def _rank_vs_wealth(levels, backtest):
    path = backtest / "analysis/performance_extended.csv"
    if not path.is_file():
        return ""
    target = levels.loc[levels.role.eq("target")]
    perf = pd.read_csv(path)
    full = perf.loc[perf.cost_bps.eq(5) & perf.scope.eq("full_validation") & perf.window_complete
                    & perf.model_id.isin(target.model_id)]
    if target.mean_rank_ic.notna().sum() and full.net_cagr.notna().sum():
        highest_ic = target.loc[target.mean_rank_ic.idxmax()]
        highest_net = full.loc[full.net_cagr.idxmax()]
        return (f"十二个目标模型的最高 IC 来自 {highest_ic.model_id}（{highest_ic.mean_rank_ic:.5f}）。"
                f"在有完整路径的目标模型中，5 bps 净 CAGR 最高的是 {highest_net.model_id}"
                f"（{highest_net.net_cagr:.2%}）。目标组比较涉及不同的可用股票池。")
    return ""


def _actual_fit_count(validation, matrix):
    manifests = sorted((validation / "tune").glob("*/manifest.json"))
    actual = sum(read_json(path)["new_fits"] for path in manifests)
    if actual != matrix.expected_new_fits.sum():
        raise ValueError("Actual candidate fit count differs from the frozen experiment matrix.")
    return actual


def build_report(validation, backtest):
    analysis = validation / "analysis"
    levels = pd.read_csv(analysis / "model_prediction_summary.csv")
    pairs = pd.read_csv(analysis / "paired_rank_ic_summary.csv")
    primary = pairs.loc[pairs.inference_family.eq("primary")]
    sensitivity = pairs.loc[pairs.inference_family.eq("sensitivity")]
    descriptive = pairs.loc[pairs.inference_family.eq("descriptive")]
    matrix = pd.read_csv(validation / "Feature_V2_Experiment_Matrix.csv")
    target_count = matrix.role.eq("target").sum()
    fit_count = _actual_fit_count(validation, matrix)
    net_summary = backtest / "inference/paired_net_return_summary.csv"
    net = pd.read_csv(net_summary) if net_summary.is_file() else None
    fit_counts = matrix.loc[matrix.role.eq("target"), "expected_new_fits"].sum()
    archive_count = int(matrix.status.eq("archive").sum())
    report = [
        "# Feature Selection V2 验证报告",
        "",
        "NYU Tandon · Machine Learning in Financial Engineering · Project 2 · Team 2-T1",
        "",
        "## 设计、样本与数据版本",
        "",
        "十二个目标实验为 A Core V2、B Core V2 + 普通 BM/EP、C Core V2 + Snapshot BM/EP、D Core V2 + "
        "Snapshot BM/GP。尾号 1、2、3 分别对应 Ridge、Random Forest 和 LightGBM。对照模型在各自的共同池内独立选参，"
        "两个不同股票池的目标表现仅作描述性对照。",
        "",
        f"清单列出 {target_count} 个目标实验和 {len(matrix) - target_count} 个同池对照或敏感性实验。"
        f"共新增 {fit_count} 次候选拟合，其中目标 {fit_counts} 次、其余 {fit_count - fit_counts} 次，"
        f"另复用 {archive_count} 个经哈希与矩阵检查的历史任务。每个实际训练任务沿用 8 套候选、随机种子 42 和固定参数设置。",
        "",
        "因子及目标按信号月在共同池内重新计算 1%/99% 缩尾、z-score、收益秩和排名成熟日。最后两个研发截止日分别为 "
        "2016-01-29、2020-01-31。预测资格按信号日特征决定，成熟的个股收益和排名另行核对。所有持有期根据同一交易日历匹配。"
        "样本键、标签、执行日与输入矩阵留存哈希。Core V2 输入依次为 mom_12_1、idio_vol_252d、"
        "avg_dollar_volume_21d、beta_252d、vol_stress_21_252、sector_relative_6m_resid。",
        "",
        _coverage_table(validation / "prepared/sample_fingerprints.csv"),
        "Snapshot 早期 2006 年 1–4 月缺少可核对标识，对应月份保留缺失。GP 限定为同源四个连续季度的"
        "毛利润之和除以 ATQ，并沿用上游的金融行业筛除。BM/GP 池只要求 BM、GP 和 Core 具备，"
        "BM/EP/GP 三项同时具备的池用于替换实验。",
        "",
        _pool_composition(validation),
        "普通 Compustat + SEC 使用经过审核的公开日规则，财务金额仍可能含后续重述。Snapshot 来自已提取的历史版本，"
        "第三方分发、授权及实际历史可获取日仍有不确定性。同财季敏感性固定信号日、证券、财季、估值分母、市值日期"
        "和 EP 对应的四个连续季度，并额外匹配发行人 CIK 和 SEC 所报的精确期末日，同时遵守两源各自可用规则。"
        "剩余差异可能涉及金额版本及构建口径。",
        "",
        "使用标准财季编号先匹配得到初训 39,570、验证 17,078 个合格股票月。加入发行人和精确期末日守门后，"
        "初训和验证分别减少 262、18 个股票月，详见 [匹配敏感性覆盖](results/feature_v2_validation_v04/vintage_matching_sensitivity/coverage.csv)。",
        "",
        _source_table(validation),
        "上表计算的是财务因子原值及其排序。已对应的同财季股票月仍由两源各自的可用规则筛出，"
        "源级一致性无法单独验证快照实际发放时点。",
        "",
        "## 十二个目标模型",
        "",
        _selected_models(levels),
        "选参使用验证月均 Spearman Rank IC。表中 Rank IC 采用有效月的真实相关系数，"
        "候选选择对恒定分数的月份沿用预设的零分规则。D10−D1 先分箱，再核验两端实际持有期毛收益。"
        "表中 Top 50 毛收益来自 0 bps 已核实持仓路径。预测诊断 CSV 同时保留回放源表中的同口径月度诊断。"
        "缺失项保持空白。ICIR 为月均 IC 除以月度样本标准差。",
        "",
        "## 同池主要配对",
        "",
        _paired_table(primary),
        f"IC 家族 {len(primary)} 项比较中，原始双侧 p < 0.05 的有 {primary.p_value.lt(.05).sum()} 项，"
        f"Holm 调整后 p ≤ 0.05 的有 {primary.p_holm.le(.05).sum()} 项。"
        "置信区间为各比较的点态区间。缺失的计划检验仍计入 Holm 家族。",
        "",
    ]
    if not sensitivity.empty:
        report.extend(["### 同财季版本敏感性", "", _paired_table(sensitivity)])
    if not descriptive.empty:
        report.extend(["### 其他描述性配对", "", _paired_table(descriptive)])
    report.extend(["## 主要比较的方向", "", *_findings(pairs, net), ""])
    spectrum = _ridge_spectrum(validation, levels.set_index("model_id"))
    if spectrum:
        report.extend(["## Ridge 共线性", "", "下表使用岭回归实际训练矩阵中心化后的 X′X/N 特征值。"
                       "条件比率和 IC 均基于同一个 r1 股票池。", "", spectrum])
        ridge_change = primary.loc[primary.comparison_id.eq("core_minus_engineered")
                                   & primary.model_kind.eq("ridge"), "mean_difference"]
        if len(ridge_change) and ridge_change.iat[0] < 0:
            report.extend(["Core V2 的训练矩阵条件比率较低，Ridge 的同期 IC 也下降。观察结果未显示降冗余对应更高的 Ridge 排名能力。", ""])
    if net is not None:
        net_primary = net.loc[net.inference_family.eq("primary")]
        report.extend([
            "## 费后结果与推断边界", "",
            f"5 bps 月净收益家族有 {len(net_primary)} 项主要比较，Holm 校正后有"
            f" {net_primary.p_holm.le(.05).sum()} 项达到 5% 水平。完整比较、交易费用、"
            "流动性与行业暴露见 [Feature_V2_Backtest_Report.md](Feature_V2_Backtest_Report.md)。",
            "",
            _rank_vs_wealth(levels, backtest), "",
        ])
    report.extend([
        "验证期参与了八项候选选参且本阶段为探索性比较。Newey–West HAC(3) 与 Holm 校正"
        "分别处理月度相关和预设多重比较。同财季版本分析为单列敏感性。",
        "",
        "## 产物与复现", "",
        "- [实验矩阵](results/feature_v2_validation_v04/Feature_V2_Experiment_Matrix.csv)"
        " · [配对设计](results/feature_v2_validation_v04/Pair_Matrix.csv)",
        "- [样本指纹](results/feature_v2_validation_v04/prepared/sample_fingerprints.csv)"
        " · [输入及审计清单](results/feature_v2_validation_v04/prepared/manifest.json)",
        "- [完整预测评价](results/feature_v2_validation_v04/analysis/model_prediction_summary.csv)"
        " · [月度与滚动 IC](results/feature_v2_validation_v04/analysis/model_prediction_monthly.csv)"
        " · [年度 IC](results/feature_v2_validation_v04/analysis/model_prediction_annual.csv)",
        "- [配对 IC 主表](results/feature_v2_validation_v04/analysis/paired_rank_ic_summary.csv)"
        " · [月度配对](results/feature_v2_validation_v04/analysis/paired_rank_ic_monthly.csv)"
        " · [年度配对](results/feature_v2_validation_v04/analysis/paired_rank_ic_annual.csv)",
        "- [候选、参数和预测](results/feature_v2_validation_v04/tune/)"
        " · [英文 Rank IC 图](results/feature_v2_validation_v04/analysis/figures/01_rank_ic_comparison.pdf)"
        " · [回归测试记录](results/feature_v2_validation_v04/regression_tests.log)",
        "", "复核既有输出时可用 `python -m portfolio_fe.feature_v2_analysis --validation-out "
        "results/feature_v2_validation_v04/analysis_repro --backtest-out "
        "results/feature_v2_backtest_v04/inference_repro` 写入新目录。",
    ])
    return "\n".join(report) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--backtest", type=Path, default=BACKTEST)
    parser.add_argument("--out", type=Path, default=Path("Feature_V2_Validation_Report.md"))
    args = parser.parse_args(argv)
    report = build_report(args.validation, args.backtest)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
