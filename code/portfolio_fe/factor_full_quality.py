"""Factor definitions, data coverage, tails, and preprocessing diagnostics."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .features import FEATURES, standardize_cross_section
from .validation_plots import FEATURE_LABELS, STYLE, _figure, _grid


DEFINITION_COLUMNS = (
    "factor", "category", "formula", "lookback_trading_days", "economic_intuition",
    "prior_direction", "potential_weaknesses",
)
QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
WINDOW_COLORS = {"train": "#225A92", "validation": "#A9472C"}
WINDOW_LABELS = {"train": "Training", "validation": "Validation"}
RAW_FIELDS = [f"raw_{factor}" for factor in FEATURES]
KEYS = ["signal_date", "permno"]
NEAR_ZERO_RELATIVE_SD = 1e-8


def factor_definitions(minimum_peers=3):
    records = [
        ("mom_3m", "Momentum", "prod(1 + ret_total[t-j], j=0..62) - 1", "63 including signal day",
         "过去一个季度的累计涨跌，刻画较近趋势。", "趋势延续假设预期正，最近一个月反转效应可能削弱该关系。",
         "包含最近21日，且与均线和其他动量窗口重叠。"),
        ("mom_6m", "Momentum", "prod(1 + ret_total[t-j], j=0..125) - 1", "126 including signal day",
         "过去半年的累计涨跌，刻画中期延续。", "趋势延续假设预期正，较短周期反转可能抵消。",
         "包含最近21日，且可能包含行业共振。"),
        ("mom_12_1", "Momentum", "prod(1 + ret_total[t-j], j=21..251) - 1", "231 within trailing 252, skip 21",
         "保留更长的历史趋势并排除最近约一个月。", "动量延续假设预期正。",
         "有更长的完整日历史要求。与3、6个月动量的对照同时改变回看长度和是否跳月。"),
        ("ma20_60", "Trend", "mean_20(price_usd / cum_price_factor) / mean_60(price_usd / cum_price_factor) - 1",
         "20 and 60 including signal day", "短均线超过长均线时表征近端上涨趋势。",
         "趋势延续假设预期正，过度伸展后的反转可能压低短期收益。",
         "对跌涨路径和窗口端点敏感，与短期动量重叠。报价型价格也能进入滚动均线。"),
        ("ma50_200", "Trend", "mean_50(price_usd / cum_price_factor) / mean_200(price_usd / cum_price_factor) - 1",
         "50 and 200 including signal day", "较短均线相对长期均线的位置，过滤部分短期波动。",
         "趋势延续假设预期正。", "反转后的响应滞后，与中期动量共享价格趋势。"),
        ("vol_21d", "Volatility", "sample_std_21(ret_total), ddof=1", "21 including signal day",
         "对近期冲击最敏感的日总收益波动。", "低波动假设下高波动预期负，风险补偿方向可能相反。",
         "容易被单日事件推高，且样本标准差不稳定。"),
        ("vol_63d", "Volatility", "sample_std_63(ret_total), ddof=1", "63 including signal day",
         "衡量季度波动，介于短期冲击和年尺度稳定性之间。", "低波动假设下预期负，方向取决于风险补偿和市场环境。",
         "窗口嵌套，与其他总波动因子高度重叠。"),
        ("vol_252d", "Volatility", "sample_std_252(ret_total), ddof=1", "252 including signal day",
         "衡量年尺度日总波动，混合市场风险和个股风险。", "低波动假设下预期负，风险补偿可以给出相反方向。",
         "窗口长，难快速识别风险突变，与市场 Beta 和特质波动共享信息。"),
        ("avg_dollar_volume_21d", "Liquidity / trading activity", "log1p(mean_21(price_usd * volume_shares))",
         "21 including signal day", "反映以美元计量的交易活动，价格和规模都会影响其取值。",
         "若低流动性风险补偿主导则预期负，交易活跃也可能伴随较快的信息吸收，方向未定。",
         "成交额不能直接衡量冲击成本或买卖价差，高载荷可能反映大市值而非纯流动性。"),
        ("relative_volume", "Liquidity / trading activity",
         "mean(volume_shares * cum_share_factor, lags 0..20) / mean(volume_shares * cum_share_factor, lags 21..83)",
         "21 recent versus preceding 63, non-overlapping", "衡量近期成交活跃度相对自身历史的变化。",
         "信息扩散和关注度冲击可能给出不同方向，无统一单调先验。",
         "此前63日均量须为正，低基期可放大比率。高成交量不区分买卖方向。"),
        ("beta_252d", "Market risk", "sample_cov_252(ret_total - rf_ret, mkt_excess_ret) / sample_var_252(mkt_excess_ret)",
         "252 including signal day", "衡量个股超额收益对市场超额收益的线性敏感度，等同带截距回归的斜率。",
         "标准风险补偿假设预期正，低 Beta 异常或市场状态可能改变样本方向。",
         "市场方差须为正且有变化。估计值依赖市场代理、历史窗口及风险状态。"),
        ("idio_vol_252d", "Market risk",
         "sqrt(sample_var_252(ret_total - rf_ret) - beta_252d * sample_cov_252(ret_total - rf_ret, mkt_excess_ret))",
         "252 including signal day", "带截距市场回归残差的样本标准差，分母 N−1，隔离一个市场因子解释之外的风险。",
         "若低特质波动异常成立则预期负，传统分散化叙事本身未给出稳定方向。",
         "市场模型遗漏的行业或其他共同风险仍会计入残差。与总波动的构成有直接联系。"),
        ("sector_relative_6m", "Industry relative",
         f"mom_6m_i - mean(mom_6m of other same-date FF12 constituents), at least {minimum_peers} valid peers",
         "126 including signal day, same-month FF12 peers", "把个股动量与同一历史 FF12 行业的其他指数成分比较。",
         "行业内趋势延续假设预期正。",
         "指数同行等权且剔除自身与已确认退市证券。小行业、行业代码和共同缺失可影响行业基准。"),
    ]
    result = pd.DataFrame.from_records(records, columns=DEFINITION_COLUMNS)
    if tuple(result.factor) != FEATURES:
        raise ValueError("Factor dictionary is out of sync with the ordered model inputs.")
    return result


def membership_cohorts(windows, membership_history=None):
    """Prior-month membership status, independent of prices, eligibility and labels."""
    if membership_history is None:
        membership_history = pd.concat([panel[KEYS] for panel in windows.values()], ignore_index=True)
    history = membership_history[KEYS].copy()
    latest = max(panel.signal_date.max() for panel in windows.values())
    history = history.loc[history.signal_date.le(latest)]
    history["month"] = history.signal_date.dt.to_period("M")
    if history.duplicated(["month", "permno"]).any():
        raise ValueError("Prior-month membership history must be unique by month and PERMNO.")
    months = pd.Index(history.month.unique())
    members = pd.MultiIndex.from_frame(history[["month", "permno"]])
    earliest = history.groupby("permno").month.min()
    output = {}
    for window, panel in windows.items():
        month = panel.signal_date.dt.to_period("M")
        previous = month - 1
        previous_key = pd.MultiIndex.from_arrays([previous, panel.permno])
        current_key = pd.MultiIndex.from_arrays([month, panel.permno])
        if not current_key.isin(members).all():
            raise ValueError(f"Membership history omits members present in the {window} panel.")
        left_censored = ~previous.isin(months)
        prior_member = previous_key.isin(members)
        seen_earlier = panel.permno.map(earliest).lt(month)
        cohort = np.select(
            [left_censored, prior_member, seen_earlier],
            ["prior_month_unavailable", "continuing", "returning_after_gap"],
            default="first_observed_entry",
        )
        output[window] = pd.Series(cohort, index=panel.index, name="membership_cohort")
    return output


def _finite_members(panel):
    values = panel[RAW_FIELDS].set_axis(FEATURES, axis=1)
    return values.where(np.isfinite(values))


def _summarize_distributions(stages, window):
    rows = []
    for stage, frame in stages.items():
        for factor in FEATURES:
            values = frame[factor].dropna()
            quantiles = values.quantile(list(QUANTILES))
            iqr = quantiles.loc[0.75] - quantiles.loc[0.25]
            extremes = values.lt(quantiles.loc[0.25] - 3 * iqr) | values.gt(quantiles.loc[0.75] + 3 * iqr)
            sd = values.std(ddof=1)
            near_zero = float(values.std(ddof=0)) <= NEAR_ZERO_RELATIVE_SD * max(1, abs(quantiles.loc[0.50]))
            rows.append({
                "window": window, "stage": stage, "factor": factor, "pool_rows": len(frame),
                "observations": len(values), "missing": len(frame) - len(values),
                "missing_rate": 1 - len(values) / len(frame), "mean": values.mean(), "sample_sd": sd,
                "min": values.min(), "max": values.max(), "skewness": values.skew(),
                "excess_kurtosis": values.kurt(), "unique_values": values.nunique(),
                "unique_share": values.nunique() / len(values) if len(values) else np.nan,
                "furthest_tukey_fence_rows": int(extremes.sum()), "near_zero_variance": near_zero,
                **{f"p{round(q * 100):02d}": value for q, value in quantiles.items()},
            })
    return rows


def _coverage_and_clipping(window, panel, raw, limits):
    monthly, clipping, winsorized = [], [], []
    for date, group in panel.groupby("signal_date", sort=True):
        raw_month = raw.loc[group.index]
        eligible = group.index[group.eligible]
        raw_eligible = raw_month.loc[eligible]
        ready = group.loc[eligible, list(FEATURES)]
        bounds = raw_eligible.quantile(list(limits))
        clipped = raw_eligible.clip(bounds.iloc[0], bounds.iloc[1], axis=1)
        winsorized.append(clipped)
        for factor in FEATURES:
            before = raw_eligible[factor]
            after = ready[factor]
            available = raw_month[factor].count()
            monthly.append({
                "window": window, "signal_date": date, "factor": factor, "member_rows": len(group),
                "raw_available_rows": available, "raw_missing_rows": len(group) - available,
                "raw_coverage": available / len(group), "eligible_rows": len(eligible),
                "eligible_fraction": len(eligible) / len(group), "ready_available_rows": after.count(),
            })
            raw_sd = before.std(ddof=0)
            clipped_sd = clipped[factor].std(ddof=0)
            threshold = NEAR_ZERO_RELATIVE_SD * max(1, abs(before.median()))
            count = len(before)
            clipping.append({
                "window": window, "signal_date": date, "factor": factor, "eligible_rows": count,
                "lower_clip": bounds.iloc[0][factor], "upper_clip": bounds.iloc[1][factor],
                "clipped_low_rows": int(before.lt(bounds.iloc[0][factor]).sum()),
                "clipped_high_rows": int(before.gt(bounds.iloc[1][factor]).sum()),
                "raw_population_sd": raw_sd, "winsorized_population_sd": clipped_sd,
                "raw_near_zero": raw_sd <= threshold, "winsorized_near_zero": clipped_sd <= threshold,
                "ready_mean": after.mean(), "ready_population_sd": after.std(ddof=0),
                "ready_near_zero": after.std(ddof=0) <= NEAR_ZERO_RELATIVE_SD,
                "eligible_raw_unique": before.nunique(), "winsorized_unique": clipped[factor].nunique(),
                "ready_unique": after.nunique(),
                "largest_raw_tie_fraction": before.value_counts().max() / count,
                "largest_ready_tie_fraction": after.value_counts().max() / count,
            })
    return monthly, clipping, pd.concat(winsorized).reindex(panel.index[panel.eligible])


def _stratified_coverage(window, panel, raw, cohort):
    missing = raw.isna()
    any_missing = missing.any(axis=1)
    missing = missing.assign(any_raw_feature_missing=any_missing, any_eligibility_exclusion=~panel.eligible)
    strata = {
        "calendar_year": panel.signal_date.dt.year.astype("string"),
        "FF12": panel.ff12.astype("Int64").astype("string").fillna("unknown"),
        "membership_cohort": cohort,
    }
    rows = []
    for strata_name, series in strata.items():
        for level, group in missing.groupby(series, sort=True):
            for feature, number in group.sum().items():
                rows.append({
                    "window": window, "stratification": strata_name, "level": level, "factor": feature,
                    "members": len(group), "missing_or_excluded_rows": int(number),
                    "missing_or_excluded_rate": number / len(group),
                })
    return rows


def _extreme_cases(window, panel, stages):
    rows = []
    for stage in ("raw_members", "model_ready"):
        for factor in FEATURES:
            values = stages[stage][factor].dropna()
            for tail, sample in (("lower", values.nsmallest(3)), ("upper", values.nlargest(3))):
                for rank, (index, value) in enumerate(sample.items(), 1):
                    item = panel.loc[index]
                    rows.append({
                        "window": window, "stage": stage, "factor": factor, "tail": tail, "tail_rank": rank,
                        "signal_date": item.signal_date, "permno": item.permno, "value": value,
                        "eligible": item.eligible,
                    })
    return rows


def _size_overlap(window, panel):
    rows = []
    for date, group in panel.loc[panel.eligible].groupby("signal_date", sort=True):
        cap = group.signal_market_cap_usd
        pair = pd.DataFrame({"raw_log_dollar_volume": group.raw_avg_dollar_volume_21d,
                             "log_market_cap": np.log(cap.where(cap.gt(0)))})
        pair = pair.where(np.isfinite(pair)).dropna()
        rows.append({
            "window": window, "signal_date": date, "stock_months": len(pair),
            "pearson": pair.raw_log_dollar_volume.corr(pair.log_market_cap),
            "spearman": pair.raw_log_dollar_volume.corr(pair.log_market_cap, method="spearman"),
        })
    return rows


def _quality_summary(coverage, clipping, size):
    cover = coverage.assign(
        eligible_excluded=lambda rows: rows.member_rows - rows.eligible_rows,
    ).groupby(["window", "factor"], sort=False).agg(
        months=("signal_date", "size"), member_rows=("member_rows", "sum"),
        raw_missing_rows=("raw_missing_rows", "sum"), minimum_monthly_raw_coverage=("raw_coverage", "min"),
        mean_monthly_raw_coverage=("raw_coverage", "mean"), eligible_rows=("eligible_rows", "sum"),
        eligible_excluded=("eligible_excluded", "sum"), ready_available_rows=("ready_available_rows", "sum"),
    ).reset_index()
    cover["raw_missing_rate"] = cover.raw_missing_rows / cover.member_rows
    cover["ready_eligible_coverage"] = cover.ready_available_rows / cover.eligible_rows
    worst = coverage.loc[coverage.groupby(["window", "factor"]).raw_coverage.idxmin(),
                         ["window", "factor", "signal_date"]].rename(columns={"signal_date": "worst_coverage_month"})
    cover = cover.merge(worst, on=["window", "factor"], validate="1:1")
    clip = clipping.assign(
        clipped_rows=clipping.clipped_low_rows + clipping.clipped_high_rows,
        ready_abs_mean=clipping.ready_mean.abs(),
        ready_unit_sd_error=(clipping.ready_population_sd - 1).abs().where(~clipping.ready_near_zero),
        ready_distinct_loss=clipping.eligible_raw_unique - clipping.ready_unique,
    ).groupby(["window", "factor"], sort=False).agg(
        eligible_rows=("eligible_rows", "sum"), clipped_rows=("clipped_rows", "sum"),
        raw_near_zero_months=("raw_near_zero", "sum"), winsorized_near_zero_months=("winsorized_near_zero", "sum"),
        ready_near_zero_months=("ready_near_zero", "sum"), largest_ready_tie_fraction=("largest_ready_tie_fraction", "max"),
        maximum_absolute_ready_mean=("ready_abs_mean", "max"), maximum_ready_unit_sd_error=("ready_unit_sd_error", "max"),
        mean_distinct_values_lost=("ready_distinct_loss", "mean"),
    ).reset_index()
    clip["clip_fraction"] = clip.clipped_rows / clip.eligible_rows
    size_summary = size.groupby("window", sort=False).agg(
        signal_months=("signal_date", "size"), stock_months=("stock_months", "sum"),
        mean_pearson=("pearson", "mean"), mean_spearman=("spearman", "mean"),
        monthly_spearman_sd=("spearman", "std"),
    ).reset_index()
    return cover, clip, size_summary


def _coverage_figure(monthly):
    figure = _figure(10.6, 5.0)
    axis = figure.subplots()
    cohort = monthly.groupby(["window", "signal_date"], sort=True).agg(
        lowest_factor_coverage=("raw_coverage", "min"), eligible_fraction=("eligible_fraction", "first"),
    ).reset_index()
    for window, group in cohort.groupby("window", sort=False):
        label = WINDOW_LABELS[window]
        color = WINDOW_COLORS[window]
        axis.plot(group.signal_date, group.lowest_factor_coverage, color=color, linewidth=1.5, label=label)
        axis.plot(group.signal_date, group.eligible_fraction, color=color, linewidth=1.1, linestyle="--", alpha=0.85)
    window_handles, window_names = axis.get_legend_handles_labels()
    style_handles = [Line2D([], [], color="#536878", linestyle="-"), Line2D([], [], color="#536878", linestyle="--")]
    axis.legend(window_handles + style_handles, window_names + ["Lowest factor coverage", "All-feature eligibility"],
                ncol=2, loc="lower right")
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set(xlabel="Signal month", ylabel="Share of all historical members", title="Monthly factor availability")
    axis.set_ylim(bottom=min(0.985, min(cohort.eligible_fraction.min(), cohort.lowest_factor_coverage.min()) - 0.003),
                  top=1.002)
    _grid(axis)
    return figure


def _distribution_figure(stages, title, series, *, standardized=False):
    figure = _figure(12, 8.1)
    axes = figure.subplots(4, 4).ravel()
    for axis, feature in zip(axes, FEATURES):
        samples = [stages[key][feature].dropna() for key, _, _ in series]
        merged = pd.concat(samples, ignore_index=True)
        lower, upper = merged.quantile([0.005, 0.995]) if not standardized else (merged.min(), merged.max())
        if lower == upper:
            lower, upper = lower - 0.5, upper + 0.5
        bins = np.linspace(lower, upper, 28)
        for sample, (_, _, color) in zip(samples, series, strict=True):
            counts, _ = np.histogram(sample, bins)
            axis.stairs(counts / max(len(sample), 1), bins, color=color, linewidth=1.3)
        axis.set_title(FEATURE_LABELS[feature], loc="left", fontsize=10)
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(3))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.tick_params(axis="both", labelsize=8, length=0)
        axis.grid(axis="y", alpha=0.85)
    for axis in axes[len(FEATURES):]:
        axis.set_visible(False)
    key_axis = axes[len(FEATURES)]
    key_axis.set_visible(True)
    key_axis.set_axis_off()
    handles = [Line2D([], [], color=color, linewidth=1.5) for _, _, color in series]
    key_axis.legend(handles, [label for _, label, _ in series], loc="upper left", fontsize=10)
    figure.suptitle(title, x=0.015, ha="left")
    figure.supxlabel("Factor value" if not standardized else "Model-ready z-score", fontsize=10)
    figure.supylabel("Share of each sample per bin", fontsize=10)
    if not standardized:
        key_axis.text(0.05, 0.38, "Display range uses\npooled p0.5 to p99.5.", transform=key_axis.transAxes,
                      ha="left", va="top", fontsize=9, color="#455C6F")
    return figure


def _render_figures(out, coverage, distributions):
    with mpl.rc_context(STYLE):
        fig = _coverage_figure(coverage)
        fig.savefig(out / "quality_coverage_over_time.png", dpi=300)
        fig.savefig(out / "quality_coverage_over_time.pdf")
        for window, stages in distributions.items():
            fig = _distribution_figure(
                stages, f"{WINDOW_LABELS[window]} factor distributions before and after clipping",
                [("raw_eligible", "Raw eligible", WINDOW_COLORS[window]),
                 ("winsorized_eligible", "Winsorized eligible", "#008272")],
            )
            fig.savefig(out / f"quality_clipping_distributions_{window}.png", dpi=300)
        standardized = {window: stages["model_ready"] for window, stages in distributions.items()}
        fig = _distribution_figure(
            standardized, "Model-ready factor distributions", [
                (window, WINDOW_LABELS[window], WINDOW_COLORS[window]) for window in standardized
            ], standardized=True,
        )
        fig.savefig(out / "quality_model_ready_distributions.png", dpi=300)


def run_quality(
    windows: Mapping[str, pd.DataFrame], out: Path, *, membership_history=None, winsor_limits=(0.01, 0.99),
    minimum_peers=3,
):
    """Write auditable quality outputs for train/validation all-member panels."""
    out = Path(out)
    tables, figures, diagnostics = (out / name for name in ("tables", "figures", "diagnostics"))
    for directory in (tables, figures, diagnostics):
        directory.mkdir(parents=True, exist_ok=True)
    cohorts = membership_cohorts(windows, membership_history)
    description = factor_definitions(minimum_peers)
    description.to_csv(tables / "quality_factor_dictionary.csv", index=False, encoding="utf-8-sig")
    distribution_rows, coverage_rows, clipping_rows, stratified_rows, extremes, size_rows = [], [], [], [], [], []
    distributions = {}
    for window, panel in windows.items():
        raw = _finite_members(panel)
        raw_eligible = raw.loc[panel.eligible]
        ready = panel.loc[panel.eligible, list(FEATURES)]
        expected, _ = standardize_cross_section(raw_eligible, panel.signal_date, winsor_limits)
        np.testing.assert_allclose(ready, expected, atol=1e-10, rtol=1e-10)
        coverage, clipping, winsorized = _coverage_and_clipping(window, panel, raw, winsor_limits)
        stages = {"raw_members": raw, "raw_eligible": raw_eligible, "winsorized_eligible": winsorized, "model_ready": ready}
        distributions[window] = stages
        distribution_rows.extend(_summarize_distributions(stages, window))
        coverage_rows.extend(coverage)
        clipping_rows.extend(clipping)
        stratified_rows.extend(_stratified_coverage(window, panel, raw, cohorts[window]))
        extremes.extend(_extreme_cases(window, panel, stages))
        size_rows.extend(_size_overlap(window, panel))

    coverage = pd.DataFrame(coverage_rows)
    clipping = pd.DataFrame(clipping_rows)
    size = pd.DataFrame(size_rows)
    coverage_summary, clipping_summary, size_summary = _quality_summary(coverage, clipping, size)
    outputs = {
        "distribution_statistics": pd.DataFrame(distribution_rows), "coverage_summary": coverage_summary,
        "coverage_monthly": coverage, "preprocessing_summary": clipping_summary, "preprocessing_monthly": clipping,
        "missingness_by_group": pd.DataFrame(stratified_rows), "size_overlap_monthly": size,
        "size_overlap_summary": size_summary,
    }
    for name, frame in outputs.items():
        frame.to_csv(tables / f"quality_{name}.csv", index=False)
    pd.DataFrame(extremes).to_csv(diagnostics / "quality_local_distribution_extremes.csv", index=False)
    _render_figures(figures, coverage, distributions)
    return outputs
