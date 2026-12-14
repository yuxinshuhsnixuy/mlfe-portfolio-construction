"""Single-factor IC, chronological stability, and market-state diagnostics."""

import json
from math import sqrt

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm

from .factor_diagnostics import REPRESENTATIONS
from .features import FEATURES
from .metrics import hac_mean
from .validation_plots import FEATURE_LABELS, STYLE, _figure, _grid


LABELS = {
    **FEATURE_LABELS,
    "avg_dollar_volume_21d": "Log dollar volume",
    "sector_relative_6m": "Sector-relative momentum",
}
WINDOW_LABELS = {"train": "Training", "validation": "Validation"}
WINDOW_COLORS = {"train": "#225A92", "validation": "#A9472C"}
CURVE_COLOR = "#008272"
NEUTRAL = "#8B9CAA"
IC_KEYS = ["window", "representation", "feature", "measure"]
STATE_RULES = {
    "trailing_return": ("nonpositive", "positive"),
    "trailing_volatility": ("low", "high"),
}
INTERVAL_Z = float(norm.ppf(0.975))


def _correlations(features, outcome):
    """Pearson correlation between each column and one outcome on common rows."""
    if len(features) < 2:
        return np.full(features.shape[1], np.nan)
    x = features.to_numpy(dtype=float)
    y = outcome.to_numpy(dtype=float)
    varying = (np.ptp(x, axis=0) > 0) & (np.ptp(y) > 0)
    x = x - x.mean(axis=0)
    y = y - y.mean()
    scale = np.sqrt(np.square(x).sum(axis=0) * np.square(y).sum())
    return np.divide(y @ x, scale, out=np.full(len(scale), np.nan), where=varying & (scale > 0)).clip(-1, 1)


def _cross_section_ic(sample, columns):
    x = sample[list(columns)]
    outcome = sample.forward_return
    return {
        "rank_ic": _correlations(x.rank(method="average"), outcome.rank(method="average")),
        "pearson_ic": _correlations(x, outcome),
    }


def monthly_ic_tables(scored):
    """Equal-month IC inputs and a diagnostic trimming each outcome tail at 1%."""
    rows = []
    for window, frame in scored.items():
        for date, month in frame.groupby("signal_date", sort=True):
            verified = month.loc[np.isfinite(month.forward_return)]
            tail_limits = verified.forward_return.quantile([0.01, 0.99])
            trimmed = verified.loc[verified.forward_return.between(*tail_limits)]
            for representation, columns in REPRESENTATIONS.items():
                primary = _cross_section_ic(verified, columns)
                sensitivity = _cross_section_ic(trimmed, columns)
                for measure, values in primary.items():
                    rows.extend({
                        "window": window, "representation": representation, "feature": feature,
                        "measure": measure, "signal_date": date, "ic": value, "eligible_rows": len(month),
                        "verified_rows": len(verified), "trimmed_ic": trimmed_value, "trimmed_rows": len(trimmed),
                    } for feature, value, trimmed_value in zip(columns.values(), values, sensitivity[measure], strict=True))
    return pd.DataFrame(rows).sort_values([*IC_KEYS, "signal_date"], ignore_index=True)


def _bh_adjusted(pvalues):
    ordered = pvalues.dropna().sort_values()
    tests = len(ordered)
    adjusted = ordered * tests / np.arange(1, tests + 1)
    return adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1).reindex(pvalues.index)


def _ic_statistics(group, hac_lags):
    observed = group.ic.dropna()
    estimate = hac_mean(group.ic, group.signal_date, lags=hac_lags)
    mean, se, t = estimate["mean"], estimate["hac_se"], estimate["t_stat"]
    sd = observed.std(ddof=1)
    icir = mean / sd if sd > 0 else np.nan
    return {
        "calendar_months": len(group), "valid_months": estimate["observations"], "mean_ic": mean,
        "median_ic": observed.median(), "sd_ic": sd, "icir": icir, "annualized_icir": icir * sqrt(12),
        "positive_rate": observed.gt(0).mean(), "negative_rate": observed.lt(0).mean(),
        "hac_lags": hac_lags, "hac_se": se, "hac_t": t, "p_value_2sided": 2 * norm.sf(abs(t)),
        "ci_95_lower": mean - INTERVAL_Z * se, "ci_95_upper": mean + INTERVAL_Z * se,
        "verified_rows": int(group.verified_rows.sum()),
    }


def _summarize(monthly, group_keys, hac_lags):
    rows = [{**dict(zip(group_keys, keys, strict=True)), **_ic_statistics(group, hac_lags)}
            for keys, group in monthly.groupby(group_keys, sort=False)]
    return pd.DataFrame(rows)


def _ic_summary(monthly, hac_lags):
    result = _summarize(monthly, IC_KEYS, hac_lags)
    family_keys = ["window", "representation", "measure"]
    families = result.groupby(family_keys).p_value_2sided
    result["p_value_bh_fdr"] = families.transform(_bh_adjusted)
    result["fdr_family_tests"] = families.transform("count")
    return result


def _calendar_curves(monthly):
    output = []
    for _, group in monthly.groupby(IC_KEYS, sort=False):
        ordered = group.copy()
        months = pd.PeriodIndex(ordered.signal_date, freq="M")
        scores = pd.Series(ordered.ic.to_numpy(), index=months)
        calendar = pd.period_range(months.min(), months.max(), freq="M")
        scores = scores.reindex(calendar)
        ordered["cumulative_ic"] = scores.cumsum().reindex(months).to_numpy()
        for lookback in (12, 24):
            rolling = scores.rolling(lookback, min_periods=lookback)
            mean, sd = rolling.mean(), rolling.std(ddof=1)
            ordered[f"rolling_{lookback}m_mean_ic"] = mean.reindex(months).to_numpy()
            ordered[f"rolling_{lookback}m_icir"] = (mean / sd.where(sd.gt(0))).reindex(months).to_numpy()
        output.append(ordered)
    return pd.concat(output, ignore_index=True)


def _stability(monthly, summary):
    directions = summary.pivot(index=IC_KEYS[1:], columns="window", values="mean_ic")
    rows, leave_out = [], []
    for (window, representation, feature, measure), group in monthly.groupby(IC_KEYS, sort=False):
        keys = {"window": window, "representation": representation, "feature": feature, "measure": measure}
        used = group.dropna(subset=["ic"])
        train_mean, validation_mean = directions.loc[(representation, feature, measure), ["train", "validation"]]
        current = used.ic
        if len(used):
            outliers = current.abs().nlargest(3).index
            largest = used.loc[outliers[0]]
            abs_total = current.abs().sum()
            first, last = current.quantile([0.05, 0.95])
            trimmed = current.loc[current.between(first, last)]
        else:
            outliers, largest, abs_total, trimmed = [], {}, 0, current
        years = used.signal_date.dt.year
        for year in years.unique():
            kept = used.loc[years.ne(year)]
            left_mean = kept.ic.mean()
            leave_out.append({**keys, "excluded_year": year, "months_excluded": int(years.eq(year).sum()),
                              "remaining_months": len(kept), "mean_ic_without_year": left_mean,
                              "change_vs_full_mean_ic": left_mean - current.mean()})
        baseline_sign = np.sign(train_mean)
        comparison = used.assign(month=used.signal_date.dt.to_period("M").astype(int))
        previous = comparison.ic.shift()
        adjacent = comparison.month.diff().eq(1) & comparison.ic.ne(0) & previous.ne(0)
        rows.append({
            **keys, "training_mean_ic": train_mean, "validation_mean_ic": validation_mean,
            "validation_minus_training_ic": validation_mean - train_mean,
            "mean_ic_sign_flips": bool(train_mean * validation_mean < 0),
            "share_months_matching_training_sign": current.map(np.sign).eq(baseline_sign).mean(),
            "adjacent_nonzero_pair_count": int(adjacent.sum()),
            "adjacent_ic_sign_agreement": np.sign(comparison.loc[adjacent, "ic"]).eq(np.sign(previous[adjacent])).mean(),
            "largest_absolute_ic_month": largest.get("signal_date", pd.NaT),
            "largest_absolute_ic_month_value": largest.get("ic", np.nan),
            "top_three_share_of_absolute_ic": float(current.loc[outliers].abs().sum() / abs_total) if abs_total else np.nan,
            "mean_ic_without_three_largest_absolute_months": current.drop(index=outliers).mean(),
            "mean_ic_after_5pct_month_tail_trim": trimmed.mean(),
        })
    return pd.DataFrame(rows), pd.DataFrame(leave_out)


def _tail_sensitivity(monthly, hac_lags):
    rows = []
    for keys, group in monthly.groupby(IC_KEYS, sort=False):
        paired = group.dropna(subset=["ic", "trimmed_ic"])
        difference = hac_mean(paired.trimmed_ic - paired.ic, paired.signal_date, lags=hac_lags)
        rows.append({
            **dict(zip(IC_KEYS, keys, strict=True)), "paired_months": len(paired),
            "intact_verified_rows": int(paired.verified_rows.sum()), "trimmed_verified_rows": int(paired.trimmed_rows.sum()),
            "mean_ic_intact": paired.ic.mean(), "mean_ic_trimmed": paired.trimmed_ic.mean(),
            "mean_ic_trimmed_minus_intact": difference["mean"], "difference_hac_t": difference["t_stat"],
        })
    return pd.DataFrame(rows)


def _regime_calendar(monthly, benchmark):
    signals = monthly[["window", "signal_date"]].drop_duplicates().sort_values("signal_date")
    end = signals.signal_date.max()
    daily = benchmark.loc[benchmark.date.le(end)].set_index("date", verify_integrity=True).sort_index()
    trailing_sessions = 63
    daily_returns = daily.sp500_total_ret.rolling(trailing_sessions, min_periods=trailing_sessions)
    market = pd.DataFrame({
        "market_return_63d": daily_returns.apply(lambda values: (1 + values).prod() - 1, raw=True),
        "market_daily_volatility_63d": daily_returns.std(ddof=1),
    })
    signals = signals.join(market, on="signal_date", validate="1:1")
    training_vol = signals.loc[signals.window.eq("train"), "market_daily_volatility_63d"]
    threshold = float(training_vol.median())
    if not np.isfinite(threshold):
        raise ValueError("No complete 63-session training volatility is available to define market states.")
    signals["trailing_return"] = np.where(signals.market_return_63d.gt(0), "positive", "nonpositive")
    signals["trailing_volatility"] = np.where(signals.market_daily_volatility_63d.gt(threshold), "high", "low")
    for variable, state in zip(market.columns, STATE_RULES, strict=True):
        signals[state] = signals[state].mask(signals[variable].isna())
    policy = {
        "benchmark": "sp500_total_ret", "trailing_trading_sessions": trailing_sessions,
        "latest_date_used": end.strftime("%Y-%m-%d"), "return_positive_threshold": 0,
        "high_volatility_threshold_training_median_daily_sd": threshold,
        "training_months_used_to_fit_volatility_threshold": int(training_vol.count()),
        "information_cutoff": "Close of the signal date, inclusive",
    }
    return signals, policy


def _regime_summary(monthly, states, hac_lags):
    regime_months = states.melt(["window", "signal_date"], list(STATE_RULES), "state_variable", "market_state")
    joined = monthly.merge(regime_months, on=["window", "signal_date"], validate="m:m")
    keys = [*IC_KEYS, "state_variable", "market_state"]
    summary = _summarize(joined, keys, hac_lags)
    summary["few_months_flag"] = summary.valid_months.lt(12)
    return summary


def _primary(table):
    return table.loc[table.representation.eq("model_ready") & table.measure.eq("rank_ic")]


def _point_comparison(summary, column, title, xlabel, intervals=False):
    figure = _figure(8.8, 6.2)
    axis = figure.subplots()
    primary = _primary(summary)
    order = primary.loc[primary.window.eq("train")].sort_values("mean_ic").feature
    ypos = np.arange(len(order))
    for offset, (window, label) in zip((-0.16, 0.16), WINDOW_LABELS.items(), strict=True):
        group = primary.loc[primary.window.eq(window)].set_index("feature").reindex(order)
        if intervals:
            low = group[column] - group.ci_95_lower
            high = group.ci_95_upper - group[column]
            axis.errorbar(group[column], ypos + offset, xerr=np.vstack([low, high]), fmt="o",
                          color=WINDOW_COLORS[window], capsize=2.7, ms=4.0, label=label, zorder=3)
        else:
            axis.barh(ypos + offset, group[column], height=0.28, color=WINDOW_COLORS[window], label=label, zorder=3)
    if column == "positive_rate":
        axis.axvline(0.5, color=NEUTRAL, lw=1)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.set_xlim(0, 1)
    else:
        axis.axvline(0, color=NEUTRAL, lw=1)
    axis.set_yticks(ypos, [LABELS[name] for name in order])
    axis.set(title=title, xlabel=xlabel)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    _grid(axis, "x")
    return figure


def _ic_scatter(summary):
    figure = _figure(8.1, 6.1)
    axis = figure.subplots()
    values = _primary(summary).pivot(index="feature", columns="window", values="mean_ic")
    limit = max(float(values.abs().max().max()) * 1.2, 1e-9)
    axis.axhline(0, color=NEUTRAL, lw=0.8)
    axis.axvline(0, color=NEUTRAL, lw=0.8)
    axis.plot([-limit, limit], [-limit, limit], ls="--", color=NEUTRAL, lw=0.9, alpha=0.7)
    axis.scatter(values.train, values.validation, s=34, color=WINDOW_COLORS["train"], zorder=3)
    nearby = values.validation.abs().nlargest(4).index
    for feature, offset in zip(nearby, ((7, 6), (8, -13), (-8, -4), (7, 10)), strict=True):
        row = values.loc[feature]
        axis.annotate(LABELS[feature], (row.train, row.validation), xytext=offset,
                      textcoords="offset points", fontsize=8, ha="right" if offset[0] < 0 else "left")
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Training mean monthly Rank IC",
             ylabel="Validation mean monthly Rank IC", title="Single-factor Rank IC across windows")
    axis.set_aspect("equal", adjustable="box")
    _grid(axis, "both")
    return figure


def _time_panels(monthly, columns, title, ylabel):
    figure = _figure(13.0, 9.7)
    figure.suptitle(title, x=0.035, ha="left")
    axes = figure.subplots(nrows=4, ncols=4, sharex=True, sharey=True).ravel()
    primary = _primary(monthly)
    palette = [("#225A92", "#A9472C"), ("#4678AA", "#CB745C")]
    validation_begins = primary.loc[primary.window.eq("validation"), "signal_date"].min().to_period("M").start_time
    training_ends = primary.loc[primary.window.eq("train"), "signal_date"].max().to_period("M").end_time.normalize()
    for feature, axis in zip(FEATURES, axes[:len(FEATURES)], strict=True):
        rows = primary.loc[primary.feature.eq(feature)]
        for index, (column, description) in enumerate(columns.items()):
            for color, (window, label) in zip(palette[index], WINDOW_LABELS.items(), strict=True):
                series = rows.loc[rows.window.eq(window)]
                axis.plot(series.signal_date, series[column], color=color, lw=1.0 if index == 0 else 1.4,
                          ls="-" if index == 0 else "--", label=f"{label} {description}".strip())
        axis.axhline(0, color=NEUTRAL, lw=0.8)
        axis.axvspan(training_ends, validation_begins, color="#E5EBF0", zorder=0)
        axis.set_title(LABELS[feature], loc="left", fontsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.xaxis.set_major_locator(mdates.YearLocator(3))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.tick_params(labelsize=8, labelbottom=True)
        _grid(axis)
    for unused in axes[len(FEATURES):]:
        unused.set_axis_off()
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-2].legend(handles, labels, loc="center", ncol=1, fontsize=9)
    figure.supylabel(ylabel, x=0.008, fontsize=10)
    return figure


def _year_heatmap(yearly):
    figure = _figure(13.2, 6.8)
    axis = figure.subplots()
    primary = _primary(yearly)
    matrix = primary.pivot(index="feature", columns="year", values="mean_ic").reindex(FEATURES)
    maximum = max(float(np.nanmax(np.abs(matrix))), 1e-9)
    cmap = LinearSegmentedColormap.from_list("ic_diverging", ["#A9472C", "#F5F8FB", "#225A92"])
    image = axis.imshow(matrix, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum))
    axis.set_yticks(np.arange(len(matrix)), [LABELS[name] for name in matrix.index])
    axis.set_xticks(np.arange(len(matrix.columns)), matrix.columns)
    first_validation = primary.loc[primary.window.eq("validation"), "year"].min()
    cutoff = matrix.columns.get_loc(first_validation) - 0.5
    axis.axvline(cutoff, color="#192E42", lw=1.6)
    for (row, col), value in np.ndenumerate(matrix.to_numpy()):
        color = "white" if abs(value) > maximum * 0.61 else "#172D42"
        axis.text(col, row, f"{value:+.03f}", va="center", ha="center", color=color, fontsize=7.2)
    figure.colorbar(image, ax=axis, shrink=0.8, label="Mean monthly Rank IC")
    axis.set(title="Calendar-year factor Rank IC", xlabel=f"Signal year     |     Validation starts in {first_validation}")
    axis.tick_params(length=0)
    return figure


def _state_comparison(regimes):
    figure = _figure(13.0, 7.2)
    axes = figure.subplots(nrows=2, ncols=2, sharey=True, sharex=True)
    figure.suptitle("Single-factor Rank IC by trailing market state", x=0.025, ha="left")
    rows = _primary(regimes)
    ypos = np.arange(len(FEATURES))
    for col, variable in enumerate(STATE_RULES):
        for row, window in enumerate(WINDOW_LABELS):
            axis = axes[row, col]
            filtered = rows.loc[rows.window.eq(window) & rows.state_variable.eq(variable)]
            for index, state in enumerate(STATE_RULES[variable]):
                subset = filtered.loc[filtered.market_state.eq(state)].set_index("feature").reindex(FEATURES)
                counts = subset.valid_months.dropna().astype(int)
                n = str(counts.min()) if counts.nunique() <= 1 and len(counts) else "varies"
                axis.barh(ypos + (-0.16, 0.16)[index], subset.mean_ic, height=0.27,
                          color=(WINDOW_COLORS["train"], CURVE_COLOR)[index], label=f"{state.capitalize()} · {n} months")
            axis.axvline(0, color=NEUTRAL, lw=0.8)
            axis.set_yticks(ypos, [LABELS[feature] for feature in FEATURES], fontsize=8)
            axis.set_title(f"{WINDOW_LABELS[window]} · {variable.replace('_', ' ')}", loc="left", fontsize=10)
            axis.legend(loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2, fontsize=8)
            _grid(axis, "x")
    figure.supxlabel("Mean monthly Rank IC", fontsize=10)
    return figure


def plot_ic(figures_dir, monthly, summary, yearly, regimes):
    with mpl.rc_context(STYLE):
        builders = {
            "ic_ranked_mean": lambda: _point_comparison(summary, "mean_ic", "Ranked mean single-factor Rank IC", "Mean monthly Rank IC"),
            "ic_confidence_intervals": lambda: _point_comparison(summary, "mean_ic", "Single-factor Rank IC with pointwise 95% HAC intervals", "Mean monthly Rank IC", intervals=True),
            "ic_annualized_icir": lambda: _point_comparison(summary, "annualized_icir", "Single-factor annualized ICIR", "Monthly ICIR × √12"),
            "ic_window_scatter": lambda: _ic_scatter(summary),
            "ic_positive_rate": lambda: _point_comparison(summary, "positive_rate", "Frequency of positive single-factor Rank IC", "Share of valid months"),
            "ic_monthly_panels": lambda: _time_panels(monthly, {"ic": ""}, "Monthly single-factor Rank IC", "Monthly Rank IC"),
            "ic_cumulative_panels": lambda: _time_panels(monthly, {"cumulative_ic": ""}, "Cumulative single-factor Rank IC by window", "Sum of monthly Rank IC"),
            "ic_rolling_mean": lambda: _time_panels(monthly, {"rolling_12m_mean_ic": "12m", "rolling_24m_mean_ic": "24m"}, "Rolling single-factor Rank IC by window", "Mean monthly Rank IC"),
            "ic_rolling_icir": lambda: _time_panels(monthly, {"rolling_12m_icir": "12m", "rolling_24m_icir": "24m"}, "Rolling single-factor ICIR by window", "Monthly ICIR"),
            "ic_calendar_year_heatmap": lambda: _year_heatmap(yearly),
            "ic_regime_comparison": lambda: _state_comparison(regimes),
        }
        vector = {"ic_confidence_intervals", "ic_rolling_mean", "ic_calendar_year_heatmap", "ic_regime_comparison"}
        for name, build in builders.items():
            figure = build()
            figure.savefig(figures_dir / f"{name}.png", dpi=300)
            if name in vector:
                figure.savefig(figures_dir / f"{name}.pdf")
            figure.clear()


def run_ic(scored, benchmark, out, config):
    """Write factor IC and stability results from the two audited analysis windows."""
    tables_dir, figures_dir, diagnostics_dir = (out / name for name in ("tables", "figures", "diagnostics"))
    for directory in (tables_dir, figures_dir, diagnostics_dir):
        directory.mkdir(parents=True, exist_ok=True)
    monthly = _calendar_curves(monthly_ic_tables(scored))
    summary = _ic_summary(monthly, config.hac_lags)
    yearly = _summarize(monthly.assign(year=monthly.signal_date.dt.year), [*IC_KEYS, "year"], config.hac_lags)
    stability, leave_year_out = _stability(monthly, summary)
    states, policy = _regime_calendar(monthly, benchmark)
    regimes = _regime_summary(monthly, states, config.hac_lags)
    tables = {
        "ic_monthly": monthly, "ic_summary": summary, "ic_calendar_year": yearly,
        "ic_stability": stability, "ic_regime_summary": regimes, "ic_leave_one_year_out": leave_year_out,
        "ic_tail_sensitivity": _tail_sensitivity(monthly, config.hac_lags),
    }
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    states.to_csv(diagnostics_dir / "ic_regime_months.csv", index=False, date_format="%Y-%m-%d")
    (diagnostics_dir / "ic_regime_policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    plot_ic(figures_dir, monthly, summary, yearly, regimes)
