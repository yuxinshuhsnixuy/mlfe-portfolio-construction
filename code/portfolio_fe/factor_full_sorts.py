"""Ex-ante factor portfolios, decile shapes, and target selection persistence."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import RAW_IDS
from .features import FEATURES
from .metrics import FORECAST_KEYS, hac_mean
from .raw_validation_diagnostics import monthly_risk_free


def _decile_labels(size):
    """Allocate descending scores, preserving the project's edge bucket sizes."""
    edge = size // 10
    middle = size - 2 * edge
    counts = np.full(8, middle // 8)
    counts[:middle % 8] += 1
    return np.repeat(np.arange(10, 0, -1), np.r_[edge, counts, edge])


def _return_rows(window, signal_date, signal, ordered, rf):
    hold = ordered.holding_return.to_numpy(copy=True)
    labels = ordered.forward_return.to_numpy()
    hold[ordered.entry_executable.eq(False).fillna(False).to_numpy(dtype=bool)] = rf
    if len(ordered) < 10:
        raise ValueError(f"{window} {signal_date}: fewer than ten eligible securities.")
    groups = _decile_labels(len(ordered))
    records = []
    missing = np.flatnonzero(~np.isfinite(hold))
    unresolved = [
        (window, signal_date, signal, int(groups[i]), int(ordered.permno.iloc[i]))
        for i in missing
    ]
    for basis, outcomes in (("settled", hold), ("verified_label", labels)):
        for decile in range(11):
            values = outcomes[groups == decile] if decile else outcomes
            available = np.isfinite(values)
            observed = int(available.sum())
            can_average = observed and (basis == "verified_label" or observed == len(values))
            records.append((window, signal_date, signal, basis, decile, len(values), observed,
                            float(values[available].mean()) if can_average else np.nan))
    return records, unresolved


def _curve_stats(values):
    if not np.isfinite(values).all():
        return np.nan, np.nan, np.nan, np.nan, np.nan, "unresolved"
    steps = np.diff(values)
    up, down = int((steps > 0).sum()), int((steps < 0).sum())
    rho = spearmanr(range(1, 11), values).statistic if np.ptp(values) > 0 else np.nan
    low, middle, high = values[:2].mean(), values[3:7].mean(), values[-2:].mean()
    curvature = 0.5 * (low + high) - middle
    if up >= 7 and rho >= 0.7:
        shape = "mostly_increasing"
    elif down >= 7 and rho <= -0.7:
        shape = "mostly_decreasing"
    elif min(low, high) > middle and np.ptp(values) > 0:
        shape = "both_tails_above_middle"
    elif max(low, high) < middle and np.ptp(values) > 0:
        shape = "both_tails_below_middle"
    else:
        shape = "mixed_or_flat"
    return rho, up, down, curvature, high - low, shape


def _curves_and_tails(deciles, IC, lags):
    index = ["window", "signal", "basis", "signal_date"]
    curves = deciles.pivot(index=index, columns="decile", values="mean_return")
    tails = curves[[0, 1, 10]].rename(columns={0: "ew", 1: "d1", 10: "d10"}).reset_index()
    tails["spread"] = tails.d10 - tails.d1
    tails["d10_minus_ew"] = tails.d10 - tails.ew
    tails["d1_minus_ew"] = tails.d1 - tails.ew
    tails = tails.merge(IC, on=["window", "signal", "signal_date"], validate="m:1")
    curve_names = ["spearman", "adjacent_up", "adjacent_down", "tail_minus_middle", "high_minus_low_tail", "shape"]
    shape_monthly = pd.DataFrame(
        [_curve_stats(values) for values in curves.loc[:, 1:10].to_numpy()],
        columns=curve_names,
        index=curves.index,
    ).reset_index()
    subset_keys = ["window", "signal", "basis"]

    spreads, mean_curves, shapes = [], [], []
    for keys, panel in curves.groupby(level=subset_keys, sort=False):
        is_complete = panel.loc[:, 1:10].notna().all(axis=1)
        complete = panel.loc[is_complete]
        full_mean = complete.loc[:, 1:10].mean().to_numpy()
        for decile in range(11):
            mean_curves.append((*keys, decile, panel[decile].mean(), int(panel[decile].count()),
                                complete[decile].mean(), int(complete[decile].count())))
        shapes.append((*keys, len(complete), *_curve_stats(full_mean)))
    for keys, frame in tails.groupby(subset_keys, sort=False):
        frame = frame.sort_values("signal_date")
        for measure in ("spread", "d10_minus_ew", "d1_minus_ew"):
            series = frame[measure]
            inference = hac_mean(series, frame.signal_date, lags=lags)
            spreads.append((*keys, measure, inference["observations"], inference["mean"], series.std(),
                            12 * inference["mean"], inference["hac_se"], inference["t_stat"],
                            series.dropna().gt(0).mean()))
    spread_summary = pd.DataFrame(
        spreads, columns=[*subset_keys, "metric", "valid_months", "mean_monthly", "std_monthly",
                          "annualized_arithmetic_mean", "hac_se", "hac_t", "positive_month_share"],
    )
    average_curves = pd.DataFrame(
        mean_curves, columns=[*subset_keys, "decile", "mean_available", "available_months",
                              "mean_complete_curve_months", "complete_curve_months"],
    )
    shape_summary = pd.DataFrame(shapes, columns=[*subset_keys, "complete_curve_months", *curve_names])
    return tails, average_curves, shape_monthly, shape_summary, spread_summary


def _common_spreads(tails, lags):
    rows = []
    for (window, basis), frame in tails.groupby(["window", "basis"], sort=False):
        for metric in ("spread", "d10_minus_ew", "d1_minus_ew"):
            panel = frame.pivot(index="signal_date", columns="signal", values=metric).dropna()
            for name, values in panel.items():
                inference = hac_mean(values, panel.index, lags=lags)
                rows.append((window, basis, metric, name, len(panel), len(panel.columns),
                             inference["mean"], inference["hac_se"], inference["t_stat"]))
    return pd.DataFrame(rows, columns=["window", "basis", "metric", "signal", "common_months",
                                      "signal_count", "mean", "hac_se", "hac_t"])


def _model_agreement(tails):
    archived = tails.loc[tails.signal.isin(RAW_IDS) & tails.basis.eq("settled")]
    rows = []
    for name, group in archived.groupby("signal"):
        paired = group.dropna(subset=["rank_ic", "spread"])
        ic_up = paired.rank_ic.gt(0)
        spread_down = paired.spread.lt(0)
        spread_up = paired.spread.gt(0)
        rows.append({
            "signal": name,
            "paired_months": len(paired),
            "positive_ic_months": int(ic_up.sum()),
            "positive_spread_months": int(spread_up.sum()),
            "negative_spread_months": int(spread_down.sum()),
            "positive_ic_negative_spread_months": int((ic_up & spread_down).sum()),
            "ic_on_spread_valid_months": paired.rank_ic.mean(),
            "spread_on_ic_valid_months": paired.spread.mean(),
            "spread_when_ic_positive": paired.loc[ic_up, "spread"].mean(),
            "mean_positive_spread": paired.loc[spread_up, "spread"].mean(),
            "mean_negative_spread": paired.loc[spread_down, "spread"].mean(),
            "spearman_ic_vs_spread": paired[["rank_ic", "spread"]].corr(method="spearman").iloc[0, 1],
        })
    return pd.DataFrame(rows)


def _spells(tails):
    """Sum spreads only inside consecutive one-calendar-month spells."""
    regular = tails.sort_values(["window", "basis", "signal", "signal_date"]).copy()
    valid = regular.loc[regular.spread.notna()].copy()
    valid["month_ordinal"] = valid.signal_date.dt.to_period("M").astype("int64")
    key = ["window", "basis", "signal"]
    sequence = valid.groupby(key, sort=False).month_ordinal.diff().ne(1)
    valid["new_spell"] = sequence.astype(int)
    valid["spell"] = valid.groupby(key, sort=False).new_spell.cumsum()
    grouped = valid.groupby([*key, "spell"], sort=False).spread
    valid["spell_months"] = grouped.transform("size")
    valid["cumulative_arithmetic_spread"] = grouped.cumsum()
    return valid[[*key, "signal_date", "spell", "spell_months", "spread", "cumulative_arithmetic_spread"]]


def _membership(window, signal, date, leg, current, previous, members, eligible, old_members, old_eligible):
    exited = previous - current
    entered = current - previous
    overlap = len(previous & current)
    del_index = exited - members
    del_eligibility = (exited & members) - eligible
    add_index = entered - old_members
    add_eligibility = (entered & old_members) - old_eligible
    denominator = max(len(previous), len(current))
    return (window, date, signal, leg, len(previous), len(current), overlap,
            overlap / len(previous) if previous else np.nan,
            1 - overlap / denominator if denominator else np.nan,
            len(del_index), len(del_eligibility), len(exited & eligible),
            len(add_index), len(add_eligibility), len(entered & old_eligible))


def _rank_persistence(current, old):
    common = current.merge(old, on="permno", suffixes=("_now", "_old"), validate="1:1")
    if len(common) < 2:
        return len(common), np.nan
    corr = common[["score_now", "score_old"]].corr(method="spearman").iloc[0, 1]
    return len(common), corr


def _signal_records(window, panel, cash, predictions, members, top_n):
    deciles, unresolved, IC, retention_rows, rank_rows = [], [], [], [], []
    forecasts = predictions.pivot(index=FORECAST_KEYS, columns="model_id", values="prediction")
    signals = [*FEATURES, *forecasts.columns]
    aligned = panel.join(forecasts, on=FORECAST_KEYS, validate="1:1")
    member_map = {date.to_period("M"): set(cohort.permno) for date, cohort in members.groupby("signal_date")}
    eligible_map = {}
    history = {}
    for date, cohort in aligned.groupby("signal_date", sort=True):
        month = date.to_period("M")
        eligible_map[month] = set(cohort.permno)
        for signal in signals:
            ordered = cohort[["permno", signal, "forward_return", "holding_return", "entry_executable"]]
            ordered = ordered.rename(columns={signal: "score"})
            if not np.isfinite(ordered.score).all():
                raise ValueError(f"{window} {date}: incomplete scores for {signal}.")
            ordered = ordered.sort_values(["score", "permno"], ascending=[False, True])
            outcomes, missing = _return_rows(window, date, signal, ordered, cash.loc[date])
            deciles.extend(outcomes)
            unresolved.extend(missing)
            ic = ordered[["score", "forward_return"]].corr(method="spearman").iloc[0, 1]
            IC.append((window, date, signal, ic))
            if signal not in FEATURES:
                continue
            edge = len(ordered) // 10
            targets = {
                "Top_decile": set(ordered.permno.head(edge)),
                "Bottom_decile": set(ordered.permno.tail(edge)),
                "Top_N": set(ordered.permno.head(top_n)),
            }
            prior_month = month - 1
            if (prior_month, signal) in history:
                previous_targets = history[prior_month, signal][1]
                for leg, holdings in targets.items():
                    retention_rows.append(_membership(
                        window, signal, date, leg, holdings, previous_targets[leg], member_map[month],
                        eligible_map[month], member_map[prior_month], eligible_map[prior_month],
                    ))
            ranks = ordered[["permno", "score"]]
            for lag in (1, 3, 6):
                previous = history.get((month - lag, signal))
                if previous is not None:
                    matched, corr = _rank_persistence(ranks, previous[0])
                    rank_rows.append((window, date, signal, lag, matched, corr))
            history[month, signal] = (ranks, targets)
    return deciles, unresolved, IC, retention_rows, rank_rows


def _save_plot(fig, directory, stem, *, pdf=False):
    fig.savefig(directory / f"{stem}.png", dpi=300)
    if pdf:
        fig.savefig(directory / f"{stem}.pdf")


def _decile_plot(average, directory):
    from .factor_diagnostic_plots import LABELS, WINDOW_COLORS
    from .validation_plots import _figure, _grid

    sample = average.loc[average.basis.eq("settled") & average.decile.gt(0)]
    figure = _figure(13, 10)
    axes = figure.subplots(4, 4, sharex=True, sharey=False)
    for index, (axis, signal) in enumerate(zip(axes.flat, FEATURES)):
        rows = sample.loc[sample.signal.eq(signal)]
        for window, color in zip(("train", "validation"), WINDOW_COLORS, strict=True):
            values = rows.loc[rows.window.eq(window)]
            axis.plot(values.decile, values.mean_complete_curve_months * 1e4, marker="o", ms=2.7,
                      color=color, lw=1.4, label=window.title() if index == 0 else None)
        if index % 4 == 0:
            axis.set_ylabel("Monthly return (bps)")
        axis.set_title(LABELS[signal], loc="left", fontsize=9)
        axis.set_xticks([1, 5, 10], ["D1", "D5", "D10"])
        axis.tick_params(labelbottom=True)
        _grid(axis, "y")
    for axis in axes.flat[len(FEATURES):]:
        axis.set_visible(False)
    figure.suptitle("Single-factor decile return curves on complete holding months", x=0.03, ha="left")
    axes.flat[0].legend(loc="best", fontsize=7, frameon=False)
    _save_plot(figure, directory, "sorts_01_factor_decile_curves", pdf=True)


def _model_plots(average, tails, directory):
    from .factor_diagnostic_plots import WINDOW_COLORS
    from .validation_plots import _figure, _grid

    names = {"M1": "Ridge", "M2": "LightGBM", "M5": "Random Forest"}
    figure = _figure(10, 6.5)
    axes = figure.subplots(2, 3, sharey="row")
    model_tails = tails.loc[tails.signal.isin(RAW_IDS) & tails.basis.eq("settled")]
    for column, model in enumerate(RAW_IDS):
        curve = average.loc[average.signal.eq(model) & average.decile.gt(0) & average.basis.eq("settled")]
        axis = axes[0, column]
        axis.plot(curve.decile, curve.mean_complete_curve_months * 1e4, color=WINDOW_COLORS[0],
                  marker="o", lw=1.5, ms=3)
        axis.set_title(names[model], loc="left", fontsize=10)
        axis.set_xticks([1, 5, 10], ["D1", "D5", "D10"])
        _grid(axis, "y")
        month = model_tails.loc[model_tails.signal.eq(model)].dropna(subset=["spread", "rank_ic"])
        axis = axes[1, column]
        axis.scatter(month.rank_ic, month.spread * 1e4, s=15, alpha=0.72, color=WINDOW_COLORS[1])
        axis.axhline(0, lw=0.75, color="#8B9CAA")
        axis.axvline(0, lw=0.75, color="#8B9CAA")
        axis.set_xlabel("Monthly Rank IC")
        _grid(axis)
    axes[0, 0].set_ylabel("Decile mean return (bps)")
    axes[1, 0].set_ylabel("D10 minus D1 (bps)")
    figure.suptitle("Validation model scores, realized deciles, and tail spreads", x=0.03, ha="left")
    _save_plot(figure, directory, "sorts_02_model_ic_and_deciles", pdf=True)


def _persistence_plot(persistence, retention, IC, directory):
    from .factor_diagnostic_plots import LABELS
    from .validation_plots import _figure, _grid

    factor_names = list(FEATURES)
    figure = _figure(12, 6.8)
    ax_corr, ax_turn = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.15]})
    palette = ("#225A92", "#008272", "#A9472C")
    values = persistence.loc[persistence.window.eq("validation")].pivot(
        index="signal", columns="lag_months", values="mean_rank_spearman",
    ).reindex(factor_names)
    positions = np.arange(len(factor_names))
    for lag, color, offset in zip((1, 3, 6), palette, (-0.22, 0, 0.22), strict=True):
        ax_corr.scatter(values[lag], positions + offset, color=color, s=22, label=f"{lag}m lag")
    ax_corr.set_yticks(positions, [LABELS[name] for name in factor_names])
    ax_corr.set_ylim(len(positions) - 0.55, -0.55)
    ax_corr.set_xlabel("Mean cross-sectional Spearman autocorrelation")
    ax_corr.legend(loc="upper left", ncol=3, frameon=False, fontsize=8)
    _grid(ax_corr, "x")
    mean_ic = IC.loc[IC.window.eq("validation")].groupby("signal").rank_ic.mean()
    targets = retention.loc[retention.window.eq("validation") & retention.leg.eq("Top_N")].set_index("signal")
    values = targets.join(mean_ic)
    ax_turn.scatter(values.mean_turnover * 100, values.rank_ic, color=palette[0], s=25)
    for name, row in values.loc[["beta_252d", "mom_6m", "vol_63d", "avg_dollar_volume_21d", "relative_volume"]].iterrows():
        ax_turn.annotate(LABELS[name], (row.mean_turnover * 100, row.rank_ic), xytext=(4, 4),
                         textcoords="offset points", fontsize=7)
    ax_turn.margins(x=0.19, y=0.13)
    ax_turn.axhline(0, color="#8B9CAA", lw=0.75)
    ax_turn.set(xlabel="Mean Top 50 target turnover proxy (%)", ylabel="Mean monthly Rank IC")
    _grid(ax_turn)
    figure.suptitle("Validation factor persistence and target turnover", x=0.03, ha="left")
    _save_plot(figure, directory, "sorts_03_factor_persistence", pdf=True)


def _cumulative_plot(spells, directory):
    from .factor_diagnostic_plots import LABELS, WINDOW_COLORS
    from .validation_plots import _figure, _grid

    chosen = ("mom_6m", "vol_63d", "beta_252d")
    data = spells.loc[spells.basis.eq("settled") & spells.signal.isin(chosen) & spells.spell_months.ge(6)]
    if data.empty:
        return
    figure = _figure(10.5, 6.4)
    axes = figure.subplots(3, 1, sharex=True)
    for axis, name in zip(axes, chosen, strict=True):
        balances = data.loc[data.signal.eq(name)]
        seen = set()
        for (window, _), segment in balances.groupby(["window", "spell"], sort=False):
            color = WINDOW_COLORS[window == "validation"]
            axis.plot(segment.signal_date, segment.cumulative_arithmetic_spread * 100, color=color,
                      label=window.title() if window not in seen else None, lw=1.4)
            seen.add(window)
        axis.axhline(0, color="#8B9CAA", lw=0.75)
        axis.set_title(LABELS[name], loc="left", fontsize=9)
        axis.set_ylabel("Spread (%)")
        _grid(axis)
    for axis in axes:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, loc="best", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Signal date")
    figure.suptitle("Cumulative arithmetic decile spreads within uninterrupted spells", x=0.03, ha="left")
    _save_plot(figure, directory, "sorts_04_continuous_spread_spells")


def run_sorts(scored, windows, calendars, benchmark, predictions, out, config):
    """Write factor sort, turnover, and archived-model diagnostics."""
    import matplotlib as mpl

    from .validation_plots import STYLE

    out = Path(out)
    for name in ("tables", "figures", "diagnostics"):
        (out / name).mkdir(parents=True, exist_ok=True)
    decile_rows, unresolved_rows, ic_rows, retention_rows, rank_rows = [], [], [], [], []
    for window, panel in scored.items():
        cash = monthly_risk_free(calendars[window], benchmark).set_index("signal_date").rf_return
        archived = predictions if window == "validation" else predictions.iloc[:0]
        parts = _signal_records(window, panel, cash, archived, windows[window], config.top_n)
        for destination, records in zip((decile_rows, unresolved_rows, ic_rows, retention_rows, rank_rows),
                                        parts, strict=True):
            destination.extend(records)
    deciles = pd.DataFrame(decile_rows, columns=["window", "signal_date", "signal", "basis", "decile",
                                                  "target_rows", "observed_rows", "mean_return"])
    unresolved = pd.DataFrame(unresolved_rows, columns=["window", "signal_date", "signal", "decile", "permno"])
    IC = pd.DataFrame(ic_rows, columns=["window", "signal_date", "signal", "rank_ic"])
    retention = pd.DataFrame(
        retention_rows, columns=["window", "signal_date", "signal", "leg", "previous_n", "current_n",
                                 "retained_n", "retention", "turnover", "exit_index", "exit_eligibility",
                                 "exit_rank", "entry_index", "entry_eligibility", "entry_rank"],
    )
    lagged = pd.DataFrame(rank_rows, columns=["window", "signal_date", "signal", "lag_months",
                                             "common_eligible_rows", "rank_spearman"])
    tails, average, monthly_shapes, shapes, spread_summary = _curves_and_tails(deciles, IC, config.hac_lags)
    common = _common_spreads(tails, config.hac_lags)
    agreement = _model_agreement(tails)
    spells = _spells(tails)
    retention_summary = retention.groupby(["window", "signal", "leg"], as_index=False).agg(
        month_pairs=("signal_date", "size"), mean_retention=("retention", "mean"), mean_turnover=("turnover", "mean"),
        mean_exit_index=("exit_index", "mean"), mean_exit_eligibility=("exit_eligibility", "mean"),
        mean_exit_rank=("exit_rank", "mean"), mean_entry_index=("entry_index", "mean"),
        mean_entry_eligibility=("entry_eligibility", "mean"), mean_entry_rank=("entry_rank", "mean"),
    )
    families = ["Momentum"] * 3 + ["Trend"] * 2 + ["Volatility"] * 3 + ["Liquidity"] * 2 + ["Risk"] * 2 + ["Industry"]
    family_groups = retention_summary.assign(family=retention_summary.signal.map(dict(zip(FEATURES, families, strict=True))))
    family = family_groups.groupby(["window", "family", "leg"], as_index=False).agg(
        factor_count=("signal", "size"), mean_turnover=("mean_turnover", "mean"), mean_retention=("mean_retention", "mean"),
        mean_exit_index=("mean_exit_index", "mean"), mean_exit_rank=("mean_exit_rank", "mean"),
        mean_exit_eligibility=("mean_exit_eligibility", "mean"),
    )
    persistence = lagged.groupby(["window", "signal", "lag_months"], as_index=False).agg(
        month_pairs=("signal_date", "size"), valid_month_pairs=("rank_spearman", "count"),
        mean_rank_spearman=("rank_spearman", "mean"), mean_common_eligible_rows=("common_eligible_rows", "mean"),
    )
    tables = {
        "decile_returns_monthly": deciles, "decile_curve_summary": average, "tail_returns_monthly": tails,
        "tail_returns_summary": spread_summary, "tail_returns_common_months": common,
        "monotonicity_monthly": monthly_shapes, "monotonicity_summary": shapes, "cumulative_continuous_spells": spells,
        "model_ic_spread_agreement": agreement, "membership_monthly": retention, "membership_summary": retention_summary,
        "family_turnover_summary": family, "rank_persistence_monthly": lagged, "rank_persistence_summary": persistence,
    }
    for stem, frame in tables.items():
        frame.to_csv(out / "tables" / f"sorts_{stem}.csv", index=False, date_format="%Y-%m-%d")
    unresolved.to_csv(out / "diagnostics" / "sorts_unresolved_holdings_local_only.csv", index=False, date_format="%Y-%m-%d")
    with mpl.rc_context(STYLE):
        _decile_plot(average, out / "figures")
        _model_plots(average, tails, out / "figures")
        _persistence_plot(persistence, retention_summary, IC, out / "figures")
        _cumulative_plot(spells, out / "figures")
    return tables
