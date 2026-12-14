"""Reproduce core_03 report tables from sealed forecasts and ledgers, without the model/replay stack."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

MODELS = [f"M{i}" for i in range(1, 7)]
FEES = [0, 5, 10, 25]
HOLD = ["signal_date", "entry_date", "exit_date"]
KEY = ["signal_date", "permno"]
PAIRS = [
    ("H1", "M2", "M1"), ("H1", "M5", "M1"), ("H2", "M3", "M1"),
    ("H2", "M4", "M2"), ("H2", "M6", "M5"),
]


def ensure(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(a, b, detail):
    try:
        np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-12, equal_nan=True)
    except AssertionError as error:
        raise ValueError(detail) from error


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_csv(path, dates=(), **kwargs):
    return pd.read_csv(path, parse_dates=list(dates), float_precision="round_trip", **kwargs)


def checked_manifest(folder, filename, expected):
    path = folder / filename
    ensure(digest(path) == expected, f"Unexpected SHA-256 for {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, sha in manifest["artifact_sha256"].items():
        ensure(digest(folder / name) == sha, f"Sealed mismatch: {folder / name}")
    return manifest


def hac(series):
    sample = series.dropna()
    n = len(sample)
    start = sample.index.min().to_period("M")
    residual = {date.to_period("M").ordinal - start.ordinal: value - sample.mean()
                for date, value in sample.items()}
    variance_sum = sum(value ** 2 for value in residual.values())
    for lag in range(1, 4):
        variance_sum += 2 * (1 - lag / 4) * sum(
            value * residual.get(month - lag, 0.0) for month, value in residual.items()
        )
    se = np.sqrt(max(variance_sum, 0)) / n
    t_stat = sample.mean() / se if se > 0 and n > 4 else np.nan
    ci_width = se * student_t.ppf(0.975, n - 1) if np.isfinite(t_stat) else np.nan
    return {
        "observations": n, "mean": sample.mean(), "hac_se": se, "t_stat": t_stat,
        "ci95_lower": sample.mean() - ci_width, "ci95_upper": sample.mean() + ci_width,
        "p_value": 2 * student_t.sf(abs(t_stat), n - 1) if np.isfinite(t_stat) else np.nan,
    }


def check_training_boundary(core, outcomes, inputs):
    forecast_manifest = json.loads((core / "predictions/manifest.json").read_text(encoding="utf-8"))
    through = pd.Timestamp("2020-01-31")
    windows = outcomes[
        outcomes.signal_date.between("2006-01-01", "2019-11-30") & outcomes.eligible
        & np.isfinite(outcomes.target_rank)
        & outcomes[["exit_date", "label_known_date", "rank_known_date"]].le(through).all(axis=1)
    ].sort_values(KEY)
    ensure(len(windows) == 83101 and windows.signal_date.nunique() == 167, "Core final-fit count boundary")
    ensure(not windows.duplicated(KEY).any(), "Core final-fit duplicate")
    ensure(windows.signal_date.dt.to_period("M").eq(pd.Period("2015-12")).sum() == 496, "December restoration")
    key_hash_array = pd.util.hash_pandas_object(windows[KEY], index=False).to_numpy(dtype="<u8")
    sample_sha = hashlib.sha256(key_hash_array.tobytes()).hexdigest()
    rows = []
    for model, sha in forecast_manifest["fit_manifest_sha256"].items():
        folder = core / "fits" / model
        model_manifest = checked_manifest(folder, "manifest.json", sha)
        inputs[(folder / "manifest.json").as_posix()] = sha
        audit = read_csv(folder / "fit_audit.csv", ["fit_date", "first_signal_date", "last_signal_date",
                                                   "max_label_known_date", "max_rank_known_date"]).iloc[0]
        ensure(audit.sample_sha256 == sample_sha and audit.fit_date == through, f"{model} fit sample mismatch")
        ensure(audit.training_rows == len(windows) and audit.training_months == windows.signal_date.nunique(),
               f"{model} fit coverage mismatch")
        ensure(audit.first_signal_date == windows.signal_date.min() and audit.last_signal_date == windows.signal_date.max(),
               f"{model} fit signal window mismatch")
        for field in ["label_known_date", "rank_known_date"]:
            ensure(audit[f"max_{field}"] == windows[field].max(), f"{model} fit maturity date mismatch")
        row = {"model_id": model, "training_months": audit.training_months, "training_rows": audit.training_rows,
               "first_signal_date": audit.first_signal_date, "last_signal_date": audit.last_signal_date,
               "fit_date": through, "latest_exit_date": windows.exit_date.max(),
               "latest_label_known_date": audit.max_label_known_date, "latest_rank_known_date": audit.max_rank_known_date,
               "restored_dec_2015_mature_count": 496, "training_key_sha256": sample_sha,
               "pca_retained": 0, "pca_cumulative_variance": np.nan}
        if model_manifest["pca"]:
            ratio = read_csv(folder / "pca_diagnostics.csv")
            loadings = read_csv(folder / "pca_loadings.csv")
            cumulative = ratio.explained_variance_ratio.cumsum()
            retained = int(np.flatnonzero(cumulative >= model_manifest["pca_threshold"])[0] + 1)
            ensure(retained == int(ratio.retained.sum()) == 6, f"{model} PCA dimension mismatch")
            close(cumulative, ratio.cumulative_variance_ratio, f"{model} PCA variance reconciliation")
            for _, axis in loadings.groupby("component", sort=True):
                ensure(axis.feature.tolist() == model_manifest["feature_order"], f"{model} PCA input order mismatch")
            weight = loadings.pivot(index="component", columns="feature", values="loading").to_numpy()
            close(weight @ weight.T, np.eye(retained), f"{model} PCA retained orthonormality")
            row.update(pca_retained=retained, pca_cumulative_variance=float(cumulative.iloc[retained - 1]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("model_id")


def forecast_results(core, raw, inputs):
    scores = core / "forecast_evaluation"
    expected = "5abe63a6df8ea15b781d292f8831556144c09a8d30eb8c27ba5296988a4fece8"
    manifest = checked_manifest(scores, "manifest.json", expected)
    for path, value in (
        (core / "predictions/manifest.json", manifest["prediction_manifest_sha256"]),
        (core / "predictions/predictions.csv", manifest["predictions_sha256"]),
        (raw / "panel_full.csv", manifest["phase14_input_sha256"]["raw_panel_sha256"]),
        (raw / "schedule.csv", manifest["phase14_input_sha256"]["schedule_sha256"]),
    ):
        ensure(digest(path) == value, f"Score lineage digest mismatch: {path}")
        inputs[path.as_posix()] = value
    schedule = read_csv(raw / "schedule.csv", HOLD)
    schedule = schedule[schedule.signal_date.between("2020-01-01", "2025-10-31")].reset_index(drop=True)
    ensure(len(schedule) == 70, "Wrong schedule size")
    predictions = read_csv(core / "predictions/predictions.csv", ["signal_date", "fit_date"])
    ensure(set(predictions.model_id) == set(MODELS), "Wrong cohort")
    ensure(np.isfinite(predictions.prediction).all(), "Nonfinite scores")
    ensure(not predictions.duplicated(["model_id", *KEY]).any(), "Duplicate forecast key")
    outcomes = read_csv(
        raw / "panel_full.csv", [*HOLD, "label_known_date", "rank_known_date"],
        usecols=[*HOLD, "permno", "eligible", "forward_return", "target_rank",
                 "label_known_date", "rank_known_date", "label_status"],
    )
    training_audit = check_training_boundary(core, outcomes, inputs)
    eligible = outcomes[outcomes.eligible & outcomes.signal_date.isin(schedule.signal_date)].copy()
    ensure(len(eligible) == 35082 and not eligible.duplicated(KEY).any(), "Wrong frozen eligibility")
    schedule_alignment = eligible.merge(schedule, on=HOLD, how="inner", validate="many_to_one")
    ensure(len(schedule_alignment) == len(eligible), "Outcome and schedule windows differ")
    cutoff = pd.Timestamp(manifest["outcome_cutoff"])
    ensure(cutoff == pd.Timestamp("2025-12-31"), "Wrong maturity cutoff")
    alive = eligible[["exit_date", "label_known_date", "rank_known_date"]].le(cutoff).all(axis=1)
    eligible["mature"] = alive & np.isfinite(eligible.target_rank) & np.isfinite(eligible.forward_return)
    ensure(int(eligible.mature.sum()) == 35077, "Mature labels differ from the archived count")
    entries = []
    for model, part in predictions.groupby("model_id"):
        ensure(len(part) == len(eligible), f"Unexpected forecast count for {model}")
        joined = part.merge(eligible, on=KEY, how="inner", validate="one_to_one")
        ensure(len(joined) == len(eligible), f"Mismatched eligible keys for {model}")
        for signal, group in joined.groupby("signal_date"):
            observed = group[group.mature]
            ic = np.corrcoef(rankdata(observed.prediction), rankdata(observed.forward_return))[0, 1]
            entries.append((model, signal, len(group), len(observed), ic))
    monthly = pd.DataFrame(entries, columns=["model_id", "signal_date", "prediction_rows", "rank_ic_observations", "rank_ic"])
    reference = read_csv(scores / "monthly_prediction_metrics.csv", ["signal_date"])
    exact = monthly.merge(reference, on=["model_id", "signal_date"], suffixes=("", "_sealed"), validate="one_to_one")
    ensure(len(exact) == len(monthly) == len(reference) == 420, "Wrong Rank IC coverage")
    ensure(exact.status.eq("ok").all(), "Non-estimable archived Rank IC")
    for field in ["prediction_rows", "rank_ic_observations", "rank_ic"]:
        close(exact[field], exact[field + "_sealed"], field)
    summaries = []
    score_wide = monthly.pivot(index="signal_date", columns="model_id", values="rank_ic")
    reference_summary = read_csv(scores / "prediction_summary.csv").set_index("model_id")
    for model in MODELS:
        stats = hac(score_wide[model])
        sample_sd = score_wide[model].std(ddof=1)
        row = {
            "rank_ic_mean": stats["mean"], "rank_ic_hac_se": stats["hac_se"], "rank_ic_t": stats["t_stat"],
            "rank_ic_ci95_lower": stats["ci95_lower"], "rank_ic_ci95_upper": stats["ci95_upper"],
            "rank_ic_p_value": stats["p_value"], "rank_ic_months": stats["observations"],
            "rank_ic_ir": stats["mean"] / sample_sd,
            "prediction_rows": len(eligible), "rank_ic_observations": int(eligible.mature.sum()),
        }
        for key, value in row.items():
            close(value, reference_summary.at[model, key], f"{model} {key}")
        summaries.append({"model_id": model, **row})
    return (schedule, predictions, monthly, score_wide, pd.DataFrame(summaries),
            eligible.loc[~eligible.mature, "label_status"].value_counts().to_dict(), training_audit)


def valid_months(monthly):
    observed = monthly.nav_valid & (monthly.entry_nav > 0) & (monthly.exit_nav >= 0)
    observed &= np.isfinite(monthly.net_return)
    close(monthly.loc[observed, "net_return"],
          monthly.loc[observed, "exit_nav"] / monthly.loc[observed, "entry_nav"] - 1, "Monthly return reconciliation")
    prefix = observed.cummin()
    ensure(prefix.equals(observed), "Non-contiguous verified months")
    return monthly[prefix]


def nav_path(daily, months):
    begin, end = months.entry_date.iloc[0], months.exit_date.iloc[-1]
    frame = daily[daily.date.between(begin, end)].copy().set_index("date")
    ensure(frame.index[0] == begin and frame.index[-1] == end, "Daily coverage not aligned")
    ensure(frame.index.is_unique and frame.index.is_monotonic_increasing and frame.nav_valid.all(),
           "Nonverified daily NAV in an otherwise verified prefix")
    origin = frame.pre_trade_nav.iloc[0]
    nav = frame.nav / origin
    nav.iloc[-1] = frame.pre_trade_nav.iloc[-1] / origin
    ret = np.r_[float(nav.iloc[0]) - 1, nav.iloc[1:].to_numpy() / nav.iloc[:-1].to_numpy() - 1]
    close(nav.iloc[-1], float(np.prod(1 + months.net_return)), "Terminal NAV vs complete monthly product")
    return pd.Series(ret, index=frame.index), frame.rf_ret


def held_returns(returns):
    held = returns.iloc[1:].copy()
    held.iloc[0] = (1 + returns.iloc[0]) * (1 + held.iloc[0]) - 1
    return held


def risk_stats(returns, rf, market=None):
    cumulative = (1 + returns).cumprod()
    days = (returns.index[-1] - returns.index[0]).days
    cagr = cumulative.iloc[-1] ** (365.25 / days) - 1
    drawdown = (cumulative / np.maximum.accumulate(np.r_[1.0, cumulative])[1:] - 1).min()
    held = held_returns(returns)
    excess = held - rf.reindex(held.index)
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    stats = {
        "net_cagr": cagr, "net_cumulative_return": cumulative.iloc[-1] - 1,
        "annualized_volatility": held.std(ddof=1) * np.sqrt(252),
        "sharpe": excess.mean() / excess.std(ddof=1) * np.sqrt(252),
        "max_drawdown": drawdown, "sortino": excess.mean() / downside * np.sqrt(252),
        "calmar": cagr / -drawdown,
    }
    if market is not None:
        active = held - held_returns(market.reindex(returns.index))
        stats.update(ir_sp500=active.mean() / active.std(ddof=1) * np.sqrt(252),
                     tracking_error_sp500=active.std(ddof=1) * np.sqrt(252),
                     annualized_excess_return_sp500=active.mean() * 252)
    return stats, cumulative.rename("nav")


def replay_results(core, schedule, predictions, inputs):
    replay = core / "replay_research_v2_equal"
    folder = replay / "summary"
    completed_path = replay / "complete/manifest.json"
    complete_digest = "dab9ed6bcfe2e1d5c2dd2223eb9ad2b861ebed5e1b747814e9e765e6a35fd635"
    inputs[completed_path.as_posix()] = complete_digest
    ensure(digest(completed_path) == complete_digest, "Unexpected core replay completion SHA-256")
    manifest = json.loads(completed_path.read_text(encoding="utf-8"))
    ensure(len(manifest["artifact_sha256"]) == 211, "Unexpected root inventory size")
    for file, sha in manifest["artifact_sha256"].items():
        ensure(digest(replay / file) == sha, f"Root replay SHA-256 mismatch: {file}")
    for run, sha in manifest["path_manifest_sha256"].items():
        path = replay / run
        if path.is_dir():
            path /= "manifest.json"
        ensure(digest(path) == sha, f"Path replay SHA-256 mismatch: {run}")
        sub = json.loads(path.read_text(encoding="utf-8"))
        for file, member_digest in sub["artifact_sha256"].items():
            ensure(digest(path.parent / file) == member_digest, f"Path member mismatch: {run}/{file}")

    passive = read_csv(folder / "SP500_TR_RF_daily.csv", ["date"]).set_index("date")
    passive_months = read_csv(folder / "SP500_TR_RF_monthly.csv", HOLD)
    ensure(passive_months[HOLD].equals(schedule), "Passive schedule differs from frozen schedule")
    for row in passive_months.itertuples():
        part = passive.loc[(passive.index > row.entry_date) & (passive.index <= row.exit_date)]
        close((1 + part.sp500_total_ret).prod() - 1, row.sp500_return, "S&P daily-to-monthly")
        close((1 + part.rf_ret).prod() - 1, row.rf_return, "RF daily-to-monthly")
    performance_ref = read_csv(folder / "verified_prefix_performance.csv").set_index(["model_id", "cost_bps"])
    bench_ref = read_csv(folder / "matched_comparisons.csv").set_index(["model_id", "cost_bps", "benchmark"])
    s_and_p, rf = passive.sp500_total_ret, passive.rf_ret
    benchmark_stats, benchmark_nav = risk_stats(s_and_p, rf)
    benchmark_stats.update({"gross_cagr": benchmark_stats["net_cagr"], "verified_months": 70})
    for field, value in benchmark_stats.items():
        close(value, performance_ref.at[("SP500_TR", 0), field], f"S&P {field}")
    perf_rows = [{"model_id": "SP500_TR", "cost_bps": 0, "first_entry_date": s_and_p.index[0],
                  "last_exit_date": s_and_p.index[-1], **benchmark_stats}]
    nav_rows = [benchmark_nav.to_frame().assign(model_id="SP500_TR", cost_bps=0).reset_index()]
    coverage = []
    monthly_paths, daily_paths = {}, {}
    for model in [*MODELS, "EW"]:
        expected = (predictions if model == "EW" else predictions[predictions.model_id.eq(model)]).copy()
        if model == "EW":
            expected = expected.loc[expected.model_id.eq("M1"), KEY].sort_values(KEY)
        else:
            expected = (
                expected.sort_values(["signal_date", "prediction", "permno"], ascending=[True, False, True])
                .groupby("signal_date", sort=False).head(50)[KEY]
            )
        for fee in FEES:
            run = replay / f"runs/{model}/{fee}bps/base"
            daily = read_csv(run / "daily.csv", ["date"])
            monthly = read_csv(run / "monthly.csv", HOLD)
            ensure(monthly[HOLD].equals(schedule), f"Ledger schedule mismatch: {model}/{fee}")
            targets = read_csv(run / "targets.csv", ["signal_date"])
            pd.testing.assert_frame_equal(
                targets[KEY].sort_values(KEY).reset_index(drop=True),
                expected.sort_values(KEY).reset_index(drop=True),
            )
            counts = targets.groupby("signal_date").permno.transform("count")
            close(targets.target_weight, 1 / counts, f"Equal target weights: {model}/{fee}")
            valid = valid_months(monthly)
            monthly_paths[model, fee] = valid
            returns, daily_rf = nav_path(daily, valid)
            daily_paths[model, fee] = (returns, daily_rf)
            sale_and_purchase = read_csv(
                run / "trades_and_events.csv", ["date"], usecols=["date", "permno", "kind", "reason", "amount", "cost"]
            )
            fills = sale_and_purchase[sale_and_purchase.kind.isin(["buy", "sell"])].copy()
            close(fills.cost, fills.amount.abs() * fee / 10000, f"One fee per execution {model}/{fee}")
            close(sale_and_purchase.loc[~sale_and_purchase.index.isin(fills.index), "cost"], 0,
                  f"Non-trade event fee {model}/{fee}")
            totals = fills.assign(amount=fills.amount.abs()).groupby("date")[["amount", "cost"]].sum()
            close(valid.cost, valid.entry_date.map(totals.cost).fillna(0), f"Monthly cost {model}/{fee}")
            close(valid.traded_notional, valid.entry_date.map(totals.amount).fillna(0), f"Traded notional {model}/{fee}")
            close(valid.turnover_two_sided, valid.traded_notional / valid.entry_nav, f"Two-sided turnover {model}/{fee}")
            close(valid.turnover_half, valid.turnover_two_sided / 2, f"Half turnover {model}/{fee}")
            verified_days = daily[daily.nav_valid]
            marked = verified_days[["cash", "stock_value", "cash_receivable", "locked_claim_value"]].sum(axis=1)
            close(verified_days.nav, marked, f"NAV components {model}/{fee}")

            first_break = daily.loc[~daily.nav_valid, "date"].min()
            first_reason = sale_and_purchase.loc[
                sale_and_purchase.date.eq(first_break) & sale_and_purchase.kind.str.startswith("unresolved")
            ]
            first = returns.index[0]
            last = returns.index[-1]
            stats, nav = risk_stats(returns, daily_rf, s_and_p)
            gross, _ = nav_path(read_csv(replay / f"runs/{model}/0bps/base/daily.csv", ["date"]),
                                monthly_paths[model, 0].iloc[:len(valid)])
            if gross.index.equals(returns.index):
                gross_stats, _ = risk_stats(gross, daily_rf)
                stats.update(gross_cagr=gross_stats["net_cagr"],
                             gross_minus_net_cagr=gross_stats["net_cagr"] - stats["net_cagr"],
                             gross_cumulative_return=gross_stats["net_cumulative_return"])
            stats.update(verified_months=len(valid), mean_monthly_turnover_half=valid.turnover_half.mean(),
                         transaction_cost=valid.cost.sum())
            for field, value in stats.items():
                close(value, performance_ref.at[(model, fee), field], f"{model}/{fee} {field}")
            archived_break = pd.to_datetime(performance_ref.at[(model, fee), "first_unverified_date"])
            ensure((pd.isna(first_break) and pd.isna(archived_break)) or first_break == archived_break,
                   f"Unexpected first NAV interruption {model}/{fee}")
            coverage.append({
                "model_id": model, "cost_bps": fee, "planned_months": len(schedule), "continuous_months": len(valid),
                "first_entry_date": first, "last_exit_date": last, "first_unverified_date": first_break,
                "first_unresolved_permno": "|".join(first_reason.permno.astype(str)),
                "first_direct_reason": "|".join(first_reason.reason),
            })
            perf_rows.append({"model_id": model, "cost_bps": fee, "first_entry_date": first,
                              "last_exit_date": last, **stats})
            if fee == 5:
                nav_rows.append(nav.to_frame().assign(model_id=model, cost_bps=fee).reset_index())

    compared = []
    for model in [*MODELS, "EW"]:
        for fee in FEES:
            for ref in (["SP500_TR", "EW"] if model in MODELS else ["SP500_TR"]):
                lhs = monthly_paths[model, fee]
                rhs = (passive_months.rename(columns={"sp500_return": "net_return"})
                       if ref == "SP500_TR" else monthly_paths[ref, fee])
                joined = lhs.merge(rhs, on=HOLD, suffixes=("_strategy", "_benchmark"), validate="one_to_one")
                difference = joined.set_index("signal_date").eval("net_return_strategy - net_return_benchmark")
                stats = hac(difference)
                start, end = joined.entry_date.iloc[0], joined.exit_date.iloc[-1]
                candidate_rets = daily_paths[model, fee][0].loc[start:end].copy()
                benchmark_rets = s_and_p.loc[start:end].copy() if ref == "SP500_TR" else daily_paths[ref, fee][0].loc[start:end].copy()
                for item, name in ((candidate_rets, model), (benchmark_rets, ref)):
                    if item.index[-1] != daily_paths.get((name, fee), (s_and_p,))[0].index[-1] and name != "SP500_TR":
                        run = replay / f"runs/{name}/{fee}bps/base"
                        item.iloc[-1] = nav_path(read_csv(run / "daily.csv", ["date"]),
                                                  monthly_paths[name, fee].iloc[:len(joined)])[0].iloc[-1]
                if ref == "SP500_TR":
                    benchmark_rets.iloc[0] = 0
                relative = ((1 + candidate_rets).prod() / (1 + benchmark_rets).prod()) ** (365.25 / (end - start).days) - 1
                active = held_returns(candidate_rets) - held_returns(benchmark_rets)
                row = {
                    **stats, "continuous_months": len(joined), "relative_compound_annualized": relative,
                    "ir_common_daily": active.mean() / active.std(ddof=1) * np.sqrt(252),
                    "tracking_error": active.std(ddof=1) * np.sqrt(252),
                    "annualized_excess_return": active.mean() * 252,
                }
                for field, value in row.items():
                    close(value, bench_ref.at[(model, fee, ref), field], f"{model}/{fee} vs {ref} {field}")
                compared.append({"model_id": model, "cost_bps": fee, "benchmark": ref,
                                 "first_entry_date": start, "last_exit_date": end, **row})
    monthly_five = pd.concat(
        [monthly_paths[model, 5].set_index("signal_date").net_return.rename(model) for model in MODELS], axis=1
    )
    return (pd.DataFrame(perf_rows), pd.DataFrame(coverage), pd.DataFrame(compared),
            pd.concat(nav_rows, ignore_index=True), monthly_five)


def paired_results(core, score_wide, monthly_five, schedule):
    paired = []
    for endpoint, values, archive in (
        ("rank_ic", score_wide, core / "forecast_evaluation/preregistered_rank_ic_summary.csv"),
        ("net_return_5bps", monthly_five, core / "replay_research_v2_equal/summary/paired_summary.csv"),
    ):
        reference = read_csv(archive).set_index(["endpoint", "candidate_id", "baseline_id"])
        arms = []
        for family, candidate, baseline in PAIRS:
            difference = (values[candidate] - values[baseline]).dropna()
            window = schedule[schedule.signal_date.isin(difference.index)]
            arms.append({"endpoint": endpoint, "family": family, "candidate_id": candidate, "baseline_id": baseline,
                         "common_first_entry": window.entry_date.min(), "common_last_exit": window.exit_date.max(),
                         **hac(difference)})
        frame = pd.DataFrame(arms)
        for _, group in frame.groupby("family"):
            running = 0.0
            for order, (index, row) in enumerate(group.sort_values("p_value").iterrows()):
                running = max(running, min(1.0, row.p_value * (len(group) - order)))
                frame.loc[index, "holm_family_p"] = running
        for row in frame.to_dict("records"):
            key = (row["endpoint"], row["candidate_id"], row["baseline_id"])
            for field in ["observations", "mean", "hac_se", "t_stat", "ci95_lower", "ci95_upper", "p_value", "holm_family_p"]:
                close(row[field], reference.at[key, field], f"{key} {field}")
            for field in ["common_first_entry", "common_last_exit"]:
                ensure(row[field] == pd.Timestamp(reference.at[key, field]), f"{key} {field}")
        paired.append(frame)
    return pd.concat(paired, ignore_index=True)


def decile_results(core, forecasts):
    folder = core / "replay_research_v2_equal/summary"
    deciles = read_csv(folder / "settlement_verified_deciles.csv", HOLD)
    expected = forecasts.groupby(["model_id", "signal_date"]).size().rename("count")
    test = deciles.set_index(["model_id", "signal_date"]).join(expected)
    ensure(len(test) == len(expected) == 420 and test.index.is_unique, "Invalid decile key coverage")
    close(test.decile_size, test["count"] // 10, "Decile headcounts from forecast universe")
    spread = test.top_decile_gross - test.bottom_decile_gross
    excess = test.top_decile_gross - test.same_pool_ew_gross
    close(spread, test.decile_spread, "D10 - D1 arithmetic")
    close(excess, test.top_decile_minus_ew, "D10 - EW arithmetic")
    ensure(test.groupby(level=0).same_pool_ew_gross.count().eq(65).all(), "Unexpected decile EW coverage")
    return test.groupby(level=0).agg(
        d10_d1_months=("decile_spread", "count"), d10_d1_mean=("decile_spread", "mean"),
        d10_ew_months=("top_decile_minus_ew", "count"), d10_ew_mean=("top_decile_minus_ew", "mean"),
        independent_months_ew=("same_pool_ew_gross", "count"),
    ).reset_index()


def plot_nav(nav, destination):
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    for model, rows in nav.groupby("model_id", sort=False):
        line, = ax.plot(rows.date, rows.nav, label=model,
                        linewidth=2 if model in {"SP500_TR", "EW"} else 1.3)
        if model in {"M6", "EW"}:
            ax.scatter(rows.date.iloc[-1], rows.nav.iloc[-1], s=23, color=line.get_color(), zorder=4)
    ax.set(title="Core fixed strategies and benchmarks | verified NAV only", xlabel="Execution date",
           ylabel="Growth of 1 unit of initial capital")
    ax.text(0, -0.18, "Strategies and same-pool EW at 5 bps per side. S&P 500 TR is a passive reference.\n"
            "EW stops after 9 months; M6 stops after 66 months.", transform=ax.transAxes, fontsize=9)
    ax.legend(ncols=4, loc="upper left", frameon=False)
    ax.grid(alpha=0.22)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project
    core = project / "results/formal_oos_v04/core_03"
    raw = project / "results/real_data_prepared_v04_r1"
    inputs = {
        (core / "forecast_evaluation/manifest.json").as_posix():
            "5abe63a6df8ea15b781d292f8831556144c09a8d30eb8c27ba5296988a4fece8"
    }
    schedule, predictions, ic, score_wide, ic_summary, exclusions, training_audit = forecast_results(core, raw, inputs)
    perf, coverage, bench, nav, monthly_five = replay_results(core, schedule, predictions, inputs)
    pairs = paired_results(core, score_wide, monthly_five, schedule)
    deciles = decile_results(core, predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    for stem, table in (
        ("Core_Monthly_Rank_IC", ic), ("Core_Rank_IC", ic_summary), ("Core_Performance", perf),
        ("Core_Window_Boundaries", coverage), ("Core_Matched_Benchmarks", bench),
        ("Core_Training_Boundaries", training_audit), ("Core_Verified_NAV", nav), ("Core_Primary_Pairs", pairs), ("Core_Decile_Diagnostics", deciles),
    ):
        table.to_csv(args.output / f"{stem}.csv", index=False)
    plot_nav(nav, args.output / "Core_Verified_NAV.png")
    log = {
        "core_prediction_monthly_ic_checks": len(ic),
        "core_fit_input_boundary_checks": len(training_audit), "exclusions_by_reason_per_model": exclusions,
        "root_replay_artifact_digests_verified": 211, "sealed_replay_paths_verified": len(coverage),
        "matched_benchmark_comparisons_verified": len(bench), "preregistered_core_pair_endpoint_rows": len(pairs),
        "validation_level": "sealed forecasts, prepared mature labels and path ledgers; decile arithmetic from saved legs",
        "input_sha256": {Path(path).relative_to(project).as_posix(): value for path, value in inputs.items()},
    }
    (args.output / "Core_Audit_Metadata.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

