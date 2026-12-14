"""Rebuild Engineered Rank IC, Top 50 and Buffer tables from sealed artifacts.

Run from the project root with Python -B. Uses pandas, numpy and scipy.
No model, portfolio engine, or formal result-writing entry point is called.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t


E_ROOT = Path("results/formal_oos_engineered_v04")
CORE = Path("results/formal_oos_v04/core_03")
CORE_RUN = CORE / "replay_research_v2_equal"
E_SCORE = E_ROOT / "e_01_forecast_evaluation"
TOP50 = E_ROOT / "e_01_replay_research_v2_equal"
BUFFER = E_ROOT / "e_01_buffer_replay_research_v2_equal"
PREPARED = Path("results/real_data_prepared_v04_r1")
PAIRS = {"E1": "M1", "E2": "M2", "E3": "M5"}
FEES = (0, 5, 10, 25)
LIMITS = (80, 60)
WINDOW = ["signal_date", "entry_date", "exit_date"]
STOCK_MONTH = ["signal_date", "permno"]
LABELS = ["forward_return", "target_rank", "label_known_date", "rank_known_date"]
CUTOFF = "2025-12-31"
ROOT_DIGESTS = {
    E_SCORE / "manifest.json": "9ba2ebc96d56fc1a6a0db694fbab4864bc94c466ded15f106da91803b1665f55",
    CORE / "forecast_evaluation/manifest.json": "5abe63a6df8ea15b781d292f8831556144c09a8d30eb8c27ba5296988a4fece8",
    CORE_RUN / "complete/manifest.json": "dab9ed6bcfe2e1d5c2dd2223eb9ad2b861ebed5e1b747814e9e765e6a35fd635",
    TOP50 / "manifest.json": "441b4d468a39eb6c8b3ba1db6d52838ba31646948901652b09ca4a712b9ecd5d",
    BUFFER / "manifest.json": "07347d484caacf2fd4f6941ed15967890e0853df11dd378ba54040566a87dd26",
}


def require(condition, description):
    if not condition:
        raise ValueError(description)


@lru_cache(maxsize=None)
def digest(path):
    with path.open("rb") as stream:
        return sha256_iter(stream)


def sha256_iter(stream):
    result = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=None)
def manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv(path, columns=None):
    return pd.read_csv(path, usecols=columns, float_precision="round_trip")


def verify_artifacts(directory, record):
    for name, expected in record["artifact_sha256"].items():
        require(digest(directory / name) == expected, f"Artifact SHA-256 mismatch: {directory / name}")


def verify_lineage(root, check_market_source):
    for name, expected in ROOT_DIGESTS.items():
        require(digest(root / name) == expected, f"Root SHA-256 mismatch: {name}")
    for name in (E_SCORE, TOP50, BUFFER):
        record = manifest(root / name / "manifest.json")
        verify_artifacts(root / name, record)
        binding = record["binding"]
        for ref in binding["inputs"].values():
            require(digest(root / ref["path"]) == ref["sha256"], f"Sealed input SHA-256 mismatch: {ref['path']}")
        for path, expected in binding.get("settlement_sha256", {}).items():
            require(digest(root / path) == expected, f"Settlement input SHA-256 mismatch: {path}")
        if check_market_source:
            for tag, path in binding.get("market_paths", {}).items():
                require(digest(root / path) == binding["market_sha256"][tag], f"Market input SHA-256 mismatch: {path}")
    top_binding = manifest(root / TOP50 / "manifest.json")["binding"]
    buffer_binding = manifest(root / BUFFER / "manifest.json")["binding"]
    for field in ("market_sha256", "settlement_sha256", "policy_sha256", "predictions_sha256"):
        require(top_binding[field] == buffer_binding[field], f"Top 50 and Buffer different bindings: {field}")
    for name, expected in manifest(root / TOP50 / "manifest.json")["binding"]["verified_raw_path_sha256"].items():
        path = root / CORE_RUN / "runs" / name
        require(digest(path / "manifest.json") == expected, f"Raw control manifest mismatch: {name}")
        verify_artifacts(path, manifest(path / "manifest.json"))
    for name, ref in manifest(root / BUFFER / "manifest.json")["binding"]["baseline_paths"].items():
        path = root / name
        require(digest(path / "manifest.json") == ref["manifest_sha256"], f"Buffer control mismatch: {name}")
        verify_artifacts(path, manifest(path / "manifest.json"))
    for name in (TOP50, BUFFER):
        root_record = manifest(root / name / "manifest.json")
        for item in root_record["artifact_sha256"]:
            path = root / name / item
            if path.name == "manifest.json":
                verify_artifacts(path.parent, manifest(path))


def hac3(dates, values):
    observations = {int(date[:4]) * 12 + int(date[5:7]): float(value)
                    for date, value in zip(dates, values) if np.isfinite(value)}
    n = len(observations)
    average = fsum(observations.values()) / n
    residuals = {month: value - average for month, value in observations.items()}
    variance = fsum(value * value for value in residuals.values())
    for lag in range(1, 4):
        products = (value * residuals.get(month - lag, 0.0) for month, value in residuals.items())
        variance += 2 * (1 - lag / 4) * fsum(products)
    se = sqrt(max(0.0, variance)) / n
    width = t.ppf(0.975, n - 1) * se if n > 4 and se > 0 else np.nan
    return {"hac_se": se, "ci95_lower": average - width, "ci95_upper": average + width}


def prediction_file(root, path):
    forecasts = csv(root / path, ["model_id", *STOCK_MONTH, "prediction"])
    require(not forecasts.duplicated(["model_id", *STOCK_MONTH]).any(), f"Duplicate predictions: {path}")
    require(np.isfinite(forecasts.prediction).all(), f"Nonfinite predictions: {path}")
    return forecasts


def score(root, schedule, engineered, raw):
    outcomes = csv(root / PREPARED / "panel_full.csv", [*WINDOW, "permno", "eligible", *LABELS])
    eligible = outcomes.loc[outcomes.eligible & outcomes.signal_date.isin(schedule.signal_date)].copy()
    require(len(eligible) == 35082 and not eligible.duplicated(STOCK_MONTH).any(), "Eligible stock-month coverage changed")
    require(eligible[WINDOW].drop_duplicates().sort_values(WINDOW).reset_index(drop=True).equals(schedule),
            "Outcomes and execution schedule disagree")
    eligible["mature"] = (eligible[["exit_date", "label_known_date", "rank_known_date"]].le(CUTOFF).all(axis=1)
                          & eligible.target_rank.notna() & np.isfinite(eligible.forward_return))
    require(int(eligible.mature.sum()) == 35077, "Mature stock-month count changed")
    excluded = eligible.loc[~eligible.mature, [*WINDOW, "permno"]].sort_values(STOCK_MONTH).reset_index(drop=True)
    sealed_excluded = csv(root / E_SCORE / "label_exclusions.csv", [*WINDOW, "permno"])[excluded.columns]
    require(excluded.equals(sealed_excluded), "Maturity exclusions differ")

    def evaluate(forecasts, models):
        records = []
        for model in models:
            model_scores = forecasts.loc[forecasts.model_id.eq(model), [*STOCK_MONTH, "prediction"]]
            joined = eligible.merge(model_scores, on=STOCK_MONTH, how="outer", validate="one_to_one", indicator=True)
            require(joined._merge.eq("both").all(), f"Stock-month key difference for {model}")
            for date, rows in joined.groupby("signal_date", sort=True):
                matured = rows.loc[rows.mature]
                statistic = spearmanr(matured.prediction, matured.forward_return).statistic
                records.append((model, date, len(rows), len(matured), statistic))
        return pd.DataFrame(records, columns=["model_id", "signal_date", "prediction_rows", "label_rows", "rank_ic"])

    independent = pd.concat([evaluate(engineered, PAIRS), evaluate(raw, PAIRS.values())])
    compare_cols = ["model_id", "signal_date", "prediction_rows", "label_rows", "rank_ic", "status"]
    sealed = pd.concat([csv(root / E_SCORE / "monthly_rank_ic.csv", compare_cols),
                        csv(root / CORE / "forecast_evaluation/monthly_prediction_metrics.csv", compare_cols)])
    checked = independent.merge(sealed, on=["model_id", "signal_date"], suffixes=("", "_sealed"), validate="one_to_one")
    require(len(checked) == 420 and checked.status.eq("ok").all(), "IC month coverage differs")
    for field in ("prediction_rows", "label_rows", "rank_ic"):
        np.testing.assert_allclose(checked[field], checked[f"{field}_sealed"], rtol=0, atol=2e-14)

    sealed_pairs = csv(root / E_SCORE / "paired_rank_ic_summary.csv").set_index("engineered_model")
    summary, monthly = [], []
    for e, m in PAIRS.items():
        base = schedule.copy()
        for model, arm in ((e, "engineered"), (m, "raw")):
            rows = checked.loc[checked.model_id.eq(model), ["signal_date", "rank_ic"]]
            base = base.merge(rows.rename(columns={"rank_ic": arm}), on="signal_date", validate="one_to_one")
        base["difference"] = base.engineered - base.raw
        result = {
            "engineered_model": e, "raw_model": m, "common_months": len(base),
            "mean_engineered_ic": base.engineered.mean(), "mean_raw_ic": base.raw.mean(),
            "mean_difference": base.difference.mean(), **hac3(base.signal_date, base.difference),
        }
        validate(result, sealed_pairs.loc[e], ["common_months", "mean_difference", "hac_se", "ci95_lower", "ci95_upper"])
        monthly.append(base.assign(engineered_model=e, raw_model=m))
        summary.append(result)
    return (pd.DataFrame(summary), pd.concat(monthly, ignore_index=True), excluded,
            float((checked.rank_ic - checked.rank_ic_sealed).abs().max()))


def validate(result, sealed, fields):
    for key in fields:
        actual, expected = result[key], sealed[key]
        if isinstance(actual, str) or isinstance(expected, str):
            require(actual == expected, f"{key}: {actual!r} vs {expected!r}")
        else:
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0, equal_nan=True, err_msg=key)


def run_dir(base, model, fee, retain=None):
    middle = f"50_{retain}" if retain else ""
    return base / "runs" / model / middle / f"{fee}bps/base"


def read_ledgers(root, schedule, forecast):
    ledgers, coverage = {}, []
    for model, baseline in PAIRS.items():
        scored = forecast.loc[forecast.model_id.eq(model)].sort_values(
            ["signal_date", "prediction", "permno"], ascending=[True, False, True], kind="stable")
        ranks = scored.assign(rank=scored.groupby("signal_date", sort=False).cumcount() + 1)
        expected_top = ranks.loc[ranks["rank"].le(50), STOCK_MONTH].sort_values(STOCK_MONTH).reset_index(drop=True)
        for fee in FEES:
            paths = [(model, 50, run_dir(TOP50, model, fee)), (baseline, 50, run_dir(CORE_RUN, baseline, fee))]
            paths.extend((model, retain, run_dir(BUFFER, model, fee, retain)) for retain in LIMITS)
            for identifier, retain, path in paths:
                monthly = csv(root / path / "monthly.csv")
                require(monthly[WINDOW].equals(schedule), f"Monthly execution calendar differs: {path}")
                complete = (monthly.nav_valid & monthly.entry_nav.gt(0) & monthly.exit_nav.ge(0)
                            & np.isfinite(monthly.net_return))
                count = int(complete.sum())
                require(complete.iloc[:count].all() and not complete.iloc[count:].any(), f"NAV resumed after first break: {path}")
                prefix = monthly.iloc[:count].copy()
                np.testing.assert_allclose(prefix.exit_nav / prefix.entry_nav - 1, prefix.net_return, atol=1e-13, rtol=0)
                np.testing.assert_allclose(prefix.cost, prefix.traded_notional * fee / 1e4, atol=1e-13, rtol=0)
                np.testing.assert_allclose(prefix.traded_notional / prefix.entry_nav, 2 * prefix.turnover_half, atol=1e-13, rtol=0)
                prefix["cost_return"] = prefix.cost / prefix.entry_nav
                np.testing.assert_allclose(prefix.exit_nav.iloc[:-1], prefix.entry_nav.iloc[1:], atol=1e-13, rtol=0)
                daily = csv(root / path / "daily.csv", ["date", "nav_valid"])
                failure = daily.loc[~daily.nav_valid]
                first = failure.date.iloc[0] if len(failure) else ""
                audit = manifest(root / path / "manifest.json")["audit"]
                require((audit["first_unverified_date"] or "") == first and audit["verified_months"] == count,
                        f"Manifest and ledger break differ: {path}")
                reason, failed_permno = "", ""
                if first:
                    trades = csv(root / path / "trades_and_events.csv", ["signal_date", "date", "permno", "kind", "reason"])
                    direct = trades.loc[trades.date.eq(first) & trades.kind.str.startswith("unresolved")]
                    require(not direct.empty, f"First invalid daily mark has no direct event: {path}")
                    reason = ";".join(map(str, direct.reason.unique()))
                    failed_permno = ";".join(map(str, direct.permno.unique()))
                if identifier == model and retain == 50:
                    observed = csv(root / path / "targets.csv")
                    require(observed[STOCK_MONTH].sort_values(STOCK_MONTH).reset_index(drop=True).equals(expected_top),
                            f"Top 50 target stock-months differ: {path}")
                    np.testing.assert_allclose(observed.target_weight, 1 / 50, atol=1e-15, rtol=0)
                if retain in LIMITS:
                    verify_decisions(root / path, ranks, retain)
                coverage.append({
                    "model_id": identifier, "retain_n": retain, "fee_bps": fee,
                    "scheduled_months": len(schedule), "verified_months": count,
                    "first_entry": prefix.entry_date.iloc[0], "last_exit": prefix.exit_date.iloc[-1],
                    "first_break_signal_date": monthly.signal_date.iloc[count] if count < len(monthly) else "",
                    "first_break_date": first, "break_permno": failed_permno, "first_break_reason": reason,
                    "source_monthly": (path / "monthly.csv").as_posix(),
                })
                ledgers[identifier, retain, fee] = prefix
    return ledgers, pd.DataFrame(coverage)


def verify_decisions(path, ranks, retain):
    decisions = csv(path / "decisions.csv")
    checks = decisions.merge(ranks[[*STOCK_MONTH, "rank"]], on=STOCK_MONTH, suffixes=("", "_independent"),
                             how="left", validate="one_to_one")
    empty_ranks = checks["rank"].isna() & checks.rank_independent.isna()
    require((checks["rank"].eq(checks.rank_independent) | empty_ranks).all(), f"Buffer rank differs: {path}")
    require((checks.loc[empty_ranks, "held"] & ~checks.loc[empty_ranks, "selected"]).all(),
            f"An unranked Buffer security is absent from actual holdings or selected: {path}")
    expected_ranked = ranks.loc[ranks.signal_date.isin(checks.signal_date), STOCK_MONTH]
    actual_ranked = checks.loc[~empty_ranks, STOCK_MONTH]
    require(expected_ranked.sort_values(STOCK_MONTH).reset_index(drop=True).equals(
        actual_ranked.sort_values(STOCK_MONTH).reset_index(drop=True)), f"Buffer ranking omitted a pool member: {path}")
    for date, rows in checks.groupby("signal_date", sort=True):
        keep = set(rows.loc[rows.held & rows["rank"].le(retain), "permno"])
        new = rows.loc[rows["rank"].le(50) & ~rows.permno.isin(keep)].sort_values("rank")
        expected = keep | set(new.head(50 - len(keep)).permno)
        require(set(rows.loc[rows.selected, "permno"]) == expected, f"Buffer targets differ: {path} {date}")
        np.testing.assert_allclose(rows.target_weight, rows.selected.astype(float) / 50, atol=1e-15, rtol=0)


def pairs(root, ledgers):
    sealed_top = csv(root / TOP50 / "paired_top50_summary.csv").set_index(["engineered_model", "fee_bps"])
    sealed_buffer = csv(root / BUFFER / "paired_buffer_summary.csv").set_index(["model_id", "retain_n", "fee_bps"])
    summaries, monthly = [], []
    for e, m in PAIRS.items():
        for comparison, retain, baseline in (("top50", 50, m), ("buffer", 80, e), ("buffer", 60, e)):
            for fee in FEES:
                fields = [*WINDOW, "net_return", "turnover_half", "cost_return"]
                candidate = ledgers[e, retain, fee]
                control = ledgers[baseline, 50, fee]
                paired = candidate[fields].merge(control[fields], on=WINDOW, suffixes=("_candidate", "_baseline"),
                                                   validate="one_to_one")
                n = len(paired)
                require(n == min(len(candidate), len(control)), "Execution-window alignment dropped a complete month")
                for model, arm, threshold in ((e, "candidate", retain), (baseline, "baseline", 50)):
                    gross = ledgers[model, threshold, 0][[*WINDOW, "net_return"]].rename(
                        columns={"net_return": f"gross_return_{arm}"})
                    paired = paired.merge(gross, on=WINDOW, how="left", validate="one_to_one")
                require(paired[["gross_return_candidate", "gross_return_baseline"]].notna().all().all(), "Missing gross comparator")
                for col in ("net_return", "gross_return", "turnover_half", "cost_return"):
                    paired[f"{col}_difference"] = paired[f"{col}_candidate"] - paired[f"{col}_baseline"]
                result = {
                    "comparison": comparison, "model_id": e, "baseline_model": baseline, "retain_n": retain,
                    "fee_bps": fee, "candidate_months": len(candidate), "baseline_months": len(control),
                    "common_months": n, "common_first_entry": paired.entry_date.iloc[0],
                    "common_last_exit": paired.exit_date.iloc[-1], "gross_comparable_months": n,
                    "mean_net_difference": paired.net_return_difference.mean(),
                    "mean_gross_difference": paired.gross_return_difference.mean(),
                    "mean_cost_difference": paired.cost_return_difference.mean(),
                    "mean_half_turnover_difference": paired.turnover_half_difference.mean(),
                    **hac3(paired.signal_date, paired.net_return_difference),
                }
                sealed = sealed_top.loc[(e, fee)] if comparison == "top50" else sealed_buffer.loc[(e, retain, fee)]
                validate(result, sealed, ["common_months", "common_first_entry", "common_last_exit",
                                         "gross_comparable_months", "mean_net_difference", "mean_gross_difference",
                                         "mean_cost_difference", "mean_half_turnover_difference", "hac_se",
                                         "ci95_lower", "ci95_upper"])
                result["candidate_mean_net"] = paired.net_return_candidate.mean()
                result["baseline_mean_net"] = paired.net_return_baseline.mean()
                result["mean_net_difference_bps"] = 1e4 * result["mean_net_difference"]
                result["ci95_lower_bps"] = 1e4 * result["ci95_lower"]
                result["ci95_upper_bps"] = 1e4 * result["ci95_upper"]
                result["mean_gross_difference_bps"] = 1e4 * result["mean_gross_difference"]
                result["mean_cost_difference_bps"] = 1e4 * result["mean_cost_difference"]
                result["mean_half_turnover_difference_pp"] = 100 * result["mean_half_turnover_difference"]
                summaries.append(result)
                monthly.append(paired.assign(comparison=comparison, model_id=e, baseline_model=baseline,
                                             retain_n=retain, fee_bps=fee))
    monthly = pd.concat(monthly, ignore_index=True)
    verify_pair_details(root, monthly)
    return pd.DataFrame(summaries), monthly


def verify_pair_details(root, independent):
    joins = [*WINDOW, "model_id", "fee_bps", "retain_n"]
    numeric = {
        "net_difference": "net_return_difference", "gross_difference": "gross_return_difference",
        "cost_difference": "cost_return_difference", "half_turnover_difference": "turnover_half_difference",
    }
    for name, folder in (("top50", TOP50), ("buffer", BUFFER)):
        sealed = csv(root / folder / f"paired_{name}_monthly.csv")
        if name == "top50":
            sealed = sealed.rename(columns={"engineered_model": "model_id"}).assign(retain_n=50)
        observed = sealed.loc[sealed.common_month, [*joins, *numeric]]
        actual = independent.loc[independent.comparison.eq(name)]
        merged = actual.merge(observed, on=joins, validate="one_to_one")
        require(len(merged) == len(actual) == len(observed), f"Sealed {name} full monthly pair keys differ")
        for old, new in numeric.items():
            np.testing.assert_allclose(merged[old], merged[new], atol=2e-13, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check-market-source", action="store_true", help="Hash the 4 raw handoff inputs as well")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    verify_lineage(root, args.check_market_source)
    schedule = csv(root / PREPARED / "schedule.csv", WINDOW)
    schedule = schedule.loc[schedule.signal_date.between("2020-01-31", "2025-10-31")].reset_index(drop=True)
    require(len(schedule) == 70 and not schedule.signal_date.str[:7].duplicated().any(), "Invalid execution schedule")
    e = prediction_file(root, E_ROOT / "e_01_predictions/predictions.csv")
    raw = prediction_file(root, CORE / "predictions/predictions.csv")
    ic, ic_monthly, excluded, max_ic_error = score(root, schedule, e, raw)
    ledgers, coverage = read_ledgers(root, schedule, e)
    paired, monthly = pairs(root, ledgers)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("engineered_rank_ic", ic), ("engineered_rank_ic_monthly", ic_monthly),
                        ("engineered_excluded_label_keys", excluded), ("engineered_and_buffer_path_coverage", coverage),
                        ("engineered_and_buffer_pairs", paired), ("engineered_and_buffer_monthly", monthly)]:
        table.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    print(f"Verified {len(ROOT_DIGESTS)} sealed root manifests, dependent artifacts and policy evidence")
    if args.check_market_source:
        print("Verified the 4 bound raw market input SHA-256 digests")
    print(f"420 monthly ICs, max absolute error {max_ic_error:.3g}, each model with 35,077 mature labels and {len(excluded)} exclusions")
    print(f"Verified {len(coverage)} ledgers, {len(paired)} fee-matched pairs, {len(monthly)} pair-months")
    print(paired.loc[paired.fee_bps.eq(5), ["comparison", "model_id", "retain_n", "common_months",
                                          "mean_net_difference_bps", "ci95_lower_bps", "ci95_upper_bps"]].to_string(index=False))


if __name__ == "__main__":
    main()
