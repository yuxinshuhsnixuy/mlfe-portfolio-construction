"""Read-only time-boundary audit and frozen Ordinary V feature preparation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_fe.config import StudyConfig, assign_split
from portfolio_fe.data import _load_table, file_sha256, identify_tables, load_market, ordered_panel_rows
from portfolio_fe.features import FEATURES, build_features, standardize_cross_section
from portfolio_fe.fundamental_factors import Settings
from portfolio_fe.fundamental_handoff import _keys_in_file_order, check_lineage, validate_valuation
from portfolio_fe.models import FitTrace, _refit_rows, _sample_fingerprint
from portfolio_fe.pipeline import read_frame, read_json, verify_artifacts, write_json
from portfolio_fe.returns import build_schedule, rank_labels
from portfolio_fe.valuation_validation import COLUMNS, PROXY_FILE, PROXY_POOL, TRACE_FILE


KEYS = ["signal_date", "permno"]
DATES = ["signal_date", "entry_date", "exit_date"]
RAW_COLUMNS = [f"raw_{name}" for name in FEATURES]
SIGNAL_COLUMNS = [*KEYS, "entry_date", "exit_date", "split", "eligible", *RAW_COLUMNS, *FEATURES]
LABEL_DATES = ["label_known_date", "rank_known_date"]
LABEL_COLUMNS = [*LABEL_DATES, "forward_return", "holding_return", "target_rank",
                 "entry_executable", "exit_executable"]
V_EXPOSURES = ["gvkey", "fiscal_period_end", "public_date", "available_date", "bm", "ep"]
DEFAULT_R1 = Path("results/real_data_prepared_v04_r1")
DEFAULT_V = Path("results/valuation_validation_v04/prepared")
DEFAULT_HANDOFF = Path("handoff_xinshu/data")
DEFAULT_FUNDAMENTALS = Path("results/fundamental_features_v04")
DEFAULT_OUTPUT = Path("results/pre_oos_audit_v04")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_panel(path, columns, *, last_signal_month=None):
    """Parse listed columns and validate all signal dates before a bounded read."""
    dates = [column for column in columns if column in DATES + LABEL_DATES]
    with path.open(encoding="utf-8-sig", newline="") as source:
        nrows = None
        if last_signal_month is not None:
            nrows = ordered_panel_rows(source, last_signal_month=last_signal_month)
            source.seek(0)
        frame = pd.read_csv(source, usecols=columns, nrows=nrows, float_precision="round_trip",
                            keep_default_na=False, na_values=[""], dtype={"gvkey": "string"})
    for column in dates:
        frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="raise")
    require(not frame[KEYS].isna().any().any() and not frame.duplicated(KEYS).any(),
            "Signal panel has missing or duplicate stock-month keys.")
    return frame.sort_values(KEYS, ignore_index=True)


def assert_calendar(frame, first, last):
    periods = pd.PeriodIndex(frame.signal_date.drop_duplicates(), freq="M")
    require(periods.equals(pd.period_range(first, last, freq="M")), "Missing or extra calendar month.")


def benchmark_calendar(path):
    calendar = pd.DatetimeIndex(pd.read_csv(path, usecols=["date"], parse_dates=["date"]).date)
    require(calendar.is_unique and calendar.is_monotonic_increasing and not calendar.hasnans,
            "Expected a sorted, unique, complete benchmark calendar.")
    return calendar


def valuation_features(raw, valuation, calendar, config):
    """Build V1--V6 signal-only inputs with the archived pair's common pool rule."""
    require(pd.api.types.is_bool_dtype(raw.eligible) and not raw.eligible.isna().any(),
            "Expected Boolean r1 signal eligibility.")
    frame = raw.merge(valuation[KEYS + V_EXPOSURES], on=KEYS, validate="one_to_one", how="left", indicator=True)
    require(frame.pop("_merge").eq("both").all(), "Ordinary proxy does not cover the r1 signal keys.")
    populated = frame[["bm", "ep"]].notna().any(axis=1)
    active = frame.loc[populated]
    next_index = calendar.searchsorted(active.public_date, side="right")
    require((next_index < len(calendar)).all(), "Public-date next session missing in the supplied calendar.")
    timing = (active.gvkey.str.fullmatch(r"[0-9]{6}", na=False)
              & active.public_date.ge(active.fiscal_period_end)
              & active.available_date.eq(calendar.take(next_index))
              & active.available_date.le(active.signal_date)
              & (active.signal_date - active.fiscal_period_end).dt.days.between(0, config.valuation_max_age))
    require(timing.all() and not np.isinf(active[["bm", "ep"]].to_numpy(float)).any(),
            "Ordinary proxy contains a populated value with invalid availability, age, key or amount.")
    frame["raw_eligible"] = frame.eligible
    frame["valuation_eligible"] = frame[["bm", "ep"]].notna().all(axis=1)
    frame["eligible"] &= frame.valuation_eligible
    shared = frame.loc[frame.eligible, RAW_COLUMNS + ["bm", "ep"]].set_axis(COLUMNS, axis=1)
    require(np.isfinite(shared.to_numpy(float)).all(), "V eligible inputs include nonfinite features.")
    scaled, _ = standardize_cross_section(shared, frame.signal_date, config.winsor_limits)
    frame[list(COLUMNS)] = scaled
    return frame


def load_ordinary_test_features(r1_dir, valuation_path, benchmark_path, config):
    """Load the forecast-time V test panel. No outcome or label field is parsed."""
    raw = read_panel(r1_dir / "panel_full.csv", SIGNAL_COLUMNS)
    test = raw.loc[raw.signal_date.dt.to_period("M").between(config.test_start, config.test_end)].reset_index(drop=True)
    assert_calendar(test, config.test_start, config.test_end)
    require(test.split.eq("test").all(), "Frozen OOS months differ from stored split.")
    return valuation_features(test, _load_table("valuation_monthly", valuation_path),
                              benchmark_calendar(benchmark_path), config)


def attach_ordinary_outcomes(features, source_outcomes):
    """For later authorized scoring, rebuild ranks and maturity in the frozen V pool."""
    outcomes = ["forward_return", "holding_return", "label_known_date", "entry_executable", "exit_executable"]
    require(not set(outcomes).intersection(features), "Use separate signal and outcome panels.")
    joined = features.merge(source_outcomes[KEYS + outcomes], on=KEYS, how="left", validate="one_to_one", indicator=True)
    require(joined.pop("_merge").eq("both").all(), "Missing r1 outcome keys for the V panel.")
    return rank_labels(joined)


def load_ordinary_final_training(r1_dir, valuation_prepared_dir, valuation_path, benchmark_path, config):
    """Rebuild the final training panel and certify exact overlap with archived V development rows."""
    prepared = read_json(valuation_prepared_dir / "manifest.json")
    require(prepared.get("source") == PROXY_POOL and prepared.get("validation_only") is True,
            "Expected Rui's frozen Ordinary V development archive.")
    require(prepared["upstream_sha256"]["r1_manifest"] == file_sha256(r1_dir / "manifest.json")
            and prepared["upstream_sha256"][PROXY_FILE] == file_sha256(valuation_path)
            and prepared["input_sha256"]["benchmark_daily"] == file_sha256(benchmark_path),
            "Ordinary V dependencies differ from the frozen development inputs.")
    verify_artifacts(r1_dir, {"panel_full.csv": prepared["upstream_sha256"]["panel_full.csv"]})
    verify_artifacts(valuation_prepared_dir, {"panel_valuation.csv": prepared["artifact_sha256"]["panel_valuation.csv"]})
    raw = read_panel(r1_dir / "panel_full.csv", SIGNAL_COLUMNS + LABEL_COLUMNS,
                     last_signal_month=config.validation_end)
    raw = raw.loc[raw.signal_date.dt.to_period("M").between(config.train_start, config.validation_end)].reset_index(drop=True)
    assert_calendar(raw, config.train_start, config.validation_end)
    features = valuation_features(raw[SIGNAL_COLUMNS], _load_table("valuation_monthly", valuation_path),
                                  benchmark_calendar(benchmark_path), config)
    panel = attach_ordinary_outcomes(features, raw)
    columns = [*KEYS, "split", "eligible", "entry_date", "exit_date", *LABEL_COLUMNS, *COLUMNS]
    archived = read_panel(valuation_prepared_dir / "panel_valuation.csv", columns,
                          last_signal_month=config.validation_end)
    expected = panel.loc[panel.split.isin(["train", "validation"]), columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, archived[columns], check_exact=True)
    return panel


def audit_sources(project, normalized, schedule):
    """Anchor both calendars and signal-date constituent keys to raw handoff sources."""
    names = {"sp500_constituents_daily_2004_2025.csv.gz", "sp500tr_daily_2004-2025.csv",
             "ff3_daily_2004-2025.csv"}
    inputs = pd.read_csv(project / "handoff_xinshu/checks/input_sha256.csv")
    paths = {}
    for row in inputs.itertuples(index=False):
        name = Path(row.relative_path).name
        if name not in names:
            continue
        matches = list(project.glob("Team_2-T1*/" + row.relative_path))
        require(len(matches) == 1 and file_sha256(matches[0]) == row.sha256,
                f"Raw benchmark/roster source ambiguous or not pinned: {name}.")
        paths[name] = {"path": matches[0].relative_to(project).as_posix(), "sha256": row.sha256}
    require(paths.keys() == names, "Raw handoff benchmark/roster receipt incomplete.")

    def read_named(name, columns, aliases=None):
        path = project / paths[name]["path"]
        return pd.read_csv(path, usecols=columns).rename(columns=aliases or {})

    benchmark = normalized.benchmark
    for name, columns in (("sp500tr_daily_2004-2025.csv", ["sp500_total_ret"]),
                          ("ff3_daily_2004-2025.csv", ["mkt_excess_ret", "rf_ret", "mkt_total_ret"])):
        original = read_named(name, ["date", *columns])
        original["date"] = pd.to_datetime(original.date, format="%Y-%m-%d")
        original = original.sort_values("date", ignore_index=True)
        pd.testing.assert_series_equal(original.date, benchmark.date)
        np.testing.assert_allclose(original[columns], benchmark[columns], atol=1e-12, rtol=0)
    roster = read_named("sp500_constituents_daily_2004_2025.csv.gz",
                        ["dlycaldt", "permno", "mbrstartdt", "mbrenddt"], {"dlycaldt": "signal_date"})
    roster["signal_date"] = pd.to_datetime(roster.signal_date, format="%Y-%m-%d")
    authoritative_periods = roster.loc[roster.signal_date.isin(schedule.signal_date)].copy()
    for column in ("mbrstartdt", "mbrenddt"):
        authoritative_periods[column] = pd.to_datetime(authoritative_periods[column], format="%Y-%m-%d")
    require(authoritative_periods.signal_date.ge(authoritative_periods.mbrstartdt).all()
            and authoritative_periods.signal_date.le(authoritative_periods.mbrenddt).all(),
            "Raw membership intervals do not cover the month-end signal date.")
    actual = normalized.universe.loc[normalized.universe.signal_date.isin(schedule.signal_date), KEYS]
    reference = authoritative_periods[KEYS].drop_duplicates().sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(reference, actual.sort_values(KEYS, ignore_index=True), check_exact=True)
    require(pd.DatetimeIndex(roster.signal_date.unique()).sort_values().equals(pd.DatetimeIndex(benchmark.date)),
            "CRSP roster dates and benchmark trading sessions differ.")
    return paths, len(reference)


def audit_maturity_dates(raw_dates, schedule, config):
    rankable = raw_dates.eligible & raw_dates.rank_known_date.notna()
    available = raw_dates.loc[rankable]
    require(available.label_known_date.notna().all() and available.label_known_date.ge(available.exit_date).all(),
            "A rankable label has a missing known date or claims availability before exit.")
    require(available.groupby("signal_date").label_known_date.transform("max").eq(available.rank_known_date).all(),
            "Ranks must have the latest eligible ranked label's knowability date at each signal.")
    months = raw_dates.signal_date.dt.to_period("M")
    updates = []
    boundaries = [("final", config.validation_end, pd.Timestamp(config.final_fit_date))]
    boundaries.extend((f"annual_{date.year}", str(date.to_period("M") - 1), date) for date in
                      schedule.loc[schedule.signal_date.dt.month.eq(1) & schedule.signal_date.gt(config.final_fit_date)
                                   & schedule.signal_date.le(pd.Period(config.test_end, "M").end_time), "signal_date"])
    for name, last_candidate, cutoff in boundaries:
        cohort = raw_dates.loc[rankable & months.between(config.train_start, last_candidate)]
        mask = cohort.label_known_date.le(cutoff) & cohort.rank_known_date.le(cutoff) & cohort.exit_date.le(cutoff)
        sample = cohort.loc[mask]
        require(sample.signal_date.lt(cutoff).all(), "Training signal overlaps its deployment date.")
        actual_months = sample.signal_date.drop_duplicates().dt.to_period("M")
        require(pd.PeriodIndex(actual_months).equals(pd.period_range(config.train_start, actual_months.iloc[-1], freq="M")),
                "Training contains a gap in the mature cross-section history.")
        require(cohort.groupby("signal_date").size().loc[sample.signal_date.drop_duplicates()].equals(
            sample.groupby("signal_date").size()), "A training month was only partly included before its rank matured.")
        updates.append({"pool": "raw", "stage": name, "fit_date": cutoff, "candidate_through": last_candidate,
                        "mature_rows": len(sample), "mature_months": sample.signal_date.nunique(),
                        "last_mature_signal": sample.signal_date.max(), "latest_label_known": sample.label_known_date.max(),
                        "latest_rank_known": sample.rank_known_date.max(), "last_exit": sample.exit_date.max(),
                        "excluded_immature_rows": int((~mask).sum()), "key_sha256": _sample_fingerprint(sample)})
    return updates


def model_input_coverage(raw, valuation, schedule, benchmark, config):
    test = raw.loc[raw.split.eq("test")].reset_index(drop=True)
    v_test = valuation_features(test, valuation, pd.DatetimeIndex(benchmark.date), config)
    s = schedule.loc[schedule.signal_date.dt.to_period("M").between(config.test_start, config.test_end)].reset_index(drop=True)
    lifecycle = test[DATES].drop_duplicates(ignore_index=True)
    pd.testing.assert_frame_equal(s, lifecycle, check_exact=True)
    require(s.exit_date.iloc[:-1].reset_index(drop=True).equals(s.entry_date.iloc[1:].reset_index(drop=True)),
            "Holding intervals do not meet at the next rebalance close.")
    raw_input = test.groupby("signal_date").agg(assembly_rows=("permno", "size"), raw_eligible=("eligible", "sum"))
    rows = v_test.groupby("signal_date").eligible.sum().rename("ordinary_eligible")
    timing = s.set_index("signal_date")
    coverage = timing.join(raw_input).join(rows)
    columns = ["sp500_total_ret", "rf_ret"]
    data = benchmark.set_index("date")
    for signal_date, entry, exit_ in s.itertuples(index=False):
        required = data.loc[entry:exit_, columns].iloc[1:]
        coverage.loc[signal_date, "benchmark_sessions"] = len(required)
        for column in columns:
            coverage.loc[signal_date, f"{column}_missing"] = int((~np.isfinite(required[column])).sum())
    coverage[["benchmark_sessions", *[f"{name}_missing" for name in columns]]] = coverage[
        ["benchmark_sessions", *[f"{name}_missing" for name in columns]]].astype("int64")
    coverage["ordinary_excluded_from_raw"] = coverage.raw_eligible - coverage.ordinary_eligible
    require(coverage.ordinary_eligible.ge(config.top_n).all(), "At least one V pool cannot form Top 50.")
    return coverage.reset_index(), v_test


def run_audit(project, output):
    r1_dir, v_dir = project / DEFAULT_R1, project / DEFAULT_V
    handoff_dir, fundamentals = project / DEFAULT_HANDOFF, project / DEFAULT_FUNDAMENTALS
    manifest = read_json(r1_dir / "manifest.json")
    source_info = read_json(v_dir / "manifest.json")
    config = StudyConfig.from_dict(manifest["config"])
    require(config == StudyConfig() and manifest["config"] == source_info["config"],
            "Historical release and formal protocol configs differ.")
    verify_artifacts(r1_dir, {name: manifest["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    market_paths = identify_tables(handoff_dir)
    require({name: file_sha256(path) for name, path in market_paths.items()} == manifest["input_sha256"],
            "Handoff inputs differ from the approved r1 checksums.")
    proxy = fundamentals / PROXY_FILE
    verify_artifacts(fundamentals, {name: source_info["upstream_sha256"][name] for name in
                                  (PROXY_FILE, TRACE_FILE, "fundamental_config.toml")})

    raw_path = r1_dir / "panel_full.csv"
    raw = read_panel(raw_path, SIGNAL_COLUMNS)
    raw_dates = read_panel(raw_path, [*KEYS, *DATES[1:], "eligible", *LABEL_DATES])
    require(raw.split.equals(assign_split(raw.signal_date, config).astype(raw.split.dtype)),
            "Stored split assignments differ from the frozen time protocol.")
    market = load_market(handoff_dir)
    schedule = build_schedule(
        market.benchmark, config.train_start, config.test_end, require_exchange_sessions=True,
    )
    pd.testing.assert_frame_equal(schedule, read_frame(r1_dir / "schedule.csv"), check_exact=True)
    pd.testing.assert_frame_equal(schedule, raw[DATES].drop_duplicates(ignore_index=True), check_exact=True)
    source_paths, reference_rows = audit_sources(project, market, schedule)

    rebuilt, _ = build_features(market, config)
    rebuild = rebuilt.loc[rebuilt.signal_date.isin(schedule.signal_date)].sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(rebuild[KEYS + ["eligible"]], raw[KEYS + ["eligible"]], check_exact=True)
    all_features = RAW_COLUMNS + list(FEATURES)
    np.testing.assert_allclose(rebuild[all_features], raw[all_features], rtol=1e-12, atol=1e-12, equal_nan=True)
    feature_errors = (rebuild[all_features] - raw[all_features]).abs().max().to_dict()
    require(np.isfinite(raw.loc[raw.eligible, list(FEATURES)].to_numpy(float)).all(),
            "Raw eligible rows contain missing features.")

    trading_calendar = pd.DatetimeIndex(market.benchmark.date)
    valuation = validate_valuation(proxy, _keys_in_file_order(market_paths["universe_monthly"]), trading_calendar, config)
    lineage = check_lineage(fundamentals / TRACE_FILE, valuation, trading_calendar,
                            Settings.read(fundamentals / "fundamental_config.toml"), snapshot=False)
    require(lineage == source_info["component_lineage_audit"], "Ordinary proxy component provenance audit changed.")
    coverage, v_test = model_input_coverage(raw, valuation, schedule, market.benchmark, config)
    require(len(coverage) == 70 and not coverage[["sp500_total_ret_missing", "rf_ret_missing"]].to_numpy().any(),
            "The 70 expected windows require complete benchmark and RF input days.")

    windows = audit_maturity_dates(raw_dates, schedule, config)
    raw_dev = read_panel(raw_path, SIGNAL_COLUMNS + LABEL_COLUMNS, last_signal_month=config.validation_end)
    trace = FitTrace()
    cutoff = pd.Timestamp(config.final_fit_date)
    raw_final = _refit_rows(raw_dev, config.train_start, config.validation_end, cutoff, "M", "final", trace)
    v_train = load_ordinary_final_training(r1_dir, v_dir, proxy, market_paths["benchmark_daily"], config)
    v_final = _refit_rows(v_train, config.train_start, config.validation_end, cutoff, "V", "final", trace)
    raw_fingerprint = _sample_fingerprint(raw_final)
    require(windows[0]["key_sha256"] == raw_fingerprint, "Raw date-only schedule differs from actual labeled final sample.")
    for item in read_json(r1_dir / "timing_revision_check.json")["fit_window_comparisons"]:
        key = item["window"].replace("final_train", "final")
        comparison = next((row for row in windows if row["stage"] == key), None)
        if comparison is not None:
            require((comparison["key_sha256"], comparison["mature_rows"]) == (item["keys_sha256"], item["rows_after"]),
                    f"Maturity-only check differs from pinned r1 timing revision: {key}.")
    v_trace = trace.audit[-1]
    windows.append({"pool": "ordinary", "stage": "final", "fit_date": cutoff, "candidate_through": config.validation_end,
                    "mature_rows": len(v_final), "mature_months": v_final.signal_date.nunique(),
                    "last_mature_signal": v_final.signal_date.max(), "latest_label_known": v_final.label_known_date.max(),
                    "latest_rank_known": v_final.rank_known_date.max(), "last_exit": v_final.exit_date.max(),
                    "excluded_immature_rows": v_trace["excluded_immature_rows"], "key_sha256": _sample_fingerprint(v_final)})
    pre_cut_december = str(pd.Period(config.initial_train_end, "M") + 1)
    for phase in (raw_final, v_final):
        require(phase.signal_date.dt.to_period("M").eq(pre_cut_december).any(),
                "Final fit must include mature signals from the old validation embargo month.")
        require(phase.signal_date.dt.to_period("M").lt(str(pd.Period(config.validation_end, "M") + 1)).all(),
                "The December 2019 final-fit embargo has been breached.")
    pre_dec = {name: int(frame.signal_date.dt.to_period("M").eq(pre_cut_december).sum()) for name, frame in
               (("raw", raw_final), ("ordinary", v_final))}
    dates = raw_dates.signal_date.eq(pd.Timestamp("2023-03-31")) & raw_dates.permno.eq(12448)
    require(raw_dates.loc[dates, "label_known_date"].tolist() == [pd.Timestamp("2023-05-03")]
            and raw_dates.loc[dates, "rank_known_date"].tolist() == [pd.Timestamp("2023-05-03")],
            "The accepted FRC timing correction is missing.")
    banks = raw_dates.loc[raw_dates.permno.isin([11786, 90090]) & raw_dates.signal_date.eq(pd.Timestamp("2023-02-28"))]
    require(len(banks) == 2 and banks[LABEL_DATES].isna().all().all(), "The unresolved banks now have populated maturity dates.")

    output.mkdir(parents=True, exist_ok=True)
    names = ("Leakage_Training_Windows.csv", "Leakage_OOS_Coverage.csv", "Leakage_Evidence.json", "Leakage_Audit.md")
    require(not any((output / name).exists() for name in names), "Use a new output folder to reproduce this audit.")
    tables = {names[0]: pd.DataFrame(windows), names[1]: coverage}
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False)
    summary = {"config": asdict(config), "independent_sources": source_paths, "market_sha256": manifest["input_sha256"],
               "input_sha256": {path.relative_to(project).as_posix(): file_sha256(path) for path in
                                  [project / "Project_2_Master_Plan.md", r1_dir / "manifest.json", raw_path,
                                   r1_dir / "schedule.csv", r1_dir / "timing_revision_check.json", v_dir / "manifest.json",
                                   v_dir / "panel_valuation.csv", proxy, fundamentals / TRACE_FILE]},
               "code_sha256": {str(path.relative_to(project)): file_sha256(path) for path in
                                 [Path(__file__).resolve(), *[project / f"portfolio_fe/{name}.py" for name in
                                 ("features", "config", "returns", "models", "valuation_validation", "fundamental_handoff")]]},
               "CRSP_month_end_members": reference_rows, "recomputed_feature_max_abs_error": feature_errors,
               "ordinary_proxy_lineage": lineage, "old_validation_embargo_final_fit_rows": pre_dec,
               "frc_label_known_date": "2023-05-03", "unresolved_bank_maturity_missing": 2,
               "test": {"months": len(coverage), "rows": int(coverage.assembly_rows.sum()),
                        "raw_eligible": int(coverage.raw_eligible.sum()), "ordinary_eligible": int(coverage.ordinary_eligible.sum()),
                        "ordinary_eligible_key_sha256": _sample_fingerprint(v_test.loc[v_test.eligible]),
                        "min_raw_count": int(coverage.raw_eligible.min()), "min_ordinary_count": int(coverage.ordinary_eligible.min()),
                        "benchmark_sessions": int(coverage.benchmark_sessions.sum()),
                        "first_entry": coverage.entry_date.min(), "last_exit": coverage.exit_date.max()},
               "output_sha256": {name: file_sha256(output / name) for name in tables}}
    write_json(output / names[2], summary)
    (output / names[3]).write_text(report(summary, windows, coverage), encoding="utf-8")
    print(f"Checked {len(coverage)} OOS months, {len(raw_final)} / {len(v_final)} final fit rows, and complete RF/SPTR dates.")


def report(info, windows, coverage):
    raw, ordinary = windows[0], windows[-1]
    test = info["test"]
    lineage = info["ordinary_proxy_lineage"]
    first_signal, last_signal = coverage.signal_date.iloc[[0, -1]]
    largest_error = max(info["recomputed_feature_max_abs_error"].values())
    annual = [row for row in windows if row["stage"].startswith("annual_")]
    annual_table = "\n".join(f"| {row['fit_date'].date()} | {row['candidate_through']} | "
                             f"{row['last_mature_signal'].date()} | {row['mature_rows']:,} | {row['mature_months']} |"
                             for row in annual)
    return f"""# 正式期时间切分与防泄漏复核

本次只读取预先冻结的行情、可用日期、信号资格、训练期标签及正式期成熟日期元数据。正式期收益和排名标签数值未由审计或信号适配器解析。未生成模型、PCA、预测、选股、组合收益或绩效。

## 最终重拟合样本

固定训练候选信号为 2006-01 至 2019-11。2020-01-31 收盘的信息截止同时约束 `label_known_date`、`rank_known_date` 和 `exit_date`。真实样本使用现有 `_refit_rows` 复核资格、目标检查与日期断言，只生成样本和诊断，不调用任何拟合。

| 工作流 | 成熟行数 | 月数 | 最后信号 | 最晚标签成熟 | 最晚排名成熟 | 最晚退出 |
|---|---:|---:|---|---|---|---|
| Rui Raw 和 Xinshu PCA | {raw['mature_rows']:,} | {raw['mature_months']} | {raw['last_mature_signal'].date()} | {raw['latest_label_known'].date()} | {raw['latest_rank_known'].date()} | {raw['last_exit'].date()} |
| Rui Ordinary V | {ordinary['mature_rows']:,} | {ordinary['mature_months']} | {ordinary['last_mature_signal'].date()} | {ordinary['latest_label_known'].date()} | {ordinary['latest_rank_known'].date()} | {ordinary['last_exit'].date()} |

2015-12 和 2019-12 在历史初训与验证时均为隔离月。最终固定训练分别纳入 2015-12 已成熟的 Raw {info['old_validation_embargo_final_fit_rows']['raw']:,} 行和 Ordinary V {info['old_validation_embargo_final_fit_rows']['ordinary']:,} 行，2019-12 仍排除。旧 Ordinary V 验证面板没有这两个隔离月。阶段十四通过 r1 和同一份冻结的普通估值代理重建最终训练，在原验证归档重叠的行上，对标签、资格、日期、输入顺序和缩放结果做逐值精确比较。2015-12 的目标秩和成熟日期按 Ordinary V 共同样本重新计算。V1–V6 使用同一共同池。

Formal PCA 的代码路径只接受最终可用的训练矩阵做 SVD，禁用白化，选累计解释方差首次达到 90% 的最小维数。已归档的验证期维度用于核对方法。正式维度在授权拟合时确定。固定训练方案在 2020 年 1 月收盘完成一次拟合，之后仅按该模型与变换预测。

## 行情、股票池与估值时间

- 以冻结的 CRSP 历史日成分文件的成员有效区间及月末日复算 {info['CRSP_month_end_members']:,} 个信号键，和标准交付与 r1 完全一致。核对市场日历时 CRSP 成分日期、SPTR 与 RF 原始日期及规范化交付一致。
- 按规范化 CRSP 市场历史重新计算 Raw 13 原始及标准化值，全阶段逐行核对，最大绝对差为 {largest_error:.3g}。实现使用向后的滚动窗口，12–1 动量先滞后 21 个交易日，价格及股数相关比率中信号日之后的共同比例因子相消。输入先判断信号日同池资格，按当期截面 1%/99% 缩尾和总体标准差计算 z-score。标签和可成交状态在该步骤之后附加。
- 普通估值代理逐季度复核 {lineage['audited_quarter_rows']:,} 条来源记录。源表含 {lineage['audited_populated_values']['bm']:,} 个 B/M 和 {lineage['audited_populated_values']['ep']:,} 个 E/P。复核包括连续财季、公开日后下一交易日、185 天时效、SEC 日期及构成值。已核对的时间证据在信号日可用。SEC 日期门槛无法证明后续 Compustat 重述金额在当时已知，V1–V6 只作为普通估值代理敏感性结果。
- FRC 12448 沿用 2023-05-03 的标签及该截面成熟日期。SIVB 11786、SBNY 90090 的成熟日期继续为空。此处的日期检查不证明证券可成交，也不生成实际持仓结算。

## 正式期输入和日程完整性

70 个信号月从 {first_signal.date()} 到 {last_signal.date()}，覆盖 {test['rows']:,} 个历史成员证券月。首个入场收盘为 {test['first_entry'].date()}，最后退出收盘为 {test['last_exit'].date()}。按下一交易日收盘执行、相邻次月执行点相接，每月核对日历与 r1 排程。执行窗口内无重复或缺失市场交易日。SPTR 和 RF 的 {test['benchmark_sessions']:,} 个应有持有交易日均有原始观测，本次只验证字段覆盖。

| 信号池 | 可用证券月 | 相对全部成分覆盖 | 单月最低资格数 |
|---|---:|---:|---:|
| Raw 13 及 PCA | {test['raw_eligible']:,} | {test['raw_eligible'] / test['rows']:.2%} | {test['min_raw_count']} |
| Ordinary V1–V6 | {test['ordinary_eligible']:,} | {test['ordinary_eligible'] / test['rows']:.2%} | {test['min_ordinary_count']} |

正式 Ordinary 特征适配器从 r1 只解析信号字段和执行日期，连接冻结的普通 Compustat 加 SEC 代理。对当月同时具备 Raw 13、B/M、E/P 的股票重新计算十五项截面输入。后续获授权评分时使用 `attach_ordinary_outcomes` 另行加入 r1 已封存标签，在完全相同的 V 共同池重新计算秩及其成熟日期。该函数在本轮只用于正式截止前的训练数据和合成测试。

## 年度扩展训练的边界检查

2020 路径直接沿用固定拟合，将来仅对 M1、M2、M5 做年度扩展。以下只使用 `label_known_date`、`rank_known_date`、`exit_date` 与资格元数据模拟时间筛选，样本键摘要和数量全部匹配 r1 已有的时间修订核查，未拟合、评分或读取正式期标签收益数值。每年候选可截至上年 12 月，实际当年 1 月收盘时仍未到退出或排名成熟时点的截面整月排除。2019-12 在固定训练明确排除，后续年度方案可在已经成熟后使用该月。

| 后续拟合信息截止 | 候选末月 | 最后成熟信号 | 成熟候选行 | 月数 |
|---|---|---|---:|---:|
{annual_table}

[训练窗口与样本哈希](Leakage_Training_Windows.csv) · [正式期逐月覆盖与执行日期](Leakage_OOS_Coverage.csv) · [来源及校验](Leakage_Evidence.json)

本地复核命令在项目根目录运行。指定独立空输出目录即可保留本次结果。

```powershell
python -m pre_oos_audit.leakage --out results/pre_oos_audit_reproduction
```
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    run_audit(args.project.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()

