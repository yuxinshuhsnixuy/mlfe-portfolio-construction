"""Rebuild classroom EW, S&P TR, and their windows from sealed intermediate inputs."""

import csv
from datetime import date
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ARCHIVE = ROOT / "results/formal_oos_v04/core_03/replay_research_v2_equal"
EW = ROOT / "results/ew_monthly_repair_v04"
MODELS = tuple(f"M{number}" for number in range(1, 7))
FIELDS = ("complete_pool_ew_gross", "available_constituent_ew_gross", "research_v2_ew_gross")
SCHEDULE = ("signal_date", "entry_date", "exit_date")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(name, records):
    rows = list(records)
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def by_key(records, fields):
    keyed = {}
    for row in records:
        key = tuple(row[field] for field in fields)
        require(key not in keyed, f"Duplicate {fields} key {key}")
        keyed[key] = row
    return keyed


def check_number(actual, expected, label):
    if actual is None or expected in (None, ""):
        require(actual is None and expected in (None, ""), f"Missing value mismatch in {label}")
        return
    require(math.isfinite(actual) and math.isclose(actual, float(expected), rel_tol=2e-10, abs_tol=1e-11),
            f"{label}: {actual} != {expected}")


def growth(values, first, last):
    level = math.prod(1 + value for value in values)
    years = (date.fromisoformat(last) - date.fromisoformat(first)).days / 365.25
    return level - 1, level ** (1 / years) - 1


def compound(values):
    return math.prod(1 + value for value in values) - 1


def archive(path, manifest):
    result = ARCHIVE / path
    require(sha(result) == manifest["artifact_sha256"][path], f"Core archive hash mismatch: {path}")
    return read_csv(result)


def load_months(manifest, source_hashes):
    benchmark = ROOT / "handoff_xinshu/data/benchmark_daily.csv.gz"
    require(sha(benchmark) == manifest["request"]["market_sha256"]["benchmark_daily"],
            "Bound benchmark input changed")
    source_hashes[benchmark.relative_to(ROOT).as_posix()] = sha(benchmark)
    daily = by_key(read_csv(benchmark), ("date",))
    sealed_daily = archive("summary/SP500_TR_RF_daily.csv", manifest)
    start, end = sealed_daily[0]["date"], sealed_daily[-1]["date"]
    observed_days = sorted(day for day, in daily if start <= day <= end)
    require(observed_days == [row["date"] for row in sealed_daily] and len(observed_days) == 1466,
            "Benchmark covered trading dates mismatch")
    for index, sealed in enumerate(sealed_daily):
        for field in ("rf_ret", "sp500_total_ret"):
            original = float(daily[(sealed["date"],)][field]) if index else 0.0
            check_number(original, sealed[field], (sealed["date"], field))
    calendar = archive("summary/SP500_TR_RF_monthly.csv", manifest)
    require(len(calendar) == 70 and calendar[0]["entry_date"] == start and calendar[-1]["exit_date"] == end,
            "Unexpected execution window")
    for index, row in enumerate(calendar):
        entry, exit_ = row["entry_date"], row["exit_date"]
        require(index == 0 or calendar[index - 1]["exit_date"] == entry, "Execution windows do not abut")
        for field, monthly in (("rf_ret", "rf_return"), ("sp500_total_ret", "sp500_return")):
            result = compound(float(daily[(day,)][field]) for day in observed_days if entry < day <= exit_)
            check_number(result, row[monthly], (row["signal_date"], monthly))
            row[monthly] = result
    return calendar, sealed_daily


def ew_months(manifest, calendar):
    deciles = by_key(archive("summary/settlement_verified_deciles.csv", manifest), ("model_id", "signal_date"))
    targets = by_key(archive("runs/EW/0bps/base/targets.csv", manifest), ("signal_date", "permno"))
    evidence = by_key(read_csv(EW / "evidence/EW_Five_Month_Constituent_Inputs.csv"), ("signal_date", "permno"))
    repair_signals = {signal for signal, _ in evidence}
    require(len(deciles) == 420 and len(targets) == 35082 and len(evidence) == 2514 and len(repair_signals) == 5,
            "Unexpected sealed row counts")
    rows, preserved = [], 0
    for period in calendar:
        signal = period["signal_date"]
        slices = [deciles[(model, signal)] for model in MODELS]
        fields = (*SCHEDULE, "eligible_rows", "same_pool_ew_gross", "same_pool_ew_status")
        require(len({tuple(item[field] for field in fields) for item in slices}) == 1,
                f"Sealed EW duplicates disagree at {signal}")
        first = slices[0]
        dates = {field: period[field] for field in SCHEDULE}
        require(all(first[field] == expected for field, expected in dates.items()), f"Calendar mismatch at {signal}")
        weights = {permno: float(row["target_weight"]) for (day, permno), row in targets.items() if day == signal}
        n = len(weights)
        original = first["same_pool_ew_gross"]
        require(int(first["eligible_rows"]) == n, f"Pool count mismatch at {signal}")
        require(all(math.isclose(weight, 1 / n, abs_tol=1e-13) for weight in weights.values()),
                f"Non-EW target at {signal}")
        missing_ids = []
        if original:
            require(signal not in repair_signals and first["same_pool_ew_status"] == "ok", "Unexpected restoration")
            full = available = research = float(original)
            method = "sealed_decile_same_pool_ew"
            preserved += 1
        else:
            constituent = {permno: row for (day, permno), row in evidence.items() if day == signal}
            require(set(constituent) == set(weights) and first["same_pool_ew_status"] != "ok",
                    f"Repair key mismatch at {signal}")
            for permno, item in constituent.items():
                require(all(item[field] == expected for field, expected in dates.items()),
                        f"Constituent interval mismatch at {signal}, {permno}")
                check_number(weights[permno], item["initial_weight"], f"{signal}, {permno} weight")
            available_rows = [item for item in constituent.values() if item["verified_gross_return"]]
            missing_ids = sorted(set(weights) - {item["permno"] for item in available_rows})
            available = mean(float(item["verified_gross_return"]) for item in available_rows)
            full = None if missing_ids else available
            research = mean(float(item["classroom_v2_gross_return"]) for item in constituent.values())
            method = "05_verified_constituent_returns" if full is not None else "05_available_and_DAP_zero_sensitivity"
        rows.append(dict(signal_month=signal[:7], **dates, complete_pool_ew_gross=full,
                         available_constituent_ew_gross=available, research_v2_ew_gross=research,
                         original_pool_count=n, verified_constituent_count=n-len(missing_ids),
                         missing_initial_weight=math.fsum(weights[permno] for permno in missing_ids),
                         missing_permno=";".join(missing_ids), archived_ew_status=first["same_pool_ew_status"],
                         sp500_tr_return=period["sp500_return"], rf_return=period["rf_return"], method=method))
    require(preserved == 65 and sum(row[FIELDS[0]] is not None for row in rows) == 69, "EW month coverage mismatch")
    return rows


def ledger_prefix(records, calendar):
    for row, period in zip(records, calendar, strict=True):
        require(all(row[field] == period[field] for field in SCHEDULE), "Ledger/calendar key mismatch")
    flags = [row["nav_valid"] == "True" and bool(row["net_return"]) for row in records]
    length = flags.index(False) if False in flags else len(flags)
    require(not any(flags[length:]), "A valid ledger month reappeared after the first gap")
    return records[:length]


def classroom_pairs(manifest, calendar, rebuilt):
    rows = []
    for model in MODELS:
        ledger = archive(f"runs/{model}/0bps/base/monthly.csv", manifest)
        prefix = ledger_prefix(ledger, calendar)
        require(all(float(item["cost"]) == 0 for item in prefix), f"Nonzero 0bps ledger fees for {model}")
        for mode, field in (("available_constituents", FIELDS[1]), ("complete_pool", FIELDS[0])):
            matched = [(item, ew) for item, ew in zip(prefix, rebuilt) if ew[field] is not None]
            excluded = ";".join(row["signal_month"] for row in rebuilt[:len(prefix)] if row[field] is None)
            values = [float(p["net_return"]) for p, _ in matched]
            controls = [e[field] for _, e in matched]
            entry, exit_ = matched[0][0]["entry_date"], matched[-1][0]["exit_date"]
            total, cagr = (None, None) if excluded else growth(values, entry, exit_)
            ew_total, ew_cagr = (None, None) if excluded else growth(controls, entry, exit_)
            rows.append(dict(model=model, ew_basis=mode, common_months=len(matched),
                             first_signal_month=matched[0][0]["signal_date"][:7],
                             last_signal_month=matched[-1][0]["signal_date"][:7], entry_date=entry, exit_date=exit_,
                             excluded_ew_months=excluded, cumulative_gross_return=total,
                             benchmark_cumulative_gross_return=ew_total, gross_cagr=cagr, benchmark_gross_cagr=ew_cagr,
                             gross_cagr_diff_pp=(cagr-ew_cagr)*100 if cagr is not None else None,
                             mean_monthly_gross_diff_bps=mean(a-b for a,b in zip(values, controls, strict=True))*10000))
    return rows


def daily_statistics(returns, rf, sp500, first, last):
    held = [(1 + returns[0]) * (1 + returns[1]) - 1, *returns[2:]]
    excess = [a-b for a,b in zip(held, rf[1:], strict=True)]
    market = [a-b for a,b in zip(held, sp500[1:], strict=True)]
    level = peak = 1.0
    max_dd = 0.0
    for result in returns:
        level *= 1 + result
        peak = max(peak, level)
        max_dd = min(max_dd, level / peak - 1)
    total, cagr = growth(returns, first, last)
    return dict(net_cumulative_return=total, net_cagr=cagr, annualized_volatility=stdev(held)*math.sqrt(252),
                sharpe=mean(excess)/stdev(excess)*math.sqrt(252) if stdev(excess) > 1e-14 else None,
                max_drawdown=max_dd, ir_sp500=mean(market)/stdev(market)*math.sqrt(252) if stdev(market) > 1e-14 else None)


def continuous_ew(manifest, calendar, passive):
    summary = by_key(archive("summary/verified_prefix_performance.csv", manifest), ("model_id", "cost_bps"))
    rows, paths = [], {}
    for bps in (0, 5, 10, 25):
        path = f"runs/EW/{bps}bps/base"
        months = ledger_prefix(archive(f"{path}/monthly.csv", manifest), calendar)
        daily = archive(f"{path}/daily.csv", manifest)
        entry, exit_ = months[0]["entry_date"], months[-1]["exit_date"]
        ledger = [item for item in daily if entry <= item["date"] <= exit_]
        benchmark = [item for item in passive if entry <= item["date"] <= exit_]
        require(all(item["nav_valid"] == "True" for item in ledger) and
                [item["date"] for item in ledger] == [item["date"] for item in benchmark],
                "EW first prefix daily grid mismatch")
        first_bad = next(item["date"] for item in daily if item["nav_valid"] == "False")
        failure = [item for item in archive(f"{path}/trades_and_events.csv", manifest)
                   if item["date"] == first_bad and item["kind"].startswith("unresolved")]
        require(len(failure) == 1 and failure[0]["permno"] == "76841" and failure[0]["reason"] == "missing_daily_return",
                "EW first-day break differs from the direct event ledger")
        values = [float(item["net_return"]) for item in ledger]
        values[0] = float(ledger[0]["nav"])/float(ledger[0]["pre_trade_nav"]) - 1
        values[-1] = float(ledger[-1]["pre_trade_nav"])/float(ledger[-2]["nav"]) - 1
        for item in months:
            check_number(float(item["exit_nav"])/float(item["entry_nav"])-1, item["net_return"], "EW monthly NAV identity")
            check_number(float(item["traded_notional"])*bps/10000, item["cost"], "EW fees")
            check_number(float(item["turnover_two_sided"])/2, item["turnover_half"], "EW half-turnover")
        stats = daily_statistics(values, [float(item["rf_ret"]) for item in benchmark],
                                 [float(item["sp500_total_ret"]) for item in benchmark], entry, exit_)
        check_number(compound(float(item["net_return"]) for item in months), stats["net_cumulative_return"], "EW daily/monthly total")
        extra = dict(mean_monthly_turnover_half=mean(float(item["turnover_half"]) for item in months),
                     transaction_cost=math.fsum(float(item["cost"]) for item in months))
        expected = summary[("EW", str(bps))]
        for field, number in {**stats, **extra, "verified_months": len(months)}.items():
            check_number(number, expected[field], (bps, field))
        require(first_bad == expected["first_unverified_date"], "First daily gap differs from archive")
        rows.append(dict(series="EW_continuous", cost_bps=bps, verified_months=len(months), entry_date=entry,
                         exit_date=exit_, first_unverified_date=first_bad, first_break_permno=failure[0]["permno"],
                         first_break_reason=failure[0]["reason"], **stats, **extra))
        if bps == 5:
            level = 1.0
            for value, item in zip(values, ledger, strict=True):
                level *= 1 + value
                paths[item["date"]] = level
    sp500 = [float(item["sp500_total_ret"]) for item in passive]
    rf = [float(item["rf_ret"]) for item in passive]
    for label, values in (("SP500_TR", sp500), ("RF", rf)):
        entry, exit_ = passive[0]["date"], passive[-1]["date"]
        stats = daily_statistics(values, rf, sp500, entry, exit_)
        expected = summary[(label, "0")]
        for field, number in stats.items():
            if number is not None:
                check_number(number, expected[field], (label, field))
        rows.append(dict(series=label, cost_bps=None, verified_months=len(calendar), entry_date=entry,
                         exit_date=exit_, first_unverified_date=None, first_break_permno=None, first_break_reason=None, **stats,
                         mean_monthly_turnover_half=None, transaction_cost=None))
    daily_points, level = [], 1.0
    for item in passive:
        level *= 1 + float(item["sp500_total_ret"])
        daily_points.append(dict(date=item["date"], ew_continuous_5bps_nav=paths.get(item["date"]), sp500_tr_nav=level))
    return rows, daily_points


def compare_and_summarize(rebuilt, pairs):
    sealed = by_key(read_csv(EW / "EW_Monthly_Benchmarks.csv"), ("signal_date",))
    require(len(sealed) == len(rebuilt), "Classroom EW row count mismatch")
    for row in rebuilt:
        old = sealed[(row["signal_date"],)]
        for field in (*FIELDS, "original_pool_count", "verified_constituent_count", "missing_initial_weight", "sp500_tr_return"):
            check_number(row[field], old[field], (row["signal_date"], field))
        require(all(row[field] == old[field] for field in (*SCHEDULE, "missing_permno", "archived_ew_status")),
                f"Published EW calendar/status mismatch at {row['signal_date']}")
    benchmarks = []
    letters = (("available_constituents", FIELDS[1], "EW 可得成分"),
               ("sp500_total_return", "sp500_tr_return", "S&P 500 TR"),
               ("research_v2_dap_zero", FIELDS[2], "EW research_v2 敏感性"))
    archived = read_csv(EW / "EW_Report_Comparison.csv")
    archived_stats = {row["series"]: row for row in archived if not row["benchmark"]}
    first, last = rebuilt[0]["entry_date"], rebuilt[-1]["exit_date"]
    for key, field, name in letters:
        total, cagr = growth([row[field] for row in rebuilt], first, last)
        expected = archived_stats[name]
        check_number(total, expected["cumulative_gross_return"], name)
        check_number(cagr, expected["gross_cagr"], name)
        benchmarks.append(dict(series=key, months=len(rebuilt), entry_date=first, exit_date=last,
                               cumulative_gross_return=total, gross_cagr=cagr))
    archived_pairs = {(row["series"].split()[0], row["benchmark"]): row for row in archived if row["benchmark"]}
    for row in pairs:
        label = "EW 可得成分" if row["ew_basis"] == "available_constituents" else "EW 完整同池"
        old = archived_pairs[(row["model"], label)]
        for field, value in row.items():
            if field in ("model", "ew_basis"):
                continue
            if isinstance(value, str):
                require(old[field] == value, (row["model"], label, field))
            else:
                check_number(value, old[field], (row["model"], label, field))
    return benchmarks


def plot(rebuilt, daily, benchmarks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 6.8), layout="constrained")
    sp = "#126783"
    ew = "#9b4f35"
    dates = [date.fromisoformat(row["date"]) for row in daily]
    top.plot(dates, [row["sp500_tr_nav"]-1 for row in daily], color=sp, label="S&P 500 Total Return", linewidth=1.7)
    top.plot(dates, [row["ew_continuous_5bps_nav"]-1 if row["ew_continuous_5bps_nav"] is not None else math.nan
                     for row in daily], color=ew, label="Continuous same-universe EW, 5 bps", linewidth=1.7)
    top.axvline(date(2020, 11, 2), color=ew, alpha=0.35, linestyle=":")
    top.set_title("Continuous execution ledger · EW ends after 9 verified months", loc="left")
    x = [date.fromisoformat(rebuilt[0]["entry_date"]), *(date.fromisoformat(row["exit_date"]) for row in rebuilt)]
    for meta, field, color, style, label in (
        (benchmarks[0], FIELDS[1], ew, "-", "EW, available constituents"),
        (benchmarks[2], FIELDS[2], "#82358b", "--", "EW, Walgreens DAP zero sensitivity"),
        (benchmarks[1], "sp500_tr_return", sp, "-", "S&P 500 Total Return"),
    ):
        level, y = 1.0, [0.0]
        for row in rebuilt:
            level *= 1 + row[field]
            y.append(level-1)
        bottom.plot(x, y, color=color, linestyle=style, label=f"{label} ({meta['gross_cagr']:.4%} CAGR)", linewidth=1.5)
    bottom.axvline(date(2025, 9, 2), color=ew, alpha=0.45, linestyle=":")
    bottom.set_title("Monthly gross classroom comparison · full-pool EW missing August 2025 holding window", loc="left")
    for ax in (top, bottom):
        ax.axhline(0, color="0.65", linewidth=0.7)
        ax.grid(axis="y", alpha=0.22)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Cumulative return")
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(OUT / "EW_Benchmark_Comparison_06.png", dpi=180)
    plt.close(fig)


def main():
    core_path = ARCHIVE / "complete/manifest.json"
    manifest = read_json(core_path)
    ew_manifest = read_json(EW / "EW_Reconciliation_Manifest.json")
    sources = dict(ew_manifest["source_sha256"])
    for name, expected in ew_manifest["artifact_sha256"].items():
        path = EW / name
        sources[path.relative_to(ROOT).as_posix()] = expected
    require(sources[core_path.relative_to(ROOT).as_posix()] ==
            "dab9ed6bcfe2e1d5c2dd2223eb9ad2b861ebed5e1b747814e9e765e6a35fd635", "Unexpected core anchor")
    for name, expected in sources.items():
        require(sha(ROOT / name) == expected, f"EW lineage hash mismatch: {name}")
    calendar, daily = load_months(manifest, sources)
    rebuilt = ew_months(manifest, calendar)
    pairs = classroom_pairs(manifest, calendar, rebuilt)
    benchmarks = compare_and_summarize(rebuilt, pairs)
    continuous, daily_points = continuous_ew(manifest, calendar, daily)
    write_csv("EW_Monthly_Recomputed_06.csv", rebuilt)
    write_csv("EW_Classroom_Pairs_Recomputed_06.csv", pairs)
    write_csv("EW_Classroom_Benchmarks_Recomputed_06.csv", benchmarks)
    write_csv("EW_Continuous_Performance_Recomputed_06.csv", continuous)
    write_csv("EW_Continuous_Figure_Data_06.csv", daily_points)
    plot(rebuilt, daily_points, benchmarks)
    result = dict(source_hashes_checked=sources, core_manifest_artifact_hashes_checked={
        name: value for name, value in manifest["artifact_sha256"].items()
        if name.startswith("summary/SP500_TR_RF_") or name in ("summary/settlement_verified_deciles.csv",
                                                                "summary/verified_prefix_performance.csv")
        or any(name == f"runs/{model}/0bps/base/monthly.csv" for model in MODELS)
        or name == "runs/EW/0bps/base/targets.csv"
        or any(name == f"runs/EW/{fee}bps/base/{file}.csv" for fee in (0, 5, 10, 25) for file in ("daily", "monthly", "trades_and_events"))
    }, benchmark_daily_close_marks=len(daily), independently_compounded_months=len(rebuilt),
                  sealed_decile_ew_records_checked=420, five_month_evidence_records_matched=2514,
                  sealed_months_carried=65, complete_pool_months=sum(row[FIELDS[0]] is not None for row in rebuilt),
                  missing_months=[row["signal_month"] for row in rebuilt if row[FIELDS[0]] is None],
                  confirmed_passive_self_ratio_roundoff={"SP500_TR_self_information_ratio": None, "RF_self_sharpe": None},
                  recompilation_scope="sealed intermediate prediction/replay benchmarks plus normalized daily passive inputs")
    (OUT / "EW_Rebuild_Checks_06.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("benchmark_daily_close_marks", "independently_compounded_months",
                                                   "sealed_decile_ew_records_checked", "five_month_evidence_records_matched",
                                                   "sealed_months_carried", "complete_pool_months", "missing_months")}, indent=2))


if __name__ == "__main__":
    main()
