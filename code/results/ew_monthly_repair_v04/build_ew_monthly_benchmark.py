"""Build the classroom EW comparison from the sealed core replay and accepted 05 evidence."""

import argparse
import csv
from datetime import date
from hashlib import file_digest, sha256
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
STAGE = Path(__file__).resolve().parent
REPLAY = ROOT / "results/formal_oos_v04/core_03/replay_research_v2_equal"
REPLAY_SEAL = "dab9ed6bcfe2e1d5c2dd2223eb9ad2b861ebed5e1b747814e9e765e6a35fd635"
EVIDENCE = STAGE / "evidence/EW_Five_Month_Constituent_Inputs.csv"
EVIDENCE_SEAL = "df768acbd6bf8b605b25c70f550471a33a74bb557cf2d42e823be793ae7f2911"
MODELS = {"M1": "Ridge", "M2": "LightGBM", "M3": "PCA Ridge", "M4": "PCA LightGBM",
          "M5": "RF", "M6": "PCA RF"}
DATES = ("signal_date", "entry_date", "exit_date")
REPAIRS = {"2020-10-30": (502, "13.2212%"), "2021-04-30": (503, "1.7170%"),
           "2021-06-30": (502, "0.2858%"), "2021-11-30": (504, "7.9898%"),
           "2025-07-31": (503, None)}
LAST_GAP = "2025-07-31"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verified(path, expected, used):
    require(digest(path) == expected, f"Source SHA-256 differs: {path.name}")
    used[path.relative_to(ROOT).as_posix()] = expected
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index_rows(rows, fields):
    fields = (fields,) if isinstance(fields, str) else fields
    get_key = (lambda row: row[fields[0]]) if len(fields) == 1 else (lambda row: tuple(row[f] for f in fields))
    result = {get_key(row): row for row in rows}
    require(len(result) == len(rows) and all(all(row[f] for f in fields) for row in rows), f"Invalid keys: {fields}")
    return result


def interval(row):
    return tuple(row[f] for f in DATES)


def return_value(value):
    parsed = float(value)
    require(math.isfinite(parsed) and parsed >= -1, "Invalid gross return")
    return parsed


def frozen_calendar(deciles):
    keyed = index_rows(deciles, ("model_id", "signal_date"))
    by_signal = {signal: row for (model, signal), row in keyed.items() if model == "M1"}
    ordered = dict(sorted(by_signal.items()))
    months = list(range(2020 * 12, 2025 * 12 + 10))
    observed_months = [int(s[:4]) * 12 + int(s[5:7]) - 1 for s in ordered]
    require(observed_months == months and len(keyed) == len(MODELS) * len(months), "Unexpected sealed date or model coverage")
    fields = (*DATES, "eligible_rows", "same_pool_ew_gross", "same_pool_ew_status")
    for signal, row in ordered.items():
        require(all(tuple(keyed[model, signal][f] for f in fields) == tuple(row[f] for f in fields)
                    for model in MODELS), f"The six model records disagree on EW at {signal}")
        require(row["signal_date"] < row["entry_date"] < row["exit_date"], "Invalid holding interval")
    valid = [row for row in ordered.values() if row["same_pool_ew_gross"]]
    require(len(valid) == 65 and all(row["same_pool_ew_status"] == "ok" for row in valid), "Unexpected 65-month EW archive")
    require({signal for signal, row in ordered.items() if not row["same_pool_ew_gross"]} == set(REPAIRS),
            "The missing sealed months do not match the accepted evidence")
    return ordered


def repaired_month(signal, original, evidence, targets):
    count = int(original["eligible_rows"])
    keys = {(signal, row["permno"]) for row in evidence}
    require(keys == set(targets) and len(keys) == count == REPAIRS[signal][0], f"Evidence pool differs at {signal}")
    require(all(interval(row) == interval(original) for row in evidence), f"Evidence holding interval differs at {signal}")
    weights = [float(row["initial_weight"]) for row in evidence]
    require(math.isclose(math.fsum(weights), 1, abs_tol=1e-12, rel_tol=0), f"Weights do not sum to one at {signal}")
    for row, weight in zip(evidence, weights, strict=True):
        target = float(targets[signal, row["permno"]]["target_weight"])
        require(math.isclose(weight, 1 / count, abs_tol=1e-14, rel_tol=0)
                and math.isclose(weight, target, abs_tol=1e-14, rel_tol=0), f"Nonmatching equal weight at {signal}")
    known = [return_value(row["verified_gross_return"]) for row in evidence if row["verified_gross_return"]]
    unknown = [row for row in evidence if not row["verified_gross_return"]]
    v2 = [return_value(row["classroom_v2_gross_return"]) for row in evidence]
    require(all(return_value(row["verified_gross_return"]) == value for row, value in zip(evidence, v2, strict=True)
                if row["verified_gross_return"]), f"Sensitivity changes a verified return at {signal}")
    available, sensitivity = mean(known), mean(v2)
    if signal == LAST_GAP:
        require(len(known) == 502 and len(unknown) == 1 and unknown[0]["permno"] == "19502"
                and unknown[0]["evidence_basis"] == "research_v2_zero_open_right"
                and "DAP" in unknown[0]["unobserved_right"], "Expected exactly the unvalued Walgreens DAP")
        require(f"{available:.4%}" == "3.2621%" and f"{sensitivity:.4%}" == "3.2524%", "Unexpected July EW reconstruction")
    else:
        require(not unknown and f"{available:.4%}" == REPAIRS[signal][1], f"Unexpected full-pool reconstruction at {signal}")
    return dict(complete_pool_ew_gross=available if not unknown else None, available_constituent_ew_gross=available,
                research_v2_ew_gross=sensitivity, original_pool_count=count, verified_constituent_count=len(known),
                available_constituent_count=len(known), research_v2_constituent_count=len(v2),
                missing_initial_weight=math.fsum(float(row["initial_weight"]) for row in unknown),
                research_v2_missing_initial_weight=0, missing_permno=";".join(row["permno"] for row in unknown),
                missing_reason=unknown[0]["unobserved_right"] if unknown else "",
                complete_pool_source="05_verified_full_pool" if not unknown else "05_unverified_Walgreens_DAP",
                available_source="05_verified_full_pool" if not unknown else "05_equal_weight_502_verified_constituents",
                research_v2_source="05_verified_full_pool" if not unknown else "05_full_pool_Walgreens_cash_DAP_zero_opening")


def monthly_benchmarks(calendar, evidence, target_rows, sp500):
    evidence_index = index_rows(evidence, ("signal_date", "permno"))
    targets = index_rows(target_rows, ("signal_date", "permno"))
    require(len(evidence_index) == 2514 and {s for s, _ in evidence_index} == set(REPAIRS), "Unexpected 05 coverage")
    require(set(calendar) == set(sp500) == {s for s, _ in targets}, "EW/strategy benchmark calendars differ")
    rows = []
    for signal, original in calendar.items():
        selected = {key: target for key, target in targets.items() if key[0] == signal}
        count = int(original["eligible_rows"])
        require(len(selected) == count and interval(sp500[signal]) == interval(original), f"Pool or benchmark interval differs at {signal}")
        if signal in REPAIRS:
            month_evidence = [row for (day, _), row in evidence_index.items() if day == signal]
            values = repaired_month(signal, original, month_evidence, selected)
        else:
            archived = original["same_pool_ew_gross"]
            return_value(archived)
            source = "sealed_settlement_verified_deciles"
            values = dict(complete_pool_ew_gross=archived, available_constituent_ew_gross=archived,
                          research_v2_ew_gross=archived, original_pool_count=count, verified_constituent_count=count,
                          available_constituent_count=count, research_v2_constituent_count=count, missing_initial_weight=0,
                          research_v2_missing_initial_weight=0, missing_permno="", missing_reason="",
                          complete_pool_source=source, available_source=source, research_v2_source=source)
        rows.append(dict(signal_month=signal[:7], **{f: original[f] for f in DATES}, **values,
                         archived_ew_status=original["same_pool_ew_status"], sp500_tr_return=sp500[signal]["sp500_return"]))
    require(sum(row["complete_pool_ew_gross"] is not None for row in rows) == 69, "Expected 69 full-pool months")
    return rows


def performance(values, periods):
    require(len(values) == len(periods) and len(periods) > 0, "Returns and intervals must align")
    require(all(left["exit_date"] == right["entry_date"] for left, right in zip(periods, periods[1:])),
            "Compounding requires continuous holding intervals")
    days = (date.fromisoformat(periods[-1]["exit_date"]) - date.fromisoformat(periods[0]["entry_date"])).days
    terminal = math.prod(1 + value for value in values)
    return terminal - 1, terminal ** (365.25 / days) - 1


def comparison(monthly, strategies):
    table = []
    for name, field in (("EW 可得成分", "available_constituent_ew_gross"), ("S&P 500 TR", "sp500_tr_return"),
                        ("EW research_v2 敏感性", "research_v2_ew_gross")):
        values = [return_value(row[field]) for row in monthly]
        table.append(comparison_row("70月基准", name, "", monthly, values))
    supplemental = []
    for model, ledger in strategies.items():
        ledger = index_rows(ledger, "signal_date")
        require(len(ledger) == 70 and set(ledger) == {row["signal_date"] for row in monthly}, f"Ledger dates differ: {model}")
        expected = 66 if model == "M6" else 70
        included = monthly[:expected]
        use = [ledger[row["signal_date"]] for row in monthly]
        for number, (row, strategy) in enumerate(zip(monthly, use, strict=True)):
            valid = number < expected
            require(interval(strategy) == interval(row) and float(strategy["cost"]) == 0
                    and (strategy["nav_valid"] == "True") == valid and bool(strategy["net_return"]) == valid,
                    f"Incorrect matching interval, fee or certified prefix: {model} {row['signal_date']}")
            require(math.isclose(return_value(strategy["sp500_return"]), return_value(row["sp500_tr_return"]),
                                 rel_tol=0, abs_tol=1e-15), "S&P 500 holding-window returns differ")
        values = [return_value(row["net_return"]) for row in use[:expected]]
        ew = [return_value(row["available_constituent_ew_gross"]) for row in included]
        name = f"{model} {MODELS[model]}"
        table.append(comparison_row("0 bps Top 50 对可得成分", name, "EW 可得成分", included, values, ew))
        matched = [(row, value) for row, value in zip(included, values, strict=True) if row["complete_pool_ew_gross"] is not None]
        periods, known_values = map(list, zip(*matched, strict=True))
        known = [return_value(row["complete_pool_ew_gross"]) for row in periods]
        supplemental.append(comparison_row("0 bps Top 50 对完整同池", name, "EW 完整同池", periods,
                                           known_values, known, compound=len(periods) == expected,
                                           missing=";".join(row["signal_month"] for row in included if row["complete_pool_ew_gross"] is None)))
    return table + supplemental


def comparison_row(section, series, benchmark, periods, values, ew=None, compound=True, missing=""):
    total, cagr = performance(values, periods) if compound else (None, None)
    ew_total, ew_cagr = performance(ew, periods) if ew is not None and compound else (None, None)
    gap = mean(a - b for a, b in zip(values, ew, strict=True)) * 1e4 if ew is not None else None
    return dict(section=section, series=series, benchmark=benchmark, common_months=len(periods),
                first_signal_month=periods[0]["signal_month"], last_signal_month=periods[-1]["signal_month"],
                entry_date=periods[0]["entry_date"], exit_date=periods[-1]["exit_date"], excluded_ew_months=missing,
                cumulative_gross_return=total, benchmark_cumulative_gross_return=ew_total, gross_cagr=cagr,
                benchmark_gross_cagr=ew_cagr, gross_cagr_diff_pp=(cagr - ew_cagr) * 100 if ew_cagr is not None else None,
                mean_monthly_gross_diff_bps=gap)


def csv_text(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def report_text(table, july, sensitivity_cagr_bps):
    benchmark = "\n".join(f"| {r['series']} | {r['common_months']} | {r['cumulative_gross_return']:.4%} | {r['gross_cagr']:.4%} |"
                          for r in table[:3])
    strategy = "\n".join(f"| {r['series']} | {r['common_months']} | {r['cumulative_gross_return']:.4%} | "
                         f"{r['benchmark_cumulative_gross_return']:.4%} | {r['gross_cagr']:.4%} | {r['benchmark_gross_cagr']:.4%} | "
                         f"{r['gross_cagr_diff_pp']:+.4f} | {r['mean_monthly_gross_diff_bps']:+.2f} |" for r in table[3:9])
    complete = "\n".join(f"| {r['series']} | {r['common_months']} | {r['mean_monthly_gross_diff_bps']:+.2f} | "
                         f"{r['excluded_ew_months'] or '无'} |" for r in table[9:])
    return f"""# 样本外月度 EW 毛收益与同窗策略比较

## 70 月描述性基准

执行区间为 2020-02-03 收盘至 2025-12-01 收盘。所有收益均为毛收益，按对应持有区间复合。CAGR 沿用项目公式，按首入至末退之间的实际日数和每年 365.25 天计算。

| 基准 | 月数 | 累计收益 | CAGR |
| --- | ---: | ---: | ---: |
{benchmark}

## 0 bps Top 50 与同窗可得成分 EW

| 策略 | 共同月数 | 策略累计 | EW 累计 | 策略 CAGR | EW CAGR | CAGR 差（百分点） | 月均收益差（bp） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{strategy}

差值均为策略减 EW。M1 至 M5 使用 70 个月。M6 使用前 66 个连续可核实月，末次退出为 2025-08-01 收盘。六个策略在各自窗口的毛收益年化均低于对应 EW。

## 完整同池的共同有效月

| 策略 | 共同有效月 | 月均收益差（bp） | 窗内 EW 缺失信号月 |
| --- | ---: | ---: | --- |
{complete}

完整同池 EW 有 69/70 月。M1 至 M5 的 69 月比较保留 2025-07 缺口，只比较共同有效月的月均收益差。M6 的前 66 月连续且该缺口位于窗外，其 CAGR 见上一表。

六模型归档中的 EW 及执行区间逐月相同。65 个原有效月原值沿用，四个新增月全池恢复。2025-07 的 503 家中，Walgreens（19502）是唯一缺项，原始期初权重 {july['missing_initial_weight']:.6%}，缺不可转让 DAP 的退出价值。502 家重新等权后毛收益 {july['available_constituent_ew_gross']:+.4%}。research_v2 敏感性保留 Walgreens 已核现金，仅将 DAP 按零开账，503 家等权为 {july['research_v2_ew_gross']:+.4%}，70 月 CAGR 相对可得成分口径改变 {sensitivity_cagr_bps:+.4f} bp。

可得成分是事后可核实样本的描述性基准。已封存的 9 个月日频连续 EW 和 5 bps 预注册主表继续单列。

[70 个月 EW 月表](EW_Monthly_Benchmarks.csv) · [同窗比较数据](EW_Report_Comparison.csv) · [来源及复算摘要](EW_Reconciliation_Manifest.json)

从项目根目录复算时运行 `python -B results/ew_monthly_repair_v04/build_ew_monthly_benchmark.py`。如需复算到另一目录，可加 `--out`。
"""


def build(out):
    used = {}
    completion = read_json(verified(REPLAY / "complete/manifest.json", REPLAY_SEAL, used))
    archived = completion["artifact_sha256"]

    def sealed_csv(relative):
        return read_csv(verified(REPLAY / relative, archived[relative], used))

    calendar = frozen_calendar(sealed_csv("summary/settlement_verified_deciles.csv"))
    sp500 = index_rows(sealed_csv("summary/SP500_TR_RF_monthly.csv"), "signal_date")
    evidence = read_csv(verified(EVIDENCE, EVIDENCE_SEAL, used))
    monthly = monthly_benchmarks(calendar, evidence, sealed_csv("runs/EW/0bps/base/targets.csv"), sp500)
    strategy = {}
    for model in MODELS:
        path = f"runs/{model}/0bps/base"
        manifest = read_json(verified(REPLAY / path / "manifest.json", completion["path_manifest_sha256"][path], used))
        binding = manifest["binding"]
        require((binding["model_id"], binding["training_scheme"], binding["weighting_scheme"], binding["pool"],
                 binding["fee_bps"], binding["scenario"]) == (model, "fixed", "equal", "full", 0, "base"),
                "Unexpected strategy replay binding")
        strategy[model] = sealed_csv(f"{path}/monthly.csv")
    table = comparison(monthly, strategy)
    july = next(row for row in monthly if row["signal_date"] == LAST_GAP)
    sensitivity_cagr_bps = (table[2]["gross_cagr"] - table[0]["gross_cagr"]) * 1e4
    outputs = {"EW_Monthly_Benchmarks.csv": csv_text(monthly), "EW_Report_Comparison.csv": csv_text(table),
               "EW_Monthly_Benchmark_Report.md": report_text(table, july, sensitivity_cagr_bps)}
    used[Path(__file__).resolve().relative_to(ROOT).as_posix()] = digest(Path(__file__))
    manifest = {
        "analysis": "classroom_post_hoc_monthly_gross_ew_comparison",
        "source_sha256": used, "artifact_sha256": {name: sha256(body.encode("utf-8")).hexdigest() for name, body in outputs.items()},
        "coverage": {"scheduled_months": 70, "six_model_ew_records_checked": 420, "archived_months_preserved": 65,
                     "restored_full_pool_months": 4, "complete_pool_months": 69, "available_constituent_months": 70,
                     "research_v2_months": 70, "accepted_constituent_rows": len(evidence)},
        "remaining_gap": july,
        "sensitivity_minus_available_cagr_bps": sensitivity_cagr_bps,
        "sensitivity_minus_available_july_return_bps": (july["research_v2_ew_gross"] - july["available_constituent_ew_gross"]) * 1e4,
        "annualization": "((product(1 + monthly_return)) ** (365.25 / actual entry-to-exit days)) - 1",
        "new_replay_runs": 0,
    }
    outputs["EW_Reconciliation_Manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    for name, body in outputs.items():
        path = out / name
        require(not path.exists() or path.read_bytes() == body.encode("utf-8"), f"Existing output differs: {path}; use --out")
    for name, body in outputs.items():
        path = out / name
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(body.encode("utf-8"))
    print(json.dumps({"rows": len(monthly), "comparison_rows": len(table), "cagr_sensitivity_bps": sensitivity_cagr_bps}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STAGE)
    build(parser.parse_args().out)
