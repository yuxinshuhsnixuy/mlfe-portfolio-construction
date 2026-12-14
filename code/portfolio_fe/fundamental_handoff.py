"""Check the Team 2-T1 valuation interface and prepare matched development pools."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import _load_table, file_sha256, identify_tables
from .factor_engineering_study import load_r1_window
from .features import FEATURES, standardize_cross_section
from .fundamental_factors import Settings, next_session
from .models import _sample_fingerprint, _validate_ranked
from .pipeline import _valuation_panel, read_frame, read_json, verify_artifacts, write_json
from .returns import rank_labels


KEY = ["signal_date", "permno"]
FUNDAMENTALS = ("bm", "ep", "roe", "gross_profitability", "revenue_growth")
VALUATION = FUNDAMENTALS[:2]
PANEL_ROWS = 132_557
COMPONENT_COUNTS = {"bm": 1, "ep": 4, "roe": 5, "gross_profitability": 4, "revenue_growth": 5}
TRACE_DATES = ["signal_date", "datadate", "sec_period_end", "filing_date", "acceptance_date", "public_date",
               "available_date", "pointdate", "snapshot_available_date", "version_evidence_date",
               "fdateq", "pdateq", "rdq"]


def _keys_in_file_order(path):
    result = pd.read_csv(path, usecols=KEY)[KEY]
    if result.isna().any().any() or result.duplicated().any():
        raise ValueError(f"Missing or duplicate stock-month key in {path}.")
    return result


def validate_valuation(path, universe_keys, calendar, config):
    """Apply the established schema and verify public timing for each populated value."""
    if not _keys_in_file_order(path).equals(universe_keys):
        raise ValueError(f"Physical key order or coverage differs from the universe in {path}.")
    table = _load_table("valuation_monthly", path)
    has_value = table[list(VALUATION)].notna().any(axis=1)
    active = table.loc[has_value]
    next_index = calendar.searchsorted(active.public_date, side="right")
    if (next_index >= len(calendar)).any():
        raise ValueError(f"A nonblank valuation has no subsequent calendar session in {path}.")
    valid = (
        active.gvkey.str.fullmatch(r"[0-9]{6}", na=False)
        & active.public_date.ge(active.fiscal_period_end)
        & active.available_date.eq(calendar.take(next_index))
        & active.available_date.le(active.signal_date)
        & (active.signal_date - active.fiscal_period_end).dt.days.between(0, config.valuation_max_age)
    )
    if not valid.all() or table.valuation_status.isna().any():
        raise ValueError(f"Invalid or missing identifier, date, age or status in {path}.")
    return table


def exploratory_pair(panel, fundamental, config, *, engineered=None, engineered_columns=()):
    """Return one matched panel and two whitelists for controlled comparisons."""
    if not panel.split.isin(("train", "validation")).all():
        raise ValueError("Exploratory model interfaces accept only train and validation rows.")
    raw_columns = [f"raw_{feature}" for feature in FEATURES]
    model_base = tuple(FEATURES)
    shared = panel.merge(fundamental[[*KEY, *FUNDAMENTALS]], on=KEY, how="left",
                         validate="one_to_one", indicator=True)
    if not shared.pop("_merge").eq("both").all():
        raise ValueError("The fundamental table is missing development stock-month keys.")
    if engineered is not None:
        model_base = tuple(engineered_columns)
        raw_columns = [name.replace("eng_", "eng_raw_", 1) for name in model_base]
        shared = shared.merge(engineered[[*KEY, "engineered_eligible", *raw_columns]],
                              on=KEY, how="left", validate="one_to_one", indicator=True)
        if not shared.pop("_merge").eq("both").all():
            raise ValueError("The engineered table is missing development stock-month keys.")
        shared["eligible"] &= shared.engineered_eligible
    input_columns = [*raw_columns, *FUNDAMENTALS]
    eligible = shared.eligible & np.isfinite(shared[input_columns]).all(axis=1)
    augmented = (*model_base, *(f"{factor}_z" for factor in FUNDAMENTALS))
    inputs = shared.loc[eligible, input_columns].set_axis(augmented, axis=1)
    standardized, _ = standardize_cross_section(inputs, shared.signal_date, config.winsor_limits)
    shared[list(augmented)] = standardized.reindex(shared.index)
    shared["eligible"] = eligible
    return rank_labels(shared), model_base, augmented


def _check_component_amount(name, components, n):
    ordered = components.set_index(KEY + ["quarter_offset"]).sort_index()
    anchor = ordered.xs(0, level="quarter_offset")
    fiscal = (ordered.fyearq * 4 + ordered.fqtr).unstack()
    if n > 1 and not fiscal.diff(axis=1).iloc[:, 1:].eq(-1).all().all():
        raise ValueError(f"{name} has a discontinuous fiscal sequence.")
    if name == "bm":
        return anchor.ceqq / anchor.market_equity_usd_m
    if name == "ep":
        return ordered.niq.groupby(level=KEY).sum(min_count=4) / anchor.market_equity_usd_m
    if name == "roe":
        last = ordered.xs(4, level="quarter_offset")
        return ordered.loc[ordered.index.get_level_values("quarter_offset") < 4].niq.groupby(
            level=KEY).sum(min_count=4) / ((anchor.ceqq + last.ceqq) / 2)
    if name == "gross_profitability":
        return (ordered.saleq - ordered.cogsq).groupby(level=KEY).sum(min_count=4) / anchor.atq
    last = ordered.xs(4, level="quarter_offset")
    revenue = anchor.saleq.where(anchor.revenue_field.eq("saleq"), anchor.revtq)
    prior = last.saleq.where(anchor.revenue_field.eq("saleq"), last.revtq)
    return (revenue - prior) / prior


def check_lineage(path, exposure, calendar, settings, *, snapshot):
    """Recompute release ratios and independently check the public and vendor dates."""
    trace = pd.read_csv(path, parse_dates=TRACE_DATES, dtype={"gvkey": "string", "cik": "string"})
    if trace.duplicated(KEY + ["quarter_offset"]).any():
        raise ValueError(f"Duplicate stock-month-fiscal-quarter provenance in {path}.")
    expected_source = "snapshot_exploratory" if snapshot else "compustat_sec_proxy_ex_post_amounts"
    public = trace[["filing_date", "acceptance_date"]].max(axis=1)
    sec_period_gap = (trace.sec_period_end - trace.datadate).abs().dt.days
    dated = (
        trace[["filing_date", "acceptance_date", "sec_period_end"]].notna().all(axis=1)
        & trace.source_version.eq(expected_source) & trace.curcdq.eq(settings.currency)
        & trace.gvkey.str.fullmatch(r"[0-9]{6}", na=False) & trace.accession.notna()
        & trace.public_date.eq(public) & trace.available_date.eq(next_session(public, calendar))
        & trace.public_date.ge(trace.datadate) & trace.public_date.ge(trace.sec_period_end)
        & sec_period_gap.le(settings.sec_tolerance_days)
        & trace.available_date.le(trace.version_evidence_date)
        & trace.version_evidence_date.le(trace.signal_date)
    )
    if snapshot:
        availability = next_session(trace.pointdate + pd.offsets.MonthEnd(0), calendar)
        extra = next_session(trace[["fdateq", "pdateq", "rdq"]].max(axis=1), calendar)
        final = pd.concat([trace.available_date, availability, extra], axis=1).max(axis=1)
        dated &= (trace.pointdate.ge(trace.datadate) & trace.snapshot_available_date.eq(availability)
                  & trace.version_evidence_date.eq(final))
    else:
        dated &= trace.version_evidence_date.eq(trace.available_date)
    if not dated.all():
        raise ValueError(f"Use of an unavailable or unverified component in {path}.")
    exposures = exposure.set_index(KEY).sort_index()
    anchor = trace.loc[trace.quarter_offset.eq(0)].set_index(KEY).sort_index()
    anchor_check = exposures.loc[anchor.index]
    anchor_age = (anchor.index.get_level_values("signal_date") - anchor.datadate).dt.days
    if not anchor_age.between(0, settings.age_days).all():
        raise ValueError(f"A populated ratio exceeds the anchor freshness limit in {path}.")
    pd.testing.assert_series_equal(anchor.datadate, anchor_check.fiscal_period_end, check_names=False)
    pd.testing.assert_series_equal(anchor.available_date, anchor_check.available_date, check_names=False)
    pd.testing.assert_series_equal(anchor.gvkey, anchor_check.gvkey.astype("string"), check_names=False)
    if snapshot and "latest_component_available_date" in exposures:
        checked_latest = trace.groupby(KEY).version_evidence_date.max().sort_index()
        expected_latest = exposures.latest_component_available_date.dropna()
        pd.testing.assert_series_equal(checked_latest, expected_latest, check_names=False)
    counts = {}
    for factor in FUNDAMENTALS if snapshot else VALUATION:
        n = COMPONENT_COUNTS[factor]
        used = trace.loc[trace.used_by.str.contains(rf"(?:^|\|){factor}(?:\||$)", regex=True, na=False)].copy()
        values = exposures[factor].dropna()
        counts[factor] = len(values)
        if used.empty and values.empty:
            continue
        offsets = used.groupby(KEY).quarter_offset.agg(["count", "min", "max"])
        if not (offsets["count"].eq(n) & offsets["min"].eq(0) & offsets["max"].eq(n - 1)).all():
            raise ValueError(f"Incomplete {factor} quarter provenance in {path}.")
        if n > 1:
            used = used.sort_values([*KEY, "quarter_offset"])
            gaps = -used.groupby(KEY).datadate.diff().dt.days
            fiscal_year_ends = used.groupby(KEY).fyr.nunique()
            if not gaps.dropna().between(settings.gap_min, settings.gap_max).all() or not fiscal_year_ends.eq(1).all():
                raise ValueError(f"Invalid quarter calendar or fiscal year end for {factor} in {path}.")
        checked = _check_component_amount(factor, used, n)
        pd.testing.assert_series_equal(checked, values, check_names=False, check_dtype=False,
                                       check_exact=False, rtol=1e-12, atol=1e-13)
    return {"source": expected_source, "audited_quarter_rows": len(trace), "audited_populated_values": counts,
            "sha256": file_sha256(path), "post_signal_versions_used": 0}


def _verify_panel_inputs(prepared, handoff, engineered_dir):
    manifest_path = prepared / "manifest.json"
    manifest = read_json(manifest_path)
    if not manifest.get("label_timing_corrections"):
        raise ValueError("Use the r1 panel with its recorded label-timing correction.")
    names = ("panel_full.csv", "schedule.csv")
    verify_artifacts(prepared, {name: manifest["artifact_sha256"][name] for name in names})
    inputs = identify_tables(handoff)
    for name in ("universe_monthly", "benchmark_daily"):
        if file_sha256(inputs[name]) != manifest["input_sha256"][name]:
            raise ValueError(f"{name} differs from the input frozen in r1.")
    engineering = read_json(engineered_dir / "manifest.json")
    engineered_file = "features/engineered_features_train_validation.csv"
    verify_artifacts(engineered_dir, {engineered_file: engineering["artifacts_sha256"][engineered_file]})
    if engineering["inputs"]["prepared_manifest_sha256"] != file_sha256(manifest_path):
        raise ValueError("The engineered table was generated from a different prepared panel.")
    return manifest, inputs, engineering, engineered_file


def _pool_audit(frame, name, config, base, augmented):
    rows = []
    _validate_ranked(frame)
    if not np.isfinite(frame.loc[frame.eligible, list(augmented)]).all().all():
        raise ValueError(f"{name}: a matched row is missing a model input.")
    if tuple(augmented[:len(base)]) != tuple(base):
        raise ValueError(f"{name}: baseline and augmented model inputs differ.")
    for split, cutoff in (("train", config.initial_fit_date), ("validation", config.final_fit_date)):
        eligible = frame.loc[frame.split.eq(split) & frame.eligible].sort_values(KEY)
        mature = eligible.loc[
            eligible.target_rank.notna() & eligible.label_known_date.le(pd.Timestamp(cutoff))
            & eligible.rank_known_date.le(pd.Timestamp(cutoff))
        ]
        monthly = eligible.groupby("signal_date").size()
        rows.append({
            "pool": name, "window": split, "cutoff": cutoff, "prediction_rows": len(eligible),
            "mature_rows": len(mature), "eligible_months": len(monthly),
            "mature_months": mature.signal_date.nunique(),
            "months_eligible_ge_50": int(monthly.ge(50).sum()),
            "min_eligible_per_covered_month": int(monthly.min()) if len(monthly) else 0,
            "eligible_key_sha256": _sample_fingerprint(eligible),
            "mature_key_sha256": _sample_fingerprint(mature),
        })
    return rows


def audit(prepared, handoff, engineered_dir, output):
    manifest, inputs, engineering, engineered_file = _verify_panel_inputs(prepared, handoff, engineered_dir)
    build_path = output / "fundamental_build_manifest.json"
    build = read_json(build_path)
    if not build.get("is_pilot"):
        extraction = build.get("snapshot_extract_manifest", {})
        if not (extraction.get("full_scan") and extraction.get("crc_verified")):
            raise ValueError("A complete extraction and verified ZIP CRC are required for release.")
    verify_artifacts(output, build["outputs_sha256"])
    config = StudyConfig.from_dict(manifest["config"])
    universe = _keys_in_file_order(inputs["universe_monthly"])
    if len(universe) != PANEL_ROWS:
        raise ValueError(f"Unexpected universe row count {len(universe):,}.")
    benchmark = pd.read_csv(inputs["benchmark_daily"], usecols=["date"], parse_dates=["date"])
    calendar = pd.DatetimeIndex(benchmark.date)
    panel = pd.concat([
        load_r1_window(prepared / "panel_full.csv", start, end, split)
        for split, start, end in (
            ("train", config.train_start, config.initial_train_end),
            ("validation", config.validation_start, config.validation_end),
        )
    ], ignore_index=True)
    baseline_counts = _pool_audit(panel, "raw_full_reference", config, FEATURES, FEATURES)
    if [row["mature_rows"] for row in baseline_counts] != [59_049, 23_556]:
        raise ValueError("Full reference no longer matches the established r1 mature samples.")
    audit_rows = list(baseline_counts)
    model_columns = {"raw_full_reference": [list(FEATURES), list(FEATURES)]}
    hashes = {}
    names = {"snapshot_bm_ep_proxy": "valuation_monthly.csv.gz",
             "compustat_sec_bm_ep_proxy": "valuation_monthly_compustat_sec_proxy.csv.gz"}
    snapshot_valuation = None
    lineages = {}
    frozen = output / "fundamental_config.toml"
    settings = Settings.read(frozen)
    if settings.age_days != config.valuation_max_age:
        raise ValueError("The frozen fundamental and study age limits disagree.")
    hashes[frozen.name] = file_sha256(frozen)
    for pool, filename in names.items():
        path = output / filename
        if not path.is_file() and pool == "compustat_sec_bm_ep_proxy":
            continue
        valuation = validate_valuation(path, universe, calendar, config)
        if pool == "snapshot_bm_ep_proxy":
            snapshot_valuation = valuation
        else:
            proxy_trace = output / "compustat_sec_proxy_quarter_provenance.csv.gz"
            lineages[pool] = check_lineage(proxy_trace, valuation, calendar, settings, snapshot=False)
        market = SimpleNamespace(valuation=valuation, benchmark=benchmark)
        paired_panel, _ = _valuation_panel(panel, market, config)
        columns = (*FEATURES, "bm_z", "ep_z")
        audit_rows.extend(_pool_audit(paired_panel, pool, config, FEATURES, columns))
        model_columns[pool] = [list(FEATURES), list(columns)]
        hashes[filename] = file_sha256(path)

    name = "fundamental_features_monthly.csv.gz"
    path = output / name
    if not _keys_in_file_order(path).equals(universe):
        raise ValueError("Fundamental output differs from the exact universe stock-month key order.")
    statuses = [f"{feature}_status" for feature in FUNDAMENTALS]
    additional = ["gvkey", "permco", "market_equity_usd_m", "company_class_count", "company_class_permnos",
                  "fiscal_period_end", "public_date", "available_date", "latest_component_available_date"]
    fundamental = pd.read_csv(path, usecols=[*KEY, *FUNDAMENTALS, *statuses, *additional],
                              parse_dates=["signal_date", "fiscal_period_end", "public_date", "available_date",
                                           "latest_component_available_date"], dtype={"gvkey": "string"})
    for feature, status in zip(FUNDAMENTALS, statuses):
        if fundamental[status].isna().any() or not fundamental[feature].notna().eq(fundamental[status].eq("available")).all():
            raise ValueError(f"Nullability and status disagree for {feature}.")
    priced = fundamental.loc[fundamental.market_equity_usd_m.notna()]
    counted = priced.groupby(["signal_date", "permco"])[
        ["market_equity_usd_m", "company_class_permnos", "company_class_count"]
    ].nunique(dropna=False)
    if not counted.eq(1).all().all() or not priced.market_equity_usd_m.gt(0).all():
        raise ValueError("Inconsistent or nonpositive company market cap across a company's security rows.")
    original_values = snapshot_valuation.set_index(KEY)[list(VALUATION)].sort_index()
    pd.testing.assert_frame_equal(original_values, fundamental.set_index(KEY)[list(VALUATION)].sort_index(),
                                  check_dtype=False, check_exact=False, rtol=1e-13, atol=0)
    hashes[name] = file_sha256(path)
    lineages["snapshot"] = check_lineage(output / "fundamental_quarter_provenance.csv.gz", fundamental,
                                         calendar, settings, snapshot=True)
    engineered = read_frame(engineered_dir / engineered_file)
    for pool, other, columns in (
        ("raw_plus_five_snapshot_proxy", None, ()),
        ("engineered_plus_five_snapshot_proxy", engineered, engineering["model_input_order"]),
    ):
        frame, base, augmented = exploratory_pair(panel, fundamental, config, engineered=other,
                                                  engineered_columns=columns)
        audit_rows.extend(_pool_audit(frame, pool, config, base, augmented))
        model_columns[pool] = [list(base), list(augmented)]

    samples = pd.DataFrame(audit_rows)
    references = samples.loc[samples.pool.eq("raw_full_reference"), ["window", "prediction_rows", "mature_rows"]]
    samples = samples.merge(references, on="window", suffixes=("", "_full_r1"), validate="many_to_one")
    for measure in ("prediction_rows", "mature_rows"):
        samples[f"{measure}_lost_vs_full_r1"] = samples[f"{measure}_full_r1"] - samples[measure]
    sample_path = output / "model_pair_sample_audit.csv"
    samples.to_csv(sample_path, index=False)
    write_json(output / "model_pair_manifest.json", {
        "purpose": "validation-only interface audit; no model fit",
        "input_pilot": bool(build.get("is_pilot")),
        "test_outcome_rows_parsed": 0,
        "exact_handoff_key_rows": len(universe),
        "fundamental_build_manifest_sha256": file_sha256(build_path),
        "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
        "r1_panel_sha256": manifest["artifact_sha256"]["panel_full.csv"],
        "r1_schedule_sha256": manifest["artifact_sha256"]["schedule.csv"],
        "engineered_features_sha256": engineering["artifacts_sha256"][engineered_file],
        "model_input_order_baseline_and_augmented": model_columns,
        "inputs_sha256": hashes,
        "component_lineage_audit": lineages,
        "sample_audit_sha256": file_sha256(sample_path),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    parser.add_argument("--handoff", type=Path, default=Path("handoff_xinshu/data"))
    parser.add_argument("--engineered", type=Path, default=Path("results/factor_engineering_v04/final"))
    parser.add_argument("--output", type=Path, default=Path("results/fundamental_features_v04"))
    args = parser.parse_args()
    audit(args.prepared, args.handoff, args.engineered, args.output)


if __name__ == "__main__":
    main()
