"""Audit the frozen Feature V2 inputs and construct strictly matched development cohorts."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .comprehensive_inputs import (
    BASE_DATES, ENGINEERED_SOURCE_COLUMNS, ORDINARY_SOURCE, ORDINARY_TRACE, RAW_SOURCE_COLUMNS,
    SNAPSHOT_EXPOSURES, SNAPSHOT_LIMITATION, SNAPSHOT_TRACE, SNAPSHOT_VALUATION,
    _archive_paths, _equal_columns, _mature, _require, _same_keys, _validate_snapshot,
    _verify_archives, _verify_dates, _window_csv,
)
from .comprehensive_selection import derive_v2_exposures
from .data import REQUIRED_TABLES, file_sha256, identify_tables
from .engineered_validation import FEATURE_FILE, _matrix_hash
from .factor_engineering_study import load_r1_window
from .features import FEATURES, standardize_cross_section
from .fundamental_factors import Settings
from .fundamental_handoff import FUNDAMENTALS, KEY, VALUATION, check_lineage
from .models import _sample_fingerprint, _validate_ranked
from .pipeline import output_directory, read_frame, read_json, write_json
from .returns import rank_labels
from .valuation_validation import INHERITED, PROXY_FILE, PROXY_POOL, TIMING_LIMITATION


BASE = Path("results/feature_v2_validation_v04")
FREEZE = Path("results/comprehensive_factor_diagnostics_v04/feature_selection_v2/frozen_config.json")
CORE = ("mom_12_1", "idio_vol_252d", "avg_dollar_volume_21d", "beta_252d",
        "vol_stress_21_252", "sector_relative_6m_resid")
RAW13 = FEATURES
ORDINARY = ("ordinary_bm_z", "ordinary_ep_z")
SNAPSHOT_EP = ("snapshot_bm_z", "snapshot_ep_z")
SNAPSHOT_GP = ("snapshot_bm_z", "snapshot_gp_z")
ORDINARY_RAW = dict(zip(ORDINARY, ("ordinary_bm", "ordinary_ep"), strict=True))
SNAPSHOT_EP_RAW = dict(zip(SNAPSHOT_EP, ("snapshot_bm", "snapshot_ep"), strict=True))
SNAPSHOT_GP_RAW = dict(zip(SNAPSHOT_GP, ("snapshot_bm", "snapshot_gross_profitability"), strict=True))
CORE_RAW = {name: RAW_SOURCE_COLUMNS.get(name, f"raw_{name}") for name in CORE}
POOL_INPUTS = {
    "full": {**RAW_SOURCE_COLUMNS, **ENGINEERED_SOURCE_COLUMNS, **CORE_RAW},
    "ordinary": {**RAW_SOURCE_COLUMNS, **ENGINEERED_SOURCE_COLUMNS, **CORE_RAW, **ORDINARY_RAW},
    "snapshot_ep": {**CORE_RAW, **SNAPSHOT_EP_RAW},
    "vintage": {**CORE_RAW, **ORDINARY_RAW, **SNAPSHOT_EP_RAW},
    "vintage_same_quarters": {**CORE_RAW, **ORDINARY_RAW, **SNAPSHOT_EP_RAW},
    "snapshot_triple": {**CORE_RAW, **SNAPSHOT_EP_RAW, **SNAPSHOT_GP_RAW},
    "snapshot_gp": {**CORE_RAW, **SNAPSHOT_GP_RAW},
}
MODEL_INPUTS = {
    "core": CORE, "raw13": FEATURES, "engineered8": tuple(ENGINEERED_SOURCE_COLUMNS),
    "ordinary": (*CORE, *ORDINARY), "snapshot_ep": (*CORE, *SNAPSHOT_EP),
    "snapshot_gp": (*CORE, *SNAPSHOT_GP), "raw13_ordinary": (*FEATURES, "bm_z", "ep_z"),
    "engineered8_ordinary": (*ENGINEERED_SOURCE_COLUMNS, "bm_z", "ep_z"),
}
TRACE_QUARTER = ["gvkey", "cik", "datadate", "fyearq", "fqtr", "fyr", "curcdq", "sec_period_end"]
TRACE_TIME = ["public_date", "available_date", "version_evidence_date"]
TRACE_AMOUNT = ["ceqq", "niq", "market_equity_usd_m"]


def _window_spec(config):
    return (
        ("train", config.train_start, config.initial_train_end, config.initial_fit_date),
        ("validation", config.validation_start, config.validation_end, config.final_fit_date),
    )


def _read_trace(path, config):
    columns = [*KEY, *TRACE_QUARTER, *TRACE_TIME, *TRACE_AMOUNT, "used_by", "quarter_offset"]
    trace = pd.read_csv(path, usecols=columns, dtype={"gvkey": "string", "cik": "string"},
                        parse_dates=["signal_date", "datadate", "sec_period_end", *TRACE_TIME],
                        float_precision="round_trip")
    months = trace.signal_date.dt.strftime("%Y-%m")
    keep = pd.Series(False, index=trace.index)
    for _, start, end, _ in _window_spec(config):
        keep |= months.between(start, end)
    return trace.loc[keep].sort_values([*KEY, "quarter_offset"], ignore_index=True)


def _same_vintage_rows(ordinary, snapshot):
    """Match both source-selected BM anchors and all EP components on their original fiscal keys."""
    def participants(frame, factor):
        mask = frame.used_by.str.contains(rf"(?:^|\|){factor}(?:\||$)", na=False)
        return frame.loc[mask].drop(columns="used_by")

    key = [*KEY, "quarter_offset"]
    comparisons = {}
    for factor in VALUATION:
        left, right = participants(ordinary, factor), participants(snapshot, factor)
        paired = left.merge(right, on=key, validate="one_to_one", suffixes=("_ordinary", "_snapshot"))
        fiscal_matches = paired[[f"{column}_ordinary" for column in TRACE_QUARTER]].set_axis(TRACE_QUARTER, axis=1).eq(
            paired[[f"{column}_snapshot" for column in TRACE_QUARTER]].set_axis(TRACE_QUARTER, axis=1),
        ).fillna(False).all(axis=1)
        same_cap = paired.market_equity_usd_m_ordinary.gt(0) & paired.market_equity_usd_m_ordinary.eq(
            paired.market_equity_usd_m_snapshot,
        )
        time = pd.Series(True, index=paired.index)
        for source in ("ordinary", "snapshot"):
            time &= (
                paired[f"public_date_{source}"].le(paired[f"available_date_{source}"])
                & paired[f"available_date_{source}"].le(paired[f"version_evidence_date_{source}"])
                & paired[f"version_evidence_date_{source}"].le(paired.signal_date)
            )
        amount = "ceqq" if factor == "bm" else "niq"
        rows = paired[KEY].assign(offset=paired.quarter_offset, fiscal=fiscal_matches, same_cap=same_cap,
                                  dated=time, amount_changed=paired[f"{amount}_ordinary"].ne(paired[f"{amount}_snapshot"]),
                                  ordinary_amount=paired[f"{amount}_ordinary"], snapshot_amount=paired[f"{amount}_snapshot"])
        grouped = rows.groupby(KEY, sort=True).agg(
            components=("offset", "size"), last_offset=("offset", "max"), fiscal=("fiscal", "all"),
            cap=("same_cap", "all"), dated=("dated", "all"), amount_components_changed=("amount_changed", "sum"),
            ordinary_amount=("ordinary_amount", "sum"), snapshot_amount=("snapshot_amount", "sum"),
        )
        required = 1 if factor == "bm" else 4
        grouped["fiscal"] &= grouped.components.eq(required) & grouped.last_offset.eq(required - 1)
        comparisons[factor] = grouped.add_prefix(f"{factor}_")

    result = comparisons["bm"].join(comparisons["ep"], how="inner").reset_index()
    result["same_anchor_and_ttm"] = result.bm_fiscal & result.ep_fiscal
    result["same_denominator"] = result.bm_cap & result.ep_cap
    result["both_time_gates"] = result.bm_dated & result.ep_dated
    result["same_fiscal"] = result.same_anchor_and_ttm & result.same_denominator & result.both_time_gates
    return result


def _development_source(paths, config, settings, calendar, fiscal):
    chunks = []
    market = identify_tables(paths["handoff"])
    industry = pd.read_csv(market["universe_monthly"], usecols=[*KEY, "siccd"], parse_dates=["signal_date"])
    for split, start, end, _ in _window_spec(config):
        frame = load_r1_window(paths["r1"] / "panel_full.csv", start, end, split)
        ordinary = _window_csv(paths["ordinary"] / "panel_valuation.csv", start, end, ordered=True)
        ordinary_source = _window_csv(paths["snapshot"] / PROXY_FILE, start, end)
        snapshot_values = _window_csv(paths["snapshot"] / SNAPSHOT_VALUATION, start, end)
        snapshot = _window_csv(paths["snapshot"] / SNAPSHOT_EXPOSURES, start, end)
        eng = _window_csv(paths["engineering"] / "final" / FEATURE_FILE, start, end)
        for name, table in (("ordinary archive", ordinary), ("ordinary source", ordinary_source),
                            ("snapshot valuation", snapshot_values), ("snapshot", snapshot), ("engineering", eng)):
            _same_keys(frame, table, name)
        _equal_columns(ordinary, ordinary_source, [*BASE_DATES, "gvkey", "source_version"])
        _equal_columns(snapshot_values, snapshot, [*BASE_DATES, "gvkey", "source_version", *VALUATION])
        _equal_columns(ordinary, frame, [*INHERITED, *RAW_SOURCE_COLUMNS.values(), "ff12", "signal_market_cap_usd"])
        _require(ordinary_source.source_version.eq(ORDINARY_SOURCE).all(), "Mixed ordinary financial vintages.")
        _verify_dates(ordinary_source, calendar, settings.age_days, "Ordinary", VALUATION)
        _validate_snapshot(snapshot, frame, calendar, settings)
        np.testing.assert_allclose(ordinary[list(VALUATION)], ordinary_source[list(VALUATION)],
                                   rtol=1e-14, atol=1e-15)
        _require(eng.engineered_eligible.equals(frame.eligible)
                 and ordinary.eligible.equals(frame.eligible & ordinary_source[list(VALUATION)].notna().all(axis=1)),
                 "An upstream eligibility rule has changed.")
        derived = derive_v2_exposures(frame).add_prefix("raw_")
        source = frame.assign(**derived, **eng[list(ENGINEERED_SOURCE_COLUMNS.values())],
                              **ordinary[list(VALUATION)].add_prefix("ordinary_"),
                              **snapshot[list(FUNDAMENTALS)].add_prefix("snapshot_"))
        source["ordinary_fiscal_end"] = ordinary_source.fiscal_period_end
        source["snapshot_fiscal_end"] = snapshot.fiscal_period_end
        source["ordinary_available_date"] = ordinary_source.available_date
        source["snapshot_available_date"] = snapshot.available_date
        source["snapshot_pointdate"] = snapshot.pointdate
        source["snapshot_latest_component_available_date"] = snapshot.latest_component_available_date
        chunks.append(source)
    combined = pd.concat(chunks, ignore_index=True)
    combined = combined.merge(industry, on=KEY, how="left", validate="one_to_one")
    return combined.merge(fiscal[KEY + ["same_fiscal"]], on=KEY, how="left", validate="one_to_one")


def _cohort_masks(source):
    finite = lambda names: np.isfinite(source.loc[:, list(names)].to_numpy(dtype=float)).all(axis=1)
    core = source.eligible & finite(CORE_RAW.values())
    _require((~core | finite(RAW_SOURCE_COLUMNS.values())).all()
             and (~core | finite(ENGINEERED_SOURCE_COLUMNS.values())).all(),
             "Comparison 1 requires an explicit smaller matched pool if a legacy feature is missing.")
    ordinary = core & finite(ORDINARY_RAW.values())
    snapshot_ep = core & finite(SNAPSHOT_EP_RAW.values())
    snapshot_gp = core & finite(SNAPSHOT_GP_RAW.values())
    both = ordinary & snapshot_ep
    return {
        "full": core, "ordinary": ordinary, "snapshot_ep": snapshot_ep, "vintage": both,
        "vintage_same_quarters": both & source.same_fiscal.eq(True), "snapshot_gp": snapshot_gp,
        "snapshot_triple": snapshot_ep & snapshot_gp,
    }


def _scale_and_rank(source, eligible, config, mapping):
    panel = source.copy()
    panel["r1_eligible"] = panel.eligible
    panel["eligible"] = eligible
    panel.loc[panel.r1_eligible & ~eligible, "exclusion_reason"] = "missing_cohort_input"
    inputs = panel.loc[eligible, list(mapping.values())].set_axis(tuple(mapping), axis=1)
    _require(np.isfinite(inputs.to_numpy(dtype=float)).all(), "Selected input is incomplete.")
    scaled, constants = standardize_cross_section(inputs, panel.signal_date, config.winsor_limits)
    panel[list(mapping)] = scaled.reindex(panel.index)
    if tuple(ORDINARY) == tuple(name for name in ORDINARY if name in mapping):
        panel[["bm_z", "ep_z"]] = panel[list(ORDINARY)]
    ranked = rank_labels(panel)
    _equal_columns(ranked, source, INHERITED)
    _validate_ranked(ranked)
    ranked_rows = ranked.target_rank.notna()
    _require(ranked.loc[ranked_rows, "rank_known_date"].le(source.loc[ranked_rows, "rank_known_date"]).all(),
             "The same-month ranks cannot mature later after filtering a subset.")
    return ranked, constants


def _cohort_fingerprints(panel, cohort, config):
    rows, matrices = [], []
    label_names = list(dict.fromkeys([*KEY, *INHERITED, "rank_known_date", "target_rank"]))
    for split, _, _, cutoff in _window_spec(config):
        split_rows = panel.loc[panel.split.eq(split)]
        eligible = split_rows.loc[split_rows.eligible]
        mature = split_rows.loc[_mature(split_rows, pd.Timestamp(cutoff))]
        for name, sample in (("eligible", eligible), ("mature", mature)):
            dates = (
                sample.signal_date.lt(sample.entry_date) & sample.entry_date.lt(sample.exit_date)
                & (sample.exit_date.le(cutoff) if name == "mature" else True)
            )
            _require(dates.all(), f"Invalid {cohort} execution dates.")
            monthly = sample.groupby("signal_date").size()
            hashed = pd.util.hash_pandas_object(sample[label_names], index=False)
            rows.append({
                "cohort": cohort, "window": split, "sample": name, "cutoff": cutoff,
                "rows": len(sample), "months": len(monthly), "months_ge_50": int(monthly.ge(50).sum()),
                "min_per_month": monthly.min(), "key_sha256": _sample_fingerprint(sample),
                "labels_and_timing_sha256": sha256(hashed.to_numpy(dtype="<u8").tobytes()).hexdigest(),
                "first_signal_date": sample.signal_date.min(), "last_signal_date": sample.signal_date.max(),
            })
            for variant, features in MODEL_INPUTS.items():
                if set(features).issubset(set(POOL_INPUTS[cohort]) | ({"bm_z", "ep_z"} if cohort == "ordinary" else set())):
                    matrices.append({
                        "cohort": cohort, "window": split, "sample": name, "variant": variant,
                        "columns": "|".join(features), "matrix_sha256": _matrix_hash(sample, features),
                    })
    return pd.DataFrame(rows), pd.DataFrame(matrices)


def _coverage(panel, cohort, config):
    context = panel.loc[panel.r1_eligible, [*KEY, "split", "eligible", "ff12", "signal_market_cap_usd"]].copy()
    size_percentile = context.groupby("signal_date").signal_market_cap_usd.rank(pct=True)
    context["size_quintile"] = np.ceil(5 * size_percentile).astype("Int64")
    mature = pd.Series(False, index=panel.index)
    for split, _, _, cutoff in _window_spec(config):
        mature |= panel.split.eq(split) & _mature(panel, pd.Timestamp(cutoff))
    context["mature"] = mature
    monthly = context.groupby(["split", "signal_date"], sort=True).agg(
        r1_rows=("eligible", "size"), eligible_rows=("eligible", "sum"), mature_rows=("mature", "sum"),
        r1_median_cap_usd=("signal_market_cap_usd", "median"),
    )
    monthly["cohort_median_cap_usd"] = context.loc[context.eligible].groupby(
        ["split", "signal_date"],
    ).signal_market_cap_usd.median()
    factor_cols = list(dict.fromkeys(POOL_INPUTS[cohort].values()))
    finite = pd.DataFrame(np.isfinite(panel.loc[context.index, factor_cols].to_numpy(dtype=float)),
                          columns=factor_cols, index=context.index)
    missing = (1 - finite.groupby([context.split, context.signal_date], sort=True).mean()).stack().rename(
        "missing_share_of_r1",
    ).rename_axis(["split", "signal_date", "raw_feature"]).reset_index()
    grouped = []
    for name in ("ff12", "size_quintile"):
        part = context.groupby(["split", "signal_date", name], dropna=False, sort=True).eligible.agg(
            r1_rows="size", eligible_rows="sum",
        ).rename_axis(["split", "signal_date", "bucket"]).reset_index()
        part["basis"] = name
        grouped.append(part)
    return tuple(table.assign(cohort=cohort) for table in
                 (monthly.reset_index(), missing, pd.concat(grouped, ignore_index=True)))


def prepare(root, destination):
    paths = _archive_paths(root)
    config, benchmark, hashes = _verify_archives(paths)
    frozen_path = root / FREEZE
    freeze = read_json(frozen_path)
    _require(freeze["scope"] == "initial_train_only" and tuple(freeze["plans"]["core"]) == CORE
             and tuple(freeze["plans"]["core_plus_ordinary"]) == (*CORE, "bm", "ep")
             and tuple(freeze["plans"]["extended"]) == (*CORE, "bm", "gross_profitability")
             and freeze["validation_looks_in_stage"] == 0
             and all(hashes[name] == expected for name, expected in freeze["inputs_sha256"].items()),
             "Feature V2 inputs or the pre-validation selection differ from the locked release.")
    for name, digest in freeze["selection_code_sha256"].items():
        _require(file_sha256(root / "portfolio_fe" / name) == digest, f"Frozen feature construction differs: {name}.")
    r1 = read_json(paths["r1"] / "manifest.json")
    market = identify_tables(paths["handoff"])
    market_hashes = {name: file_sha256(market[name]) for name in REQUIRED_TABLES}
    _require(r1["input_sha256"] == market_hashes, "The market handoff differs from the accepted r1 build.")
    snapshot_build = read_json(paths["snapshot"] / "fundamental_build_manifest.json")
    ordinary_build = read_json(paths["snapshot"] / "compustat_sec_proxy_build_manifest.json")
    _require(snapshot_build["input_sha256"]["cap"] == ordinary_build["input_sha256"]["cap"]
             and snapshot_build["code_sha256"]["fundamental_sources.py"] == ordinary_build["code_sha256"]["fundamental_sources.py"],
             "BM/EP market-equity source or definition differs across vintages.")
    calendar = pd.DatetimeIndex(pd.read_csv(benchmark, parse_dates=["date"], usecols=["date"]).date)
    _require(calendar.is_unique and calendar.is_monotonic_increasing, "Market calendar is not sorted and unique.")
    settings = Settings.read(paths["snapshot"] / "fundamental_config.toml")
    pair = read_json(paths["snapshot"] / "model_pair_manifest.json")
    lineage = {}
    for name, trace_name, exposure, is_snapshot in (
        (PROXY_POOL, ORDINARY_TRACE, PROXY_FILE, False), ("snapshot", SNAPSHOT_TRACE, SNAPSHOT_EXPOSURES, True),
    ):
        values = pd.read_csv(paths["snapshot"] / exposure, parse_dates=["signal_date", *BASE_DATES],
                             dtype={"gvkey": "string"})
        if is_snapshot:
            values["latest_component_available_date"] = pd.to_datetime(values.latest_component_available_date)
        checked = check_lineage(paths["snapshot"] / trace_name, values, calendar, settings, snapshot=is_snapshot)
        _require(checked == pair["component_lineage_audit"][name], f"{name} quarterly source evidence changed.")
        lineage[name] = checked

    fiscal = _same_vintage_rows(_read_trace(paths["snapshot"] / ORDINARY_TRACE, config),
                               _read_trace(paths["snapshot"] / SNAPSHOT_TRACE, config))
    source = _development_source(paths, config, settings, calendar, fiscal)
    schedule = read_frame(paths["r1"] / "schedule.csv")
    schedule = schedule.loc[schedule.signal_date.isin(source.signal_date)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        schedule, source[schedule.columns].drop_duplicates().reset_index(drop=True), check_exact=True,
    )
    masks = _cohort_masks(source)
    config_record = r1["config"]
    variant_hashes, sample_hashes, coverage, missing, exposure = [], [], [], [], []
    with output_directory(destination) as out:
        audit_fiscal = source.loc[masks["vintage"], [*KEY, "split"]].merge(
            fiscal, on=KEY, how="left", validate="one_to_one",
        )
        _require(audit_fiscal.same_fiscal.notna().all(), "At least one common-vintage key lacks a lineage receipt.")
        audit_fiscal.to_csv(out / "vintage_matching_rows.csv", index=False)
        matched = audit_fiscal.loc[audit_fiscal.same_fiscal].copy()
        matched["bm_amount_differs"] = matched.bm_ordinary_amount.ne(matched.bm_snapshot_amount)
        matched["ep_ttm_amount_differs"] = matched.ep_ordinary_amount.ne(matched.ep_snapshot_amount)
        monthly = audit_fiscal.groupby(["split", "signal_date"], sort=True).agg(
            joint_available=("same_fiscal", "size"), same_fiscal=("same_fiscal", "sum"),
        )
        for column in ("bm_amount_differs", "ep_ttm_amount_differs"):
            monthly[column] = matched.groupby(["split", "signal_date"])[column].sum().reindex(monthly.index, fill_value=0)
        monthly.to_csv(out / "vintage_matching_monthly.csv")
        for cohort, mapping in POOL_INPUTS.items():
            panel, constants = _scale_and_rank(source, masks[cohort], config, mapping)
            folder = out / cohort
            folder.mkdir()
            panel.to_csv(folder / "panel_full.csv", index=False)
            schedule.to_csv(folder / "schedule.csv", index=False)
            constants.to_csv(folder / "standardization_constants.csv", index=False)
            samples, matrices = _cohort_fingerprints(panel, cohort, config)
            samples.to_csv(folder / "sample_fingerprints.csv", index=False)
            matrices.to_csv(folder / "matrix_fingerprints.csv", index=False)
            collated = _coverage(panel, cohort, config)
            variant_hashes.append(matrices)
            sample_hashes.append(samples)
            coverage.append(collated[0])
            missing.append(collated[1])
            exposure.append(collated[2])
            write_json(folder / "manifest.json", {
                "stage": "prepare", "origin": "handoff", "validation_only": True, "test_outcome_rows_parsed": 0,
                "cohort": cohort, "config": config_record, "input_dir": r1["input_dir"], "input_sha256": market_hashes,
                "r1_manifest_sha256": hashes["r1_manifest"], "feature_selection_sha256": file_sha256(frozen_path),
                "artifact_sha256": {path.name: file_sha256(path) for path in folder.iterdir()},
                "feature_columns": list(mapping),
            })
        for name, rows in (("sample_fingerprints", sample_hashes), ("matrix_fingerprints", variant_hashes),
                           ("monthly_coverage", coverage), ("monthly_factor_missingness", missing),
                           ("monthly_industry_size_coverage", exposure)):
            pd.concat(rows, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
        write_json(out / "manifest.json", {
            "stage": "feature_v2_prepare", "scope": "development_only", "test_outcome_rows_parsed": 0,
            "core_in_frozen_order": list(CORE), "input_sha256": {**hashes, **market_hashes},
            "feature_selection_sha256": file_sha256(frozen_path), "code_sha256": file_sha256(Path(__file__)),
            "forecast_eligibility": "r1 signal eligibility and finite point-in-time inputs; no label screening",
            "normalization": "1%/99% winsorization and population z-score by cohort and signal month",
            "ordinary_source_limit": TIMING_LIMITATION, "snapshot_source_limit": SNAPSHOT_LIMITATION,
            "lineage_checks": lineage, "both_vintage_market_equity_source_sha256": snapshot_build["input_sha256"]["cap"],
            "same_quarter_rule": "same stock-month, issuer, currency and four fiscal quarter keys, exact matched as-of "
                                 "market capitalization on the signal session and separate source time gates",
            "artifact_sha256": {path.relative_to(out).as_posix(): file_sha256(path)
                                for path in out.rglob("*") if path.is_file()},
        })
    return pd.concat(sample_hashes, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=BASE / "prepared")
    args = parser.parse_args(argv)
    result = prepare(args.root, args.out)
    print(result[["cohort", "window", "sample", "rows", "months", "months_ge_50"]].to_string(index=False))


if __name__ == "__main__":
    main()
