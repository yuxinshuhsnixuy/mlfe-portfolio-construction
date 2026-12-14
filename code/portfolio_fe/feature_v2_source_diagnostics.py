"""Describe ordinary and historical Snapshot inputs on the verified V2 cohorts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_sha256
from .fundamental_handoff import KEY
from .pipeline import output_directory, read_json, verify_artifacts, write_json


PREPARED = Path("results/feature_v2_validation_v04/prepared")
FUNDAMENTAL = Path("results/fundamental_features_v04")
ORDINARY = "valuation_monthly_compustat_sec_proxy.csv.gz"
SNAPSHOT = "fundamental_features_monthly.csv.gz"
RESULT = "vintage_source_diagnostics.csv"
COVERAGE = "vintage_source_coverage_diagnostics.csv"
RECEIPT = "vintage_source_diagnostics_manifest.json"
COHORTS = {
    "full": "full", "ordinary": "ordinary", "snapshot_ep": "snapshot_ep",
    "snapshot_gp": "snapshot_gp", "triplet": "snapshot_triple",
    "source_overlap": "vintage", "same_fiscal": "vintage_same_quarters",
}
WINDOWS = ("train", "validation")
CONTEXT = [*KEY, "split", "eligible", "ff12", "signal_market_cap_usd"]


def _eligible(prepared, name):
    path = prepared / name / "panel_full.csv"
    panel = pd.read_csv(path, usecols=CONTEXT, parse_dates=["signal_date"], float_precision="round_trip")
    if (panel[KEY].isna().any().any() or panel.duplicated(KEY).any()
            or not panel.split.isin(WINDOWS).all() or panel.eligible.isna().any()):
        raise ValueError(f"Invalid development cohort keys or scope: {name}.")
    return panel.loc[panel.eligible].sort_values(KEY, ignore_index=True)


def _raw_ratios(overlap, fundamental):
    result = overlap
    for path, suffix in ((fundamental / ORDINARY, "_o"), (fundamental / SNAPSHOT, "_s")):
        raw = pd.read_csv(path, usecols=[*KEY, "bm", "ep"], parse_dates=["signal_date"],
                          float_precision="round_trip")
        result = result.merge(raw.rename(columns={"bm": f"bm{suffix}", "ep": f"ep{suffix}"}),
                              on=KEY, how="left", validate="one_to_one")
    if not np.isfinite(result[["bm_o", "ep_o", "bm_s", "ep_s"]].to_numpy(dtype=float)).all():
        raise ValueError("The verified source intersection contains an unavailable raw ratio.")
    return result


def _top50(monthly, feature):
    return set(monthly.sort_values([feature, "permno"], ascending=[False, True]).head(50).permno)


def _source_row(pool, window, factor, stocks):
    ordinary, snapshot = f"{factor}_o", f"{factor}_s"
    delta = stocks[snapshot] - stocks[ordinary]
    same = np.isclose(stocks[snapshot], stocks[ordinary], rtol=1e-12, atol=1e-14)
    months = stocks.groupby("signal_date", sort=True)
    correlations, overlaps = [], []
    for _, monthly in months:
        correlations.append(monthly[ordinary].corr(monthly[snapshot], method="spearman"))
        if len(monthly) >= 50:
            overlaps.append(len(_top50(monthly, ordinary) & _top50(monthly, snapshot)))
    correlations = pd.Series(correlations, dtype=float)
    return {
        "pool": pool, "window": window, "factor": factor, "stock_months": len(stocks),
        "covered_months": len(months), "near_identical_stock_months": int(same.sum()),
        "fraction_near_identical": same.mean(), "signed_mean_delta": delta.mean(),
        "median_abs_delta": delta.abs().median(), "p95_abs_delta": delta.abs().quantile(0.95),
        "mean_monthly_spearman": correlations.mean(), "valid_spearman_months": correlations.count(),
        "mean_factor_top50_overlap": pd.Series(overlaps, dtype=float).mean(), "valid_top50_months": len(overlaps),
    }


def _coverage_row(pool, window, ff12, stocks):
    size = stocks.signal_market_cap_usd
    industry_size = stocks.loc[stocks.ff12.eq(ff12), "signal_market_cap_usd"]
    return {
        "pool": pool, "window": window, "ff12": ff12, "eligible_pool_count": len(stocks),
        "eligible_industry_count": len(industry_size), "eligible_industry_share": len(industry_size) / len(stocks),
        "eligible_pool_median_size_usd": size.median(), "eligible_industry_median_size_usd": industry_size.median(),
    }


def describe(prepared, fundamental, destination):
    manifest = read_json(prepared / "manifest.json")
    if manifest.get("stage") != "feature_v2_prepare" or manifest.get("test_outcome_rows_parsed") != 0:
        raise ValueError("Expected the verified development-only Feature V2 cohorts.")
    verify_artifacts(prepared, manifest["artifact_sha256"])
    for name in (ORDINARY, SNAPSHOT):
        if file_sha256(fundamental / name) != manifest["input_sha256"][name]:
            raise ValueError(f"Source ratios differ from the verified Feature V2 input: {name}.")
    cases = {public: _eligible(prepared, name) for public, name in COHORTS.items()}
    common = _raw_ratios(cases["source_overlap"], fundamental)
    keys = pd.MultiIndex.from_frame(cases["same_fiscal"][KEY])
    if not keys.isin(pd.MultiIndex.from_frame(common[KEY])).all():
        raise ValueError("Same-fiscal matches must be a subset of the full source intersection.")
    matches = pd.MultiIndex.from_frame(common[KEY]).isin(keys)
    slices = {
        "pipeline_overlap": common, "same_fiscal": common.loc[matches],
        "nonmatching_fiscal": common.loc[~matches],
    }
    source = pd.DataFrame(_source_row(name, window, factor, stocks.loc[stocks.split.eq(window)])
                          for name, stocks in slices.items() for window in WINDOWS for factor in ("bm", "ep"))
    coverage = pd.DataFrame(_coverage_row(name, window, industry, stocks.loc[stocks.split.eq(window)])
                            for name, stocks in cases.items() for window in WINDOWS for industry in range(1, 13))
    with output_directory(destination) as out:
        source.to_csv(out / RESULT, index=False)
        coverage.to_csv(out / COVERAGE, index=False)
        write_json(out / RECEIPT, {
            "artifact_sha256": {name: file_sha256(out / name) for name in (RESULT, COVERAGE)},
            "input_sha256": {name: manifest["input_sha256"][name] for name in (
                ORDINARY, SNAPSHOT, "compustat_sec_proxy_quarter_provenance.csv.gz",
                "fundamental_quarter_provenance.csv.gz", "r1_panel")},
            "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "code_sha256": file_sha256(Path(__file__)),
            "scope": "Signal-eligible, finite Core V2 inputs in the development window.",
            "cohort_spec": "Reuse audited source eligibility and same-fiscal keys. The fiscal check matches issuer, "
                           "native and standardized fiscal periods, statement currency, signal-date market value, "
                           "the BM quarter and all four EP quarters under both sources' availability rules.",
            "diagnostics": "Compute Snapshot minus ordinary ratios, monthly rank agreement, near equality at "
                           "relative tolerance 1e-12 and absolute tolerance 1e-14, and factor Top 50 overlap "
                           "with ascending permno to break ties. FF12 and size describe eligible stock-months.",
            "limitation": "Ordinary amounts may be restated. Snapshot actual release time and vendor provenance "
                          "remain unverified. Matched fiscal periods do not identify the causal effect of restatement.",
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--fundamental", type=Path, default=FUNDAMENTAL)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args(argv)
    describe(options.prepared, options.fundamental, options.out)


if __name__ == "__main__":
    main()
