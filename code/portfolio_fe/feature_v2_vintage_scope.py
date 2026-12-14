"""Explain how the optional issuer and SEC-period checks change fiscal matching coverage."""

import argparse
from pathlib import Path

import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .feature_v2_inputs import BASE, KEY, ORDINARY_TRACE, SNAPSHOT_TRACE, _read_trace, _same_vintage_rows
from .pipeline import output_directory, read_json, verify_artifacts, write_json


def audit(prepared, fundamental, destination):
    manifest = read_json(prepared / "manifest.json")
    verify_artifacts(prepared, {
        "vintage_matching_rows.csv": manifest["artifact_sha256"]["vintage_matching_rows.csv"],
    })
    config = StudyConfig.from_dict(read_json(prepared / "vintage/manifest.json")["config"])
    paths = [fundamental / name for name in (ORDINARY_TRACE, SNAPSHOT_TRACE)]
    verify_artifacts(fundamental, {path.name: manifest["input_sha256"][path.name] for path in paths})
    ordinary, snapshot = [_read_trace(path, config) for path in paths]
    baseline = pd.read_csv(prepared / "vintage_matching_rows.csv", parse_dates=["signal_date"],
                           usecols=[*KEY, "split", "same_fiscal"])
    matches = (
        ("standardized_fiscal", {"cik": "not_required", "sec_period_end": pd.Timestamp("2000-01-01")}),
        ("plus_cik", {"sec_period_end": pd.Timestamp("2000-01-01")}),
        ("plus_sec_period", {"cik": "not_required"}),
        ("strict", {}),
    )
    for name, ignore in matches:
        evaluated = _same_vintage_rows(ordinary.assign(**ignore), snapshot.assign(**ignore))
        baseline = baseline.merge(evaluated[KEY + ["same_fiscal"]].rename(columns={"same_fiscal": name}),
                                  on=KEY, how="left", validate="one_to_one")
        if baseline[name].isna().any():
            raise ValueError(f"An audited vintage key lacks the {name} comparison.")
    if baseline.same_fiscal.ne(baseline.strict).any() or not baseline.loc[baseline.strict, "standardized_fiscal"].all():
        raise ValueError("The audit does not recover the canonical same-fiscal sample.")
    baseline["joint_available"] = True
    baseline["standardized_fiscal_excluded"] = ~baseline.standardized_fiscal
    baseline["extra_issuer_or_sec_gate_excluded"] = baseline.standardized_fiscal & ~baseline.strict
    columns = ["joint_available", "standardized_fiscal", "plus_cik", "plus_sec_period", "strict",
               "standardized_fiscal_excluded", "extra_issuer_or_sec_gate_excluded"]
    audit_summary = baseline.groupby("split", sort=True)[columns].sum().reset_index()
    detailed = baseline.loc[baseline.extra_issuer_or_sec_gate_excluded, [*KEY, "split", "plus_cik", "plus_sec_period"]]
    with output_directory(destination) as out:
        audit_summary.to_csv(out / "coverage.csv", index=False)
        detailed.to_csv(out / "additional_gate_exclusions.csv", index=False)
        write_json(out / "manifest.json", {
            "stage": "feature_v2_same_fiscal_scope_audit",
            "source_scope": "same-fiscal sensitivity only; identical denominator and source-specific lag gates retained",
            "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "trace_sha256": {path.name: file_sha256(path) for path in paths},
            "source_code_sha256": file_sha256(Path(__file__)),
            "output_sha256": {path.name: file_sha256(path) for path in out.iterdir()},
        })
    return audit_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=BASE / "prepared")
    parser.add_argument("--fundamental", type=Path, default=Path("results/fundamental_features_v04"))
    parser.add_argument("--out", type=Path, default=BASE / "vintage_matching_sensitivity")
    args = parser.parse_args(argv)
    print(audit(args.prepared, args.fundamental, args.out).to_string(index=False))


if __name__ == "__main__":
    main()
