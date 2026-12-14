"""Rebuild report tables and figures from frozen ledgers or publishable aggregates."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
AUDIT = PROJECT / "results/final_submission_audit_06_v04"
AGGREGATES = Path(__file__).resolve().parent / "aggregate_inputs"
CORE_HOME = Path("core")
E_HOME = Path("engineered")
EW_HOME = Path("ew")

# Only model-, portfolio-, and month-level values enter the distributable input.
# The complete authorized replay route also recomputes private diagnostic tables.
PUBLIC_TABLES = {
    CORE_HOME / "Core_Performance.csv": (),
    CORE_HOME / "Core_Rank_IC.csv": (),
    CORE_HOME / "Core_Primary_Pairs.csv": (),
    CORE_HOME / "Core_Decile_Diagnostics.csv": (),
    CORE_HOME / "Core_Verified_NAV.csv": (),
    Path("Core_Matched_Model_Risk_5bps.csv"): (),
    E_HOME / "engineered_rank_ic.csv": (),
    E_HOME / "engineered_and_buffer_pairs.csv": (),
    EW_HOME / "EW_Monthly_Recomputed_06.csv": ("missing_permno",),
    EW_HOME / "EW_Classroom_Pairs_Recomputed_06.csv": (),
    EW_HOME / "EW_Classroom_Benchmarks_Recomputed_06.csv": (),
    EW_HOME / "EW_Continuous_Performance_Recomputed_06.csv": ("first_break_permno",),
    EW_HOME / "EW_Continuous_Figure_Data_06.csv": (),
}
FIGURES = {
    CORE_HOME / "Core_Verified_NAV.png",
    Path("Engineered_and_Buffer_Effects_06.png"),
    EW_HOME / "EW_Benchmark_Comparison_06.png",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_audit_source(name, relative):
    spec = importlib.util.spec_from_file_location(name, AUDIT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def public_table(path, dropped):
    report = read_table(path).drop(columns=list(dropped))
    if {"permno", "first_break_permno", "missing_permno", "prediction", "forward_return"} & set(report):
        raise ValueError(f"Security-level columns in report table {path.name}")
    return report


def make_aggregate_snapshot(audit, out):
    """Record the independently audited public tables for aggregate-only use."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Aggregate destination is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for relative, dropped in PUBLIC_TABLES.items():
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        public_table(audit / relative, dropped).to_csv(destination, index=False, lineterminator="\n")
        tables[relative.as_posix()] = {
            "sha256": digest(destination),
            "reference_sha256": digest(audit / relative),
            "bytes": destination.stat().st_size,
            "columns_removed": list(dropped),
        }
    manifest = {
        "source": "06 independent final submission audit, 2026-12-11",
        "public_tables": tables,
        "reference_figure_sha256": {
            path.as_posix(): digest(audit / path) for path in sorted(FIGURES)
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_aggregate_manifest():
    description = json.loads((AGGREGATES / "manifest.json").read_bytes())
    tables = description["public_tables"]
    if set(tables) != {path.as_posix() for path in PUBLIC_TABLES}:
        raise ValueError("Unexpected aggregate input inventory")
    if set(description["reference_figure_sha256"]) != {path.as_posix() for path in FIGURES}:
        raise ValueError("Unexpected figure reference inventory")
    for relative, entry in tables.items():
        source = AGGREGATES / relative
        if source.stat().st_size != entry["bytes"] or digest(source) != entry["sha256"]:
            raise ValueError(f"Aggregate input digest or size differs: {relative}")
    return description


def run_audit(relative, *options):
    args = [sys.executable, "-B", str(AUDIT / relative), *map(str, options)]
    print(subprocess.list2cmdline(args), flush=True)
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
    subprocess.run(args, cwd=PROJECT, env=env, check=True)


def rebuild_from_frozen(frozen, out):
    run_audit(CORE_HOME / "recompute_core_06.py", "--project", frozen, "--output", out / CORE_HOME)
    run_audit("rebuild_core_matched_risk.py", "--root", frozen, "--out", out / "Core_Matched_Model_Risk_5bps.csv")
    run_audit(E_HOME / "recompute_engineered_06.py", "--root", frozen, "--output", out / E_HOME)
    # The archived auditor receives its explicit roots in this isolated report process.
    ew = import_audit_source("submission_ew_audit", EW_HOME / "rebuild_ew.py")
    ew.ROOT, ew.OUT = frozen, out / EW_HOME
    ew.ARCHIVE = frozen / "results/formal_oos_v04/core_03/replay_research_v2_equal"
    ew.EW = frozen / "results/ew_monthly_repair_v04"
    ew.OUT.mkdir()
    ew.main()
    run_audit("plot_extension_pairs.py", "--audit-dir", out)


def records(path):
    """Preserve ISO date strings, with missing numeric cells mapped to None."""
    rows = read_table(path)
    return rows.astype(object).where(rows.notna(), None).to_dict("records")


def rebuild_from_aggregates(out):
    for relative in PUBLIC_TABLES:
        destination = out / relative
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(AGGREGATES / relative, destination)
    core = import_audit_source("submission_core_audit", CORE_HOME / "recompute_core_06.py")
    nav = pd.read_csv(out / CORE_HOME / "Core_Verified_NAV.csv", parse_dates=["date"], float_precision="round_trip")
    core.plot_nav(nav, out / CORE_HOME / "Core_Verified_NAV.png")
    ew = import_audit_source("submission_ew_audit", EW_HOME / "rebuild_ew.py")
    ew.OUT = out / EW_HOME
    ew.plot(
        records(ew.OUT / "EW_Monthly_Recomputed_06.csv"),
        records(ew.OUT / "EW_Continuous_Figure_Data_06.csv"),
        records(ew.OUT / "EW_Classroom_Benchmarks_Recomputed_06.csv"),
    )
    run_audit("plot_extension_pairs.py", "--audit-dir", out)


def verify_tables_and_figures(out, manifest, aggregate_only):
    tables = {}
    for path, dropped in PUBLIC_TABLES.items():
        actual_path = out / path
        actual = read_table(actual_path) if aggregate_only else public_table(actual_path, dropped)
        expected = read_table(AGGREGATES / path)
        pd.testing.assert_frame_equal(
            actual, expected, check_dtype=False, rtol=2e-10, atol=2e-12,
            obj=path.as_posix(),
        )
        tables[path.as_posix()] = {
            "rows": len(actual),
            "columns_compared": len(actual.columns),
            "output_sha256": digest(actual_path),
            "values_and_row_order_match": True,
        }

    performance = read_table(out / CORE_HOME / "Core_Performance.csv")
    daily_ew_stats = read_table(out / EW_HOME / "EW_Continuous_Performance_Recomputed_06.csv")
    if not performance.loc[performance.model_id.eq("SP500_TR"), "ir_sp500"].isna().all():
        raise ValueError("S&P 500 TR information ratio relative to itself must be N/A.")
    if daily_ew_stats.loc[daily_ew_stats.series.eq("RF"), "sharpe"].notna().any():
        raise ValueError("Risk-free Sharpe relative to itself must be N/A.")

    figures = {}
    for path in sorted(FIGURES):
        actual = digest(out / path)
        expected = manifest["reference_figure_sha256"][path.as_posix()]
        # Matplotlib's encoded PNG may depend on the installed binary and fonts.
        image = read_png(out / path)
        figures[path.as_posix()] = {
            "image_dimensions_px": list(image.shape[:2][::-1]),
            "output_sha256": actual,
            "reference_sha256": expected,
            "bytes_match_reference": actual == expected,
            "plotted_table_values_and_row_order_match": True,
        }
    return {"tables": tables, "figures": figures}


def read_png(path):
    from matplotlib.image import imread

    image = imread(path)
    if image.ndim != 3 or image.shape[-1] not in (3, 4) or min(image.shape[:2]) < 480:
        raise ValueError(f"Invalid report image {path}")
    if not np.isfinite(image).all() or float(image[..., :3].std()) == 0.0:
        raise ValueError(f"Blank or non-finite report image {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frozen-root", type=Path, help="Authorized, read-only project-shaped mount.")
    source.add_argument("--aggregate-only", action="store_true", help="Render from distributable table inputs.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty report output directory.")
    opts = parser.parse_args()
    out = opts.out.resolve()
    frozen = opts.frozen_root.resolve() if opts.frozen_root else None
    if frozen and (not frozen.is_dir() or out.is_relative_to(frozen)):
        parser.error("Give an existing frozen root and keep report output outside that root.")
    if out.is_relative_to(AGGREGATES) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("Report output must be empty and separate from the aggregate inputs.")
    bindings = read_aggregate_manifest()
    out.mkdir(parents=True, exist_ok=True)
    if opts.aggregate_only:
        rebuild_from_aggregates(out)
    else:
        rebuild_from_frozen(frozen, out)
    checks = verify_tables_and_figures(out, bindings, opts.aggregate_only)
    report = {
        "mode": "aggregate_only" if opts.aggregate_only else "frozen_read_only_recomputation",
        "aggregate_manifest_sha256": digest(AGGREGATES / "manifest.json"),
        "formal_fit_predict_score_replay_executed": False,
        **checks,
    }
    (out / "Report_Reproduction_Checks.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    png_match = sum(row["bytes_match_reference"] for row in checks["figures"].values())
    print(f"{len(checks['tables'])} report tables match; {png_match}/{len(checks['figures'])} figure SHA-256 digests match.")


if __name__ == "__main__":
    main()
