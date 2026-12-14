"""Verify frozen training and development rows without fitting or predicting."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import pandas as pd

from portfolio_fe.config import load_config
from portfolio_fe.data import file_sha256, identify_tables
from portfolio_fe.features import FEATURES
from portfolio_fe.models import FitTrace, _refit_rows, _sample_fingerprint, _validate_ranked, _validated_panel
from portfolio_fe.pipeline import read_json, verify_artifacts
from portfolio_fe.returns import build_schedule
from portfolio_fe.valuation_validation import COLUMNS

from .leakage import (
    LABEL_COLUMNS, SIGNAL_COLUMNS, attach_ordinary_outcomes, audit_maturity_dates, read_panel, valuation_features,
)
from .manifests import ARCHIVES, FUNDAMENTALS, R1, R1_SHA256


def check(condition, message):
    if not condition:
        raise ValueError(message)


def archive_evidence(root, schedule, panels, config):
    rows = []
    for name, archive in ARCHIVES.items():
        tuned = root / archive.tuned
        selection = tuned / "manifest.json"
        check(file_sha256(selection) == archive.selection_sha256, f"Changed selection manifest: {name}")
        manifest = read_json(selection)
        verify_artifacts(tuned, manifest.get("artifact_sha256", {}))
        predictions_hash = file_sha256(tuned / "predictions.csv")
        check(predictions_hash == manifest["predictions_sha256"], f"Changed validation predictions: {name}")
        panel = panels[name == "ordinary_valuation"]
        initial, validate = (panel.loc[panel.split.eq(split)] for split in ("train", "validation"))
        cutoff = pd.Timestamp(config.final_fit_date)
        for model in archive.ids:
            features = COLUMNS if model in {"V4", "V5", "V6"} else FEATURES
            _validated_panel(panel, features, schedule=schedule)
            trace = FitTrace()
            _refit_rows(initial, config.train_start, config.initial_train_end,
                        pd.Timestamp(config.initial_fit_date), model, "initial", trace)
            _validate_ranked(validate)
            forecast = validate.loc[validate.eligible]
            scored = forecast.loc[forecast.target_rank.notna() & forecast.label_known_date.le(cutoff)
                                  & forecast.rank_known_date.le(cutoff)]
            observed = {key: trace.audit[0][key] for key in ("training_rows", "training_months", "sample_sha256")}
            observed.update(validation_prediction_rows=len(forecast), validation_scoring_rows=len(scored),
                            validation_months=scored.signal_date.nunique(),
                            validation_sample_sha256=_sample_fingerprint(scored),
                            validation_prediction_sample_sha256=_sample_fingerprint(forecast))
            saved = pd.read_csv(tuned / "fit_audit.csv").set_index("model_id").loc[model]
            for field, expected in observed.items():
                check(saved[field] == expected, f"{model}: unchanged-development check failed for {field}")
            rows.append({"model_id": model, "predictions_artifact_sha256": predictions_hash, **observed})
    return rows


def development_value_dates(raw, handoff, original_path, config):
    """Measure the dated reference metadata with development outcomes only."""
    columns = ["permno", "delistingdt", "delnextdt"]
    original = pd.read_csv(original_path, usecols=columns, parse_dates=columns[1:])
    prices = handoff.loc[handoff.delpaymenttype.eq("PRCF") & handoff.delret.notna()]
    prices = prices.merge(original, on=["permno", "delistingdt"], how="left", validate="one_to_one")
    candidates = raw.loc[raw.eligible & raw.target_rank.notna(), [
        "permno", "signal_date", "entry_date", "exit_date", "exit_executable", "label_known_date", "rank_known_date",
    ]].merge(prices, on="permno", how="inner", validate="many_to_many")
    overlaps = (candidates.delistingdt.le(candidates.exit_date)
                & candidates.deldlydt.gt(candidates.entry_date)
                & (candidates.deldlydt.le(candidates.exit_date) | ~candidates.exit_executable))
    deferred = candidates.loc[overlaps & candidates.delnextdt.gt(candidates.label_known_date)]
    contingent_cutoff = pd.Series(pd.Timestamp(config.final_fit_date), index=deferred.index)
    is_initial = deferred.signal_date.dt.to_period("M").le(config.initial_train_end)
    contingent_cutoff = contingent_cutoff.mask(is_initial, pd.Timestamp(config.initial_fit_date))
    crossing = deferred.loc[deferred.rank_known_date.le(contingent_cutoff)
                            & deferred.delnextdt.gt(contingent_cutoff)]
    check(crossing.empty, "Dated PRCF evidence changes the archived eligibility. Revalidation is required.")
    return {
        "dated_prcf_events": int(prices.delnextdt.notna().sum()),
        "development_rows_with_later_prcf_value_date_if_imported": len(deferred),
        "development_cutoff_crossings_if_imported": len(crossing),
        "normalized_handoff_has_dated_label_source": bool({"delnextdt", "label_value_known_date"} & set(handoff)),
    }


def audit(root):
    config = load_config(root / "configs/study.toml")
    tables = identify_tables(root / "handoff_xinshu/data")
    benchmark = pd.read_csv(tables["benchmark_daily"], usecols=["date"], parse_dates=["date"])
    schedule = build_schedule(benchmark, config.train_start, config.test_end, require_exchange_sessions=True)
    prepared = root / R1
    manifest = prepared / "manifest.json"
    check(file_sha256(manifest) == R1_SHA256, "The frozen r1 manifest changed")
    files = read_json(manifest)["artifact_sha256"]
    verify_artifacts(prepared, {name: files[name] for name in ("panel_full.csv", "schedule.csv")})
    archived = pd.read_csv(prepared / "schedule.csv", parse_dates=list(schedule.columns))
    pd.testing.assert_frame_equal(schedule, archived)
    panel_path = prepared / "panel_full.csv"
    raw = read_panel(panel_path, [*SIGNAL_COLUMNS, *LABEL_COLUMNS], last_signal_month=config.validation_end)
    ordinary_prep = root / ARCHIVES["ordinary_valuation"].prepared
    ordinary_manifest = ordinary_prep / "manifest.json"
    check(file_sha256(ordinary_manifest) == ARCHIVES["ordinary_valuation"].prepared_sha256,
          "The frozen valuation manifest changed")
    v = read_json(ordinary_manifest)
    verify_artifacts(ordinary_prep, {"panel_valuation.csv": v["artifact_sha256"]["panel_valuation.csv"]})
    ordinary = read_panel(ordinary_prep / "panel_valuation.csv", [
        *SIGNAL_COLUMNS, *LABEL_COLUMNS, "bm_z", "ep_z",
    ], last_signal_month=config.validation_end)
    sample_records = archive_evidence(root, schedule, {False: raw, True: ordinary}, config)

    # This pass reads calendar metadata for the full history and omits return and rank values.
    dates = read_panel(panel_path, [*schedule.columns, "permno", "eligible", "label_known_date", "rank_known_date"])
    windows = audit_maturity_dates(dates, schedule, config)
    archived_windows = pd.read_csv(root / "results/pre_oos_audit_v04/Leakage_Training_Windows.csv")
    for item in windows:
        archived_window = archived_windows.loc[
            archived_windows.stage.eq(item["stage"]) & archived_windows.pool.eq("raw"),
        ].iloc[0]
        for field in ("mature_rows", "mature_months", "key_sha256"):
            check(archived_window[field] == item[field], f"Archive sample changed: {item['stage']} {field}")

    # Restore the already approved 2015-12 rows for a final-eligibility fingerprint only.
    proxy_path = root / v["valuation_input"]
    check(file_sha256(proxy_path) == v["upstream_sha256"][proxy_path.name], "Ordinary proxy input changed")
    dec = raw.loc[raw.signal_date.dt.to_period("M").eq(pd.Period("2015-12"))]
    proxy_columns = ["signal_date", "permno", "gvkey", "fiscal_period_end", "public_date", "available_date", "bm", "ep"]
    proxy_dates = ["signal_date", "fiscal_period_end", "public_date", "available_date"]
    with gzip.open(proxy_path, mode="rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        proxy = pd.DataFrame.from_records(
            ({name: row[name] for name in proxy_columns} for row in reader if row["signal_date"].startswith("2015-12")),
            columns=proxy_columns,
        ).replace("", pd.NA)
    proxy["permno"] = proxy.permno.astype("int64")
    proxy["gvkey"] = proxy.gvkey.astype("string")
    proxy[["bm", "ep"]] = proxy[["bm", "ep"]].apply(pd.to_numeric, errors="raise")
    proxy[proxy_dates] = proxy[proxy_dates].apply(pd.to_datetime, format="%Y-%m-%d")
    features = valuation_features(dec[SIGNAL_COLUMNS], proxy,
                                  pd.DatetimeIndex(benchmark.date), config)
    december = attach_ordinary_outcomes(features, dec)
    final_ordinary = _validated_panel(pd.concat([ordinary, december], ignore_index=True), COLUMNS, schedule=schedule)
    trace = FitTrace()
    _refit_rows(final_ordinary, config.train_start, config.validation_end, pd.Timestamp(config.final_fit_date),
                "V", "final", trace)
    expected = archived_windows.loc[archived_windows.pool.eq("ordinary")].iloc[0]
    check(trace.audit[0]["training_rows"] == expected.mature_rows
          and trace.audit[0]["sample_sha256"] == expected.key_sha256, "Ordinary final eligibility changed")

    event_path = tables["delisting_events"]
    handoff_events = pd.read_csv(event_path, parse_dates=["delistingdt", "deldlydt"])
    original, = root.glob("Team_2-T1*/**/crsp_delistings_2004_2025.csv.gz")
    return {"archive_models": sample_records, "verified_signal_months": len(schedule),
            "formal_eligibility_metadata": windows + [trace.audit[0]],
            "delisting_value_dates": development_value_dates(raw, handoff_events, original, config)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.root)
    with args.out.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=str)
        file.write("\n")


if __name__ == "__main__":
    main()
