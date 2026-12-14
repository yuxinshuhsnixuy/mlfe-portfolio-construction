"""Build the frozen Engineered 8 tables without opening r1 outcome fields."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from portfolio_fe.config import StudyConfig
from portfolio_fe.data import file_sha256, identify_tables
from portfolio_fe.factor_engineering_daily import BENCHMARK_COLUMNS, DAILY_COLUMNS, MAX_LOOKBACK, build_daily_candidates
from portfolio_fe.factor_engineering_study import _hash_keys, _market_input
from portfolio_fe.factor_engineering_transforms import construct_engineered_exposures, final_feature_frame
from portfolio_fe.features import FEATURES
from portfolio_fe.pipeline import output_directory, read_json, verify_artifacts


R1 = ROOT / "results/real_data_prepared_v04_r1"
ARCHIVE = ROOT / "results/factor_engineering_v04"
FREEZE = ARCHIVE / "screening/frozen_features.json"
RELEASE = ARCHIVE / "final/manifest.json"
TUNE = ROOT / "results/engineered_validation_v04/tune/manifest.json"
ADDENDUM = ROOT / "OOS_Engineered_Buffer_Snapshot_Addendum.md"
OLD_EXPORT = "features/engineered_features_train_validation.csv"
KEY = ["signal_date", "permno"]
CALENDAR = ["signal_date", "entry_date", "exit_date"]
PANEL_COLS = [*KEY, *CALENDAR[1:], "split", "eligible", "exclusion_reason", "ff12", "signal_market_cap_usd",
              *[f"raw_{name}" for name in FEATURES]]


def read_signals(config):
    panel = pd.read_csv(R1 / "panel_full.csv", usecols=PANEL_COLS, parse_dates=CALENDAR,
                        keep_default_na=False, na_values=[""], float_precision="round_trip")
    panel["signal_month"] = panel.signal_date.dt.to_period("M")
    panel = panel.loc[panel.signal_month.between(config.train_start, config.test_end)
                      & panel.signal_month.ne("2019-12")].sort_values(KEY, ignore_index=True)
    if (panel[KEY].isna().any().any() or panel.duplicated(KEY).any()
            or not pd.api.types.is_bool_dtype(panel.eligible) or panel.eligible.isna().any()):
        raise ValueError("Invalid signal-time panel keys or eligible flags")
    schedule = pd.read_csv(R1 / "schedule.csv", usecols=CALENDAR, parse_dates=CALENDAR)
    expected = schedule.loc[schedule.signal_date.isin(panel.signal_date)].sort_values("signal_date", ignore_index=True)
    actual = panel[CALENDAR].drop_duplicates().reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected[CALENDAR])
    if not (actual.signal_date.lt(actual.entry_date) & actual.entry_date.lt(actual.exit_date)).all():
        raise ValueError("Holding intervals are not ordered")
    return panel, actual


def provenance():
    frozen, release, prepared, tune = map(read_json, (FREEZE, RELEASE, R1 / "manifest.json", TUNE))
    original = frozen["inputs"]
    bindings = {R1 / "manifest.json": original["prepared_manifest_sha256"],
                R1 / "panel_full.csv": original["panel_sha256"], R1 / "schedule.csv": original["schedule_sha256"],
                ARCHIVE / "Factor_Engineering_Research_Plan.md": original["research_plan_sha256"],
                FREEZE: release["frozen_features_sha256"], ARCHIVE / "final" / OLD_EXPORT: release["artifacts_sha256"][OLD_EXPORT]}
    bindings.update({ROOT / "portfolio_fe" / name: value for name, value in frozen["formula_sha256"].items()})
    bindings[ROOT / "portfolio_fe/features.py"] = tune["runtime"]["source_sha256"]["features.py"]
    bindings[ROOT / "portfolio_fe/factor_engineering_study.py"] = frozen["formula_sha256"]["factor_engineering_study.py"]
    market = identify_tables(ROOT / "handoff_xinshu/data")
    bindings.update({market[name]: digest for name, digest in original["handoff_sha256"].items()})
    for path, digest in bindings.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen file does not match its archive: {path}")
    verify_artifacts(ARCHIVE / "screening", frozen["screening_sha256"])
    if (release["inputs"] != original or frozen["scope"] != "initial_train_only"
            or frozen["model_input_order"] != [f"eng_{name}" for name in frozen["selected"]]
            or frozen["model_input_order"] != release["model_input_order"] or frozen["model_input_order"] != tune["features"]
            or len(frozen["selected"]) != 8 or not tune["validation_only"]):
        raise ValueError("Feature ordering, selection or archive scope disagrees")
    config = StudyConfig.from_dict(prepared["config"])
    if list(config.winsor_limits) != frozen["preprocessing"]["winsor_limits"] or not frozen["preprocessing"]["population_z_score"]:
        raise ValueError("The prepared winsorization does not match the frozen preprocessing")
    for path in (ADDENDUM, RELEASE, TUNE, Path(__file__).resolve()):
        bindings[path] = file_sha256(path)
    return frozen, release, config, market, bindings


def date_bounds(panel, calendar):
    first, last = panel.signal_date.min(), panel.signal_date.max()
    pos = max(0, int(calendar.date.searchsorted(first)) - MAX_LOOKBACK + 1)
    return calendar.date.iloc[pos], last


def feature_frame(panel, market, calendar, config, frozen):
    panel = panel.reset_index(drop=True)
    first, last = date_bounds(panel, calendar)
    daily = market.loc[market.date.between(first, last) & market.permno.isin(panel.permno)]
    market_calendar = calendar.loc[calendar.date.between(first, last)].reset_index(drop=True)
    daily_features = build_daily_candidates(daily, market_calendar, panel[KEY])
    pd.testing.assert_frame_equal(daily_features[KEY], panel[KEY], check_dtype=False)
    exposures_input = panel.merge(daily_features, on=KEY, how="left", validate="1:1", sort=False)
    exposures = construct_engineered_exposures(exposures_input, config.minimum_peers)
    return final_feature_frame(exposures, exposures_input, frozen["selected"], config.winsor_limits)


def compare_tables(old, new, columns):
    if old.columns.tolist() != new.columns.tolist():
        raise ValueError("Feature export column order differs")
    plain = list(new.columns.difference(columns, sort=False))
    left = old.sort_values(KEY, ignore_index=True)
    right = new.sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(left[plain].fillna(""), right[plain].fillna(""), check_dtype=False)
    errors = []
    for name in columns:
        a, b = left[name].to_numpy(float), right[name].to_numpy(float)
        present = np.isfinite(a)
        if not np.array_equal(np.isnan(a), np.isnan(b)) or not np.allclose(a, b, atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError(f"Numerical or missingness difference above tolerance: {name}")
        errors.append({"feature": name, "finite_rows": int(present.sum()), "missing_rows": int(np.isnan(a).sum()),
                       "exact_finite_values": int((a[present] == b[present]).sum()),
                       "max_abs_difference": float(np.max(np.abs(a[present] - b[present]), initial=0))})
    return errors


def audit_coverage(exports, panels, frozen):
    coverage, monthly, missing, losses = [], [], [], []
    for window, data in exports.items():
        p = panels[window].set_index(KEY)
        joined = data.set_index(KEY).join(p[["eligible"]], how="left", validate="1:1").reset_index()
        eligibility = joined.engineered_eligible
        if (joined.eligible.isna().any() or (eligibility & ~joined.eligible).any()
                or not np.isfinite(joined.loc[eligibility, frozen["model_input_order"]]).all().all()
                or not joined.loc[~eligibility, frozen["model_input_order"]].isna().all().all()):
            raise ValueError(f"Invalid eligibility or scaled values in {window}")
        for date, month in joined.groupby("signal_date", sort=True):
            n_raw, n_eng = int(month.eligible.sum()), int(month.engineered_eligible.sum())
            monthly.append(dict(window=window, signal_date=date, r1_rows=len(month), r1_eligible=n_raw,
                                engineered_eligible=n_eng, raw_eligible_lost=n_raw-n_eng,
                                raw_eligible_key_sha256=_hash_keys(month.loc[month.eligible]),
                                engineered_eligible_key_sha256=_hash_keys(month.loc[month.engineered_eligible])))
        subset = joined.loc[joined.eligible & ~eligibility, [*KEY, "exclusion_reason"]].copy()
        subset.insert(0, "window", window)
        losses.append(subset)
        n_raw, n_eng = int(joined.eligible.sum()), int(eligibility.sum())
        coverage.append(dict(window=window, first_signal=joined.signal_date.min(), last_signal=joined.signal_date.max(),
                             signal_months=joined.signal_date.nunique(), r1_rows=len(joined), r1_eligible=n_raw,
                             engineered_eligible=n_eng, raw_eligible_lost=n_raw-n_eng,
                             eligible_coverage=n_eng/n_raw, all_key_sha256=_hash_keys(joined),
                             raw_eligible_key_sha256=_hash_keys(joined.loc[joined.eligible]),
                             engineered_eligible_key_sha256=_hash_keys(joined.loc[eligibility])))
        for name in frozen["selected"]:
            raw_nan = joined[f"eng_raw_{name}"].isna()
            for cohort, mask in (("all_r1_keys", pd.Series(True, index=joined.index)), ("r1_eligible", joined.eligible)):
                n, count = int(mask.sum()), int((raw_nan & mask).sum())
                missing.append(dict(window=window, cohort=cohort, feature=f"eng_{name}", n=n,
                                    raw_missing=count, raw_missing_share=count/n))
    return (pd.DataFrame(coverage), pd.DataFrame(monthly), pd.DataFrame(missing), pd.concat(losses, ignore_index=True))


def write_csv(path, frame):
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.17g")


def build(out):
    frozen, release, config, source, bindings = provenance()
    panel, schedule = read_signals(config)
    windows = {
        "initial_train": (config.train_start, config.initial_train_end, "train"),
        "bridge_2015_12": ("2015-12", "2015-12", "embargo"),
        "validation": (config.validation_start, config.validation_end, "validation"),
        "official_feature_only": (config.test_start, config.test_end, "test"),
    }
    panels = {}
    for name, (start, end, split) in windows.items():
        subset = panel.loc[panel.signal_month.between(start, end)].reset_index(drop=True)
        months = pd.PeriodIndex(subset.signal_month.unique())
        if not (months.equals(pd.period_range(start, end, freq="M")) and subset.split.eq(split).all()):
            raise ValueError(f"Incorrect source window: {name} ({subset.split.unique()})")
        panels[name] = subset
    old_window = pd.concat([panels["initial_train"], panels["validation"]], ignore_index=True)
    last = panel.signal_date.max().strftime("%Y-%m-%d")
    calendar = _market_input(source["benchmark_daily"], BENCHMARK_COLUMNS, "1900-01-01", last).sort_values("date", ignore_index=True)
    first, _ = date_bounds(panel, calendar)
    daily = _market_input(source["daily_market"], DAILY_COLUMNS, first.strftime("%Y-%m-%d"), last, set(panel.permno))

    print("Rebuilding frozen initial train and validation", flush=True)
    original = feature_frame(old_window, daily, calendar, config, frozen)
    archived = pd.read_csv(ARCHIVE / "final" / OLD_EXPORT, parse_dates=["signal_date"], float_precision="round_trip")
    columns = [*[f"eng_raw_{name}" for name in frozen["selected"]], *frozen["model_input_order"]]
    errors = compare_tables(archived, original, columns)
    exports = {name: original.loc[original.signal_date.isin(panels[name].signal_date)].reset_index(drop=True)
               for name in ("initial_train", "validation")}
    for name in ("bridge_2015_12", "official_feature_only"):
        print(f"Building {name}", flush=True)
        exports[name] = feature_frame(panels[name], daily, calendar, config, frozen)
    final = pd.concat([exports[name] for name in ("initial_train", "bridge_2015_12", "validation")], ignore_index=True)
    outputs = {**exports, "final_train_candidate": final}
    panels["final_train_candidate"] = pd.concat([panels[name] for name in ("initial_train", "bridge_2015_12", "validation")], ignore_index=True)
    coverage, monthly, missing, losses = audit_coverage(outputs, panels, frozen)

    # Independently rebuild the first formal cross section using physical input prefixes.
    first_test = panels["official_feature_only"].signal_date.min()
    test_prefix = panels["official_feature_only"].loc[lambda p: p.signal_date.eq(first_test)].reset_index(drop=True)
    rebuilt = feature_frame(test_prefix, daily.loc[daily.date.le(first_test)], calendar.loc[calendar.date.le(first_test)], config, frozen)
    prefix = exports["official_feature_only"].loc[lambda p: p.signal_date.eq(first_test)].reset_index(drop=True)
    prefix_errors = compare_tables(prefix, rebuilt, columns)
    if len(outputs["official_feature_only"].signal_date.unique()) != 70:
        raise ValueError("The formal feature release must contain 70 signal months")

    with output_directory(out / "features") as stage:
        write_csv(stage / "engineered_features_reproduced_train_validation.csv", original)
        write_csv(stage / "engineered_features_2015_12.csv", exports["bridge_2015_12"])
        write_csv(stage / "engineered_features_final_train.csv", final)
        write_csv(stage / "engineered_features_oos_70_months.csv", exports["official_feature_only"])
        write_csv(stage / "engineered_oos_schedule.csv", schedule.loc[schedule.signal_date.isin(outputs["official_feature_only"].signal_date)])
        for name, data in (("Feature_Coverage_By_Window", coverage), ("Feature_Coverage_By_Month", monthly),
                           ("Feature_Missing_By_Window", missing), ("Engineered_Eligibility_Losses", losses),
                           ("Historical_Reproduction_By_Column", pd.DataFrame(errors)),
                           ("As_Of_Prefix_Reproduction", pd.DataFrame(prefix_errors))):
            write_csv(stage / f"{name}.csv", data)
        replica = file_sha256(stage / "engineered_features_reproduced_train_validation.csv")
        manifest = {
            "scope": "engineered_8_preparation_only",
            "official_outcomes_parsed": False,
            "panel_projection": PANEL_COLS,
            "development_windows": [config.train_start, config.validation_end],
            "candidate_final_fit_cutoff": config.final_fit_date,
            "winsor_limits": list(config.winsor_limits), "minimum_peers": config.minimum_peers,
            "features_in_order": frozen["model_input_order"],
            "archived_rows": len(archived), "historical_export_byte_identical": replica == release["artifacts_sha256"][OLD_EXPORT],
            "historical_max_abs_difference": max(x["max_abs_difference"] for x in errors),
            "as_of_prefix_checked": str(first_test.date()), "as_of_prefix_rows": len(rebuilt),
            "source_sha256": {path.relative_to(ROOT).as_posix(): digest for path, digest in bindings.items()},
            "artifact_sha256": {p.name: file_sha256(p) for p in sorted(stage.glob("*.csv"))},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(coverage[["window", "signal_months", "r1_rows", "r1_eligible", "engineered_eligible", "raw_eligible_lost"]].to_string(index=False))
    print(f"Historical SHA-identical: {manifest['historical_export_byte_identical']}; max diff {manifest['historical_max_abs_difference']:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    build(parser.parse_args().out)
