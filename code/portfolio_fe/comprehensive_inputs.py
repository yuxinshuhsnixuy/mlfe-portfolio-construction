"""Audit and align one development window of the four comprehensive model arms."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256, identify_tables
from .engineered_validation import ENG_FEATURES, FEATURE_FILE, _matrix_hash
from .factor_engineering_study import load_r1_window
from .features import FEATURES, standardize_cross_section
from .fundamental_factors import Settings, next_session
from .fundamental_handoff import FUNDAMENTALS, KEY, VALUATION
from .metrics import HOLDING_KEYS
from .models import _sample_fingerprint, _validate_ranked
from .pipeline import read_frame, read_json, verify_artifacts
from .raw_validation_diagnostics import monthly_risk_free
from .returns import rank_labels
from .valuation_validation import INHERITED, PROXY_FILE, PROXY_POOL, TIMING_LIMITATION, _fingerprints


ORDINARY_COLUMNS = ("bm_z", "ep_z")
FUNDAMENTAL_COLUMNS = tuple(f"{feature}_z" for feature in FUNDAMENTALS)
ORDINARY_MATCHED_COLUMNS = ("ordinary_bm_z", "ordinary_ep_z")
RAW_SOURCE_COLUMNS = {feature: f"raw_{feature}" for feature in FEATURES}
ENGINEERED_SOURCE_COLUMNS = {feature: feature.replace("eng_", "eng_raw_", 1) for feature in ENG_FEATURES}
ORDINARY_SOURCE_COLUMNS = dict(zip(ORDINARY_COLUMNS, VALUATION, strict=True))
SNAPSHOT_SOURCE_COLUMNS = {
    name: f"snapshot_{source}" for name, source in zip(FUNDAMENTAL_COLUMNS, FUNDAMENTALS, strict=True)
}
SNAPSHOT_VALUATION_SOURCE_COLUMNS = {
    name: SNAPSHOT_SOURCE_COLUMNS[name] for name in ORDINARY_COLUMNS
}
ORDINARY_MATCHED_SOURCE_COLUMNS = dict(zip(ORDINARY_MATCHED_COLUMNS, VALUATION, strict=True))
MODEL_INPUTS = {
    "A": (*FEATURES, *ORDINARY_COLUMNS),
    "B": (*ENG_FEATURES, *ORDINARY_COLUMNS),
    "C": (*FEATURES, *FUNDAMENTAL_COLUMNS),
    "D": (*ENG_FEATURES, *FUNDAMENTAL_COLUMNS),
}
SUPPLEMENT_INPUTS = {
    "R1": FEATURES,
    "S2": (*FEATURES, *ORDINARY_COLUMNS),
    "F2": (*FEATURES, *ORDINARY_COLUMNS),
    "F5": (*FEATURES, *FUNDAMENTAL_COLUMNS),
    "O2M": (*FEATURES, *ORDINARY_MATCHED_COLUMNS),
    "S2M": (*FEATURES, *ORDINARY_COLUMNS),
}
ARM_FEATURES = {**MODEL_INPUTS, **SUPPLEMENT_INPUTS}

ORDINARY_SOURCE = "compustat_sec_proxy_ex_post_amounts"
SNAPSHOT_SOURCE = "snapshot_exploratory"
SNAPSHOT_LIMITATION = (
    "Historical release dates, report basis and source authorization are not independently "
    "confirmed. Use as a local exploratory, conservatively lagged Snapshot proxy."
)
SNAPSHOT_EXPOSURES = "fundamental_features_monthly.csv.gz"
SNAPSHOT_VALUATION = "valuation_monthly.csv.gz"
SNAPSHOT_TRACE = "fundamental_quarter_provenance.csv.gz"
ORDINARY_TRACE = "compustat_sec_proxy_quarter_provenance.csv.gz"
RELEASE_POOLS = {
    "A": PROXY_POOL, "B": PROXY_POOL, "C": "raw_plus_five_snapshot_proxy",
    "D": "engineered_plus_five_snapshot_proxy", "R1": "raw_full_reference",
    "S2": "snapshot_bm_ep_proxy", "F2": "raw_plus_five_snapshot_proxy",
    "F5": "raw_plus_five_snapshot_proxy",
}
BASE_DATES = ("fiscal_period_end", "public_date", "available_date")
SNAPSHOT_DATES = ("pointdate", "snapshot_available_date", "version_evidence_date", "latest_component_available_date")
TIMINGS = ("entry_date", "exit_date", "label_known_date", "rank_known_date")
SOURCE_CONTEXT = ("split", "signal_market_cap_usd", "ff12")


@dataclass(frozen=True)
class ComprehensiveInputs:
    window: str
    config: StudyConfig
    schedule: pd.DataFrame
    rf: pd.DataFrame
    panels: dict[str, pd.DataFrame]
    features_by_arm: dict[str, tuple[str, ...]]
    raw_frames: dict[str, pd.DataFrame]
    coverage_frames: dict[str, pd.DataFrame]
    samples: pd.DataFrame
    coverage: pd.DataFrame
    source_coverage: pd.DataFrame
    source_audit: pd.DataFrame
    inputs_sha256: dict[str, str]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _scope(config, window):
    if window == "train":
        return config.train_start, config.initial_train_end, pd.Timestamp(config.initial_fit_date)
    if window == "validation":
        return config.validation_start, config.validation_end, pd.Timestamp(config.final_fit_date)
    raise ValueError("Only a single train or validation window may be loaded.")


def _window_csv(path, start, end, *, ordered=False):
    """Select records by their leading date key before parsing any data fields."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        header = source.readline()
        keys = header.split(",", 2)[:2]
        _require(set(keys) == set(KEY), f"Expected leading stock-month keys in {path}.")
        date_position = keys.index("signal_date")
        records = [header]
        previous = ""
        for line in source:
            signal = line.split(",", date_position + 1)[date_position]
            if ordered:
                if signal < previous:
                    raise ValueError(f"Expected ordered signal dates in {path}.")
                previous = signal
                if signal[:7] > end:
                    break
            if start <= signal[:7] <= end:
                records.append(line)
    frame = pd.read_csv(StringIO("".join(records)), keep_default_na=False, na_values=[""],
                        float_precision="round_trip", dtype={"gvkey": "string"})
    for name in ("signal_date", *TIMINGS, *BASE_DATES, *SNAPSHOT_DATES):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d")
    _require(not frame.empty and not frame[KEY].isna().any().any() and not frame.duplicated(KEY).any(),
             f"Missing or duplicate development keys in {path}.")
    return frame.sort_values(KEY, ignore_index=True)


def _archive_paths(root):
    results = root / "results"
    return {
        "r1": results / "real_data_prepared_v04_r1",
        "ordinary": results / "valuation_validation_v04" / "prepared",
        "ordinary_engineered": results / "engineered_valuation_validation_v04" / "prepared",
        "snapshot": results / "fundamental_features_v04",
        "engineering": results / "factor_engineering_v04",
        "rf_diagnostics": results / "raw_models_validation_v04" / "diagnostics",
        "handoff": root / "handoff_xinshu" / "data",
    }


def _verify_archives(paths):
    r1_path = paths["r1"] / "manifest.json"
    ordinary_path = paths["ordinary"] / "manifest.json"
    ordinary_engineered_path = paths["ordinary_engineered"] / "manifest.json"
    snapshot_build = paths["snapshot"] / "fundamental_build_manifest.json"
    ordinary_build = paths["snapshot"] / "compustat_sec_proxy_build_manifest.json"
    pair_path = paths["snapshot"] / "model_pair_manifest.json"
    pair_sample = paths["snapshot"] / "model_pair_sample_audit.csv"
    final = paths["engineering"] / "final" / "manifest.json"
    freeze = paths["engineering"] / "screening" / "frozen_features.json"
    raw_diagnostics = paths["rf_diagnostics"] / "manifest.json"
    archive_files = {
        "r1_manifest": r1_path, "ordinary_prepared_manifest": ordinary_path,
        "ordinary_engineered_prepared_manifest": ordinary_engineered_path,
        "snapshot_build_manifest": snapshot_build, "ordinary_source_build_manifest": ordinary_build,
        "fundamental_pair_manifest": pair_path, "fundamental_sample_audit": pair_sample,
        "engineered_release": final, "engineered_freeze": freeze,
        "raw_diagnostics_manifest": raw_diagnostics,
    }
    hashes = {name: file_sha256(path) for name, path in archive_files.items()}
    r1, ordinary, release, snapshot, valuation, engineering, lock, rf = map(
        read_json, (r1_path, ordinary_path, pair_path, snapshot_build, ordinary_build, final, freeze, raw_diagnostics)
    )
    ev = read_json(ordinary_engineered_path)
    config = StudyConfig.from_dict(r1["config"])
    _require(r1["stage"] == "prepare" and bool(r1.get("label_timing_corrections"))
             and config == StudyConfig.from_dict(ordinary["config"])
             and ordinary["validation_only"] is True and ordinary["source"] == PROXY_POOL
             and ordinary["test_outcome_rows_parsed"] == 0 and release["test_outcome_rows_parsed"] == 0
             and release["input_pilot"] is False, "Expected approved development-only r1 and fundamental inputs.")
    r1_artifacts = {name: r1["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")}
    _require(release["prepared_manifest_sha256"] == ordinary["upstream_sha256"]["r1_manifest"]
             == hashes["r1_manifest"] == engineering["inputs"]["prepared_manifest_sha256"]
             == rf["prepared_manifest_sha256"]
             and ordinary["upstream_sha256"]["release_manifest"] == hashes["fundamental_pair_manifest"]
             and release["fundamental_build_manifest_sha256"] == hashes["snapshot_build_manifest"]
             and ordinary["upstream_sha256"]["proxy_build_manifest"] == hashes["ordinary_source_build_manifest"]
             and release["sample_audit_sha256"] == hashes["fundamental_sample_audit"]
             and release["r1_panel_sha256"] == r1_artifacts["panel_full.csv"]
             and release["r1_schedule_sha256"] == r1_artifacts["schedule.csv"],
             "At least one archive disagrees with the frozen r1 or Stage 04 lineage.")
    verify_artifacts(paths["r1"], r1_artifacts)
    ordinary_artifacts = {name: ordinary["artifact_sha256"][name] for name in
                          ("panel_valuation.csv", "schedule.csv", "sample_fingerprints.csv",
                           "model_pair_sample_audit.csv")}
    verify_artifacts(paths["ordinary"], ordinary_artifacts)
    _require(ev["stage"] == "prepare" and ev["source"] == PROXY_POOL and ev["validation_only"]
             and ev["retained_v_eligibility"] and ev["test_outcome_rows_parsed"] == 0
             and StudyConfig.from_dict(ev["config"]) == config
             and tuple(ev["engineered_model_order"]) == ENG_FEATURES
             and ev["source_sha256"]["engineering_release"] == hashes["engineered_release"]
             and ev["source_sha256"]["engineered_freeze"] == hashes["engineered_freeze"]
             and ev["source_sha256"]["engineering_table"] == release["engineered_features_sha256"]
             and ev["source_sha256"][PROXY_FILE] == release["inputs_sha256"][PROXY_FILE],
             "EV archived valuation preparation has inconsistent lineage.")
    ev_artifacts = {name: ev["artifact_sha256"][name] for name in ("panel_valuation.csv", "sample_fingerprints.csv")}
    verify_artifacts(paths["ordinary_engineered"], ev_artifacts)
    extraction = snapshot["snapshot_extract_manifest"]
    _require(extraction["full_scan"] and extraction["crc_verified"], "Snapshot extraction was not fully verified.")
    source_artifacts = dict(release["inputs_sha256"])
    source_artifacts[SNAPSHOT_TRACE] = release["component_lineage_audit"]["snapshot"]["sha256"]
    source_artifacts[ORDINARY_TRACE] = release["component_lineage_audit"][PROXY_POOL]["sha256"]
    for name in (SNAPSHOT_EXPOSURES, SNAPSHOT_VALUATION, SNAPSHOT_TRACE, "fundamental_config.toml"):
        _require(snapshot["outputs_sha256"][name] == source_artifacts[name], f"Snapshot advance digest changed for {name}.")
    for name in (PROXY_FILE, ORDINARY_TRACE):
        _require(ordinary["upstream_sha256"][name] == source_artifacts[name] == valuation["outputs_sha256"][name],
                 f"Ordinary valuation advance digest changed for {name}.")
    verify_artifacts(paths["snapshot"], source_artifacts)
    _require(engineering["stage"] == "locked_engineered_train_validation"
             and engineering["test_signals"] == engineering["models_fit"] == 0
             and engineering["inputs"] == lock["inputs"]
             and engineering["frozen_features_sha256"] == hashes["engineered_freeze"]
             and tuple(engineering["model_input_order"]) == tuple(lock["model_input_order"]) == ENG_FEATURES
             and engineering["artifacts_sha256"][FEATURE_FILE] == release["engineered_features_sha256"],
             "The engineering release does not match the training-only frozen feature design.")
    verify_artifacts(paths["engineering"] / "final", {FEATURE_FILE: release["engineered_features_sha256"]})
    benchmark = identify_tables(paths["handoff"])["benchmark_daily"]
    hashes.update({
        "r1_panel": r1_artifacts["panel_full.csv"], "r1_schedule": r1_artifacts["schedule.csv"],
        "benchmark_daily": file_sha256(benchmark), "engineered_features": release["engineered_features_sha256"],
        "archived_risk_free": rf["artifact_sha256"]["validation_risk_free.csv"],
        **{f"ordinary_{k}": v for k, v in ordinary_artifacts.items()},
        **{f"ordinary_engineered_{k}": v for k, v in ev_artifacts.items()},
        **source_artifacts,
    })
    _require(hashes["benchmark_daily"] == r1["input_sha256"]["benchmark_daily"] == rf["benchmark_sha256"],
             "The normalized benchmark differs from the archived risk-free input.")
    verify_artifacts(paths["rf_diagnostics"], {"validation_risk_free.csv": hashes["archived_risk_free"]})
    return config, benchmark, hashes


def _same_keys(reference, other, name):
    if not other[KEY].equals(reference[KEY]):
        raise ValueError(f"{name} keys disagree with the r1 window.")


def _equal_columns(left, right, names):
    pd.testing.assert_frame_equal(left[list(names)], right[list(names)], check_dtype=False, check_exact=True)


def _verify_dates(source, calendar, age_limit, name, value_columns):
    values = source.loc[:, list(value_columns)]
    _require(not np.isinf(values.to_numpy(dtype=float)).any(), f"{name} has infinite fundamentals.")
    active = source.loc[values.notna().any(axis=1)]
    dates = (
        active.gvkey.str.fullmatch(r"[0-9]{6}", na=False)
        & active.public_date.ge(active.fiscal_period_end)
        & active.available_date.eq(next_session(active.public_date, calendar))
        & active.available_date.le(active.signal_date)
        & (active.signal_date - active.fiscal_period_end).dt.days.between(0, age_limit)
    )
    _require(dates.all(), f"{name} has an identifier, availability date or freshness failure.")
    return active


def _validate_snapshot(frame, raw, calendar, settings):
    active = _verify_dates(frame, calendar, settings.age_days, "Snapshot", FUNDAMENTALS)
    _equal_columns(frame, raw, ("ff12",))
    gates = (
        active.pointdate.ge(active.fiscal_period_end)
        & active.snapshot_available_date.eq(next_session(active.pointdate + pd.offsets.MonthEnd(0), calendar))
        & active.version_evidence_date.ge(active.available_date)
        & active.version_evidence_date.ge(active.snapshot_available_date)
        & active.latest_component_available_date.ge(active.version_evidence_date)
        & active.latest_component_available_date.le(active.signal_date)
    )
    _require(gates.all() and frame.source_version.eq(SNAPSHOT_SOURCE).all(), "A Snapshot vintage fails its date gates.")
    for feature in FUNDAMENTALS:
        _require(frame[f"{feature}_status"].notna().all()
                 and frame[feature].notna().equals(frame[f"{feature}_status"].eq("available")),
                 f"Snapshot {feature} availability status disagrees with its values.")
    gp = frame.loc[frame.gross_profitability.notna(), "ff12"]
    _require(gp.notna().all() and gp.ne(settings.financial_ff12).all(),
             "Snapshot gross profitability must exclude financial and unknown industries.")
    denominator = frame.loc[frame[list(VALUATION)].notna().any(axis=1), "market_equity_usd_m"]
    _require(denominator.gt(0).all() and np.isfinite(denominator).all(), "Invalid Snapshot BM/EP company equity.")


def _validate_bm_ep_trace(path, source, start, end):
    """Validate source ratios against the separately frozen quarterly evidence."""
    fields = [*KEY, "quarter_offset", "used_by", "ceqq", "niq", "market_equity_usd_m", "version_evidence_date"]
    chunks = pd.read_csv(path, usecols=fields, dtype={"signal_date": "string"}, chunksize=100_000,
                         float_precision="round_trip")
    retained = [block.loc[block.signal_date.str[:7].between(start, end)] for block in chunks]
    trace = pd.concat(retained, ignore_index=True)
    trace["signal_date"] = pd.to_datetime(trace.signal_date, format="%Y-%m-%d")
    trace["version_evidence_date"] = pd.to_datetime(trace.version_evidence_date, format="%Y-%m-%d")
    _require(trace.version_evidence_date.le(trace.signal_date).all() and not trace.duplicated(KEY + ["quarter_offset"]).any(),
             f"Invalid as-of evidence or duplicate traced fiscal position in {path.name}.")
    result, denominator = {}, {}
    values = source.set_index(KEY)
    for feature in VALUATION:
        offsets = 1 if feature == "bm" else 4
        mask = trace.used_by.str.contains(rf"(?:^|\|){feature}(?:\||$)", na=False)
        used = trace.loc[mask].set_index(KEY).sort_index()
        counts = used.groupby(level=KEY).agg(lower=("quarter_offset", "min"), upper=("quarter_offset", "max"),
                                             count=("quarter_offset", "size"), caps=("market_equity_usd_m", "nunique"))
        _require((counts.lower.eq(0) & counts.upper.eq(offsets - 1) & counts["count"].eq(offsets)
                  & counts.caps.eq(1)).all(), f"Inconsistent fiscal component or denominator in {path.name}.")
        cap = used.groupby(level=KEY).market_equity_usd_m.first()
        _require(cap.gt(0).all() and np.isfinite(cap).all(), f"Nonpositive or non-finite BM/EP cap in {path.name}.")
        if "market_equity_usd_m" in values:
            pd.testing.assert_series_equal(cap, values.loc[cap.index, "market_equity_usd_m"],
                                           check_exact=False, rtol=1e-13, atol=0, check_names=False)
        amount = used.ceqq if feature == "bm" else used.groupby(level=KEY).niq.sum(min_count=4)
        pd.testing.assert_series_equal(amount / cap, values[feature].dropna(), check_names=False,
                                       check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-13)
        result[f"{feature}_verified_denominators"] = len(cap)
        denominator[feature] = cap
    return result, denominator


def _calendar_and_rf(paths, base, benchmark_path, window):
    date_grid = base[HOLDING_KEYS].drop_duplicates(ignore_index=True)
    benchmark = pd.read_csv(benchmark_path, usecols=["date", "rf_ret"], parse_dates=["date"])
    calendar = pd.DatetimeIndex(benchmark.date)
    _require(calendar.is_unique and calendar.is_monotonic_increasing, "The market calendar is invalid.")
    for folder in ("r1", "ordinary"):
        archived = read_frame(paths[folder] / "schedule.csv")
        subset = archived.loc[archived.signal_date.isin(date_grid.signal_date), HOLDING_KEYS]
        pd.testing.assert_frame_equal(subset.reset_index(drop=True), date_grid, check_exact=True)
    benchmark = benchmark.loc[benchmark.date.between(date_grid.entry_date.min(), date_grid.exit_date.max())]
    rf = monthly_risk_free(date_grid, benchmark)
    if window == "validation":
        archived = read_frame(paths["rf_diagnostics"] / "validation_risk_free.csv")
        pd.testing.assert_frame_equal(rf, archived, check_exact=False, rtol=0, atol=1e-14)
        rf = archived
    return date_grid, calendar, rf


def _scale(panel, source_columns, config):
    columns = list(source_columns)
    values = panel.loc[panel.eligible, list(source_columns.values())].set_axis(columns, axis=1)
    _require(np.isfinite(values.to_numpy(dtype=float)).all(), "A paired pool lacks a finite model exposure.")
    scaled, _ = standardize_cross_section(values, panel.signal_date, config.winsor_limits)
    panel[columns] = scaled.reindex(panel.index)
    return panel


def _paired_pool(base, eligible, source_columns, config):
    """Re-rank the common verified returns once for every variant in the new pool."""
    _require(eligible.index.equals(base.index) and not (eligible & ~base.eligible).any(),
             "A feature pool cannot admit non-r1-eligible stock months.")
    child = _scale(base.assign(eligible=eligible), source_columns, config)
    ranked = rank_labels(child)
    _equal_columns(ranked, base, INHERITED)
    _validate_ranked(ranked)
    valid = ranked.target_rank.notna()
    _require(ranked.loc[valid, "rank_known_date"].le(base.loc[valid, "rank_known_date"]).all(),
             "The child pool's latest verified label cannot be later than its parent.")
    return ranked


def _mature(panel, cutoff):
    return (panel.eligible & panel.target_rank.notna() & panel.label_known_date.le(cutoff)
            & panel.rank_known_date.le(cutoff))


def _sample_records(panels, window, cutoff, archive):
    rows = []
    for arm, panel in panels.items():
        _validate_ranked(panel)
        eligible, mature = panel.loc[panel.eligible], panel.loc[_mature(panel, cutoff)]
        _require(eligible.signal_date.lt(eligible.entry_date).all()
                 and eligible.entry_date.lt(eligible.exit_date).all()
                 and mature.exit_date.le(cutoff).all(), f"Nonchronological signal or label timing in {arm}.")
        if window == "train":
            _require(mature.signal_date.lt(cutoff).all(), f"Post-fit training signal in {arm}.")
        monthly = eligible.groupby("signal_date").size()
        row = {
            "arm": arm, "window": window, "cutoff": cutoff.strftime("%Y-%m-%d"),
            "prediction_rows": len(eligible), "mature_rows": len(mature), "eligible_months": len(monthly),
            "mature_months": mature.signal_date.nunique(), "months_eligible_ge_50": int(monthly.ge(50).sum()),
            "min_eligible_per_covered_month": int(monthly.min()) if len(monthly) else 0,
            "eligible_key_sha256": _sample_fingerprint(eligible), "mature_key_sha256": _sample_fingerprint(mature),
        }
        if arm in RELEASE_POOLS:
            expected = archive.loc[(RELEASE_POOLS[arm], window)]
            audit = {key: value for key, value in row.items() if key not in ("arm", "window")}
            _require(all(expected[key] == value for key, value in audit.items()),
                     f"{arm} pool disagrees with the approved Stage 04 sample and maturity fingerprints.")
        dates = ["target_rank", "rank_known_date", *INHERITED]
        labels = pd.util.hash_pandas_object(eligible[[*KEY, *dates]], index=False)
        rows.append({**row, "labels_and_timing_sha256": sha256(labels.to_numpy(dtype="<u8").tobytes()).hexdigest()})
    return pd.DataFrame(rows)


def _sample_coverage(panels, raw, window, cutoff):
    frames = []
    for arm, panel in panels.items():
        valid = panel.eligible
        frame = pd.DataFrame({
            "signal_date": panel.signal_date, "r1_candidates": 1, "r1_eligible": raw.eligible,
            "eligible": valid, "mature": _mature(panel, cutoff),
            "missing_holding_eligible": valid & panel.holding_return.isna(),
            "missing_label_eligible": valid & panel.target_rank.isna(),
            "invalid_cap_eligible": valid & ~(panel.signal_market_cap_usd.gt(0) & np.isfinite(panel.signal_market_cap_usd)),
            "missing_ff12_eligible": valid & panel.ff12.isna(),
        }).groupby("signal_date", as_index=False).sum()
        frame = frame.assign(arm=arm, window=window, eligible_share_of_r1=frame.eligible / frame.r1_eligible)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _source_coverage(raw, columns, source, window):
    base = raw.loc[raw.eligible]
    groups = base.groupby("signal_date")
    availability = groups[list(columns)].count().reset_index()
    availability = availability.assign(r1_eligible=groups.size().to_numpy(), source=source, window=window)
    return availability.melt(id_vars=["signal_date", "r1_eligible", "source", "window"],
                             var_name="source_feature", value_name="available_rows").assign(
                                 available_share_of_r1=lambda x: x.available_rows / x.r1_eligible)


def load_inputs(root: Path, window: str) -> ComprehensiveInputs:
    """Read and validate one window; train never parses validation or test outcome rows."""
    _require(window in ("train", "validation"), "Only train and validation windows are supported.")
    paths = _archive_paths(Path(root))
    config, benchmark, hashes = _verify_archives(paths)
    start, end, cutoff = _scope(config, window)
    raw = load_r1_window(paths["r1"] / "panel_full.csv", start, end, window)
    ordinary = _window_csv(paths["ordinary"] / "panel_valuation.csv", start, end, ordered=True)
    ordinary_source = _window_csv(paths["snapshot"] / PROXY_FILE, start, end)
    snapshot = _window_csv(paths["snapshot"] / SNAPSHOT_EXPOSURES, start, end)
    snapshot_valuation = _window_csv(paths["snapshot"] / SNAPSHOT_VALUATION, start, end)
    engineering = _window_csv(paths["engineering"] / "final" / FEATURE_FILE, start, end)
    for name, frame in (("V prepared", ordinary), ("ordinary source", ordinary_source),
                        ("Snapshot", snapshot), ("Snapshot BM/EP", snapshot_valuation), ("engineering", engineering)):
        _same_keys(raw, frame, name)
    schedule, calendar, rf = _calendar_and_rf(paths, raw, benchmark, window)
    settings = Settings.read(paths["snapshot"] / "fundamental_config.toml")
    _require(settings.age_days == config.valuation_max_age, "Study and release fiscal age limits differ.")
    _equal_columns(ordinary, raw, [*KEY, *INHERITED, *RAW_SOURCE_COLUMNS.values(), *SOURCE_CONTEXT])
    _equal_columns(ordinary, ordinary_source, [*BASE_DATES, "gvkey", "source_version"])
    # The archived V preparation read the original CSV with pandas' default
    # float parser. Preserve the archived numeric values for A/B and accept
    # only last-bit CSV parsing differences when checking the source release.
    np.testing.assert_allclose(ordinary[list(VALUATION)], ordinary_source[list(VALUATION)], rtol=1e-14, atol=1e-15)
    _equal_columns(snapshot_valuation, snapshot, [*VALUATION, "source_version"])
    _require(ordinary_source.source_version.eq(ORDINARY_SOURCE).all(), "Ordinary input has mixed source vintages.")
    _verify_dates(ordinary_source, calendar, settings.age_days, "Ordinary valuation", VALUATION)
    _validate_snapshot(snapshot, raw, calendar, settings)
    _require(not engineering.engineered_eligible.isna().any() and engineering.engineered_eligible.equals(raw.eligible),
             "The released Engineered 8 does not preserve exact r1 eligibility.")
    _require(not (ordinary.eligible & ~raw.eligible).any()
             and ordinary.eligible.equals(raw.eligible & ordinary_source[list(VALUATION)].notna().all(axis=1)),
             "The archived ordinary eligibility differs from the live approved source.")
    ordinary_audit, ordinary_caps = _validate_bm_ep_trace(
        paths["snapshot"] / ORDINARY_TRACE, ordinary_source, start, end
    )
    snapshot_audit, snapshot_caps = _validate_bm_ep_trace(
        paths["snapshot"] / SNAPSHOT_TRACE, snapshot, start, end
    )
    for measure in VALUATION:
        common = ordinary_caps[measure].index.intersection(snapshot_caps[measure].index)
        pd.testing.assert_series_equal(ordinary_caps[measure].loc[common], snapshot_caps[measure].loc[common],
                                       check_exact=False, rtol=1e-13, atol=0)

    snapshot_raw = snapshot[list(FUNDAMENTALS)]
    cap = raw.signal_market_cap_usd.where(raw.signal_market_cap_usd.gt(0) & np.isfinite(raw.signal_market_cap_usd))
    raw["log_market_cap"] = np.log(cap)
    base = raw.assign(**engineering[list(ENGINEERED_SOURCE_COLUMNS.values())],
                      **ordinary[list(VALUATION)], **snapshot_raw.add_prefix("snapshot_"))
    ab = _scale(ordinary.assign(log_market_cap=raw.log_market_cap, **engineering[list(ENGINEERED_SOURCE_COLUMNS.values())]),
                ENGINEERED_SOURCE_COLUMNS, config)
    raw_eligible = raw.eligible
    snapshot_two = raw_eligible & snapshot_raw[list(VALUATION)].notna().all(axis=1)
    snapshot_five = raw_eligible & snapshot_raw.notna().all(axis=1)
    snapshot_match = _paired_pool(base, snapshot_five,
                                  {**RAW_SOURCE_COLUMNS, **ENGINEERED_SOURCE_COLUMNS, **SNAPSHOT_SOURCE_COLUMNS}, config)
    snapshot_standalone = _paired_pool(
        base, snapshot_two, {**RAW_SOURCE_COLUMNS, **SNAPSHOT_VALUATION_SOURCE_COLUMNS}, config
    )
    both = _paired_pool(base, snapshot_two & ordinary.eligible, {
        **RAW_SOURCE_COLUMNS, **SNAPSHOT_VALUATION_SOURCE_COLUMNS, **ORDINARY_MATCHED_SOURCE_COLUMNS,
    }, config)
    panels = {
        "A": ab, "B": ab, "C": snapshot_match, "D": snapshot_match, "R1": raw,
        "S2": snapshot_standalone, "F2": snapshot_match, "F5": snapshot_match,
        "O2M": both, "S2M": both,
    }
    archive = pd.read_csv(paths["snapshot"] / "model_pair_sample_audit.csv").set_index(["pool", "window"])
    samples = _sample_records(panels, window, cutoff, archive)
    v_fingerprints = _fingerprints(ab, samples.loc[samples.arm.eq("A")].to_dict("records"))
    frozen = read_frame(paths["ordinary"] / "sample_fingerprints.csv")
    for date in ("cutoff", "max_label_known_date", "max_rank_known_date"):
        frozen[date] = pd.to_datetime(frozen[date], format="%Y-%m-%d")
    pd.testing.assert_frame_equal(v_fingerprints, frozen.loc[frozen.window.eq(window)].reset_index(drop=True),
                                  check_exact=True)
    ev = pd.read_csv(paths["ordinary_engineered"] / "sample_fingerprints.csv")
    ev = ev.loc[ev.window.eq(window)].set_index("sample", verify_integrity=True)
    for label, scope in (("eligible", ab.eligible), ("mature", _mature(ab, cutoff))):
        verified = ev.loc[label]
        chosen = ab.loc[scope]
        _require(verified.key_sha256 == _sample_fingerprint(chosen)
                 and verified.engineered_plus_value_matrix_sha256 == _matrix_hash(chosen, MODEL_INPUTS["B"]),
                 f"B {window} {label} inputs differ from the frozen EV4-6 matrix.")

    source_maps = {
        "A": {**RAW_SOURCE_COLUMNS, **ORDINARY_SOURCE_COLUMNS},
        "B": {**ENGINEERED_SOURCE_COLUMNS, **ORDINARY_SOURCE_COLUMNS},
        "C": {**RAW_SOURCE_COLUMNS, **SNAPSHOT_SOURCE_COLUMNS},
        "D": {**ENGINEERED_SOURCE_COLUMNS, **SNAPSHOT_SOURCE_COLUMNS},
        "R1": RAW_SOURCE_COLUMNS,
        "S2": {**RAW_SOURCE_COLUMNS, **SNAPSHOT_VALUATION_SOURCE_COLUMNS},
        "F2": {**RAW_SOURCE_COLUMNS, **SNAPSHOT_VALUATION_SOURCE_COLUMNS},
        "F5": {**RAW_SOURCE_COLUMNS, **SNAPSHOT_SOURCE_COLUMNS},
        "O2M": {**RAW_SOURCE_COLUMNS, **ORDINARY_MATCHED_SOURCE_COLUMNS},
        "S2M": {**RAW_SOURCE_COLUMNS, **SNAPSHOT_VALUATION_SOURCE_COLUMNS},
    }
    coverage_frames, raw_frames = {}, {}
    for arm, mapping in source_maps.items():
        fields = [*KEY, *SOURCE_CONTEXT, "log_market_cap", *mapping.values()]
        alias = dict(zip(mapping.values(), mapping, strict=True))
        _require(tuple(mapping) == ARM_FEATURES[arm], f"{arm} has differing standardized and raw feature order.")
        coverage_frames[arm] = base.loc[raw_eligible, fields].rename(columns=alias).reset_index(drop=True)
        raw_frames[arm] = base.loc[panels[arm].eligible, fields].rename(columns=alias).reset_index(drop=True)
    source_coverage = pd.concat([
        _source_coverage(base, VALUATION, "ordinary", window),
        _source_coverage(base, list(SNAPSHOT_SOURCE_COLUMNS.values()), "snapshot", window),
    ], ignore_index=True)
    source_audit = pd.DataFrame([
        {"window": window, "source": ORDINARY_SOURCE, "source_limit": TIMING_LIMITATION,
         "source_file_sha256": hashes[PROXY_FILE], "quarter_trace_sha256": hashes[ORDINARY_TRACE], **ordinary_audit},
        {"window": window, "source": SNAPSHOT_SOURCE, "source_limit": SNAPSHOT_LIMITATION,
         "source_file_sha256": hashes[SNAPSHOT_EXPOSURES], "quarter_trace_sha256": hashes[SNAPSHOT_TRACE], **snapshot_audit},
    ])
    return ComprehensiveInputs(
        window, config, schedule, rf, panels, dict(ARM_FEATURES), raw_frames, coverage_frames, samples,
        _sample_coverage(panels, raw, window, cutoff), source_coverage, source_audit, hashes,
    )
