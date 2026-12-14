"""Screen only on initial training, then diagnose the frozen feature set once."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import StudyConfig
from .data import file_sha256, identify_tables
from .factor_engineering_daily import BENCHMARK_COLUMNS, DAILY_COLUMNS, MAX_LOOKBACK, build_daily_candidates
from .factor_engineering_metrics import compare_diagnostics, diagnose_factors
from .factor_engineering_protocol import CANDIDATES, CORE, OPTIONAL, PAIRS, PARENT_MAP, SENSITIVITY, THRESHOLDS, TRAIN_BLOCKS, protocol
from .factor_engineering_transforms import construct_engineered_exposures, final_feature_frame, preprocessing_variants
from .factor_full_ic import _bh_adjusted
from .features import FEATURES, standardize_cross_section
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean
from .pipeline import output_directory, read_frame, read_json, verify_artifacts, write_json
from .raw_validation_diagnostics import monthly_risk_free


LOG = logging.getLogger("portfolio_fe.factor_engineering_study")
OUTCOMES = ["forward_return", "holding_return", "target_rank", "entry_executable", "exit_executable",
            "label_known_date", "rank_known_date", "entry_date", "exit_date"]
PANEL_FIELDS = [*FORECAST_KEYS, "eligible", "exclusion_reason", "split", "ff12", "signal_market_cap_usd",
                *[f"raw_{feature}" for feature in FEATURES], *FEATURES, *OUTCOMES]
TIMING_FIELDS = ["label_known_date", "rank_known_date", "entry_date", "exit_date"]
FORMULA_FILES = ("factor_engineering_daily.py", "factor_engineering_transforms.py", "factor_engineering_metrics.py",
                 "factor_engineering_protocol.py", "factor_engineering_study.py")


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _formula_hashes():
    package = Path(__file__).parent
    return {file: file_sha256(package / file) for file in FORMULA_FILES}


def _inputs(prepared_dir, plan, handoff_dir):
    manifest_file = prepared_dir / "manifest.json"
    manifest = read_json(manifest_file)
    if manifest["stage"] != "prepare" or "label_timing_corrections" not in manifest:
        raise ValueError("Use the corrected r1 prepared artifact with its timing reconciliation.")
    verify_artifacts(prepared_dir, {name: manifest["artifact_sha256"][name] for name in ("panel_full.csv", "schedule.csv")})
    handoff = identify_tables(handoff_dir or Path(manifest["input_dir"].replace("\\", "/")))
    expected = {name: manifest["input_sha256"][name] for name in ("daily_market", "benchmark_daily")}
    for name, digest in expected.items():
        if file_sha256(handoff[name]) != digest:
            raise ValueError(f"Prepared inputs no longer match the {name} archive.")
    return StudyConfig.from_dict(manifest["config"]), handoff, {
        "research_plan_sha256": file_sha256(plan), "prepared_manifest_sha256": file_sha256(manifest_file),
        "panel_sha256": manifest["artifact_sha256"]["panel_full.csv"],
        "schedule_sha256": manifest["artifact_sha256"]["schedule.csv"], "handoff_sha256": expected,
    }


def load_r1_window(path, start, end, expected_split):
    """Filter the ordered r1 rows by their leading date key before parsing any outcomes."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = source.readline()
        if header.split(",", 2)[:2] != ["permno", "signal_date"]:
            raise ValueError("Expected the canonical leading keys in the r1 CSV.")
        records = [header]
        previous = ""
        for line in source:
            date = line.split(",", 2)[1]
            if date < previous:
                raise ValueError("The prepared panel must be sorted by signal date.")
            previous = date
            if date[:7] > end:
                break
            if date[:7] >= start:
                records.append(line)
    frame = pd.read_csv(StringIO("".join(records)), usecols=PANEL_FIELDS, float_precision="round_trip",
                        keep_default_na=False, na_values=[""])
    for name in ["signal_date", *TIMING_FIELDS]:
        frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d")
    dates = pd.DatetimeIndex(frame.signal_date.unique()).to_period("M")
    if not dates.equals(pd.period_range(start, end, freq="M")) or not frame.split.eq(expected_split).all():
        raise ValueError(f"Unexpected signal dates or split values in {expected_split}.")
    if frame[FORECAST_KEYS].isna().any().any() or frame.duplicated(FORECAST_KEYS).any():
        raise ValueError("The r1 cohort has invalid stock-month keys.")
    if frame.eligible.isna().any() or not pd.api.types.is_bool_dtype(frame.eligible):
        raise ValueError("Unexpected r1 eligibility encoding.")
    return frame.sort_values(FORECAST_KEYS, ignore_index=True)


def _calendar(prepared, panel):
    dates = panel.signal_date.unique()
    schedule = read_frame(prepared / "schedule.csv")
    expected = schedule.loc[schedule.signal_date.isin(dates), HOLDING_KEYS].reset_index(drop=True)
    actual = panel[HOLDING_KEYS].drop_duplicates().reset_index(drop=True)
    if not expected.equals(actual) or len(expected) != len(dates):
        raise ValueError("The r1 dates disagree with the prepared trading schedule.")
    return expected


def _market_input(path, columns, first, last, permit_keys=None):
    """Slice normalized CSV rows by date before passing them to the daily calculations."""
    if path.suffix == ".parquet":
        data = pd.read_parquet(path, columns=list(columns))
        sources = (data.assign(date=pd.to_datetime(data.date).dt.strftime("%Y-%m-%d")),)
    else:
        text_fields = {key: "string" for key in ("date", "price_flag", "trading_status") if key in columns}
        sources = pd.read_csv(path, usecols=list(columns), dtype=text_fields, float_precision="round_trip",
                              chunksize=250_000, keep_default_na=False, na_values=[""])
    retained = []
    for source in sources:
        keep = source.date.between(first, last)
        if permit_keys is not None:
            keep &= source.permno.isin(permit_keys)
        retained.append(source.loc[keep])
    data = pd.concat(retained, ignore_index=True)
    data["date"] = pd.to_datetime(data.date, format="%Y-%m-%d")
    return data


def _window_inputs(prepared, handoff, config, windows):
    panels = {}
    if "train" in windows:
        panels["train"] = load_r1_window(prepared / "panel_full.csv", config.train_start, config.initial_train_end, "train")
    if "validation" in windows:
        panels["validation"] = load_r1_window(prepared / "panel_full.csv", config.validation_start, config.validation_end, "validation")
    calendars = {name: _calendar(prepared, panel) for name, panel in panels.items()}
    panel = pd.concat(panels.values(), ignore_index=True)
    first_signal, last_signal = panel.signal_date.min(), panel.signal_date.max()
    last_exit = max(calendar.exit_date.max() for calendar in calendars.values())
    benchmark = _market_input(handoff["benchmark_daily"], BENCHMARK_COLUMNS, "1900-01-01", last_exit.strftime("%Y-%m-%d"))
    market = benchmark.loc[benchmark.date.le(last_signal)].sort_values("date", ignore_index=True)
    first = max(0, int(market.date.searchsorted(first_signal)) - MAX_LOOKBACK + 1)
    daily = _market_input(handoff["daily_market"], DAILY_COLUMNS, market.date.iloc[first].strftime("%Y-%m-%d"),
                          last_signal.strftime("%Y-%m-%d"), set(panel.permno))
    LOG.info("Constructing exposures for %s through %s on %d stock-month keys", ", ".join(windows), last_signal.date(), len(panel))
    built = build_daily_candidates(daily, market.iloc[first:].reset_index(drop=True), panel[FORECAST_KEYS])
    pd.testing.assert_frame_equal(built[FORECAST_KEYS], panel[FORECAST_KEYS], check_dtype=False)
    del daily
    aligned = panel.merge(built, on=FORECAST_KEYS, how="left", validate="1:1", sort=False)
    windows = {name: aligned.loc[aligned.split.eq(name)].reset_index(drop=True) for name in windows}
    cash = {name: monthly_risk_free(calendar, benchmark) for name, calendar in calendars.items()}
    return windows, calendars, cash


def scoreable_panel(panel, cutoff):
    """Preserve candidate eligibility, mask returns by the project's label maturity rule."""
    cohort = panel.copy()
    eligible = cohort.eligible
    mature = cohort.label_known_date.le(cutoff) & cohort.rank_known_date.le(cutoff)
    known = cohort.loc[eligible & mature & np.isfinite(cohort.forward_return)]
    if not (known.target_rank.between(0, 1).all() and known.label_known_date.ge(known.exit_date).all()
            and known.rank_known_date.ge(known.label_known_date).all()):
        raise ValueError("The r1 data contain inconsistent mature outcome dates or ranks.")
    cohort["forward_return"] = cohort.forward_return.where(eligible & mature)
    cohort["holding_return"] = cohort.holding_return.mask(~eligible | cohort.label_known_date.gt(cutoff))
    return cohort


def _analysis_frame(frame, scores, keep):
    columns = [*FORECAST_KEYS, "forward_return", "holding_return", "entry_executable"]
    if not frame.index.equals(scores.index) or not frame.index.equals(keep.index):
        raise ValueError("Scored factor rows are misaligned.")
    return frame.loc[keep, columns].join(scores.loc[keep])


def _save_tables(tables, directory, prefix=""):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{prefix}{name}.csv", index=False, date_format="%Y-%m-%d")


def _matched_pair_ic(frame, pairs, window, lags):
    rows = []
    for date, cross in frame.groupby("signal_date", sort=True):
        for child, parent in pairs.items():
            sample = cross[[child, parent, "forward_return"]].dropna()
            ranks = sample.rank()
            child_ic = ranks[child].corr(ranks.forward_return) if len(sample) >= 3 else np.nan
            raw_ic = ranks[parent].corr(ranks.forward_return) if len(sample) >= 3 else np.nan
            rows.append((window, date, child, parent, len(sample), child_ic, raw_ic, child_ic - raw_ic))
    monthly = pd.DataFrame(rows, columns=["window", "signal_date", "feature", "raw_parent", "matched_label_rows",
                                          "engineered_ic", "raw_parent_ic", "ic_difference"])
    results = []
    for (child, parent), group in monthly.groupby(["feature", "raw_parent"], sort=False):
        common = group.dropna(subset=["ic_difference"])
        stat = hac_mean(group.ic_difference, group.signal_date, lags=lags)
        results.append({"window": window, "feature": child, "raw_parent": parent,
                        "matched_label_rows": common.matched_label_rows.sum(), "common_months": stat["observations"],
                        "engineered_mean_ic": common.engineered_ic.mean(), "raw_parent_mean_ic": common.raw_parent_ic.mean(),
                        "mean_ic_difference": stat["mean"], "difference_hac_t": stat["t_stat"],
                        "p_value_2sided": 2 * norm.sf(abs(stat["t_stat"]))})
    summary = pd.DataFrame(results)
    if not summary.empty:
        summary["p_value_bh_fdr"] = _bh_adjusted(summary.p_value_2sided)
    return {"paired_raw_ic_monthly": monthly, "paired_raw_ic_summary": summary}


def _preprocessing_sensitivity(frame, variants, lags):
    source = variants["raw"][list(SENSITIVITY)]
    positive = ("amihud_21d", "share_turnover_21d")
    variants = {**variants, "positive_log": np.log(source[list(positive)].where(source[list(positive)].gt(0)))}
    rows = []
    for variant, values in variants.items():
        for feature in values.columns.intersection(SENSITIVITY):
            batch = pd.DataFrame({"signal_date": frame.signal_date, "ret": frame.forward_return,
                                  "raw": source[feature], "transformed": values[feature]})
            for date, cross in batch.groupby("signal_date", sort=True):
                pairs = cross[["ret", "raw", "transformed"]].dropna()
                ranks = pairs.rank()
                base = ranks.raw.corr(ranks.ret) if len(pairs) >= 3 else np.nan
                ic = ranks.transformed.corr(ranks.ret) if len(pairs) >= 3 else np.nan
                rows.append((variant, feature, date, int(cross.transformed.notna().sum()), len(pairs), base, ic,
                             ic - base, cross.raw.nunique(), cross.transformed.nunique()))
    monthly = pd.DataFrame(rows, columns=["variant", "feature", "signal_date", "finite_exposure_rows",
                                          "matched_label_rows", "paired_raw_ic", "transformed_ic", "ic_difference",
                                          "raw_distinct", "transformed_distinct"])
    summary = []
    for keys, group in monthly.groupby(["variant", "feature"], sort=False):
        diff = hac_mean(group.ic_difference, group.signal_date, lags=lags)
        summary.append({"variant": keys[0], "feature": keys[1], "mean_ic_difference": diff["mean"],
                        "difference_hac_t": diff["t_stat"], "max_abs_monthly_difference": group.ic_difference.abs().max(),
                        "mean_paired_raw_ic": group.paired_raw_ic.mean(), "mean_transformed_ic": group.transformed_ic.mean(),
                        "mean_distinct_values_removed": (group.raw_distinct - group.transformed_distinct).mean(),
                        "matched_months": diff["observations"], "matched_label_rows": group.matched_label_rows.sum()})
    return {"preprocessing_monthly": monthly, "preprocessing_summary": pd.DataFrame(summary)}


def choose_features(tables, months):
    coverage = tables["coverage_summary"].set_index("feature")
    summary = tables["ic_summary"]
    rank = summary.loc[summary.measure.eq("rank_ic")].set_index("feature")
    partial = summary.loc[summary.measure.eq("partial_rank_ic")].set_index("feature")
    blocks = tables["ic_blocks"].loc[lambda table: table.measure.eq("partial_rank_ic")]
    correlations = {
        frozenset((left, right)): value for left, right, value in
        tables["correlations"][["feature_a", "feature_b", "mean_spearman"]].itertuples(index=False, name=None)
    }
    thresholds = THRESHOLDS
    decisions = {name: {"feature": name, "coverage": coverage.at[name, "coverage"],
                        "min_monthly_coverage": coverage.at[name, "min_monthly_coverage"],
                        "valid_rank_ic_months": int(rank.at[name, "valid_months"]),
                        "train_rank_ic": rank.at[name, "mean_ic"], "train_rank_ic_hac_t": rank.at[name, "hac_t"],
                        "train_rank_ic_bh_p": rank.at[name, "p_value_bh_fdr"], "selected": False,
                        "selection_role": "diagnostic_only", "reason": "prespecified_comparator_or_alternative"}
                 for name in CANDIDATES}

    def quality(info):
        return (info["coverage"] >= thresholds["coverage"]
                and info["min_monthly_coverage"] >= thresholds["min_monthly_coverage"]
                and info["valid_rank_ic_months"] == months)

    selected = []
    for role, options in CORE.items():
        chosen = False
        for name in options:
            info = decisions[name]
            info["selection_role"] = role
            if chosen:
                info["reason"] = "higher_priority_core_already_selected"
            elif not quality(info):
                info["reason"] = "initial_coverage_or_cross_section_gate"
            else:
                info.update(selected=True, reason="prespecified_core_passed_initial_quality")
                selected.append(name)
                chosen = True

    used = 0
    for name in OPTIONAL:
        info = decisions[name]
        mean, t_stat = partial.at[name, "mean_ic"], partial.at[name, "hac_t"]
        block_signs = np.sign(blocks.loc[blocks.feature.eq(name), "mean_ic"])
        signed_blocks = int((block_signs == np.sign(mean)).sum()) if mean != 0 else 0
        maximum = max(abs(correlations.get(frozenset((name, parent)), np.nan)) for parent in selected)
        info.update(selection_role="optional_increment", max_abs_spearman_with_selected=maximum,
                    train_partial_ic=mean, train_partial_hac_t=t_stat, train_partial_bh_p=partial.at[name, "p_value_bh_fdr"],
                    sign_aligned_initial_blocks=signed_blocks)
        fail = []
        if not quality(info):
            fail.append("initial_coverage_or_cross_section_gate")
        if not np.isfinite(maximum) or maximum >= thresholds["max_abs_spearman"]:
            fail.append("redundancy_gate")
        if not (abs(mean) >= thresholds["min_abs_partial_ic"] and abs(t_stat) >= thresholds["min_abs_partial_t"]):
            fail.append("initial_increment_gate")
        if signed_blocks < thresholds["min_aligned_blocks"]:
            fail.append("initial_block_stability_gate")
        if used >= thresholds["max_optional"]:
            fail.append("optional_budget")
        if fail:
            info["reason"] = "|".join(fail)
        else:
            info.update(selected=True, reason="prespecified_optional_gates_passed")
            selected.append(name)
            used += 1
    return selected, pd.DataFrame(decisions.values())


def _hash_keys(data):
    rows = data[FORECAST_KEYS].sort_values(FORECAST_KEYS)
    keys = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype="<u8")
    return sha256(keys.tobytes()).hexdigest()


def _artifacts(directory):
    return {path.relative_to(directory).as_posix(): file_sha256(path)
            for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "manifest.json"}


def screen(prepared, plan, handoff_dir, output):
    config, handoff, fingerprints = _inputs(prepared, plan, handoff_dir)
    if not pd.Period(config.initial_train_end) < pd.Period(config.validation_start) < pd.Period(config.test_start):
        raise ValueError("The initial screen must precede the validation and test months.")
    formulas = _formula_hashes()
    precommit = {"recorded_utc": _utc(), "inputs": fingerprints, "formula_sha256": formulas, "protocol": protocol(),
                 "scope": "initial_train_only", "validation_results_observed": False}
    with output_directory(output / "screening") as stage:
        write_json(stage / "protocol_precommit.json", precommit)
        windows, calendars, cash = _window_inputs(prepared, handoff, config, ("train",))
        panel = scoreable_panel(windows["train"], pd.Timestamp(config.initial_fit_date))
        exposures = construct_engineered_exposures(panel, config.minimum_peers)
        variants = preprocessing_variants(exposures, panel, config.winsor_limits, SENSITIVITY, config.minimum_peers)
        frame = _analysis_frame(panel, variants["winsor_z"], panel.eligible)
        tables = diagnose_factors(frame, CANDIDATES, window="train", rf=cash["train"], blocks=TRAIN_BLOCKS,
                                  parent_map=PARENT_MAP, hac_lags=config.hac_lags, date_grid=calendars["train"].signal_date,
                                  top_n=config.top_n)
        selected, decisions = choose_features(tables, len(calendars["train"]))
        if not selected or len(selected) > len(CORE) + THRESHOLDS["max_optional"]:
            raise ValueError("The frozen feature count violates the registered design.")
        if formulas != _formula_hashes() or fingerprints["research_plan_sha256"] != file_sha256(plan):
            raise ValueError("Protocol or feature code changed during initial screening.")
        _save_tables(tables, stage / "tables", "candidate_")
        _save_tables({"raw_exposure_distributions": diagnose_raw_distributions(exposures, panel.eligible),
                      "initial_candidate_selection": decisions, **_matched_pair_ic(frame, PAIRS, "train", config.hac_lags),
                      **_preprocessing_sensitivity(panel, variants, config.hac_lags)}, stage / "tables")
        freeze = {
            **precommit, "frozen_utc": _utc(), "selected": selected,
            "model_input_order": [f"eng_{feature}" for feature in selected],
            "preprocessing": {"winsor_limits": config.winsor_limits, "population_z_score": True,
                              "eligible_pool": "all_final_engineered_complete_case_r1_eligible_signal_rows"},
            "screening_sha256": _artifacts(stage), "initial_label_cutoff": config.initial_fit_date,
            "initial_effective_labels": int(frame.forward_return.notna().sum()),
            "initial_scoring_key_sha256": _hash_keys(frame.loc[frame.forward_return.notna()]),
        }
        write_json(stage / "frozen_features.json", freeze)
    LOG.info("Frozen %d features using only initial training: %s", len(selected), ", ".join(selected))


def diagnose_raw_distributions(exposures, eligible):
    sample = exposures.loc[eligible]
    values = sample.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T.rename_axis("feature")
    return values.assign(skew=sample.skew(), excess_kurtosis=sample.kurt(), unique_values=sample.nunique()).reset_index()


def _sample_audit(window, panel, scored, export, cutoff):
    engineered = export.engineered_eligible
    labels = scored.forward_return.notna()
    mature = scored.loc[engineered & labels]
    known = mature.groupby("signal_date").agg(max_label=("label_known_date", "max"),
                                               r1_rank_date=("rank_known_date", "max"))
    changed_rank_maturity = int(known.r1_rank_date.ne(known.max_label).sum())
    return {"window": window, "months": panel.signal_date.nunique(), "r1_rows": len(panel),
            "r1_eligible_rows": int(panel.eligible.sum()), "r1_mature_labels": int(labels.sum()),
            "engineered_eligible_rows": int(engineered.sum()), "engineered_mature_labels": int((engineered & labels).sum()),
            "lost_r1_eligible_rows": int((panel.eligible & ~engineered).sum()),
            "eligible_key_sha256": _hash_keys(panel.loc[engineered]), "mature_key_sha256": _hash_keys(mature),
            "r1_rank_date_differs_from_matched_label_max_months": changed_rank_maturity,
            "first_signal_date": panel.signal_date.min(), "last_signal_date": panel.signal_date.max(),
            "label_cutoff": cutoff}


def _validate_export(panel, export, selected):
    eligible = export.engineered_eligible
    expected = [*FORECAST_KEYS, "engineered_eligible", "exclusion_reason", *[f"eng_raw_{name}" for name in selected],
                *[f"eng_{name}" for name in selected]]
    if list(export.columns) != expected or export.duplicated(FORECAST_KEYS).any():
        raise ValueError("Unexpected or ambiguous feature export columns or keys.")
    pd.testing.assert_frame_equal(panel[FORECAST_KEYS], export[FORECAST_KEYS])
    score_cols = [f"eng_{name}" for name in selected]
    numeric = export.iloc[:, 4:]
    if (eligible & ~panel.eligible).any() or not (eligible == export.exclusion_reason.eq("")).all():
        raise ValueError("The Engineered cohort or its exclusion reasons are inconsistent.")
    if not np.isfinite(numeric.loc[eligible]).all().all() or np.isinf(numeric).any().any():
        raise ValueError("Nonfinite exposure in the Engineered model input.")
    if not export.loc[~eligible, score_cols].isna().all().all():
        raise ValueError("An ineligible Engineered row contains model scores.")
    if export.loc[eligible, "signal_date"].nunique() != panel.signal_date.nunique():
        raise ValueError("An entire signal month was lost under the frozen Engineered rule.")
    fields = [*FORECAST_KEYS, *OUTCOMES]
    connected = export[FORECAST_KEYS].merge(panel[fields], on=FORECAST_KEYS, validate="1:1")
    pd.testing.assert_frame_equal(connected, panel[fields])


def _common_settled_months(tails, lags):
    rows = []
    first_two = tails.feature_set.isin(["Raw", "Engineered"])
    realized = tails.loc[first_two & tails.basis.eq("settled")]
    for window, sample in realized.groupby("window", sort=False):
        pivot = sample.pivot(index="signal_date", columns=["feature_set", "feature"], values="spread")
        complete = pivot.dropna()
        for key, column in complete.items():
            stats = hac_mean(column, complete.index, lags=lags)
            rows.append({"window": window, "feature_set": key[0], "feature": key[1], "common_months": len(complete),
                         "mean_settled_d10_minus_d1": stats["mean"], "hac_t": stats["t_stat"]})
    return pd.DataFrame(rows)


def _diagnose_matched(windows, calendars, cash, config, selected, stage):
    combined, exports, comparison, pair_tables, sample, cover = {}, [], [], {}, [], []
    cutoffs = {"train": config.initial_fit_date, "validation": config.final_fit_date}
    for window, panel in windows.items():
        cutoff = pd.Timestamp(cutoffs[window])
        scoreable = scoreable_panel(panel, cutoff)
        exposures = construct_engineered_exposures(panel, config.minimum_peers)
        export = final_feature_frame(exposures, panel, selected, config.winsor_limits)
        _validate_export(panel, export, selected)
        exports.append(export)
        sample.append(_sample_audit(window, panel, scoreable, export, cutoff))
        pool = export.engineered_eligible
        parents = {name: PARENT_MAP[name] for name in selected if name in PARENT_MAP}
        control_columns = list(dict.fromkeys(parent for controls in parents.values() for parent in controls if parent not in selected))
        base_columns = list(dict.fromkeys([*FEATURES, *selected, *control_columns]))
        normalized, _ = standardize_cross_section(exposures.loc[pool, base_columns], panel.signal_date, config.winsor_limits)
        same_pool = normalized.reindex(panel.index)
        engine = export[[f"eng_{feature}" for feature in selected]].set_axis(selected, axis="columns")
        pd.testing.assert_frame_equal(engine.loc[pool], same_pool.loc[pool, selected], check_exact=False, atol=1e-12)
        sets = {
            "Raw": (same_pool[list(FEATURES)], FEATURES, {}),
            "Engineered": (engine.join(same_pool[control_columns]), selected, parents),
            "Raw r1": (panel[list(FEATURES)], FEATURES, {}),
        }
        results = {}
        for set_name, (scores, features, controls) in sets.items():
            LOG.info("Diagnosing %s on the %s matched cohort", set_name, window)
            supplied = _analysis_frame(scoreable, scores, pool)
            tables = diagnose_factors(supplied, features, window=window, rf=cash[window], parent_map=controls,
                                      hac_lags=config.hac_lags, date_grid=calendars[window].signal_date, top_n=config.top_n)
            results[set_name] = tables
            for name, table in tables.items():
                combined.setdefault(name, []).append(table.assign(feature_set=set_name))
        paired = _matched_pair_ic(_analysis_frame(scoreable, same_pool, pool),
                                  {item: PAIRS[item] for item in selected if item in PAIRS}, window, config.hac_lags)
        for name, table in paired.items():
            pair_tables.setdefault(name, []).append(table)
        comparison.append(compare_diagnostics(results["Raw"], results["Engineered"], window=window))
        for feature in selected:
            recorded = exposures.loc[panel.eligible, feature]
            cover.append({"window": window, "feature": feature, "r1_eligible_rows": len(recorded),
                          "finite_exposure_rows": int(recorded.notna().sum()), "coverage": recorded.notna().mean()})
    write = lambda items: {name: pd.concat(tables, ignore_index=True) for name, tables in items.items()}
    tables = write(combined)
    _save_tables(tables, stage / "tables", "matched_")
    audit = pd.DataFrame(sample)
    _save_tables({"sample_audit": audit, "matched_geometry_comparison": pd.concat(comparison, ignore_index=True),
                  "matched_common_settled_spreads": _common_settled_months(tables["decile_tails_monthly"], config.hac_lags),
                  "frozen_feature_coverage_against_r1": pd.DataFrame(cover), **write(pair_tables)}, stage / "tables")
    output = pd.concat(exports, ignore_index=True)
    (stage / "features").mkdir()
    target = stage / "features" / "engineered_features_train_validation.csv"
    output.to_csv(target, index=False, date_format="%Y-%m-%d", float_format="%.17g")
    restored = read_frame(target).fillna({"exclusion_reason": ""})
    pd.testing.assert_frame_equal(output, restored, check_dtype=False, check_exact=False, rtol=1e-14, atol=1e-15)
    return audit


def validate_frozen(prepared, plan, handoff_dir, output):
    initial = output / "screening"
    frozen_path = initial / "frozen_features.json"
    frozen = read_json(frozen_path)
    config, handoff, fingerprints = _inputs(prepared, plan, handoff_dir)
    if frozen["inputs"] != fingerprints or frozen["formula_sha256"] != _formula_hashes():
        raise ValueError("The supplied data, plan or formulas do not match the untouched initial freeze.")
    verify_artifacts(initial, frozen["screening_sha256"])
    if frozen["scope"] != "initial_train_only" or pd.Period(config.validation_end) >= pd.Period(config.test_start):
        raise ValueError("The validation diagnostic must consume an initial-training freeze and pretest dates only.")
    selected = frozen["selected"]
    with output_directory(output / "final") as stage:
        start_time = _utc()
        (stage / "logs").mkdir()
        handler = logging.FileHandler(stage / "logs" / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        try:
            LOG.info("Verified initial freeze %s before loading validation labels", file_sha256(frozen_path))
            windows, calendars, cash = _window_inputs(prepared, handoff, config, ("train", "validation"))
            audit = _diagnose_matched(windows, calendars, cash, config, selected, stage)
            from .factor_engineering_plots import plot_factor_engineering

            plot_factor_engineering(stage)
            LOG.info("Completed frozen-set diagnostics and reloaded the feature export successfully")
        finally:
            LOG.removeHandler(handler)
            handler.close()
        write_json(stage / "manifest.json", {
            "stage": "locked_engineered_train_validation", "validation_started_utc": start_time,
            "completed_utc": _utc(), "frozen_features_sha256": file_sha256(frozen_path), "formula_sha256": _formula_hashes(),
            "inputs": fingerprints, "selected": selected, "model_input_order": frozen["model_input_order"],
            "test_signals": 0, "models_fit": 0, "sample_audit": audit.to_dict("records"),
            "artifacts_sha256": _artifacts(stage),
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "validate"))
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--research-plan", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    plan = args.research_plan or args.out / "Factor_Engineering_Research_Plan.md"
    action = screen if args.phase == "screen" else validate_frozen
    action(args.prepared, plan, args.data_dir, args.out)


if __name__ == "__main__":
    main()
