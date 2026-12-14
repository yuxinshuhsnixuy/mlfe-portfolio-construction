"""Run Stage 11 with a separate initial-only selection and a frozen diagnostic phase."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from .data import file_sha256
from .factor_engineering_metrics import diagnose_factors
from .factor_full_ic import _bh_adjusted
from .features import FEATURES, standardize_cross_section
from .metrics import FORECAST_KEYS, hac_mean
from .pipeline import output_directory, read_json, verify_artifacts, write_json


LOG = logging.getLogger("portfolio_fe.comprehensive_study")
DEFAULT_OUT = Path("results/comprehensive_factor_diagnostics_v04")
PLAN = "Feature_Selection_V2_Protocol.md"
ARMS = ("A", "B", "C", "D")
SUPPLEMENTAL = ("S2", "F2", "O2M", "S2M")
BLOCKS = (("B1", "2006-01", "2008-06"), ("B2", "2008-07", "2010-12"),
          ("B3", "2011-01", "2013-06"), ("B4", "2013-07", "2015-11"))
SCREEN_CODE = ("comprehensive_study.py", "comprehensive_inputs.py", "comprehensive_selection.py",
               "factor_engineering_metrics.py", "features.py")
ARCHIVED = (
    "Project_2_Master_Plan.md", "Valuation_Validation_Report.md", "Valuation_Backtest_Report.md",
    "Engineered_Valuation_Validation_Report.md", "Engineered_Valuation_Backtest_Report.md",
    "results/factor_diagnostics_full_v04/manifest.json", "results/factor_engineering_v04/screening/frozen_features.json",
    "results/factor_engineering_v04/final/manifest.json", "results/fundamental_features_v04/fundamental_build_manifest.json",
    "results/fundamental_features_v04/model_pair_manifest.json",
    "results/raw_models_validation_v04/tune/manifest.json", "results/raw_models_validation_v04/tune/predictions.csv",
    "results/engineered_validation_v04/tune/manifest.json", "results/engineered_validation_v04/tune/predictions.csv",
    "results/valuation_validation_v04/prepared/manifest.json", "results/valuation_validation_v04/tune/manifest.json",
    "results/valuation_validation_v04/tune/predictions.csv",
    "results/engineered_valuation_validation_v04/prepared/manifest.json",
    "results/engineered_valuation_validation_v04/tune/manifest.json",
    "results/engineered_valuation_validation_v04/tune/predictions.csv",
    "results/raw_validation_backtest_v04_r1/manifest.json", "results/raw_validation_backtest_v04_r1/performance.csv",
    "results/engineered_validation_backtest_v04/manifest.json", "results/engineered_validation_backtest_v04/performance.csv",
    "results/valuation_validation_backtest_v04/manifest.json", "results/valuation_validation_backtest_v04/performance.csv",
    "results/engineered_valuation_backtest_v04/manifest.json", "results/engineered_valuation_backtest_v04/performance.csv",
)


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hashes(path, files):
    return {str(name).replace("\\", "/"): file_sha256(path / name) for name in files}


def _contents(path):
    return sorted(file.relative_to(path).as_posix() for file in path.rglob("*") if file.is_file())


def _archived_hashes(root):
    return _hashes(root, [name for name in ARCHIVED if (root / name).is_file()])


def _save(directory, tables):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def _accumulate(output, new, **identifiers):
    for name, table in new.items():
        if not table.empty:
            output.setdefault(name, []).append(table.assign(**identifiers))


def _joined(tables):
    return {name: pd.concat(values, ignore_index=True) for name, values in tables.items()}


def _calendar(inputs):
    return pd.DatetimeIndex(pd.to_datetime(inputs.schedule.signal_date)).sort_values()


def _eligible(inputs, arm):
    panel = inputs.panels[arm]
    use = panel.loc[panel.eligible].copy()
    date = inputs.config.initial_fit_date if inputs.window == "train" else inputs.config.final_fit_date
    cutoff = pd.Timestamp(date)
    mature = use.label_known_date.le(cutoff) & use.rank_known_date.le(cutoff) & use.target_rank.notna()
    use[["forward_return", "target_rank"]] = use[["forward_return", "target_rank"]].where(mature)
    use["holding_return"] = use.holding_return.mask(use.label_known_date.gt(cutoff))
    return use.reset_index(drop=True)


def _financial_aliases(names):
    return {name: name.removesuffix("_z") for name in names if name.endswith("_z")}


def _raw_derived(inputs):
    from .comprehensive_selection import derive_v2_exposures

    raw = inputs.coverage_frames["C"]
    base = raw.rename(columns={name: f"raw_{name}" for name in FEATURES})
    derived = derive_v2_exposures(base)
    return raw[FORECAST_KEYS].join(derived)


def _derived_diagnostics(inputs, use, window):
    source = _raw_derived(inputs)
    fields = [name for name in source if name not in FORECAST_KEYS]
    observed = use.merge(source, on=FORECAST_KEYS, validate="1:1")
    scaled, _ = standardize_cross_section(observed[fields], observed.signal_date, inputs.config.winsor_limits)
    observed[fields] = scaled
    return diagnose_factors(observed, fields, window=window, rf=inputs.rf, hac_lags=3,
                            coverage_frame=source, blocks=BLOCKS if window == "train" else (),
                            date_grid=_calendar(inputs), top_n=inputs.config.top_n)


def screen(root, out, plan):
    from .comprehensive_inputs import load_inputs
    from .comprehensive_selection import select_v2

    protocol_hash = file_sha256(plan)
    code = _hashes(Path(__file__).parent, SCREEN_CODE)
    archived = _archived_hashes(root)
    with output_directory(out / "feature_selection_v2") as work:
        write_json(work / "precommit.json", {"created_utc": _utc(), "plan_sha256": protocol_hash,
                   "training_code_sha256": code, "archived_before_sha256": archived, "window": "initial_train_only"})
        inputs = load_inputs(root, "train")
        _save(work / "initial_data_audit", {"samples": inputs.samples, "coverage": inputs.coverage,
                                            "source_coverage": inputs.source_coverage, "source_audit": inputs.source_audit})
        original_names = tuple(inputs.features_by_arm["C"])
        alias = _financial_aliases(original_names)
        outcome_columns = [*FORECAST_KEYS, "forward_return", "holding_return", "entry_executable"]
        panel = _eligible(inputs, "C")[outcome_columns + list(original_names)].rename(columns=alias)
        names = tuple(alias.get(name, name) for name in original_names)
        LOG.info("Screening Pool C on %d initial stock-months only", len(panel))
        base = diagnose_factors(panel, names, window="train", rf=inputs.rf, blocks=BLOCKS,
                                parent_map={f: tuple(other for other in names if other != f) for f in names},
                                hac_lags=3, date_grid=_calendar(inputs), top_n=inputs.config.top_n,
                                coverage_frame=inputs.coverage_frames["C"].rename(columns=alias))
        derived = _derived_diagnostics(inputs, panel, "train")
        coverage = pd.concat([base["coverage_summary"], derived["coverage_summary"]], ignore_index=True)
        plans, dispositions = select_v2(base, derived, raw_coverage=coverage)
        _save(work / "initial_screen", base)
        _save(work / "initial_transforms", derived)
        _save(work, {"factor_dispositions": dispositions})
        if _hashes(Path(__file__).parent, SCREEN_CODE) != code or file_sha256(plan) != protocol_hash:
            raise ValueError("Selection code or protocol changed during initial training.")
        write_json(work / "frozen_config.json", {"frozen_utc": _utc(), "scope": "initial_train_only",
                   "plan_sha256": protocol_hash, "selection_code_sha256": code, "old_archives_sha256": archived,
                   "inputs_sha256": inputs.inputs_sha256, "plans": plans, "pool": "C Snapshot 5 complete",
                   "initial_artifacts_sha256": _hashes(work, _contents(work)), "validation_looks_in_stage": 0})
        LOG.info("Froze V2 from initial training: %s", plans)


def _source_pair(inputs, window):
    """Version effects conditional on exactly the same signal-time stock-month keys."""
    ordinary = _eligible(inputs, "O2M")
    snap = _eligible(inputs, "S2M")
    pd.testing.assert_frame_equal(ordinary[[*FORECAST_KEYS, "forward_return", "target_rank"]].reset_index(drop=True),
                                  snap[[*FORECAST_KEYS, "forward_return", "target_rank"]].reset_index(drop=True))
    names = inputs.features_by_arm["O2M"][-2:]
    other = inputs.features_by_arm["S2M"][-2:]
    rows = []
    ordinary_raw = inputs.raw_frames["O2M"]
    snapshot_raw = inputs.raw_frames["S2M"]
    for fa, fb in zip(names, other, strict=True):
        pair = ordinary[FORECAST_KEYS + ["forward_return", fa]].rename(columns={fa: "ordinary"})
        pair = pair.merge(snap[FORECAST_KEYS + [fb]].rename(columns={fb: "snapshot"}), on=FORECAST_KEYS, validate="1:1")
        raw = ordinary_raw[[*FORECAST_KEYS, fa]].rename(columns={fa: "raw_o"}).merge(
            snapshot_raw[[*FORECAST_KEYS, fb]].rename(columns={fb: "raw_s"}), on=FORECAST_KEYS, validate="1:1")
        pair = pair.merge(raw, on=FORECAST_KEYS, validate="1:1")
        for date, cross in pair.groupby("signal_date"):
            rho = cross[["ordinary", "snapshot"]].corr(method="spearman").iloc[0, 1]
            scored = cross[["ordinary", "snapshot", "forward_return"]].dropna().corr(method="spearman")
            top_o = set(cross.sort_values(["ordinary", "permno"], ascending=[False, True]).permno.head(50))
            top_s = set(cross.sort_values(["snapshot", "permno"], ascending=[False, True]).permno.head(50))
            rows.append((window, date, fa.removeprefix("ordinary_").removesuffix("_z"), len(cross), int(cross.forward_return.notna().sum()), rho,
                         scored.at["ordinary", "forward_return"], scored.at["snapshot", "forward_return"],
                         len(top_o & top_s), (cross.raw_s - cross.raw_o).abs().median(),
                         (cross.raw_s - cross.raw_o).median()))
    monthly = pd.DataFrame(rows, columns=["window", "signal_date", "feature", "stock_months", "mature_rows",
        "source_rank_corr", "ordinary_ic", "snapshot_ic", "top50_overlap", "median_absolute_raw_difference",
        "median_signed_raw_difference"])
    monthly["snapshot_minus_ordinary_ic"] = monthly.snapshot_ic - monthly.ordinary_ic
    stats = []
    for factor, group in monthly.groupby("feature"):
        hac = hac_mean(group.snapshot_minus_ordinary_ic, group.signal_date, lags=3)
        stats.append({"window": window, "feature": factor, "stock_months": int(group.stock_months.sum()),
                      "mature_rows": int(group.mature_rows.sum()), "mean_monthly_source_rank_corr": group.source_rank_corr.mean(),
                      "mean_top50_overlap": group.top50_overlap.mean(), "ordinary_ic": group.ordinary_ic.mean(),
                      "snapshot_ic": group.snapshot_ic.mean(), "median_monthly_abs_raw_difference": group.median_absolute_raw_difference.median(),
                      "snapshot_minus_ordinary_ic": hac["mean"], "hac_se": hac["hac_se"], "hac_t": hac["t_stat"],
                      "valid_months": hac["observations"], "p_value": 2 * norm.sf(abs(hac["t_stat"]))})
    summary = pd.DataFrame(stats)
    summary["q_value"] = _bh_adjusted(summary.p_value)
    return {"source_comparison_monthly": monthly, "source_comparison_summary": summary}


def _archive_stability(root, frozen):
    for path, digest in frozen["old_archives_sha256"].items():
        if file_sha256(root / path) != digest:
            raise ValueError(f"An archived input changed since the initial freeze: {path}")


def _frozen(out, plan, root):
    stage = out / "feature_selection_v2"
    frozen = read_json(stage / "frozen_config.json")
    if (frozen["scope"] != "initial_train_only" or frozen["plan_sha256"] != file_sha256(plan)
            or frozen["selection_code_sha256"] != _hashes(Path(__file__).parent, SCREEN_CODE)):
        raise ValueError("Input analysis code or preregistration differs from the initial-only freeze.")
    verify_artifacts(stage, frozen["initial_artifacts_sha256"])
    _archive_stability(root, frozen)
    return frozen


def _single(inputs, arm, names, window):
    from .comprehensive_single import _coverage_stability, single_factor_tables
    from .factor_engineering_metrics import _coverage_tables

    dates = _calendar(inputs)
    result = single_factor_tables(_eligible(inputs, arm), names, window=window, rf=inputs.rf,
                                  date_grid=dates, raw_frame=inputs.raw_frames[arm], hac_lags=3,
                                  top_n=inputs.config.top_n)
    coverage = _coverage_tables(inputs.coverage_frames[arm], list(names), window, dates)
    result["coverage_summary"] = coverage["coverage_summary"]
    result["coverage_monthly"] = coverage["coverage_monthly"]
    result["coverage_annual"], result["rolling_coverage"] = _coverage_stability(result)
    return result


def _v2_tables(inputs, plans, window):
    """Frozen feature proposals on the two source supports, with each Raw base retained."""
    source = _raw_derived(inputs)
    specs = (("A", ("core", "core_plus_ordinary")), ("C", ("core", "extended")))
    collected = {}
    for arm, keys in specs:
        raw = inputs.raw_frames[arm].rename(columns=_financial_aliases(inputs.features_by_arm[arm]))
        raw = raw.merge(source, on=FORECAST_KEYS, validate="1:1")
        factors = list(dict.fromkeys([*FEATURES, *(f for key in keys for f in plans[key])]))
        available = raw[factors].notna().all(axis=1)
        matched = raw.loc[available]
        scores, _ = standardize_cross_section(matched[factors], matched.signal_date, inputs.config.winsor_limits)
        outcomes = [*FORECAST_KEYS, "forward_return", "holding_return", "entry_executable"]
        observed = matched[FORECAST_KEYS].join(scores).merge(_eligible(inputs, arm)[outcomes], on=FORECAST_KEYS, validate="1:1")
        list_of_sets = {"raw_on_v2_keys": FEATURES, **{key: plans[key] for key in keys}}
        for label, names in list_of_sets.items():
            diag = diagnose_factors(observed, names, window=window, rf=inputs.rf, hac_lags=3,
                                   date_grid=_calendar(inputs), top_n=inputs.config.top_n)
            use = ("ic_summary", "ic_annual", "geometry", "vif", "turnover", "decile_spreads")
            _accumulate(collected, {name: diag[name] for name in use}, pool=arm, variant=label,
                        retained_rows=len(observed), original_rows=len(raw))
    return _joined(collected)


def diagnose(root, out, plan):
    from .comprehensive_incremental import incremental_tables
    from .comprehensive_inputs import load_inputs
    from .comprehensive_redundancy import diagnose_redundancy

    frozen = _frozen(out, plan, root)
    combined = {key: {} for key in ("data_audit", "single_factor", "redundancy", "incremental_information",
                                    "neutralization", "source_comparison", "v2_diagnostics")}
    with output_directory(out / "analysis") as work:
        began = _utc()
        for window in ("train", "validation"):
            inputs = load_inputs(root, window)
            if inputs.inputs_sha256 != frozen["inputs_sha256"]:
                raise ValueError("Sources changed between training selection and frozen validation.")
            LOG.info("Audited %s pools: %s", window, {arm: len(inputs.panels[arm]) for arm in ARMS})
            local = {"samples": inputs.samples, "coverage": inputs.coverage, "source_coverage": inputs.source_coverage,
                     "source_audit": inputs.source_audit}
            _accumulate(combined["data_audit"], local)
            eligible = {arm: _eligible(inputs, arm) for arm in ARMS}
            for arm in (*ARMS, *SUPPLEMENTAL):
                features = tuple(inputs.features_by_arm[arm]) if arm in ARMS else tuple(inputs.features_by_arm[arm][-2:])
                LOG.info("Single-factor diagnostics for %s in %s", arm, window)
                _accumulate(combined["single_factor"], _single(inputs, arm, features, window), pool=arm)
                if arm in ARMS:
                    dim = 2 if arm in ("A", "B") else 5
                    structure = diagnose_redundancy(eligible[arm], features[:-dim], features, window=window,
                                                    sample=arm, base_label="Market base", full_label="Full")
                    _accumulate(combined["redundancy"], structure, pool=arm)
            _accumulate(combined["source_comparison"], _source_pair(inputs, window))
            LOG.info("Partial ranks, cross-sectional regression and neutralization in %s", window)
            arm_features = {arm: inputs.features_by_arm[arm] for arm in ARMS}
            independent = incremental_tables(eligible, arm_features, window=window, rf=inputs.rf, lags=3)
            neutral = {name: tab for name, tab in independent.items() if name.startswith(("neutral", "residual"))}
            _accumulate(combined["incremental_information"], {name: tab for name, tab in independent.items() if name not in neutral})
            _accumulate(combined["neutralization"], neutral)
            _accumulate(combined["v2_diagnostics"], _v2_tables(inputs, frozen["plans"], window))
        for folder, tables in combined.items():
            _save(work / folder, _joined(tables))
        _archive_stability(root, frozen)
        write_json(work / "manifest.json", {"started_utc": began, "completed_utc": _utc(),
                   "selection_sha256": file_sha256(out / "feature_selection_v2" / "frozen_config.json"),
                   "inputs_sha256": frozen["inputs_sha256"], "code_sha256": _hashes(Path(__file__).parent,
                   sorted(p.name for p in Path(__file__).parent.glob("comprehensive*.py"))),
                   "existing_archives_verified": len(frozen["old_archives_sha256"]), "test_signals_used": 0,
                   "models_fitted": 0, "new_replays": 0, "frozen_validation_runs": 1,
                   "output_sha256": _hashes(work, _contents(work))})


def interpret(root, out, plan):
    from .comprehensive_model_interpretation import archived_model_tables

    frozen = _frozen(out, plan, root)
    with output_directory(out / "analysis" / "model_interpretation") as work:
        _save(work, archived_model_tables(root))
        _archive_stability(root, frozen)
        write_json(work / "manifest.json", {"completed_utc": _utc(), "new_replays": 0, "models_fitted": 0,
                   "output_sha256": _hashes(work, _contents(work))})


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("screen", "diagnose", "interpret", "figures"))
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--protocol", type=Path)
    args = cli.parse_args(argv)
    root = args.root.resolve()
    out = root / args.out
    plan = args.protocol or out / PLAN
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    with threadpool_limits(limits=1):
        if args.phase == "figures":
            from .comprehensive_figures import make_figures

            make_figures(out / "analysis")
        else:
            {"screen": screen, "diagnose": diagnose, "interpret": interpret}[args.phase](root, out, plan)


if __name__ == "__main__":
    main()
