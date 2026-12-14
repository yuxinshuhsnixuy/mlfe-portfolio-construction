"""Training-only, prespecified selection for the comprehensive factor blueprints."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .factor_engineering_transforms import cross_section_residual
from .features import FEATURES
from .fundamental_factors import FACTORS as SNAPSHOT_FEATURES
from .metrics import FORECAST_KEYS


DERIVED_FEATURES = ("vol_stress_21_252", "sector_relative_6m_resid")
CANDIDATES = (*FEATURES, *SNAPSHOT_FEATURES)
CORE_ROLES = {
    "medium_horizon_trend": ("mom_12_1", "mom_6m", "ma50_200", "mom_3m", "ma20_60"),
    "risk_level": ("idio_vol_252d", "vol_63d", "vol_252d", "vol_21d"),
    "trading_activity": ("avg_dollar_volume_21d", "relative_volume"),
    "market_exposure": ("beta_252d",),
}
EXTENDED_GROUPS = {
    "snapshot_value": ("bm", "ep"),
    "snapshot_operating": ("gross_profitability", "roe", "revenue_growth"),
}
MIN_COVERAGE_CORE = 0.97
MIN_COVERAGE_VALUE = 0.85
MIN_COVERAGE_OPERATING = 0.70
MIN_IC_MONTH_FRACTION = 0.95
MAX_TURNOVER = 0.80
MAX_DERIVED_TURNOVER = 0.90
MAX_ABS_CORRELATION = 0.80


def derive_v2_exposures(raw_frame):
    """Construct fixed transformations on the eligible signal-time cross-section.

    If the supplied cohort has an eligibility flag, it determines the fit pool.
    Without one, all supplied stock-month rows are members of the fit pool.
    Outcomes and label timing do not enter either expression.
    """
    keys = raw_frame.loc[:, FORECAST_KEYS]
    if not raw_frame.index.is_unique or keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Derived exposures require complete, unique stock-month keys and row indices.")
    monthly = keys.copy()
    monthly["eligible"] = raw_frame["eligible"] if "eligible" in raw_frame else True
    if monthly.eligible.isna().any() or not pd.api.types.is_bool_dtype(monthly.eligible):
        raise ValueError("Derived exposures require a nonmissing boolean signal-date eligibility flag.")
    values = raw_frame[["raw_vol_21d", "raw_vol_252d", "raw_sector_relative_6m", "raw_mom_6m"]].astype(float)
    values = values.where(np.isfinite(values))
    vol21 = values.raw_vol_21d.where(values.raw_vol_21d.gt(0))
    vol252 = values.raw_vol_252d.where(values.raw_vol_252d.gt(0))
    return pd.DataFrame({
        "vol_stress_21_252": (np.log(vol21) - np.log(vol252)).where(monthly.eligible),
        "sector_relative_6m_resid": cross_section_residual(values.raw_sector_relative_6m, values.raw_mom_6m, monthly),
    }, index=raw_frame.index)


def _validate_initial_tables(tables):
    for key in ("ic_summary", "ic_blocks", "coverage_summary", "correlations", "turnover"):
        if key not in tables or "window" not in tables[key]:
            continue
        labels = tables[key].window.dropna().astype(str).str.lower()
        if not labels.str.contains(r"(?:train|initial)", regex=True).all() or labels.str.contains(r"(?:val|test)").any():
            raise ValueError(f"Selection requires initial-training-only evidence in {key}.")
    if "ic_monthly" in tables and "signal_date" in tables["ic_monthly"]:
        dates = pd.to_datetime(tables["ic_monthly"].signal_date, errors="raise").dt.to_period("M")
        if dates.isna().any() or dates.gt(pd.Period("2015-11", freq="M")).any():
            raise ValueError("Selection evidence includes dates past the initial training window.")


def _source_coverages(tables, derived_tables, raw_coverage):
    if raw_coverage is None:
        source = pd.concat([table["coverage_summary"] for table in (tables, derived_tables)], ignore_index=True)
        return source.set_index("feature", verify_integrity=True).coverage.to_dict()
    if isinstance(raw_coverage, pd.DataFrame):
        return raw_coverage.set_index("feature", verify_integrity=True).coverage.to_dict()
    if isinstance(raw_coverage, (Mapping, pd.Series)):
        return dict(raw_coverage)
    raise TypeError("Supply full-source initial coverage as a factor-to-rate mapping or feature/coverage table.")


def _evidence(table, coverages, factors):
    summary = table["ic_summary"]
    turnover = table["turnover"].set_index("feature", verify_integrity=True)
    rank = summary.loc[summary.measure.eq("rank_ic")].set_index("feature", verify_integrity=True)
    partial = summary.loc[summary.measure.eq("partial_rank_ic")].set_index("feature", verify_integrity=True)
    blocks = table.get("ic_blocks", pd.DataFrame(columns=["feature", "measure", "mean_ic"]))
    evidence = {}
    for name in factors:
        rank_row = rank.loc[name] if name in rank.index else pd.Series(dtype=float)
        partial_row = partial.loc[name] if name in partial.index else pd.Series(dtype=float)
        churn = turnover.at[name, "mean_top_n_turnover"] if name in turnover.index else np.nan
        calendar = rank_row.get("calendar_months", 0)
        valid = rank_row.get("valid_months", 0)
        own_blocks = blocks.loc[blocks.feature.eq(name)]
        rank_blocks = own_blocks.loc[own_blocks.measure.eq("rank_ic"), "mean_ic"].dropna()
        partial_blocks = own_blocks.loc[own_blocks.measure.eq("partial_rank_ic"), "mean_ic"].dropna()
        rank_mean = rank_row.get("mean_ic", np.nan)
        partial_mean = partial_row.get("mean_ic", np.nan)
        evidence[name] = {
            "feature": name, "source_coverage": coverages.get(name, np.nan),
            "c_initial_calendar_months": calendar, "c_initial_valid_rank_ic_months": valid,
            "c_initial_valid_rank_ic_fraction": valid / calendar if calendar > 0 else np.nan,
            "c_initial_top50_turnover": churn,
            "c_initial_rank_ic": rank_mean, "c_initial_rank_hac_t": rank_row.get("hac_t", np.nan),
            "c_initial_rank_bh_p": rank_row.get("p_value_bh_fdr", np.nan),
            "c_initial_rank_positive_rate": rank_row.get("positive_rate", np.nan),
            "c_initial_rank_blocks_available": len(rank_blocks),
            "c_initial_rank_sign_aligned_blocks": int(np.sign(rank_blocks).eq(np.sign(rank_mean)).sum()),
            "c_initial_partial_rank_ic": partial_mean, "c_initial_partial_hac_t": partial_row.get("hac_t", np.nan),
            "c_initial_partial_bh_p": partial_row.get("p_value_bh_fdr", np.nan),
            "c_initial_partial_controls": partial_row.get("controls", ""),
            "c_initial_partial_blocks_available": len(partial_blocks),
            "c_initial_partial_sign_aligned_blocks": int(np.sign(partial_blocks).eq(np.sign(partial_mean)).sum()),
            "max_abs_c_spearman_to_kept_raw_and_snapshot": np.nan,
            "selection_role": "raw_reference" if name in FEATURES else "awaiting_prespecified_screen",
            "reason": "raw_reference_only" if name in FEATURES else "",
        }
    return evidence


def _base_failures(row, coverage, turnover):
    failures = []
    if not row["source_coverage"] >= coverage:
        failures.append("initial_source_coverage")
    if not row["c_initial_valid_rank_ic_fraction"] >= MIN_IC_MONTH_FRACTION:
        failures.append("initial_c_rank_ic_month_coverage")
    if not row["c_initial_top50_turnover"] <= turnover:
        failures.append("initial_c_top50_turnover")
    return failures


def _correlation_lookup(table):
    pairs = {}
    for first, second, value in table[["feature_a", "feature_b", "mean_spearman"]].itertuples(index=False, name=None):
        key = frozenset((first, second))
        if key in pairs:
            raise ValueError("The initial C correlation table contains duplicate pairs.")
        pairs[key] = value
    return pairs


def select_v2(tables, derived_tables, *, raw_coverage=None):
    """Return ordered Core, ordinary-valuation bridge, and Extended plans and dispositions.

    Both diagnostic collections must be initial-only. ``raw_coverage`` maps each
    exposure to coverage over full r1 initial eligibility, including months that
    are empty in C. If omitted, the supplied coverage summaries must use that
    denominator. IC magnitude and significance are evidence only.
    """
    _validate_initial_tables(tables)
    _validate_initial_tables(derived_tables)
    coverage = _source_coverages(tables, derived_tables, raw_coverage)
    decisions = {**_evidence(tables, coverage, CANDIDATES),
                 **_evidence(derived_tables, coverage, DERIVED_FEATURES)}
    core_raw = []
    for role, choices in CORE_ROLES.items():
        chosen = False
        for feature in choices:
            row = decisions[feature]
            row["selection_role"] = role
            failed = _base_failures(row, MIN_COVERAGE_CORE, MAX_TURNOVER)
            if chosen:
                row["reason"] = "higher_priority_core_choice"
            elif failed:
                row["reason"] = "|".join(failed)
            else:
                row["reason"] = "passed_prespecified_core_quality"
                core_raw.append(feature)
                chosen = True

    core = list(core_raw)
    for feature in DERIVED_FEATURES:
        row = decisions[feature]
        row["selection_role"] = "fixed_derived_core"
        failed = _base_failures(row, MIN_COVERAGE_CORE, MAX_DERIVED_TURNOVER)
        row["reason"] = "|".join(failed) if failed else "passed_prespecified_derived_quality"
        if not failed:
            core.append(feature)
    if not core:
        raise ValueError("No Core role passed the registered initial quality and turnover gates.")

    correlations = _correlation_lookup(tables["correlations"])
    additions = []
    for group, choices in EXTENDED_GROUPS.items():
        threshold = MIN_COVERAGE_VALUE if group == "snapshot_value" else MIN_COVERAGE_OPERATING
        chosen = False
        for feature in choices:
            row = decisions[feature]
            row["selection_role"] = group
            failed = _base_failures(row, threshold, MAX_TURNOVER)
            benchmark = [*core_raw, *additions]
            correlations_to_kept = [correlations.get(frozenset((feature, kept)), np.nan) for kept in benchmark]
            if correlations_to_kept:
                values = np.asarray(correlations_to_kept, dtype=float)
                maximum = np.abs(values).max()
                row["max_abs_c_spearman_to_kept_raw_and_snapshot"] = maximum
                if not maximum < MAX_ABS_CORRELATION:
                    failed.append("initial_c_spearman_redundancy_or_missing")
            if chosen:
                row["reason"] = "higher_priority_snapshot_choice"
            elif failed:
                row["reason"] = "|".join(failed)
            else:
                row["reason"] = "passed_prespecified_snapshot_quality"
                additions.append(feature)
                chosen = True

    ordinary = [*core, "bm", "ep"]
    extended = [*core, *additions]
    for feature, row in decisions.items():
        row.update(in_core=feature in core, in_core_plus_ordinary=feature in ordinary,
                   ordinary_bridge=feature in SNAPSHOT_FEATURES[:2], in_extended=feature in extended,
                   snapshot_addition=feature in additions,
                   classification="research_only_structural_probe" if feature in extended else "diagnostic_or_reference")
    plans = {"core": core, "core_plus_ordinary": ordinary, "extended": extended, "snapshot_additions": additions}
    return plans, pd.DataFrame(decisions.values())
