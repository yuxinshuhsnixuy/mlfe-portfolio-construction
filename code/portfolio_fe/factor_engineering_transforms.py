"""Point-in-time transformations for the exploratory Engineered feature set."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .factor_engineering_daily import DAILY_CANDIDATES
from .features import FEATURES, standardize_cross_section


KEYS = ["signal_date", "permno"]
DERIVED_CANDIDATES = (
    "log_market_cap",
    "vol_stress_21_252",
    "sector_mom_6_1",
    "sector_mom_6_1_resid",
    "ma50_200_resid",
    "dollar_volume_size_resid",
)


def _eligible(frame):
    eligible = frame["eligible"]
    if not pd.api.types.is_bool_dtype(eligible) or eligible.isna().any():
        raise ValueError("Engineered transformations require a boolean r1 eligibility flag.")
    return eligible


def _validate_alignment(exposures, frame):
    if not (exposures.index.equals(frame.index) and frame.index.is_unique):
        raise ValueError("Engineered exposures and the r1 cohort must use unique, aligned row indices.")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Engineered transformations require unique, nonmissing stock-month keys.")


def _finite(values):
    return values.astype(float).replace([np.inf, -np.inf], np.nan)


def _positive_log(values):
    values = _finite(values)
    return np.log(values.where(values.gt(0)))


def industry_peer_relative(values, frame, minimum_peers):
    """Subtract the leave-one-out mean in historical FF12 among eligible names."""
    values = _finite(values).where(_eligible(frame) & frame["ff12"].between(1, 12).fillna(False))
    groups = values.groupby([frame["signal_date"], frame["ff12"]], sort=False)
    peer_count = groups.transform("count") - 1
    peer_sum = groups.transform("sum") - values
    return values - peer_sum / peer_count.where(peer_count.ge(minimum_peers))


def cross_section_residual(values, controls, frame):
    """Residuals from an exposure-on-exposure OLS with an intercept in each month."""
    sample = pd.DataFrame({"value": _finite(values), "control": _finite(controls)}, index=frame.index)
    sample = sample.loc[_eligible(frame)].dropna()
    residuals = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, group in sample.groupby(frame["signal_date"], sort=False):
        if len(group) < 3 or group["control"].nunique() < 2:
            continue
        control = group["control"].to_numpy()
        centered_control = control - control.mean()
        value = group["value"].to_numpy()
        centered_value = value - value.mean()
        slope = np.dot(centered_value, centered_control) / np.dot(centered_control, centered_control)
        error = centered_value - slope * centered_control
        # A perfect linear fit should not turn roundoff into an input feature.
        tolerance = 32 * np.finfo(float).eps * np.max(np.abs(value))
        if np.max(np.abs(error)) <= tolerance:
            error.fill(0.0)
        residuals.loc[group.index] = error
    return residuals


def construct_engineered_exposures(frame, minimum_peers):
    """Build aligned original and engineered exposures without reading any outcome column."""
    _validate_alignment(frame, frame)
    raw = frame[[f"raw_{feature}" for feature in FEATURES]].set_axis(FEATURES, axis="columns")
    exposures = _finite(pd.concat([raw, frame[list(DAILY_CANDIDATES)]], axis="columns"))
    exposures["log_market_cap"] = _positive_log(frame["signal_market_cap_usd"])
    exposures["vol_stress_21_252"] = _positive_log(exposures["vol_21d"]) - _positive_log(exposures["vol_252d"])
    momentum = exposures["mom_6_1"]
    sector_momentum = industry_peer_relative(momentum, frame, minimum_peers)
    exposures["sector_mom_6_1"] = sector_momentum
    exposures["sector_mom_6_1_resid"] = cross_section_residual(sector_momentum, momentum, frame)
    exposures["ma50_200_resid"] = cross_section_residual(exposures["ma50_200"], exposures["mom_6m"], frame)
    exposures["dollar_volume_size_resid"] = cross_section_residual(
        exposures["avg_dollar_volume_21d"], exposures["log_market_cap"], frame,
    )
    return exposures


def _raw_z_score(values, dates):
    by_date = values.groupby(dates, sort=False)
    means = by_date.transform("mean")
    deviation = by_date.transform("std", ddof=0)
    constant = deviation.eq(0) & values.notna()
    z_score = (values - means) / deviation.mask(deviation.eq(0))
    return z_score.mask(constant, 0.0)


def preprocessing_variants(exposures, frame, winsor_limits, neutral_features=(), minimum_peers=3):
    """Supply matched signal-time transforms for sensitivity, before any label filtering."""
    _validate_alignment(exposures, frame)
    dates = frame["signal_date"]
    values = _finite(exposures).where(_eligible(frame))
    clipped = values.copy()
    by_date = values.groupby(dates, sort=False)
    for _, group in by_date:
        limits = group.quantile(list(winsor_limits))
        clipped.loc[group.index] = group.clip(limits.iloc[0], limits.iloc[1], axis="columns")
    percentile = (by_date.rank(method="average") - 0.5) / by_date.transform("count")
    standardized, _ = standardize_cross_section(values, dates, winsor_limits)
    variants = {
        "raw": values,
        "winsorized": clipped,
        "z_score": _raw_z_score(values, dates),
        "winsor_z": standardized,
        "percentile_rank": percentile,
        "rank_gaussian": pd.DataFrame(ndtri(percentile), index=values.index, columns=values.columns),
    }
    if neutral_features:
        industry = pd.DataFrame({feature: industry_peer_relative(values[feature], frame, minimum_peers)
                                 for feature in neutral_features})
        cap = _positive_log(frame["signal_market_cap_usd"])
        size = pd.DataFrame({feature: cross_section_residual(values[feature], cap, frame)
                             for feature in neutral_features})
        variants["industry_neutral_z"], _ = standardize_cross_section(industry, dates, winsor_limits)
        variants["size_neutral_z"], _ = standardize_cross_section(size, dates, winsor_limits)
    return variants


def final_feature_frame(exposures, frame, selected, winsor_limits):
    """Preserve all r1 keys and standardize the frozen factors on their complete rows."""
    _validate_alignment(exposures, frame)
    selected = list(selected)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("The frozen Engineered feature list must be nonempty and unique.")
    raw = _finite(exposures.loc[:, selected])
    missing = raw.isna()
    original = _eligible(frame)
    eligible = original & ~missing.any(axis="columns")
    standardized, _ = standardize_cross_section(raw.loc[eligible], frame["signal_date"], winsor_limits)
    output = frame[KEYS].copy()
    output["engineered_eligible"] = eligible
    reason = pd.Series("", index=frame.index, dtype="string")
    original_reason = frame["exclusion_reason"].fillna("").astype("string")
    excluded = ~original
    reason.loc[excluded] = "r1_ineligible" + (":" + original_reason.loc[excluded]).where(
        original_reason.loc[excluded].ne(""), "",
    )
    new_exclusions = missing.loc[original & ~eligible]
    reason.loc[new_exclusions.index] = [
        "missing:" + ",".join(name for name, is_missing in zip(selected, row, strict=True) if is_missing)
        for row in new_exclusions.to_numpy(dtype=bool)
    ]
    output["exclusion_reason"] = reason
    return output.join(raw.add_prefix("eng_raw_")).join(standardized.add_prefix("eng_"))
