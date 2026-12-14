"""Compare historical-vintage and ex-post financial factors on identical stock months."""

import numpy as np
import pandas as pd

from .factor_engineering_metrics import _rank_pair
from .features import standardize_cross_section
from .metrics import FORECAST_KEYS, hac_mean


LATEST_SOURCE = "ex_post_latest_compustat"
IDENTITY_FIELDS = ("gvkey", "fiscal_period_end")


def _unique_stock_months(frame):
    if frame[FORECAST_KEYS].isna().any().any() or frame.duplicated(FORECAST_KEYS).any():
        raise ValueError("Version diagnostics require nonmissing and unique stock-month keys.")


def _identities(frame, column):
    values = frame[column].astype("string").str.strip()
    if column.removesuffix("_latest") == "gvkey":
        return values.str.replace(r"^([0-9]+)\.0$", r"\1", regex=True).str.zfill(6)
    return pd.to_datetime(values, errors="raise").dt.normalize()


def _month_record(pairs, direction, top_n):
    vintage = pairs.vintage
    latest = pairs.latest
    change = latest - vintage
    differs = ~np.isclose(latest, vintage, rtol=1e-8, atol=1e-10)
    labelled = pairs.dropna(subset=["forward_return"])
    overlap = np.nan
    if len(pairs) >= top_n and vintage.nunique() > 1 and latest.nunique() > 1:
        order = direction < 0
        historical_names = pairs.sort_values(["vintage_z", "permno"], ascending=[order, True]).permno.head(top_n)
        latest_names = pairs.sort_values(["latest_z", "permno"], ascending=[order, True]).permno.head(top_n)
        overlap = len(set(historical_names) & set(latest_names))
    vintage_ic = _rank_pair(direction * labelled.vintage_z, labelled.forward_return)
    latest_ic = _rank_pair(direction * labelled.latest_z, labelled.forward_return)
    return {
        "paired_factor_rows": len(pairs),
        "paired_label_rows": len(labelled),
        "changed_rows": int(differs.sum()),
        "changed_share": float(differs.mean()) if len(differs) else np.nan,
        "mean_vintage": vintage.mean(),
        "mean_latest": latest.mean(),
        "mean_latest_minus_vintage": change.mean(),
        "mean_absolute_difference": change.abs().mean(),
        "median_absolute_difference": change.abs().median(),
        "p90_absolute_difference": change.abs().quantile(0.90),
        "rank_order_spearman": _rank_pair(vintage, latest),
        "top_n": top_n,
        "top_n_overlap_count": overlap,
        "top_n_replaced_fraction": 1 - overlap / top_n,
        "vintage_rank_ic": vintage_ic,
        "latest_rank_ic": latest_ic,
        "latest_minus_vintage_rank_ic": latest_ic - vintage_ic,
    }


def _window_data(merged, feature, identity, direction, calendar, config):
    fields = [feature, f"{feature}_latest"]
    numeric = merged[[*fields, "forward_return"]].apply(pd.to_numeric).astype(float)
    finite = np.isfinite(numeric[fields]).all(axis=1)
    paired = merged.loc[finite, FORECAST_KEYS].join(numeric.loc[finite]).rename(
        columns={feature: "vintage", f"{feature}_latest": "latest"})
    paired["forward_return"] = numeric.loc[finite, "forward_return"].where(np.isfinite(paired.forward_return))
    for name in identity:
        vintage_key = _identities(merged.loc[finite], name)
        latest_key = _identities(merged.loc[finite], f"{name}_latest")
        mismatch = vintage_key.isna() | latest_key.isna() | ~vintage_key.eq(latest_key)
        if mismatch.any():
            raise ValueError(f"{feature}: historical and latest version have different {name}.")

    scaled, _ = standardize_cross_section(paired[["vintage", "latest"]], paired.signal_date, config.winsor_limits)
    paired[["vintage_z", "latest_z"]] = scaled
    by_date = dict(iter(paired.groupby("signal_date", sort=False)))
    empty = paired.iloc[:0]
    monthly = pd.DataFrame.from_records([
        {"signal_date": date, **_month_record(by_date.get(date, empty), direction, config.top_n)}
        for date in calendar
    ])
    return paired, monthly


def _summary(paired, monthly, hac_lags):
    ic = monthly.dropna(subset=["vintage_rank_ic", "latest_rank_ic"])
    delta = hac_mean(ic.latest_minus_vintage_rank_ic, ic.signal_date, lags=hac_lags)
    difference = paired.latest - paired.vintage
    changed = int(monthly.changed_rows.sum())
    return {
        "calendar_months": len(monthly),
        "paired_factor_months": int(monthly.paired_factor_rows.gt(0).sum()),
        "paired_factor_rows": len(paired),
        "paired_label_rows": int(paired.forward_return.count()),
        "changed_rows": changed,
        "changed_share": changed / len(paired) if len(paired) else np.nan,
        "mean_vintage": paired.vintage.mean(),
        "mean_latest": paired.latest.mean(),
        "mean_latest_minus_vintage": difference.mean(),
        "mean_absolute_difference": difference.abs().mean(),
        "median_absolute_difference": difference.abs().median(),
        "p90_absolute_difference": difference.abs().quantile(0.90),
        "mean_monthly_rank_order_spearman": monthly.rank_order_spearman.mean(),
        "top_n": int(monthly.top_n.iloc[0]),
        "top_n_paired_months": int(monthly.top_n_overlap_count.count()),
        "mean_top_n_overlap_count": monthly.top_n_overlap_count.mean(),
        "mean_top_n_replaced_fraction": monthly.top_n_replaced_fraction.mean(),
        "paired_rank_ic_months": len(ic),
        "mean_vintage_rank_ic": ic.vintage_rank_ic.mean(),
        "mean_latest_rank_ic": ic.latest_rank_ic.mean(),
        "mean_latest_minus_vintage_rank_ic": delta["mean"],
        "rank_ic_difference_hac_se": delta["hac_se"],
        "rank_ic_difference_hac_t": delta["t_stat"],
        "rank_ic_difference_hac_95_lower": delta["mean"] - 1.959963984540054 * delta["hac_se"],
        "rank_ic_difference_hac_95_upper": delta["mean"] + 1.959963984540054 * delta["hac_se"],
        "rank_ic_difference_hac_lags": hac_lags,
    }


def version_comparison(scored_windows, latest_frame, factors, directions, config):
    """Evaluate matching historical financial periods without reading or scoring test rows.

    The latest release must build each ex-post ratio from the exact quarterly
    components used by the historical release. Available issuer and fiscal-end
    fields are independently checked here. Numeric differences and rank-order
    Spearman use raw factor values. Top N and Rank IC use monthly winsorized
    and standardized exposures on all matched factor rows, then IC excludes
    rows lacking mature outcome evidence.
    """
    limits = {
        "train": (config.train_start, config.initial_train_end),
        "validation": (config.validation_start, config.validation_end),
    }
    if not scored_windows or set(scored_windows).difference(limits):
        raise ValueError("Version comparison only accepts development-window labels.")
    if not latest_frame.source_version.eq(LATEST_SOURCE).all():
        raise ValueError("The comparison source must be explicitly identified as ex-post Compustat.")
    latest = latest_frame.copy()
    latest["signal_date"] = pd.to_datetime(latest.signal_date, errors="raise")
    _unique_stock_months(latest)
    if latest.signal_date.dt.to_period("M").ge(pd.Period(config.test_start, "M")).any():
        raise ValueError("Ex-post version comparison input must exclude test-period signals.")

    all_months, summaries = [], []
    for window, original in scored_windows.items():
        historical = original.copy()
        historical["signal_date"] = pd.to_datetime(historical.signal_date, errors="raise")
        _unique_stock_months(historical)
        periods = historical.signal_date.dt.to_period("M")
        start, end = limits[window]
        if historical.empty or not periods.between(pd.Period(start, "M"), pd.Period(end, "M")).all():
            raise ValueError(f"{window}: comparison labels extend beyond the configured window or are empty.")
        identity = tuple(name for name in IDENTITY_FIELDS if name in historical and name in latest)
        latest_columns = [*FORECAST_KEYS, *identity, *factors]
        historical_columns = [*latest_columns, "forward_return"]
        merged = historical[historical_columns].merge(
            latest[latest_columns], on=FORECAST_KEYS, how="inner", validate="one_to_one", suffixes=("", "_latest")
        )
        calendar = pd.DatetimeIndex(historical.signal_date.unique()).sort_values()
        for feature in factors:
            direction = directions[feature]
            if direction not in {-1, 1}:
                raise ValueError(f"{feature}: supply the frozen factor direction as -1 or 1.")
            paired, monthly = _window_data(merged, feature, identity, direction, calendar, config)
            metadata = {"window": window, "feature": feature, "source_version": LATEST_SOURCE,
                        "key_identity_checked": "|".join(identity) or "upstream_contract"}
            all_months.append(monthly.assign(**metadata))
            summaries.append({**metadata, **_summary(paired, monthly, config.hac_lags)})

    return {"version_monthly": pd.concat(all_months, ignore_index=True),
            "version_summary": pd.DataFrame.from_records(summaries)}
