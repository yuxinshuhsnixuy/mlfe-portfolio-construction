"""Phase 14D valuation comparisons with development-only outcomes and fixed lag checks."""

import argparse
from hashlib import sha256
from itertools import combinations
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import StudyConfig
from .data import file_sha256
from .factor_diagnostics import check_tuning_samples, select_windows
from .factor_engineering_metrics import _rank_pair
from .factor_engineering_study import load_r1_window
from .features import FEATURES, standardize_cross_section
from .fundamental_factors import next_session
from .metrics import hac_mean
from .models import _sample_fingerprint, _validate_ranked
from .pipeline import _valuation_panel, output_directory, read_frame, read_json, write_json
from .returns import rank_labels


LOG = logging.getLogger(__name__)
KEY = ["signal_date", "permno"]
FACTORS = ("bm", "ep")
RAW = [f"raw_{name}" for name in FEATURES]
DEPLOYMENT = {"A": "ordinary Compustat proxy / historical SEC dates / ex-post amounts",
              "B": "original snapshot / exploratory", "C": "corrected snapshot / exploratory"}
DATE_COLUMNS = [*KEY[:1], "fiscal_period_end", "public_date", "available_date"]
TRACE_IDENTITY = ("gvkey", "cik", "datadate", "sec_period_end", "fyr", "fyearq", "fqtr", "curcdq")
TRACE_REQUIRED = [*KEY, *TRACE_IDENTITY, "used_by", "quarter_offset", "ceqq", "niq", "market_equity_usd_m",
                  "available_date", "version_evidence_date"]


def _development(panel_path, schedule_path, fit_audit, config):
    if config.validation_end >= config.test_start:
        raise ValueError("Development windows must end before formal test.")
    train = load_r1_window(panel_path, config.train_start, config.initial_train_end, "train")
    validation = load_r1_window(panel_path, config.validation_start, config.validation_end, "validation")
    combined = pd.concat([train, validation], ignore_index=True)
    schedule = read_frame(schedule_path)
    _, _, _, reference = select_windows(combined, schedule, config)
    check_tuning_samples(reference, read_frame(fit_audit))
    _validate_ranked(combined)
    fields = [*KEY, "eligible", "split", "forward_return", "label_known_date", "target_rank", "rank_known_date"]
    hashes = pd.util.hash_pandas_object(combined[fields], index=False).to_numpy(dtype="<u8")
    return combined, reference, sha256(hashes.tobytes()).hexdigest()


def _require_keys(frame, label):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f"Missing or duplicate stock-month key in {label}.")


def _valuation(path, universe, panel, sessions, config):
    source = pd.read_csv(path, parse_dates=DATE_COLUMNS, dtype={"gvkey": "string"}, float_precision="round_trip")
    _require_keys(source, path)
    if not source[KEY].equals(universe[KEY]):
        raise ValueError(f"{path} must preserve the archival membership keys and physical row order.")
    source = source.loc[source.signal_date.isin(panel.signal_date)].copy()
    membership = panel[KEY].merge(source[KEY], how="left", on=KEY, validate="1:1", indicator=True)
    if not membership._merge.eq("both").all():
        raise ValueError(f"{path} does not cover the prepared development keys.")
    evidence = source[list(FACTORS)].notna().any(axis=1)
    active = source.loc[evidence]
    valid = (
        ~np.isinf(active[list(FACTORS)]).any(axis=1)
        & active.gvkey.str.fullmatch(r"\d{6}", na=False)
        & active.public_date.ge(active.fiscal_period_end)
        & active.available_date.eq(next_session(active.public_date, sessions))
        & active.available_date.le(active.signal_date)
        & (active.signal_date - active.fiscal_period_end).dt.days.between(0, config.valuation_max_age)
    )
    if not valid.all() or source.valuation_status.isna().any():
        raise ValueError(f"{path} has a populated valuation without valid public dating or identifiers.")
    return source


def _trace(path, panel_keys):
    retained = []
    planned = set(panel_keys.signal_date.dt.strftime("%Y-%m-%d"))
    for chunk in pd.read_csv(path, usecols=TRACE_REQUIRED, dtype={"gvkey": "string", "cik": "string"},
                             chunksize=150_000, float_precision="round_trip"):
        used = chunk.used_by.str.contains(r"(?:^|\|)(?:bm|ep)(?:\||$)", na=False)
        retained.append(chunk.loc[used & chunk.signal_date.isin(planned)].copy())
    trace = pd.concat(retained, ignore_index=True)
    trace["cik"] = trace.cik.str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)
    for name in ("signal_date", "datadate", "sec_period_end", "available_date", "version_evidence_date"):
        trace[name] = pd.to_datetime(trace[name], format="%Y-%m-%d")
    trace = trace.merge(panel_keys, on=KEY, how="inner", validate="m:1")
    if trace.duplicated([*KEY, "quarter_offset"]).any():
        raise ValueError(f"Duplicate component lineage in {path}.")
    if not (trace.datadate.le(trace.available_date) & trace.available_date.le(trace.version_evidence_date)
            & trace.version_evidence_date.le(trace.signal_date) & trace.market_equity_usd_m.gt(0)
            & trace.cik.str.fullmatch(r"\d{10}", na=False) & trace.cik.ne("0000000000")
            & trace.curcdq.eq("USD")).all():
        raise ValueError(f"Incomplete or future component evidence in {path}.")
    return trace


def _factor_provenance(exposure, trace, factor):
    n = 1 if factor == "bm" else 4
    field = "ceqq" if factor == "bm" else "niq"
    used = trace.loc[trace.used_by.str.contains(rf"(?:^|\|){factor}(?:\||$)", na=False)]
    wide = used.pivot(index=KEY, columns="quarter_offset", values=[*TRACE_IDENTITY, "market_equity_usd_m", field])
    if not len(wide):
        wide = wide.reindex(columns=pd.MultiIndex.from_product([(*TRACE_IDENTITY, "market_equity_usd_m", field), range(n)]))
    if set(wide.columns.get_level_values(1)) != set(range(n)) or wide.isna().any().any():
        raise ValueError(f"Missing or unexpected {factor} quarter offsets in the source lineage.")
    source = exposure.set_index(KEY).sort_index()
    expected = source.loc[source[factor].notna()]
    if not wide.index.equals(expected.index):
        raise ValueError(f"The {factor} lineage keys differ from the nonblank exposures on the development panel.")
    for name in ("gvkey", "fyr"):
        if not wide[name].eq(wide[name].iloc[:, 0], axis=0).all().all():
            raise ValueError(f"The issuer/quarter convention changed inside a {factor} record.")
    cap = wide["market_equity_usd_m"].astype(float)
    if not np.isclose(cap.to_numpy(), cap.iloc[:, [0]].to_numpy(), rtol=1e-12, atol=0).all():
        raise ValueError(f"Unequal denominator inside a {factor} record.")
    if n > 1:
        ordinal = wide["fyearq"].astype(int) * 4 + wide["fqtr"].astype(int)
        if not ordinal.diff(axis=1).iloc[:, 1:].eq(-1).all().all():
            raise ValueError(f"Non-continuous {factor} fiscal lineage.")
    if not (wide["datadate", 0].eq(expected.fiscal_period_end) & wide["gvkey", 0].eq(expected.gvkey)).all():
        raise ValueError(f"The displayed {factor} anchor disagrees with its lineage.")
    amount = wide[field].astype(float).sum(axis=1, min_count=n)
    if not np.isclose(amount / cap.iloc[:, 0], expected[factor], rtol=1e-12, atol=1e-13).all():
        raise ValueError(f"Independent {factor} amount/cap reconstruction disagrees with the source table.")
    identity = wide.loc[:, wide.columns.get_level_values(0).isin(TRACE_IDENTITY)]
    return identity, pd.DataFrame({"cap": cap.iloc[:, 0], "amount": amount})


def strict_pair_match(left, right):
    """Same key, issuer identity, anchor, four fiscal periods and cap for both B/M and E/P."""
    matches = {}
    for factor in FACTORS:
        a, a_amount = left[factor]
        b, b_amount = right[factor]
        common = a.index.intersection(b.index)
        same_issuer = a.loc[common, "gvkey"].eq(b.loc[common, "gvkey"]).all(axis=1)
        same_issuer &= a.loc[common, "cik"].eq(b.loc[common, "cik"]).all(axis=1)
        same_quarters = a.loc[common].eq(b.loc[common]).all(axis=1)
        same_cap = np.isclose(a_amount.loc[common, "cap"], b_amount.loc[common, "cap"], rtol=1e-12, atol=0)
        matched = pd.DataFrame({"same_issuer": same_issuer, "same_fiscal_identity": same_quarters,
                                "same_cap": same_cap}, index=common)
        matches[factor] = matched.assign(strict=matched.all(axis=1))
    common = matches["bm"].index.intersection(matches["ep"].index)
    same = matches["bm"].loc[common, "strict"] & matches["ep"].loc[common, "strict"]
    return matches, common[same]


def _pool(panel, mask, ratios, config):
    frame = panel.loc[mask].copy()
    inputs = frame[RAW].join(ratios.loc[frame.index])
    scaled, _ = standardize_cross_section(inputs, frame.signal_date, config.winsor_limits)
    if not np.isfinite(scaled.to_numpy(dtype=float)).all():
        raise ValueError("A member of a matched valuation cohort has an invalid scaled feature.")
    ranked = rank_labels(frame)
    _validate_ranked(ranked)
    cutoff = ranked.split.map({"train": pd.Timestamp(config.initial_fit_date),
                               "validation": pd.Timestamp(config.final_fit_date)})
    mature = ranked.target_rank.notna() & ranked.label_known_date.le(cutoff) & ranked.rank_known_date.le(cutoff)
    return ranked.assign(mature=mature), scaled


def _hash_inputs(frame, scaled):
    # Date is a key and rows are in archival sorted order. Both paired arms use this same digest.
    data = frame[[*KEY, "target_rank", "rank_known_date", "mature"]].join(scaled[RAW])
    return sha256(pd.util.hash_pandas_object(data, index=False).to_numpy(dtype="<u8").tobytes()).hexdigest()


def _coverage_counts(panel, dated):
    rows, details, composition = [], [], []
    for (window, date), group in panel.groupby(["split", "signal_date"], sort=True):
        mask = group.eligible
        sample = dated.loc[group.index[mask]]
        for name in (*FACTORS, "pair"):
            values = sample[list(FACTORS)].notna().all(axis=1) if name == "pair" else sample[name].notna()
            age = (sample.signal_date - sample.fiscal_period_end).dt.days[values]
            rows.append((window, date, name, len(sample), int(values.sum()), age.mean(), age.median(), age.quantile(.9)))
        details.extend((window, date, state, count) for state, count in sample.valuation_status.value_counts().items())
    base = panel.loc[panel.eligible, [*KEY, "split", "ff12", "signal_market_cap_usd"]].copy()
    size_rank = base.groupby("signal_date").signal_market_cap_usd.rank(method="average", pct=True)
    base["size_bin"] = np.ceil(size_rank * 5).astype("Int64")
    base["bm"] = dated.bm.notna()
    base["ep"] = dated.ep.notna()
    base["pair"] = base.bm & base.ep
    for group_name in ("ff12", "size_bin"):
        for (window, bucket), part in base.groupby(["split", group_name], dropna=False):
            composition.append((window, group_name, bucket, len(part), *part[["bm", "ep", "pair"]].sum()))
    names = ["window", "signal_date", "factor", "r1_eligible", "available", "mean_fiscal_age_days",
             "median_fiscal_age_days", "p90_fiscal_age_days"]
    return (pd.DataFrame(rows, columns=names),
            pd.DataFrame(details, columns=["window", "signal_date", "status", "eligible_rows"]),
            pd.DataFrame(composition, columns=["window", "dimension", "bucket", "r1_eligible", "bm", "ep", "pair"]))


def _fit_pool_summary(cohort, ranked, scaled):
    rows = []
    for window in ("train", "validation"):
        subset = ranked.loc[ranked.split.eq(window)]
        mature = subset.loc[subset.mature]
        monthly = subset.groupby("signal_date").size()
        rows.append({"cohort": cohort, "window": window, "eligible_rows": len(subset), "mature_label_rows": len(mature),
                     "eligible_months": len(monthly), "mature_label_months": mature.signal_date.nunique(),
                     "months_at_least_50": int(monthly.ge(50).sum()), "eligible_key_sha256": _sample_fingerprint(subset),
                     "mature_key_sha256": _sample_fingerprint(mature),
                     "same_pool_raw_target_sha256": _hash_inputs(subset, scaled.loc[subset.index])})
    return rows


def _diagnose_ic(cohort, ranked, scaled, source, config):
    rows = []
    for (window, date), month in ranked.groupby(["split", "signal_date"], sort=True):
        mature = month.loc[month.mature]
        scores = scaled.loc[mature.index]
        for factor in FACTORS:
            data = scores[f"{source}_{factor}"]
            rows.append((cohort, source, window, date, factor, len(mature), _rank_pair(data, mature.target_rank)))
    return pd.DataFrame(rows, columns=["cohort", "source", "window", "signal_date", "factor", "mature_rows", "rank_ic"])


def _differences(panel, dated, components, strict_keys, left, right, cohort, scaled, config):
    rows = []
    for (window, date), month in panel.groupby(["split", "signal_date"], sort=True):
        part = month.loc[month.eligible]
        for factor in (*FACTORS, "pair"):
            fields = list(FACTORS) if factor == "pair" else [factor]
            a = dated[left].loc[part.index, fields].notna().all(axis=1)
            b = dated[right].loc[part.index, fields].notna().all(axis=1)
            common = a & b
            full_keys = pd.MultiIndex.from_frame(part[KEY])
            strict = part.index[full_keys.isin(strict_keys)]
            usable = len(strict)
            resolution = {"window": window, "signal_date": date, "comparison": f"{left}-{right}", "cohort": cohort,
                          "factor": factor, "left_covered": int(a.sum()), "right_covered": int(b.sum()),
                          "common_covered": int(common.sum()), "right_added": int((b & ~a).sum()),
                          "right_lost": int((a & ~b).sum()), "strict_rows": usable}
            if factor != "pair" and usable:
                prices = scaled.loc[strict, [f"{left}_{factor}", f"{right}_{factor}"]]
                old = dated[left].loc[strict, factor]
                new = dated[right].loc[strict, factor]
                dif = new - old
                pk = pd.MultiIndex.from_frame(panel.loc[strict, KEY])
                amount_a = components[left][factor][1].loc[pk, "amount"].to_numpy()
                amount_b = components[right][factor][1].loc[pk, "amount"].to_numpy()
                changed = ~np.isclose(amount_a, amount_b, rtol=1e-10, atol=1e-12)
                top_overlap = np.nan
                if usable >= config.top_n:
                    keys = panel.loc[strict, "permno"]
                    tops = [set(prices.assign(permno=keys).sort_values([column, "permno"], ascending=[False, True])
                                .permno.head(config.top_n)) for column in prices]
                    top_overlap = len(tops[0] & tops[1]) / config.top_n
                resolution.update({"amount_changed_rows": int(changed.sum()),
                                   "mean_amount_delta_usd_m": np.mean(amount_b - amount_a),
                                   "mean_absolute_amount_delta_usd_m": np.mean(np.abs(amount_b - amount_a)),
                                   "mean_ratio_delta": dif.mean(), "mean_abs_ratio_delta": dif.abs().mean(),
                                   "score_rank_spearman": _rank_pair(prices.iloc[:, 0], prices.iloc[:, 1]),
                                   "top50_overlap_share": top_overlap})
            rows.append(resolution)
    return rows


def _lag_comparison(panel, base, lagged):
    rows = []
    for (window, date), month in panel.groupby(["split", "signal_date"], sort=True):
        idx = month.index[month.eligible]
        for name in (*FACTORS, "pair"):
            fields = list(FACTORS) if name == "pair" else [name]
            mask_base = base.loc[idx, fields].notna().all(axis=1)
            mask_lag = lagged.loc[idx, fields].notna().all(axis=1)
            overlap = idx[mask_base & mask_lag]
            if not np.isclose(base.loc[overlap, "market_equity_usd_m"], lagged.loc[overlap, "market_equity_usd_m"],
                              rtol=1e-12, atol=0).all():
                raise ValueError("The lag comparison changed the signal-date company market equity denominator.")
            age = (lagged.signal_date - lagged.fiscal_period_end).dt.days
            age_delta = (base.loc[overlap, "fiscal_period_end"] - lagged.loc[overlap, "fiscal_period_end"]).dt.days
            result = {"window": window, "signal_date": date, "factor": name, "r1_eligible": len(idx),
                      "base_available": int(mask_base.sum()), "lag_available": int(mask_lag.sum()), "overlap": len(overlap),
                      "lag_added": int((mask_lag & ~mask_base).sum()), "lag_lost": int((mask_base & ~mask_lag).sum()),
                      "median_lag_fiscal_age_days": age.loc[idx[mask_lag]].median(),
                      "mean_fiscal_age_change_days": age_delta.mean()}
            if name != "pair":
                old = base.loc[overlap, name]
                new = lagged.loc[overlap, name]
                old_amount = old * base.loc[overlap, "market_equity_usd_m"]
                new_amount = new * lagged.loc[overlap, "market_equity_usd_m"]
                same = np.isclose(old_amount, new_amount, rtol=1e-10, atol=1e-12)
                result.update({"amount_changed_rows": int((~same).sum()), "mean_amount_delta_usd_m": (new_amount - old_amount).mean(),
                               "mean_abs_amount_delta_usd_m": (new_amount - old_amount).abs().mean(),
                               "mean_abs_ratio_delta": (new - old).abs().mean()})
            rows.append(result)
    return pd.DataFrame(rows)


def _as_panel(source, panel):
    return panel[KEY].merge(source, on=KEY, how="left", validate="1:1")


def _verify_snapshot_lag(source, sessions, scenario):
    active = source.loc[source[list(FACTORS)].notna().any(axis=1)].copy()
    clocks = ["pointdate", "snapshot_available_date", "vendor_available_date", "version_evidence_date", "sec_state_start"]
    for clock in clocks:
        active[clock] = pd.to_datetime(active[clock], format="%Y-%m-%d")
    vendor_month_end = active.pointdate + pd.offsets.MonthEnd(0)
    if scenario == "month":
        vendor_month_end = vendor_month_end + pd.offsets.MonthEnd(1)
    positions = sessions.searchsorted(vendor_month_end, side="right") + {"5": 5, "10": 10}.get(scenario, 0)
    if not (positions < len(sessions)).all():
        raise ValueError(f"The {scenario} lag contains an anchor outside the available trading calendar.")
    expected = active[["available_date", "snapshot_available_date", "vendor_available_date"]].max(axis=1)
    if not (active.snapshot_available_date.eq(sessions.take(positions))
            & active.version_evidence_date.eq(expected) & active.version_evidence_date.le(active.signal_date)
            & active.sec_state_start.eq(active.available_date)).all():
        raise ValueError(f"The reported {scenario} anchor clocks disagree with the fixed lag rule.")


def _verify_canonical_pool(panel, source, proposed, proposed_scaled, sessions, config):
    market = SimpleNamespace(valuation=source, benchmark=pd.DataFrame({"date": sessions}))
    canonical, _ = _valuation_panel(panel.copy(), market, config)
    expected = canonical.loc[canonical.eligible].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected[KEY], proposed[KEY].reset_index(drop=True))
    comparisons = [["target_rank", "rank_known_date"], [*FEATURES, "bm_z", "ep_z"]]
    pd.testing.assert_frame_equal(expected[comparisons[0]], proposed[comparisons[0]].reset_index(drop=True))
    pd.testing.assert_frame_equal(expected[comparisons[1]],
                                  proposed_scaled.reset_index(drop=True).set_axis(comparisons[1], axis=1),
                                  check_dtype=False)


def _amount_summary(panel, components):
    data = []
    for source, by_factor in components.items():
        for factor, (_, amount) in by_factor.items():
            info = panel.loc[panel.eligible, [*KEY, "split"]].set_index(KEY).join(amount, how="inner")
            for window, selected in info.groupby("split"):
                selected = selected.assign(valuation_ratio=selected.amount / selected.cap)
                stats = selected[["cap", "amount", "valuation_ratio"]].describe(percentiles=[.01, .25, .5, .75, .99]).T.rename_axis(
                    "quantity",
                ).reset_index()
                data.append(stats.assign(source=source, factor=factor, window=window,
                                         unit=stats.quantity.map({"cap": "USD million", "amount": "USD million",
                                                                  "valuation_ratio": "ratio"})))
    return pd.concat(data, ignore_index=True)


def _summary_ic(monthly, config):
    rows = []
    for labels, values in monthly.groupby(["cohort", "source", "window", "factor"]):
        infer = hac_mean(values.rank_ic, values.signal_date, lags=config.hac_lags)
        sd = values.rank_ic.std()
        rows.append((*labels, infer["observations"], infer["mean"], sd, infer["mean"] / sd if sd > 0 else np.nan,
                     infer["t_stat"], infer["mean"] - 1.95996 * infer["hac_se"], infer["mean"] + 1.95996 * infer["hac_se"]))
    return pd.DataFrame(rows, columns=["cohort", "source", "window", "factor", "ic_months", "mean_rank_ic", "ic_sd", "icir",
                                       "hac_t", "hac_95_lower", "hac_95_upper"])


def _exposure_diagnostics(cohort, ranked, scaled, labels, config):
    correlations, stability = [], []
    previous = {}
    scored = scaled.join(ranked[[*KEY, "split"]])
    for (window, date), part in scored.groupby(["split", "signal_date"], sort=True):
        design = part[[*RAW, *labels]]
        pearson = design.corr(min_periods=3).loc[labels, RAW]
        spearman = design.corr(method="spearman", min_periods=3).loc[labels, RAW]
        for label in labels:
            correlations.extend((cohort, window, date, label, name, len(part), pearson.at[label, name], spearman.at[label, name])
                                for name in RAW)
            scores = part.set_index("permno")[label]
            top = set(scores.sort_index().sort_values(ascending=False, kind="stable").head(config.top_n).index)
            prior = previous.get((window, label))
            if prior is not None and prior[0].to_period("M") + 1 == date.to_period("M"):
                same = scores.index.intersection(prior[1].index)
                turnover = 1 - len(top & prior[2]) / config.top_n if len(top) == len(prior[2]) == config.top_n else np.nan
                stability.append((cohort, window, date, label, len(same), _rank_pair(scores.loc[same], prior[1].loc[same]),
                                  turnover))
            previous[window, label] = (date, scores, top)
    return (pd.DataFrame(correlations, columns=["cohort", "window", "signal_date", "exposure", "raw_feature", "rows",
                                                "pearson", "spearman"]),
            pd.DataFrame(stability, columns=["cohort", "window", "signal_date", "exposure", "adjacent_common_rows",
                                             "adjacent_score_rank_ic", "top50_target_turnover_proxy"]))


def _same_period_funnel(panel, matched, left, right, dated):
    rows = []
    for window, frame in panel.loc[panel.eligible].groupby("split"):
        idx = frame.index
        a = dated[left].loc[idx]
        b = dated[right].loc[idx]
        both = a[list(FACTORS)].notna().all(axis=1) & b[list(FACTORS)].notna().all(axis=1)
        keys = pd.MultiIndex.from_frame(frame.loc[both, KEY])
        first = a.loc[both, "gvkey"].eq(b.loc[both, "gvkey"])
        first &= a.loc[both, "fiscal_period_end"].eq(b.loc[both, "fiscal_period_end"])
        issuer = matched["bm"].loc[keys, "same_issuer"] & matched["ep"].loc[keys, "same_issuer"]
        periods = matched["bm"].loc[keys, "same_fiscal_identity"] & matched["ep"].loc[keys, "same_fiscal_identity"]
        cap = matched["bm"].loc[keys, "same_cap"] & matched["ep"].loc[keys, "same_cap"]
        rows.append({"window": window, "comparison": f"{left}-{right}", "eligible_both": len(keys),
                     "same_gvkey_and_anchor": int(first.sum()),
                     "same_anchor_and_issuer_all_components": int((first.to_numpy() & issuer).sum()),
                     "same_issuer_and_fiscal_identity": int((issuer & periods).sum()), "strict_with_same_cap":
                     int((issuer & periods & cap).sum())})
    return rows


def _coverage_transition_reasons(panel, dated):
    result = []
    eligible = panel.loc[panel.eligible, ["split", "signal_date"]]
    for left, right in combinations(dated, 2):
        a = dated[left].loc[eligible.index]
        b = dated[right].loc[eligible.index]
        for name in (*FACTORS, "pair"):
            columns = list(FACTORS) if name == "pair" else [name]
            old = a[columns].notna().all(axis=1)
            new = b[columns].notna().all(axis=1)
            changed = eligible.loc[old.ne(new)].assign(
                direction=np.where(new.loc[old.ne(new)], "right_added", "right_lost"),
                left_status=a.valuation_status, right_status=b.valuation_status,
            )
            result.append(changed.groupby(["split", "direction", "left_status", "right_status"], as_index=False).size().assign(
                comparison=f"{left}-{right}", factor=name,
            ))
    return pd.concat(result, ignore_index=True)


def _verify_original_counts(pool_summary, original):
    legacy = pd.read_csv(original / "model_pair_sample_audit.csv")
    labels = {"own_A": "compustat_sec_bm_ep_proxy", "own_B": "snapshot_bm_ep_proxy"}
    expected = ["prediction_rows", "mature_rows", "eligible_months", "mature_months", "eligible_key_sha256", "mature_key_sha256"]
    actual = ["eligible_rows", "mature_label_rows", "eligible_months", "mature_label_months", "eligible_key_sha256", "mature_key_sha256"]
    for item in pool_summary:
        if item["cohort"] in labels:
            row = legacy.loc[legacy.pool.eq(labels[item["cohort"]]) & legacy.window.eq(item["window"])].iloc[0]
            if any(item[new] != row[old] for new, old in zip(actual, expected, strict=True)):
                raise ValueError("The archived original own-lane valuation counts or key hashes changed.")


def _report(destination, tables):
    coverage, cohorts, comparisons = (tables[name] for name in ("source_coverage_summary", "cohort_samples", "comparison_summary"))
    lines = ["# Phase 14D snapshot comparisons", "",
             "All comparisons use r1 initial training and validation stock-months. Labels are read only inside those two "
             "windows. A uses ordinary Compustat amounts dated by SEC filings. B and C use the original and corrected "
             "exploratory snapshot rules. A can include accounting revisions after the signal date.", "",
             "## Coverage and matched labels", "", "| Source | Window | B/M | E/P | Both | Mature joint labels |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for (window, source), rows in coverage.groupby(["window", "source"]):
        rates = rows.set_index("factor").coverage
        matched = cohorts.loc[cohorts.cohort.eq(f"own_{source}") & cohorts.window.eq(window)].iloc[0]
        lines.append(f"| {source} | {window} | {rates.bm:.2%} | {rates.ep:.2%} | {rates.pair:.2%} | "
                     f"{matched.mature_label_rows:,} ({matched.mature_label_months} months) |")
    gap = tables["source_coverage_monthly"]
    early = gap.loc[(gap.signal_date.dt.strftime("%Y-%m") <= "2006-04") & gap.factor.eq("pair")].pivot(
        index="signal_date", columns="source", values="available",
    )
    lines.extend(["", "The first four initial-training months have these joint coverage counts on the r1 eligible pool.", "",
                  "| Signal date | A | B | C |", "| --- | ---: | ---: | ---: |"])
    lines.extend(f"| {date.date()} | {row.A:,} | {row.B:,} | {row.C:,} |" for date, row in early.iterrows())
    lines.extend(["", "## Same-security-month amount comparison", "",
                  "Strict comparison holds historical GVKEY and issuer CIK, calendarized and actual fiscal dates, fiscal "
                  "ordinal, currency and positive company equity market value fixed. All four constituent quarters of E/P "
                  "must match. The strict three-source intersection requires both B/M and E/P in each source. Effect "
                  "comparisons retain each source's own-lane results separately.", "",
                  "| Window | Comparison | Strict cohort | B/M amount changed | E/P amount changed |",
                  "| --- | --- | --- | ---: | ---: |"])
    for (window, pair, cohort), rows in comparisons.groupby(["window", "comparison", "cohort"]):
        changes = rows.set_index("factor").amount_changed_share
        lines.append(f"| {window} | {pair} | {cohort} | {changes.bm:.2%} | {changes.ep:.2%} |")
    lines.extend(["", "`same_period_funnel.csv` separates differences in issuer, fiscal period and market equity. "
                  "`comparison_monthly.csv` reports coverage additions and losses, changes in amounts, and rank and Top 50 "
                  "composition agreement on the declared common sample. Top 50 compares rankings only. "
                  "`cohort_samples.csv` records stock-month and same-cohort Raw 13 and label fingerprints. The Raw 13 are "
                  "winsorized monthly at 1%/99% then population-standardized within each intended comparison pool. Targets "
                  "are reranked inside that pool and mature at the latest constituent label date. The own-source sample and "
                  "transforms are checked against the existing valuation adapter.", "", "## Lag sensitivity", "",
                  "Fixed lags use the next session after month end, five or ten additional trading sessions, and the next "
                  "session after one extra calendar month. Lag outputs quantify matched coverage, age and amount changes. "
                  "The optional IC statistics use the fixed base only. No lag was chosen by validation performance.", "",
                  "| Window | Added lag | Both at base | Both at lag | Coverage change |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for row in tables["lag_summary"].loc[lambda frame: frame.factor.eq("pair")].itertuples(index=False):
        lines.append(f"| {row.window} | {row.lag} | {row.base_available:,} | {row.lag_available:,} | "
                     f"{row.coverage_change:+.2%} |")
    lines.append("")
    (destination / "Snapshot_PIT_Comparison.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    original = args.original
    root = args.root
    sources = {"A": (original / "valuation_monthly_compustat_sec_proxy.csv.gz",
                     original / "compustat_sec_proxy_quarter_provenance.csv.gz"),
               "B": (original / "valuation_monthly.csv.gz", original / "fundamental_quarter_provenance.csv.gz"),
               "C": (root / "valuation_monthly_snapshot_corrected.csv.gz", root / "snapshot_quarter_provenance_corrected.csv.gz")}
    lag_files = {lag: root / f"valuation_monthly_snapshot_lag_{lag}.csv.gz" for lag in ("5", "10", "month")}
    for override in args.lag:
        name, path = override.split("=", 1)
        if name not in lag_files:
            raise ValueError(f"Unknown fixed lag {name!r}.")
        lag_files[name] = Path(path)
    build_manifest = root / "snapshot_pit_build_manifest.json"
    build_hashes = read_json(build_manifest)["outputs_sha256"]
    for path in (*sources["C"], *lag_files.values()):
        if file_sha256(path) != build_hashes.get(path.name):
            raise ValueError(f"{path} disagrees with the completed corrected build manifest.")
    config = StudyConfig.from_dict(read_json(args.prepared / "manifest.json")["config"])
    panel, baseline, outcome_digest = _development(args.prepared / "panel_full.csv", args.prepared / "schedule.csv",
                                                    args.fit_audit, config)
    universe = pd.read_csv(args.universe, usecols=KEY, parse_dates=["signal_date"])
    sessions = pd.DatetimeIndex(pd.read_csv(args.calendar, usecols=["date"], parse_dates=["date"]).date)
    if not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("The project trading calendar is unordered or duplicated.")
    all_dates, components, counts, statuses, compositions, dated = {}, {}, [], [], [], {}
    for name, (path, trace_path) in sources.items():
        LOG.info("Validating %s source and component lineage", name)
        source = _valuation(path, universe, panel, sessions, config)
        if name == "C":
            _verify_snapshot_lag(source, sessions, "base")
        work = _as_panel(source, panel)
        trace = _trace(trace_path, panel[KEY])
        components[name] = {factor: _factor_provenance(work, trace, factor) for factor in FACTORS}
        all_dates[name] = source
        dated[name] = work
        count, status, composition = _coverage_counts(panel, work)
        for frame, population in zip((count, status, composition), (counts, statuses, compositions), strict=True):
            population.append(frame.assign(source=name))

    joint_ratios = pd.concat([dated[name][list(FACTORS)].add_prefix(f"{name}_") for name in sources], axis=1)
    matched_pairs = {}
    funnels = []
    for left, right in combinations(sources, 2):
        audit, strict_keys = strict_pair_match(components[left], components[right])
        matched_pairs[left, right] = strict_keys
        funnels.extend(_same_period_funnel(panel, audit, left, right, dated))
    abc = matched_pairs["A", "B"].intersection(matched_pairs["A", "C"]).intersection(matched_pairs["B", "C"])
    pool_keys = pd.MultiIndex.from_frame(panel[KEY])
    pool_summary, ic, deltas, correlations, stability = [], [], [], [], []
    for name, source in all_dates.items():
        ratios = joint_ratios[[f"{name}_{factor}" for factor in FACTORS]]
        eligible = panel.eligible & ratios.notna().all(axis=1)
        ranked, scaled = _pool(panel, eligible, ratios, config)
        _verify_canonical_pool(panel, source, ranked, scaled, sessions, config)
        cohort = f"own_{name}"
        pool_summary.extend(_fit_pool_summary(cohort, ranked, scaled))
        ic.append(_diagnose_ic(cohort, ranked, scaled, name, config))
        structure, history = _exposure_diagnostics(cohort, ranked, scaled, ratios.columns.tolist(), config)
        correlations.append(structure)
        stability.append(history)
    _verify_original_counts(pool_summary, original)
    shared = [(f"strict_{left}{right}", (left, right), keys) for (left, right), keys in matched_pairs.items()]
    shared.append(("strict_ABC", tuple(sources), abc))
    for cohort, names, keys in shared:
        ratios = joint_ratios[[f"{name}_{factor}" for name in names for factor in FACTORS]]
        ranked, scaled = _pool(panel, panel.eligible & pool_keys.isin(keys), ratios, config)
        pool_summary.extend(_fit_pool_summary(cohort, ranked, scaled))
        for name in names:
            ic.append(_diagnose_ic(cohort, ranked, scaled, name, config))
        if cohort == "strict_ABC":
            structure, history = _exposure_diagnostics(cohort, ranked, scaled, ratios.columns.tolist(), config)
            correlations.append(structure)
            stability.append(history)
        for left, right in combinations(names, 2):
            deltas.extend(_differences(panel, dated, components, keys, left, right, cohort, scaled, config))

    lag_tables = []
    base = dated["C"]
    lag_panel = panel[[*KEY, "eligible", "split"]]
    for name, path in lag_files.items():
        LOG.info("Summarizing the fixed %s lag", name)
        lag_values = _valuation(path, universe, panel, sessions, config)
        _verify_snapshot_lag(lag_values, sessions, name)
        lag = _as_panel(lag_values, panel)
        lag_tables.append(_lag_comparison(lag_panel, base, lag).assign(lag=name))
    coverage = pd.concat(counts, ignore_index=True)
    coverage_summary = coverage.groupby(["window", "source", "factor"], as_index=False).agg(
        r1_eligible=("r1_eligible", "sum"), available=("available", "sum"),
        months_with_coverage=("available", lambda values: values.gt(0).sum()),
        mean_monthly_median_fiscal_age=("median_fiscal_age_days", "mean"),
    )
    coverage_summary["coverage"] = coverage_summary.available / coverage_summary.r1_eligible
    comparison = pd.DataFrame(deltas)
    comparison_summary = comparison.groupby(["window", "comparison", "cohort", "factor"], as_index=False).agg(
        left_covered=("left_covered", "sum"), right_covered=("right_covered", "sum"), common_covered=("common_covered", "sum"),
        right_added=("right_added", "sum"), right_lost=("right_lost", "sum"), strict_rows=("strict_rows", "sum"),
        amount_changed_rows=("amount_changed_rows", lambda x: x.sum(min_count=1)),
        mean_score_rank_spearman=("score_rank_spearman", "mean"), mean_top50_overlap=("top50_overlap_share", "mean"),
    )
    comparison_summary["amount_changed_share"] = comparison_summary.amount_changed_rows / comparison_summary.strict_rows
    lag_monthly = pd.concat(lag_tables, ignore_index=True)
    lag_summary = lag_monthly.groupby(["window", "lag", "factor"], as_index=False).agg(
        r1_eligible=("r1_eligible", "sum"), base_available=("base_available", "sum"), lag_available=("lag_available", "sum"),
        overlap=("overlap", "sum"), lag_added=("lag_added", "sum"), lag_lost=("lag_lost", "sum"),
        mean_monthly_median_lag_fiscal_age=("median_lag_fiscal_age_days", "mean"),
        mean_monthly_fiscal_age_change=("mean_fiscal_age_change_days", "mean"),
        amount_changed_rows=("amount_changed_rows", lambda x: x.sum(min_count=1)),
        mean_monthly_abs_amount_delta_usd_m=("mean_abs_amount_delta_usd_m", "mean"),
    )
    lag_summary["coverage_change"] = (lag_summary.lag_available - lag_summary.base_available) / lag_summary.r1_eligible
    outcomes = pd.concat(ic, ignore_index=True)
    exposure_correlations = pd.concat(correlations, ignore_index=True)
    exposure_stability = pd.concat(stability, ignore_index=True)
    cohort_samples = pd.DataFrame(pool_summary)
    r1 = baseline.set_index("window")
    cohort_samples["eligible_rows_lost_vs_r1"] = cohort_samples.window.map(r1.eligible_rows) - cohort_samples.eligible_rows
    cohort_samples["mature_rows_lost_vs_r1"] = cohort_samples.window.map(r1.rank_ic_rows) - cohort_samples.mature_label_rows
    tables = {"source_coverage_monthly": coverage, "source_coverage_summary": coverage_summary,
              "cohort_samples": cohort_samples, "status_counts": pd.concat(statuses, ignore_index=True),
              "industry_size_coverage": pd.concat(compositions, ignore_index=True), "r1_reference": baseline,
              "source_amount_distribution": _amount_summary(panel, components), "same_period_funnel": pd.DataFrame(funnels),
              "comparison_monthly": comparison, "comparison_summary": comparison_summary,
              "eligibility_transition_reasons": _coverage_transition_reasons(panel, dated),
              "lag_monthly": lag_monthly, "lag_summary": lag_summary,
              "rank_ic_monthly": outcomes, "rank_ic_summary": _summary_ic(outcomes, config),
              "raw13_correlations_monthly": exposure_correlations, "exposure_stability_monthly": exposure_stability}
    hashed = [args.universe, args.calendar, args.fit_audit, args.prepared / "manifest.json", args.prepared / "schedule.csv",
              original / "model_pair_sample_audit.csv", build_manifest,
              Path(__file__), *lag_files.values(), *(path for pair in sources.values() for path in pair)]
    with output_directory(root / "diagnostics") as destination:
        for name, frame in tables.items():
            frame.to_csv(destination / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        _report(destination, tables)
        write_json(destination / "diagnostic_manifest.json", {
            "source_roles": DEPLOYMENT, "development_projection_sha256": outcome_digest,
            "development_last_signal": panel.signal_date.max(), "test_outcomes_read": 0, "formal_models_fit": 0,
            "portfolio_replays": 0, "lag_scores_computed": 0,
            "input_sha256": {str(path): file_sha256(path) for path in hashed},
            "artifact_sha256": {path.name: file_sha256(path) for path in sorted(destination.iterdir())},
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/snapshot_pit_remediation_v04"))
    parser.add_argument("--original", type=Path, default=Path("results/fundamental_features_v04"))
    parser.add_argument("--prepared", type=Path, default=Path("results/real_data_prepared_v04_r1"))
    parser.add_argument("--fit-audit", type=Path, default=Path("results/raw_models_validation_v04/tune/fit_audit.csv"))
    parser.add_argument("--universe", type=Path, default=Path("handoff_xinshu/data/universe_monthly.csv.gz"))
    parser.add_argument("--calendar", type=Path, default=Path("handoff_xinshu/data/benchmark_daily.csv.gz"))
    parser.add_argument("--lag", action="append", default=[])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
