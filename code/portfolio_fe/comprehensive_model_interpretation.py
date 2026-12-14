"""Interpret frozen V/EV validation fits and replay archives without fitting or replaying."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_sha256
from .engineered_valuation_factorial import (
    CELLS, EV_REPLAY, EV_VALIDATION, IC, MODEL_ARMS, NET, V_REPLAY,
    V_VALIDATION, _portfolio_sources, _validation_sources, factorial_tables,
)
from .metrics import FORECAST_KEYS, HOLDING_KEYS, hac_mean
from .models import MODEL_GRIDS, _sample_fingerprint
from .pipeline import read_frame, read_json, verify_artifacts
from .validation_backtest_report import _folder


TUNE_FILES = (
    "fit_audit.csv", "predictions.csv", "ridge_coefficients.csv", "ridge_diagnostics.csv",
    "tree_feature_importance.csv", "validation_scores.csv",
)
RIDGE_IDS = MODEL_ARMS["Ridge"]
PAIR = ("V6", "EV6")
MEASURED_FIELDS = [
    "eligible", "split", "target_rank", "forward_return", "holding_return", "ff12",
    "label_known_date", "rank_known_date", "entry_executable", "signal_market_cap_usd",
]
MAX_EXTREME_MONTHS = 3


def _check_dates(frame, allowed_dates, context):
    if not frame.signal_date.isin(allowed_dates).all():
        raise ValueError(f"{context} contains a date outside frozen validation.")


def _read_archives(valuation, engineered):
    collections, manifest_by_id, inputs = {}, {}, []
    schedule_values, schedule, config, scope_inputs = _validation_sources(valuation, engineered)
    inputs.extend(scope_inputs)
    panel = None
    for base in (valuation, engineered):
        prepared = base / "prepared"
        prepare_file = prepared / "manifest.json"
        prepare = read_json(prepare_file)
        if not (prepare.get("validation_only") and prepare.get("test_outcome_rows_parsed") == 0):
            raise ValueError("Prepared valuation data must contain development outcomes only.")
        verify_artifacts(prepared, {"panel_valuation.csv": prepare["artifact_sha256"]["panel_valuation.csv"]})
        source = read_frame(prepared / "panel_valuation.csv").sort_values(FORECAST_KEYS, ignore_index=True)
        if source.duplicated(FORECAST_KEYS).any() or not source.split.isin(["train", "validation"]).all():
            raise ValueError("Prepared valuation keys or development splits are invalid.")
        if panel is not None:
            pd.testing.assert_frame_equal(source[panel.columns], panel, check_exact=True)
        panel = source
        inputs.extend([prepare_file, prepared / "panel_valuation.csv"])

        tune = base / "tune"
        manifest = read_json(tune / "manifest.json")
        if manifest["prepared_manifest_sha256"] != file_sha256(prepare_file):
            raise ValueError("Archived tuning did not use the supplied valuation panel.")
        verify_artifacts(tune, {name: manifest["artifact_sha256"][name] for name in TUNE_FILES})
        manifest_by_id.update((model_id, manifest) for model_id in manifest["features_by_model"])
        for name in TUNE_FILES:
            items = read_frame(tune / name)
            if name == "predictions.csv":
                _check_dates(items, schedule.signal_date, name)
                if (not items.split.eq("validation").all() or not items.training_scheme.eq("fixed").all()
                        or not items.fit_date.eq(pd.Timestamp(config.initial_fit_date)).all()):
                    raise ValueError("Expected archived fixed-validation predictions.")
            collections.setdefault(name, []).append(items)
            inputs.append(tune / name)

    records = {name: pd.concat(frames, ignore_index=True) for name, frames in collections.items()}
    records["registry"] = manifest_by_id
    return panel, schedule, config, records, schedule_values, inputs


def _fit_cohort(panel, config):
    cutoff = pd.Timestamp(config.initial_fit_date)
    return panel.loc[panel.split.eq("train") & panel.eligible & panel.target_rank.notna()
                     & panel.label_known_date.le(cutoff) & panel.rank_known_date.le(cutoff)]


def _raw_feature_name(feature):
    if feature in ("bm_z", "ep_z"):
        return feature[:-2]
    if feature.startswith("eng_"):
        return f"eng_raw_{feature[4:]}"
    return f"raw_{feature}"


def _ridge_scaling(panel, config, features):
    rows = []
    for date, group in panel.loc[panel.eligible].groupby("signal_date", sort=True):
        raw = group[[_raw_feature_name(feature) for feature in features]].set_axis(features, axis="columns")
        bounds = raw.quantile(list(config.winsor_limits))
        clipped = raw.clip(bounds.iloc[0], bounds.iloc[1], axis="columns")
        sd = clipped.std(ddof=0)
        constant = clipped.max().eq(clipped.min())
        scaled = (clipped - clipped.mean()).div(sd.mask(constant))
        scaled.loc[:, constant] = clipped.loc[:, constant].where(clipped.loc[:, constant].isna(), 0.0)
        np.testing.assert_allclose(scaled, group[features], rtol=1e-12, atol=2e-12)
        records = pd.DataFrame({
            "signal_date": date, "split": group.split.iat[0], "feature": features, "eligible_rows": len(group),
            "clip_low": bounds.iloc[0], "clip_high": bounds.iloc[1], "clipped_mean": clipped.mean(),
            "clipped_population_sd": sd, "clipped_fraction": raw.ne(clipped).mean(),
            "scaled_iqr": scaled.quantile(0.75) - scaled.quantile(0.25),
        })
        rows.append(records.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def _ridge_tables(panel, config, archives):
    coefficients = archives["ridge_coefficients.csv"].copy()
    spectrum = archives["ridge_diagnostics.csv"].copy()
    trial_fields = ["model_id", "candidate", "lambda", "selected", "mean_rank_ic", "training_mean_rank_ic"]
    trials = archives["validation_scores.csv"].loc[lambda t: t.model_id.isin(RIDGE_IDS), trial_fields]
    fit = _fit_cohort(panel, config)
    audit = archives["fit_audit.csv"]
    if not (audit.training_rows.eq(len(fit)).all() and audit.sample_sha256.eq(_sample_fingerprint(fit)).all()):
        raise ValueError("The supplied model panel cannot reproduce the frozen fit sample.")
    lambda_grid = [params["lambda"] for params in MODEL_GRIDS["ridge"]]
    reconstruction, sensitivity = [], []
    union = list(dict.fromkeys(coefficients.feature))
    scaling = _ridge_scaling(panel, config, union)
    train_iqr = scaling.loc[scaling.split.eq("train")].groupby("feature").scaled_iqr.median()
    train_scales = fit[union].std(ddof=0)
    forecast = archives["predictions.csv"]
    validation = panel.loc[panel.split.eq("validation") & panel.eligible]
    for cell, model_id in zip(CELLS, RIDGE_IDS, strict=True):
        columns = archives["registry"][model_id]["features_by_model"][model_id]
        values = coefficients.loc[coefficients.model_id.eq(model_id)]
        selected = values.loc[values.selected].set_index("feature", verify_integrity=True).reindex(columns)
        by_candidate = values.pivot(index="lambda", columns="feature", values="coefficient").reindex(columns=columns)
        if list(by_candidate.index) != lambda_grid or by_candidate.isna().any().any():
            raise ValueError(f"Incomplete archived Ridge path for {model_id}.")
        matrix = validation[columns].to_numpy(dtype=float)
        intercepts = selected.intercept.unique()
        if len(intercepts) != 1:
            raise ValueError(f"Expected one archived intercept for {model_id}.")
        archive = forecast.loc[forecast.model_id.eq(model_id), [*FORECAST_KEYS, "prediction"]]
        scored = validation[FORECAST_KEYS].assign(reconstructed=matrix @ selected.coefficient + intercepts[0])
        paired = scored.merge(archive, how="outer", on=FORECAST_KEYS, validate="one_to_one")
        np.testing.assert_allclose(paired.reconstructed, paired.prediction, atol=1e-12, rtol=0, equal_nan=False)
        reconstruction.append({
            "cell": cell, "model_id": model_id, "fit_rows": len(fit), "features": len(columns),
            "selected_lambda": selected["lambda"].iat[0], "selected_alpha": selected.alpha.iat[0],
            "intercept": intercepts[0], "validation_reconciled_rows": len(paired),
            "validation_max_absolute_reconstruction_error": (paired.reconstructed - paired.prediction).abs().max(),
        })
        for feature in columns:
            path = by_candidate[feature]
            nonzero = np.sign(path.loc[path.ne(0)].to_numpy())
            sensitivity.append({
                "cell": cell, "model_id": model_id, "feature": feature,
                "selected_coefficient": selected.at[feature, "coefficient"],
                "min_coefficient": path.min(), "max_coefficient": path.max(),
                "positive_lambdas": path.gt(0).sum(), "negative_lambdas": path.lt(0).sum(),
                "nonzero_sign_switches": int(np.sum(nonzero[1:] != nonzero[:-1])),
                "coefficient_min_lambda": path.iloc[0], "coefficient_max_lambda": path.iloc[-1],
                "fit_sample_population_sd_scaled": train_scales.at[feature],
                "median_train_month_scaled_iqr": train_iqr.at[feature],
                "selected_score_shift_per_median_train_month_iqr": selected.at[feature, "coefficient"] * train_iqr.at[feature],
            })
    checked = coefficients.merge(trials, on=["model_id", "candidate", "lambda", "selected"], validate="many_to_one")
    if not (len(checked) == len(coefficients) and np.allclose(coefficients.alpha, len(fit) * coefficients["lambda"])):
        raise ValueError("Ridge archived penalty or selected candidate does not agree with its fit trace.")
    d = spectrum.eigenvalue
    np.testing.assert_allclose(spectrum.shrinkage, d / (d + spectrum["lambda"]), atol=1e-14, rtol=1e-12)
    return {
        "ridge_archived_coefficients": checked,
        "ridge_archive_reconstruction": pd.DataFrame(reconstruction),
        "ridge_coefficient_sensitivity": pd.DataFrame(sensitivity),
        "ridge_shrinkage_spectrum": spectrum,
        "ridge_feature_scaling_monthly": scaling,
    }


def _importance_table(archives):
    importance = archives["tree_feature_importance.csv"].loc[lambda t: t.selected].copy()
    groups = importance.groupby(["model_id", "importance_type"]).importance
    importance["within_model_type_rank"] = groups.rank(ascending=False, method="min")
    total = groups.transform("sum")
    importance["within_model_type_fraction"] = importance.importance.div(total.where(total.gt(0)))
    return importance


def _reconcile_factorial(root, predictions, schedule, config, paths):
    returns = pd.concat([path.monthly[HOLDING_KEYS + ["net_return"]].assign(model_id=model_id)
                         for (model_id, fee), path in paths.items() if fee == config.main_cost_bps], ignore_index=True)
    collections, receipts = {}, []
    for endpoint, value, observations, folder in (
        (IC, IC, predictions, root / EV_VALIDATION / "factorial_analysis"),
        (NET, "net_return", returns, root / EV_REPLAY / "factorial_analysis"),
    ):
        manifest_file = folder / "manifest.json"
        manifest = read_json(manifest_file)
        if manifest["split"] != "validation" or manifest["inputs_sha256"] is None:
            raise ValueError("Only the already reported validation contrasts may be reconciled.")
        verify_artifacts(root, manifest["inputs_sha256"])
        expected = factorial_tables(observations, schedule, endpoint, value)
        for table in ("factorial_summary", "factorial_monthly", "factorial_coverage", "factorial_cell_levels"):
            name = f"{table}.csv"
            verify_artifacts(folder, {name: manifest["artifact_sha256"][name]})
            saved = read_frame(folder / name)
            computed = expected[table]
            for field in computed.select_dtypes(include=["datetime"]).columns:
                saved[field] = pd.to_datetime(saved[field])
            pd.testing.assert_frame_equal(computed, saved[computed.columns], check_dtype=False,
                                          rtol=1e-11, atol=1e-13)
            collections.setdefault(f"archived_interpretation_{table}", []).append(computed)
            receipts.append(folder / name)
        weight = expected["factorial_monthly"]
        common = weight.loc[weight.common_month]
        difference = (common.D - common.C) - (common.B - common.A)
        np.testing.assert_allclose(common.interaction, difference, rtol=0, atol=1e-13)
        receipts.append(manifest_file)
    return {name: pd.concat(frames, ignore_index=True) for name, frames in collections.items()}, receipts


def _rank_ic(score, label):
    valid = np.isfinite(score) & np.isfinite(label)
    values = score[valid].rank(method="average")
    outcomes = label[valid].rank(method="average")
    if len(values) < 2 or values.nunique() < 2 or outcomes.nunique() < 2:
        return np.nan, int(valid.sum())
    return float(values.corr(outcomes)), int(valid.sum())


def _top_ids(values, model, n):
    return values.sort_values([model, "permno"], ascending=[False, True]).permno.head(n)


def _tail_rank_rows(values, groups, date):
    results = []
    for label, pair in groups.items():
        v6_ic, v6_labels = _rank_ic(values.loc[pair[0], "V6"], values.loc[pair[0], "realized_label"])
        ev6_ic, ev6_labels = _rank_ic(values.loc[pair[1], "EV6"], values.loc[pair[1], "realized_label"])
        results.append({
            "signal_date": date, "subset": label, "v6_predicted_rows": int(pair[0].sum()),
            "ev6_predicted_rows": int(pair[1].sum()), "v6_verified_label_rows": v6_labels,
            "ev6_verified_label_rows": ev6_labels, "v6_rank_ic": v6_ic, "ev6_rank_ic": ev6_ic,
            "ev6_minus_v6_rank_ic": ev6_ic - v6_ic,
        })
    return results


def _contribution(values, mask, name, n):
    returns = values.loc[mask, "verified_holding_return"]
    valid = int(returns.notna().sum())
    # Use original target weights for verified names even when a different name is missing.
    observed = returns.sum() / n if valid or returns.empty else np.nan
    return {
        f"{name}_target_rows": len(returns), f"{name}_verified_outcome_rows": valid,
        f"{name}_verified_subset_contribution": observed,
        f"{name}_realized_contribution": observed if valid == len(returns) else np.nan,
    }


def _weight_stats(values, weights):
    positive = weights.gt(0)
    cap = values.signal_market_cap_usd
    observed = positive & cap.gt(0) & np.isfinite(cap)
    codes = pd.to_numeric(values.ff12, errors="coerce")
    ff12 = codes.where(codes.between(1, 12)).astype("Int64").astype("string").fillna("unmapped")
    categories = [*[str(i) for i in range(1, 13)], "unmapped"]
    by_industry = weights[positive].groupby(ff12[positive]).sum().reindex(categories, fill_value=0.0)
    total = weights[positive].sum()
    valid_total = weights[observed].sum()
    industry_rows = by_industry.rename("portfolio_weight").rename_axis("ff12").reset_index()
    return {
        "stock_weight": total, "cap_covered_weight": valid_total, "security_count": int(positive.sum()),
        "weighted_mean_log_market_cap": np.average(np.log(cap[observed]), weights=weights[observed]) if valid_total else np.nan,
        "weighted_mean_market_cap_usd": np.average(cap[observed], weights=weights[observed]) if valid_total else np.nan,
        "max_industry_weight": by_industry.max(),
        "industry_hhi_stock_weight_normalized": np.square(by_industry / total).sum() if total else np.nan,
    }, industry_rows


def _pair_selection(panel, predictions, dates, config, targets, holdings, risk_free):
    forecast = predictions.loc[predictions.model_id.isin(PAIR)].pivot(index=FORECAST_KEYS, columns="model_id", values="prediction")
    scope_fields = [*FORECAST_KEYS, *MEASURED_FIELDS]
    eligible = panel.loc[panel.eligible & panel.split.eq("validation"), scope_fields]
    aligned = eligible.merge(forecast.reset_index(), on=FORECAST_KEYS, how="outer", validate="one_to_one", indicator=True)
    if not (aligned.pop("_merge").eq("both").all() and np.isfinite(aligned[list(PAIR)]).all().all()):
        raise ValueError("V6 and EV6 must score the same entire eligible validation pool.")
    cutoff = pd.Timestamp(config.final_fit_date)
    mature = aligned.label_known_date.le(cutoff) & aligned.rank_known_date.le(cutoff)
    aligned["realized_label"] = aligned.forward_return.where(mature)
    aligned["verified_holding_return"] = aligned.holding_return.where(
        aligned.label_known_date.le(cutoff) & np.isfinite(aligned.holding_return),
    )
    failed = aligned.entry_executable.eq(False)
    aligned.loc[failed, "verified_holding_return"] = aligned.loc[failed, "signal_date"].map(risk_free)
    reference = panel.loc[panel.split.eq("validation"), [*FORECAST_KEYS, "ff12", "signal_market_cap_usd"]]
    ranks, overlaps, industries, exposure = [], [], [], []
    for date in dates:
        values = aligned.loc[aligned.signal_date.eq(date)]
        count = len(values)
        n10, n50 = count // 10, config.top_n
        if n10 < 2 or n50 > count:
            raise ValueError("Insufficient eligible scores for predeclared tail comparison.")
        top10 = [values.permno.isin(_top_ids(values, model, n10)) for model in PAIR]
        top50 = [values.permno.isin(_top_ids(values, model, n50)) for model in PAIR]
        shared10 = top10[0] & top10[1]
        shared50 = top50[0] & top50[1]
        complete = pd.Series(True, index=values.index)
        groups = {"full": (complete, complete), "own_top_tenth": top10, "common_top_tenth": (shared10, shared10),
                  "own_top_50": top50, "common_top_50": (shared50, shared50)}
        ranks.extend(_tail_rank_rows(values, groups, date))
        common, only_v6, only_ev6 = shared50, top50[0] & ~shared50, top50[1] & ~shared50
        overlap = {
            "signal_date": date, "forecast_rows": count, "top_tenth_target_count": n10,
            "top_tenth_overlap_count": int(shared10.sum()), "top_tenth_overlap_fraction": shared10.sum() / n10,
            "top_50_overlap_count": int(shared50.sum()), "top_50_overlap_fraction": shared50.sum() / n50,
            "top_50_jaccard": shared50.sum() / (top50[0] | top50[1]).sum(),
            "score_spearman_full": values.V6.corr(values.EV6, method="spearman"),
            "score_spearman_top_tenth_union": values.loc[top10[0] | top10[1], "V6"].corr(
                values.loc[top10[0] | top10[1], "EV6"], method="spearman"),
            "score_spearman_top_50_union": values.loc[top50[0] | top50[1], "V6"].corr(
                values.loc[top50[0] | top50[1], "EV6"], method="spearman"),
            **_contribution(values, common, "common", n50), **_contribution(values, only_v6, "v6_only", n50),
            **_contribution(values, only_ev6, "ev6_only", n50),
        }
        for model in ("v6", "ev6"):
            overlap[f"{model}_target_holding_diagnostic"] = (
                overlap["common_realized_contribution"] + overlap[f"{model}_only_realized_contribution"]
            )
        overlap["ev6_minus_v6_target_holding_diagnostic"] = (
            overlap["ev6_target_holding_diagnostic"] - overlap["v6_target_holding_diagnostic"]
        )
        held_ids, peer_data = [], reference.loc[reference.signal_date.eq(date)]
        for index, model in enumerate(PAIR):
            intended = targets[model].loc[targets[model].signal_date.eq(date)]
            expected = values.loc[top50[index], "permno"]
            if len(intended) != n50 or set(intended.permno) != set(expected):
                raise ValueError(f"Archived {model} targets do not match its deterministic Top 50.")
            np.testing.assert_allclose(intended.target_weight, 1 / n50, atol=1e-15, rtol=1e-12)
            recorded = holdings[model].loc[holdings[model].signal_date.eq(date)].merge(
                peer_data[["permno", "ff12", "signal_market_cap_usd"]], on="permno", how="left", validate="one_to_one",
                suffixes=("", "_panel"),
            )
            if "signal_market_cap_usd_panel" in recorded:
                copied = recorded.signal_market_cap_usd.notna() & recorded.signal_market_cap_usd_panel.notna()
                np.testing.assert_allclose(recorded.loc[copied, "signal_market_cap_usd"],
                                           recorded.loc[copied, "signal_market_cap_usd_panel"], rtol=1e-12, atol=0)
                recorded["signal_market_cap_usd"] = recorded.signal_market_cap_usd.combine_first(
                    recorded.pop("signal_market_cap_usd_panel"),
                )
            trusted = not recorded.empty and recorded.weight_verified.eq(True).all()
            held_ids.append(set(recorded.loc[recorded.post_trade_weight.gt(0), "permno"]) if trusted else None)
            inputs = [("target_equal_weight", values, top50[index].astype(float) / n50)]
            if trusted:
                inputs.append(("verified_entry_post_trade", recorded, recorded.post_trade_weight))
            for basis, frame, weights in inputs:
                stats, category = _weight_stats(frame, weights)
                exposure.append({"signal_date": date, "model_id": model, "weight_basis": basis, **stats})
                industries.append(category.assign(signal_date=date, model_id=model, weight_basis=basis))
        overlap["verified_actual_entry_overlap_count"] = (
            len(held_ids[0] & held_ids[1]) if all(ids is not None for ids in held_ids) else np.nan
        )
        overlap["verified_actual_entry_jaccard"] = (
            len(held_ids[0] & held_ids[1]) / len(held_ids[0] | held_ids[1])
            if all(ids is not None for ids in held_ids) and (held_ids[0] | held_ids[1]) else np.nan
        )
        overlaps.append(overlap)
    return pd.DataFrame(ranks), pd.DataFrame(overlaps), pd.concat(industries, ignore_index=True), pd.DataFrame(exposure)


def _portfolio_pair_monthly(paths, schedule, fee):
    portfolio = schedule.copy()
    for model_id in PAIR:
        net = paths[model_id, fee].monthly
        gross = paths[model_id, 0].monthly
        model = model_id.lower()
        portfolio = portfolio.merge(net[HOLDING_KEYS + ["net_return", "cost", "turnover_half", "entry_nav"]].rename(columns={
            "net_return": f"{model}_net_return_5bps", "cost": f"{model}_charged_cost_dollars_initial_nav",
            "turnover_half": f"{model}_turnover_half_5bps", "entry_nav": f"{model}_entry_nav_5bps",
        }), on=HOLDING_KEYS, validate="one_to_one")
        portfolio = portfolio.merge(gross[HOLDING_KEYS + ["net_return"]].rename(
            columns={"net_return": f"{model}_gross_return_0bps"},
        ), on=HOLDING_KEYS, validate="one_to_one")
        portfolio[f"{model}_charge_as_fraction_of_entry_nav"] = portfolio[f"{model}_charged_cost_dollars_initial_nav"].div(
            portfolio[f"{model}_entry_nav_5bps"].where(portfolio[f"{model}_entry_nav_5bps"].gt(0)),
        )
        portfolio[f"{model}_period_fee_drag"] = portfolio[f"{model}_gross_return_0bps"] - portfolio[f"{model}_net_return_5bps"]
    portfolio["ev6_minus_v6_net_return_5bps"] = portfolio.ev6_net_return_5bps - portfolio.v6_net_return_5bps
    portfolio["ev6_minus_v6_gross_return_0bps"] = portfolio.ev6_gross_return_0bps - portfolio.v6_gross_return_0bps
    portfolio["delta_cost_drag_0_to_5bps"] = portfolio.ev6_period_fee_drag - portfolio.v6_period_fee_drag
    return portfolio


def _pair_summary(monthly_ranks, config):
    rows = []
    for subset, group in monthly_ranks.groupby("subset", sort=False):
        matched = group.dropna(subset=["ev6_minus_v6_rank_ic"])
        comparison = hac_mean(group.ev6_minus_v6_rank_ic, group.signal_date, lags=config.hac_lags)
        rows.append({
            "subset": subset, "scheduled_months": len(group), "n_months": len(matched),
            "n_v6_rank_ic_months": int(group.v6_rank_ic.notna().sum()),
            "n_ev6_rank_ic_months": int(group.ev6_rank_ic.notna().sum()),
            "mean_v6_rank_ic": matched.v6_rank_ic.mean(), "mean_ev6_rank_ic": matched.ev6_rank_ic.mean(),
            "mean_v6_rank_ic_on_own_valid_months": group.v6_rank_ic.mean(),
            "mean_ev6_rank_ic_on_own_valid_months": group.ev6_rank_ic.mean(),
            "mean_ev6_minus_v6_rank_ic": comparison["mean"], "ev6_minus_v6_rank_ic_hac_t": comparison["t_stat"],
            "mean_v6_verified_label_rows": group.v6_verified_label_rows.mean(),
            "mean_ev6_verified_label_rows": group.ev6_verified_label_rows.mean(),
        })
    return pd.DataFrame(rows)


def _check_full_rank_ic(ranks, archived_ic):
    full = ranks.loc[ranks.subset.eq("full")].set_index("signal_date")
    stored = archived_ic.loc[archived_ic.model_id.isin(PAIR)].pivot(
        index="signal_date", columns="model_id", values=IC,
    )
    pd.testing.assert_index_equal(full.index, stored.index)
    for model_id in PAIR:
        np.testing.assert_allclose(full[f"{model_id.lower()}_rank_ic"], stored[model_id], atol=1e-13, rtol=1e-12)


def _portfolio_pair_summary(comparison, config):
    pairs = {
        "archived_net_return_5bps": ("v6_net_return_5bps", "ev6_net_return_5bps"),
        "archived_gross_return_0bps": ("v6_gross_return_0bps", "ev6_gross_return_0bps"),
        "paired_0_to_5bps_fee_drag": ("v6_period_fee_drag", "ev6_period_fee_drag"),
        "charged_cost_fraction_of_entry_nav": ("v6_charge_as_fraction_of_entry_nav", "ev6_charge_as_fraction_of_entry_nav"),
        "executed_half_turnover_5bps": ("v6_turnover_half_5bps", "ev6_turnover_half_5bps"),
        "target_exclusive_contribution": ("v6_only_realized_contribution", "ev6_only_realized_contribution"),
    }
    rows = []
    for name, (v6, ev6) in pairs.items():
        matched = comparison.dropna(subset=[v6, ev6])
        if name == "target_exclusive_contribution":
            matched = matched.loc[matched.common_realized_contribution.notna()]
        difference = hac_mean(matched[ev6] - matched[v6], matched.signal_date, lags=config.hac_lags)
        rows.append({
            "metric": name, "scheduled_months": len(comparison), "common_months": len(matched),
            "v6_mean": matched[v6].mean(), "ev6_mean": matched[ev6].mean(),
            "ev6_minus_v6_mean": difference["mean"], "hac_t_descriptive": difference["t_stat"],
        })
    return pd.DataFrame(rows)


def archived_model_tables(root=Path(".")):
    """Return independent archive checks and agreed Stage 11 model tables for a caller to save."""
    root = Path(root)
    valuation, engineered = root / V_VALIDATION, root / EV_VALIDATION
    panel, schedule, config, archives, archived_ic, inputs = _read_archives(valuation, engineered)
    ridge = _ridge_tables(panel, config, archives)
    importance = _importance_table(archives)
    v_replay, ev_replay = root / V_REPLAY, root / EV_REPLAY
    paths, sources = _portfolio_sources(v_replay, ev_replay, valuation, engineered, config)
    factorial, receipts = _reconcile_factorial(root, archived_ic, schedule, config, paths)
    targets, holdings = {}, {}
    for model_id, replay in zip(PAIR, [v_replay, ev_replay], strict=True):
        folder = _folder(replay, model_id, config.main_cost_bps, config.fallback_delret)
        targets[model_id] = read_frame(folder / "targets.csv")
        holdings[model_id] = read_frame(folder / "holdings.csv")
        for kind, rows in (("targets", targets[model_id]), ("holdings", holdings[model_id])):
            _check_dates(rows, schedule.signal_date, f"{model_id} {kind}")
            if rows.duplicated(FORECAST_KEYS).any():
                raise ValueError(f"Duplicate archived {model_id} {kind} keys.")
        sources.extend([folder / "targets.csv", folder / "holdings.csv"])
    rf = paths["V6", config.main_cost_bps].monthly.set_index("signal_date").rf_return
    ranks, overlap, industries, exposure = _pair_selection(
        panel, archives["predictions.csv"], schedule.signal_date, config, targets, holdings, rf,
    )
    _check_full_rank_ic(ranks, archived_ic)
    comparison = _portfolio_pair_monthly(paths, schedule, config.main_cost_bps).merge(
        overlap, on="signal_date", validate="one_to_one",
    )
    extreme = comparison.dropna(subset=["ev6_minus_v6_net_return_5bps"]).assign(
        absolute_net_return_difference=lambda t: t.ev6_minus_v6_net_return_5bps.abs(),
    ).sort_values(["absolute_net_return_difference", "signal_date"], ascending=[False, True]).head(MAX_EXTREME_MONTHS).copy()
    extreme["abs_difference_rank"] = range(1, len(extreme) + 1)
    return {
        **ridge, **factorial,
        "archived_tree_selected_importance": importance,
        "v6_ev6_monthly_rank_ic": ranks,
        "v6_ev6_summary": _pair_summary(ranks, config),
        "v6_ev6_portfolio_monthly": comparison,
        "v6_ev6_portfolio_summary": _portfolio_pair_summary(comparison, config),
        "v6_ev6_industry_exposure": industries,
        "v6_ev6_size_exposure": exposure,
        "v6_ev6_extreme_months": extreme,
        "archived_interpretation_inputs": pd.DataFrame([
            {"path": p.relative_to(root).as_posix(), "sha256": file_sha256(p)}
            for p in dict.fromkeys([*inputs, *sources, *receipts])
        ]),
    }
