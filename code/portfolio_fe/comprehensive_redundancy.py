"""Matched development-sample factor geometry without an outcome dependency."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from .factor_engineering_metrics import _dependence_tables
from .metrics import FORECAST_KEYS


GROUP = ["window", "sample", "feature_set"]
PAIR_THRESHOLDS = (0.70, 0.80, 0.90)
PCA_SPECTRUM = [*GROUP, "component", "eigenvalue_xx_over_n", "variance_share", "cumulative_variance_share"]
PCA_LOADINGS = [*GROUP, "component", "feature", "component_weight", "correlation_loading"]
PCA_THRESHOLDS = [*GROUP, "variance_threshold", "n_components", "covered_variance_share"]
CLUSTER_MERGES = [*GROUP, "left_id", "right_id", "average_linkage_distance", "merged_size", "merge_id"]
OUTCOMES = {"forward_return", "holding_return", "target_rank", "label_known_date", "rank_known_date",
            "entry_executable", "exit_executable", "label_status"}


def _labels(window, sample, label):
    return {"window": window, "sample": sample, "feature_set": label}


def _common_frame(frame, features, key_columns):
    if len(key_columns) != 2 or len(set(key_columns)) != 2 or set(key_columns) & set(features):
        raise ValueError("Use two unique stock-month key columns distinct from the features.")
    required = [*key_columns, *features]
    work = frame.loc[:, required].rename(columns=dict(zip(key_columns, FORECAST_KEYS, strict=True))).copy()
    work["signal_date"] = pd.to_datetime(work.signal_date, errors="raise")
    if work[FORECAST_KEYS].isna().any().any() or work.duplicated(FORECAST_KEYS).any():
        raise ValueError("Redundancy comparison requires unique, populated stock-month keys.")
    numeric = work.loc[:, features].to_numpy(dtype=float, na_value=np.nan)
    common = np.isfinite(numeric).all(axis=1)
    result = work.loc[common].sort_values(FORECAST_KEYS, ignore_index=True)
    if len(result) < 3:
        raise ValueError("At least three complete common stock-months are required.")
    result[features] = result[features].astype(float)
    return result


def _pooled_pairs(values, labels):
    correlations = {method: values.corr(method=method) for method in ("pearson", "spearman")}
    rows = [
        {**labels, "feature_a": left, "feature_b": right, "pair_rows": len(values),
         **{f"pooled_{method}": matrix.at[left, right] for method, matrix in correlations.items()}}
        for left, right in combinations(values.columns, 2)
    ]
    return pd.DataFrame(rows, columns=[*GROUP, "feature_a", "feature_b", "pair_rows", "pooled_pearson",
                                       "pooled_spearman"])


def _high_pairs(table):
    high = table.copy()
    for method in ("pearson", "spearman"):
        absolute = high[f"mean_{method}"].abs()
        for threshold in PAIR_THRESHOLDS:
            high[f"abs_{method}_ge_{round(100 * threshold)}"] = absolute.ge(threshold)
    fields = [f"abs_{method}_ge_70" for method in ("pearson", "spearman")]
    return high.loc[high[fields].any(axis=1)].assign(abs_mean_spearman=lambda rows: rows.mean_spearman.abs()).sort_values(
        "abs_mean_spearman", ascending=False, ignore_index=True,
    )


def _clusters(features, summary, labels, cutoff):
    # Drop only features with no defined monthly pair at all. A missing pair between
    # other features contributes maximum distance, which leaves it out of close merges.
    order = list(features)
    rho = pd.DataFrame(np.eye(len(order)), index=order, columns=order, dtype=float)
    off_diagonal = ~np.eye(len(order), dtype=bool)
    rho = rho.mask(off_diagonal)
    for left, right, value in summary[["feature_a", "feature_b", "mean_spearman"]].itertuples(index=False, name=None):
        rho.loc[left, right] = rho.loc[right, left] = value
    observable = rho.mask(~off_diagonal).notna().any(axis=1)
    valid = list(observable.index[observable])
    membership = {feature: (pd.NA, pd.NA, pd.NA, "no_defined_pair") for feature in features}
    merges = pd.DataFrame(columns=CLUSTER_MERGES)
    if valid:
        distances = (1.0 - rho.loc[valid, valid].abs()).fillna(1.0).clip(0, 1).to_numpy(copy=True)
        np.fill_diagonal(distances, 0.0)
        tree = linkage(squareform(distances), method="average", optimal_ordering=True)
        ordered_leaves = leaves_list(tree)
        assigned = fcluster(tree, t=cutoff, criterion="distance")
        for display_position, leaf in enumerate(ordered_leaves, 1):
            feature = valid[leaf]
            membership[feature] = (int(assigned[leaf]), display_position, int(leaf), "ok")
        merges = pd.DataFrame(tree, columns=CLUSTER_MERGES[len(GROUP):-1])
        for name in ("left_id", "right_id", "merged_size"):
            merges[name] = merges[name].astype(int)
        merges["merge_id"] = np.arange(len(valid), 2 * len(valid) - 1)
        merges = merges.assign(**labels)[CLUSTER_MERGES]
    rows = [
        {**labels, "feature": name, "cluster_id": cluster, "display_order": position, "leaf_id": leaf,
         "cluster_status": status, "distance_threshold": cutoff, "undefined_off_diagonal_pairs":
             int(rho.loc[name].isna().sum())}
        for name, (cluster, position, leaf, status) in membership.items()
    ]
    return pd.DataFrame(rows).sort_values("display_order", ignore_index=True), merges


def _pca(values, labels, thresholds):
    if labels["window"] != "train":
        return (pd.DataFrame(columns=PCA_SPECTRUM), pd.DataFrame(columns=PCA_LOADINGS),
                pd.DataFrame(columns=PCA_THRESHOLDS))
    x = values.to_numpy(dtype=float, copy=True)
    x -= x.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(x.T @ x / len(x))
    eigenvalues = np.clip(eigenvalues[::-1], 0, None)
    vectors = vectors[:, ::-1].copy()
    tolerance = np.finfo(float).eps * max(x.shape) * eigenvalues[0]
    eigenvalues[eigenvalues <= tolerance] = 0.0
    leading_positions = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[leading_positions, np.arange(vectors.shape[1])])
    vectors *= signs
    deviations = np.sqrt(np.mean(np.square(x), axis=0))
    correlations = np.divide(vectors * np.sqrt(eigenvalues), deviations[:, None],
                             out=np.full_like(vectors, np.nan), where=deviations[:, None] > 0)
    correlations[:, eigenvalues == 0] = np.nan
    shares = eigenvalues / eigenvalues.sum() if eigenvalues.sum() else np.full(len(eigenvalues), np.nan)
    cumulative = np.minimum(np.cumsum(shares), 1.0)
    if eigenvalues.sum():
        cumulative[len(eigenvalues[eigenvalues > 0]) - 1:] = 1.0
    spectrum = pd.DataFrame([
        {**labels, "component": position, "eigenvalue_xx_over_n": eigenvalue, "variance_share": share,
         "cumulative_variance_share": covered}
        for position, (eigenvalue, share, covered) in enumerate(zip(eigenvalues, shares, cumulative, strict=True), 1)
    ], columns=PCA_SPECTRUM)
    loadings = pd.DataFrame([
        {**labels, "component": component + 1, "feature": name,
         "component_weight": vectors[feature, component], "correlation_loading": correlations[feature, component]}
        for component in range(vectors.shape[1]) for feature, name in enumerate(values.columns)
    ], columns=PCA_LOADINGS)
    threshold_rows = []
    for target in thresholds:
        reached = np.flatnonzero(cumulative >= target)
        index = int(reached[0]) if len(reached) else None
        threshold_rows.append({**labels, "variance_threshold": target,
                               "n_components": index + 1 if index is not None else pd.NA,
                               "covered_variance_share": cumulative[index] if index is not None else np.nan})
    return spectrum, loadings, pd.DataFrame(threshold_rows, columns=PCA_THRESHOLDS)


def _against_base(frame, base, full, labels):
    additions = [name for name in full if name not in base]
    controls = "|".join(base)
    rows = []
    if additions and set(base).issubset(full):
        groups = [(pd.NaT, frame), *list(frame.groupby("signal_date", sort=True))]
        for date, source in groups:
            x = source.loc[:, base].to_numpy(dtype=float, copy=True)
            y = source.loc[:, additions].to_numpy(dtype=float, copy=True)
            x -= x.mean(axis=0)
            y -= y.mean(axis=0)
            explained = np.full(len(additions), np.nan)
            rank = np.linalg.matrix_rank(x)
            if len(source) > rank + 1:
                residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
                variance = np.square(y).sum(axis=0)
                fraction = np.divide(np.square(residual).sum(axis=0), variance,
                                     out=np.full(len(additions), np.nan), where=variance > np.finfo(float).eps)
                explained = np.clip(1.0 - fraction, 0.0, 1.0)
            rows.extend({**labels, "signal_date": date, "scope": "pooled" if pd.isna(date) else "monthly",
                         "feature": factor, "base_controls": controls, "common_rows": len(source),
                         "base_numerical_rank": rank, "base_linear_r2": value}
                        for factor, value in zip(additions, explained, strict=True))
    return pd.DataFrame(rows, columns=[*GROUP, "signal_date", "scope", "feature", "base_controls", "common_rows",
                                       "base_numerical_rank", "base_linear_r2"])


def _one_set(frame, features, labels, source_rows, thresholds, cutoff):
    values = frame.loc[:, features]
    parts = _dependence_tables(frame, list(features), labels["window"])
    monthly = parts["correlations_monthly"].assign(**labels)
    summary = parts["correlations"].assign(**labels)
    vifs = parts["vif"].assign(**labels)
    vifs["r2_from_other_features"] = (1.0 - 1.0 / vifs.vif).clip(0.0, 1.0)
    geometry = parts["geometry"].assign(**labels)
    geometry["comparable_months"] = frame.signal_date.nunique()
    geometry["source_rows"] = source_rows
    geometry["omitted_nonfinite_rows"] = source_rows - len(frame)
    geometry["mean_vif"] = vifs.vif.mean()
    geometry["mean_finite_vif"] = vifs.loc[np.isfinite(vifs.vif), "vif"].mean()
    geometry["condition_number_gram"] = np.square(geometry.condition_number)
    spectrum, loadings, targets = _pca(values, labels, thresholds)
    clusters, merges = _clusters(features, summary, labels, cutoff)
    return {"geometry": geometry, "pairwise_monthly": monthly, "pairwise_summary": summary,
            "pairwise_pooled": _pooled_pairs(values, labels), "high_pairs": _high_pairs(summary),
            "vif": vifs, "pca_spectrum": spectrum, "pca_loadings": loadings,
            "pca_thresholds": targets, "clusters": clusters, "cluster_merges": merges}


def diagnose_redundancy(frame, base_features, full_features=None, *, window, sample="common",
                        base_label="Base", full_label="Full", key_columns=("signal_date", "permno"),
                        pca_thresholds=(0.80, 0.90, 0.95), cluster_distance=0.30):
    """Calculate factor geometry on one identical complete stock-month cohort.

    The caller supplies only point-in-time standardized features from one authorized
    development window. When both sets are given, a row must be finite for the union
    of their columns. Only initial training produces fitted PCA summaries. Passing
    one set is useful when a caller has already matched and audited a shared cohort.
    """
    base = list(base_features)
    full = list(full_features) if full_features is not None else []
    union = list(dict.fromkeys([*base, *full]))
    if window not in {"train", "validation"} or len(base) < 2 or (full_features is not None and len(full) < 2):
        raise ValueError("A development window and at least two distinct factors per set are required.")
    if len(base) != len(set(base)) or len(full) != len(set(full)) or OUTCOMES.intersection(union):
        raise ValueError("Feature definitions must be unique and may use only signal-time columns.")
    if any(not 0 < target <= 1 for target in pca_thresholds) or not 0 <= cluster_distance <= 1:
        raise ValueError("Variance thresholds and correlation-distance cutoff must be within [0, 1].")
    if full and base_label == full_label:
        raise ValueError("Matched sets need unique output names.")
    work = _common_frame(frame, union, key_columns)
    first = _one_set(work, base, _labels(window, sample, base_label), len(frame), pca_thresholds, cluster_distance)
    added = _against_base(work, base, full, _labels(window, sample, full_label))
    if full:
        second = _one_set(work, full, _labels(window, sample, full_label), len(frame), pca_thresholds, cluster_distance)
        for name, first_part in first.items():
            parts = [part for part in (first_part, second[name]) if not part.empty]
            if parts:
                first[name] = pd.concat(parts, ignore_index=True)
    return {**first, "incremental_linearity": added}
