"""Cross-factor redundancy and training-only PCA motivation."""

from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from .factor_diagnostic_plots import LABELS
from .features import FEATURES
from .validation_plots import STYLE, _figure, _grid


WINDOW_LABELS = {"train": "Training", "validation": "Validation"}
CORRELATION_COLORS = ("#A9472C", "#F5F8FB", "#225A92")
THRESHOLDS = (0.70, 0.80, 0.90)
TRACKED_PAIRS = (
    ("mom_3m", "mom_6m"),
    ("mom_6m", "ma50_200"),
    ("vol_63d", "vol_252d"),
    ("vol_252d", "idio_vol_252d"),
    ("mom_6m", "sector_relative_6m"),
)


def _matrix(entries, metric, row_names=FEATURES):
    matrix = pd.DataFrame(np.eye(len(row_names)), index=row_names, columns=row_names)
    for first, second, value in entries[["feature_a", "feature_b", metric]].itertuples(index=False, name=None):
        matrix.loc[first, second] = value
        matrix.loc[second, first] = value
    return matrix


def _pooled_overlap(windows):
    pieces = []
    for window, panel in windows.items():
        values = panel.loc[panel.eligible, list(FEATURES)]
        pearson = values.corr(method="pearson")
        spearman = values.corr(method="spearman")
        pieces.extend(
            (window, first, second, len(values), pearson.at[first, second], spearman.at[first, second])
            for first, second in combinations(FEATURES, 2)
        )
    columns = ["window", "feature_a", "feature_b", "eligible_rows", "pooled_pearson", "pooled_spearman"]
    return pd.DataFrame(pieces, columns=columns)


def _comparison(summary):
    fields = ["mean_pearson", "mean_spearman", "pearson_monthly_sd", "spearman_monthly_sd"]
    keys = ["feature_a", "feature_b"]
    train, validation = (summary.loc[summary.window.eq(window), keys + fields].set_index(keys)
                         for window in WINDOW_LABELS)
    result = train.add_prefix("train_").join(validation.add_prefix("validation_"), validate="1:1")
    for method in ("pearson", "spearman"):
        before = train[f"mean_{method}"]
        after = validation[f"mean_{method}"]
        result[f"validation_minus_train_{method}"] = after - before
        result[f"sign_flip_{method}"] = before.mul(after).lt(0)
    return result.reset_index()


def _eigenvalues(frame):
    values = frame.to_numpy(dtype=float)
    centered = values - values.mean(axis=0)
    gram = centered.T @ centered / len(centered)
    eigenvalues = np.linalg.eigvalsh(gram)[::-1]
    tolerance = np.finfo(float).eps * max(centered.shape) * max(eigenvalues[0], 0)
    return np.clip(eigenvalues, 0, None), tolerance


def _vif(frame):
    """Regress each centered input on all other centered inputs with an intercept implicit."""
    values = frame.to_numpy(dtype=float)
    values = values - values.mean(axis=0)
    results = []
    for index, feature in enumerate(frame.columns):
        target = values[:, index]
        denominator = float(target @ target)
        if denominator <= np.finfo(float).eps:
            results.append((feature, np.nan, "constant_input"))
            continue
        others = np.delete(values, index, axis=1)
        coefficients = np.linalg.lstsq(others, target, rcond=None)[0]
        residual = target - others @ coefficients
        unexplained = float(residual @ residual) / denominator
        value, status = (np.inf, "collinear") if unexplained <= np.finfo(float).eps else (1 / unexplained, "ok")
        results.append((feature, value, status))
    return results


def _geometry(windows, scored):
    rows, spectra, monthly_vif, aggregate_vif = [], [], [], []
    for window, panel in windows.items():
        eligible = panel.loc[panel.eligible, ["signal_date", *FEATURES]]
        observed_geometries = {"eligible": eligible[list(FEATURES)]}
        if window == "train":
            observed_geometries["fit_sample"] = scored[window].loc[
                np.isfinite(scored[window].forward_return), list(FEATURES)
            ]
        for sample, frame in observed_geometries.items():
            eigenvalues, tolerance = _eigenvalues(frame)
            rank = int(np.count_nonzero(eigenvalues > tolerance))
            shares = eigenvalues / eigenvalues.sum()
            positive = shares[shares > 0]
            effective = float(np.exp(-(positive * np.log(positive)).sum()))
            kappa = float(eigenvalues[0] / eigenvalues[-1]) if rank == len(FEATURES) else np.inf
            rows.append((window, sample, len(frame), rank, effective, kappa, np.sqrt(kappa)))
            spectra.extend((window, sample, index, eigenvalue, share)
                           for index, (eigenvalue, share) in enumerate(zip(eigenvalues, shares, strict=True), 1))
            aggregate_vif.extend(
                (window, sample, feature, len(frame), value, status) for feature, value, status in _vif(frame)
            )
        for date, tranche in eligible.groupby("signal_date", sort=True):
            monthly_vif.extend(
                (window, date, feature, len(tranche), value, status)
                for feature, value, status in _vif(tranche[list(FEATURES)])
            )
    geometry_columns = ["window", "sample", "rows", "numerical_rank", "effective_rank_entropy",
                        "condition_gram", "condition_design"]
    spectrum_columns = ["window", "sample", "component", "eigenvalue_xx_over_n", "variance_share"]
    geometry = pd.DataFrame(rows, columns=geometry_columns)
    spectrum = pd.DataFrame(spectra, columns=spectrum_columns)
    spectrum["cumulative_variance_share"] = spectrum.groupby(["window", "sample"]).variance_share.cumsum()
    aggregate = pd.DataFrame(aggregate_vif, columns=["window", "sample", "feature", "rows", "vif", "status"])
    monthly = pd.DataFrame(monthly_vif, columns=["window", "signal_date", "feature", "rows", "vif", "status"])
    finite = monthly.assign(finite_vif=monthly.vif.where(np.isfinite(monthly.vif)))
    vif_summary = finite.groupby(["window", "feature"], sort=False).agg(
        mean_monthly_vif=("finite_vif", "mean"), median_monthly_vif=("finite_vif", "median"),
        p90_monthly_vif=("finite_vif", lambda values: values.quantile(0.9)),
        valid_months=("finite_vif", "count"), all_months=("vif", "size"),
    ).reset_index()
    return geometry, spectrum, aggregate, monthly, vif_summary


def _hierarchy(spearman):
    distances = 1 - np.abs(spearman.to_numpy())
    distances = np.clip((distances + distances.T) / 2, 0, 1)
    np.fill_diagonal(distances, 0)
    tree = linkage(squareform(distances), method="average", optimal_ordering=True)
    order = leaves_list(tree)
    assignments = fcluster(tree, t=0.30, criterion="distance")
    clusters = pd.DataFrame({"feature": spearman.index[order], "cluster_id": assignments[order],
                             "display_order": np.arange(1, len(order) + 1)})
    merges = pd.DataFrame(tree, columns=["left_id", "right_id", "average_linkage_distance", "merged_size"])
    merges[["left_id", "right_id", "merged_size"]] = merges[["left_id", "right_id", "merged_size"]].astype(int)
    merges["merge_id"] = np.arange(len(order), 2 * len(order) - 1)
    return tree, clusters, merges


def _annotated_matrix(figure, axis, matrix, title, *, colorbar_axis=None):
    values = matrix.to_numpy(copy=True)
    values[np.triu_indices_from(values, k=1)] = np.nan
    cmap = LinearSegmentedColormap.from_list("factor_correlation", CORRELATION_COLORS)
    image = axis.imshow(values, vmin=-1, vmax=1, cmap=cmap)
    labels = [LABELS[feature] for feature in matrix.index]
    axis.set_xticks(np.arange(len(labels)), labels, rotation=52, ha="right", rotation_mode="anchor")
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.tick_params(length=0, pad=4, labelsize=8)
    axis.set_title(title, loc="left", pad=8)
    for side in axis.spines.values():
        side.set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value):
            color = "white" if abs(value) > 0.62 else "#172D42"
            axis.text(column, row, f"{0 if abs(value) < 0.005 else value:.2f}",
                      ha="center", va="center", fontsize=7, color=color,
                      weight="semibold" if abs(value) >= 0.80 else "normal")
    bar = figure.colorbar(image, ax=axis, cax=colorbar_axis, shrink=0.72, pad=0.02)
    bar.outline.set_visible(False)


def _overlap_figure(matrices, method):
    figure = _figure(15.0, 6.8)
    figure.suptitle(f"Mean monthly cross-sectional {method.title()} correlation")
    axes = figure.subplots(1, 2)
    for axis, (window, label) in zip(axes, WINDOW_LABELS.items(), strict=True):
        _annotated_matrix(figure, axis, matrices[window], label)
    return figure


def _cluster_figure(tree, matrix, order):
    figure = _figure(9.0, 9.5)
    figure.set_layout_engine(None)
    upper = figure.add_axes([0.215, 0.830, 0.67, 0.125])
    lower = figure.add_axes([0.215, 0.160, 0.67, 0.635])
    bar = figure.add_axes([0.907, 0.310, 0.016, 0.340])
    dendrogram(tree, ax=upper, no_labels=True, color_threshold=0.30, above_threshold_color="#516E85")
    upper.axhline(0.30, color="#8B9CAA", linestyle="--", linewidth=0.85)
    upper.set(ylabel="Distance", title="Average linkage on 1 − |mean monthly Spearman|")
    _annotated_matrix(figure, lower, matrix.loc[order, order], "Training correlations in cluster order",
                      colorbar_axis=bar)
    return figure


def _spectrum_figure(spectrum, thresholds):
    figure = _figure(10.8, 4.1)
    left, right = figure.subplots(1, 2)
    x = spectrum.component
    left.bar(x, spectrum.eigenvalue_xx_over_n, color="#225A92")
    left.set(yscale="log", xlabel="Eigenvalue order", ylabel="Eigenvalue (log scale)",
             title="Centered training X′X/N")
    right.plot(x, spectrum.cumulative_variance_share, color="#008272", linewidth=1.8, marker="o", markersize=3)
    right.set(xlabel="Principal components retained", ylabel="Cumulative explained variance", ylim=(0.25, 1.03),
              title="Training variance retained")
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for row in thresholds.itertuples(index=False):
        right.axhline(row.variance_target, color="#8B9CAA", linestyle=":", linewidth=0.65)
        right.annotate(f"{row.variance_target:.0%}: {row.components} PCs", (row.components, row.variance_target),
                       xytext=(22, -14), textcoords="offset points", color="#304659", fontsize=8)
    for axis in (left, right):
        axis.set_xticks(x)
        _grid(axis)
    return figure


def _pair_history(monthly):
    figure = _figure(12, 7.8)
    figure.suptitle("Overlap across time for five related factor pairs")
    axes = figure.subplots(len(TRACKED_PAIRS), 1, sharex=True, sharey=True)
    train_end = monthly.loc[monthly.window.eq("train"), "signal_date"].max()
    validation_start = monthly.loc[monthly.window.eq("validation"), "signal_date"].min().replace(day=1)
    for axis, (first, second) in zip(axes, TRACKED_PAIRS, strict=True):
        pair = monthly.loc[monthly.feature_a.eq(first) & monthly.feature_b.eq(second)].sort_values("signal_date")
        for window, color in {"train": "#225A92", "validation": "#A9472C"}.items():
            subset = pair.loc[pair.window.eq(window)]
            axis.plot(subset.signal_date, subset.spearman, color=color, linewidth=1.15, label=WINDOW_LABELS[window])
        axis.axvspan(train_end, validation_start, color="#E5EBF0", zorder=0)
        axis.axhline(0.8, color="#8B9CAA", linestyle="--", linewidth=0.7)
        axis.set_title(f"{LABELS[first]} × {LABELS[second]}", loc="left", fontsize=10)
        axis.set_ylim(0.0, 1.02)
        _grid(axis)
    axes[0].legend(ncol=2, loc="lower right")
    axes[2].set_ylabel("Monthly Spearman correlation")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Signal month")
    axes[-1].set_xlim(monthly.signal_date.min().replace(day=1), monthly.signal_date.max() + pd.Timedelta(days=15))
    return figure


def _write_handoff(path, geometry, thresholds, clusters, vif):
    fitted = geometry.loc[geometry.window.eq("train") & geometry["sample"].eq("fit_sample")].iloc[0]
    leading = vif.loc[vif.window.eq("train") & vif["sample"].eq("fit_sample")].nlargest(3, "vif")
    listed_vif = ", ".join(f"`{row.feature}` ({row.vif:.1f})" for row in leading.itertuples(index=False))
    linked = [", ".join(f"`{value}`" for value in group.feature)
              for _, group in clusters.groupby("cluster_id") if len(group) > 1]
    lines = [
        "# PCA handoff · Project 2", "",
        f"The initial model's {fitted.rows:,} matched stock-month observations were used to center the 13",
        "model-ready inputs and compute the spectrum of `X′X/N`. This is the same unwhitened",
        "variance geometry as train-fitted PCA. The training rows use the prepared monthly scaling.", "",
        "| Variance target | Components | Cumulative variance retained |", "|---|---:|---:|",
    ]
    lines.extend(f"| {row.variance_target:.0%} | {row.components} | {row.cumulative_variance_share:.2%} |"
                 for row in thresholds.itertuples(index=False))
    lines.extend([
        "", f"The numerical rank is {fitted.numerical_rank}. Entropy effective rank is",
        f"{fitted.effective_rank_entropy:.2f} and the centered design condition number is",
        f"{fitted.condition_design:.2f}. The three largest matched-sample VIFs are {listed_vif}.", "",
        "Training clusters use average linkage on `1 − |mean monthly Spearman|` at distance 0.30.",
        "Absolute correlation groups same-direction and opposing-direction redundancy together.",
        "The signed matrices retain the direction of each association.", "",
    ])
    lines.extend(f"- {item}" for item in linked)
    lines.extend([
        "", "PCA can reduce redundant directions and estimation variance. Explained feature variance",
        "does not measure predictive value, and low-variance contrasts can carry signal. Tree splits",
        "are axis-aligned, so rotating and truncating the inputs can make relationships harder to split.",
        "Compare M3/M1, M4/M2, and M6/M5 on the matched validation samples to evaluate the empirical effect.",
        "This diagnostic uses the training spectrum and does not fit the formal PCA models.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_structure(windows, scored, base_tables, out, config):
    """Write the extended factor correlation and training variance diagnostics."""
    out = Path(out)
    tables, figures, diagnostics = [out / name for name in ("tables", "figures", "diagnostics")]
    for directory in (tables, figures, diagnostics):
        directory.mkdir(parents=True, exist_ok=True)
    correlations = base_tables["factor_correlations"].copy()
    monthly = base_tables["factor_correlations_monthly"].copy()
    monthly["signal_date"] = pd.to_datetime(monthly.signal_date)
    for method in ("pearson", "spearman"):
        for threshold in THRESHOLDS:
            flag = f"{method}_abs_ge_{round(threshold * 100):02d}"
            correlations[flag] = correlations[f"mean_{method}"].abs().ge(threshold)
    important = correlations.loc[correlations.pearson_abs_ge_70 | correlations.spearman_abs_ge_70]
    important.to_csv(tables / "structure_highly_correlated_pairs.csv", index=False)
    correlations.to_csv(tables / "structure_pair_correlations.csv", index=False)
    _comparison(correlations).to_csv(tables / "structure_pair_window_changes.csv", index=False)
    _pooled_overlap(windows).to_csv(tables / "structure_pooled_pair_correlations.csv", index=False)

    matrices = {}
    for method in ("pearson", "spearman"):
        matrices[method] = {}
        for window in WINDOW_LABELS:
            matrix = _matrix(correlations.loc[correlations.window.eq(window)], f"mean_{method}")
            matrices[method][window] = matrix
            matrix.to_csv(tables / f"structure_{method}_matrix_{window}.csv", index_label="feature")
    geometry, spectrum, vif, monthly_vif, vif_summary = _geometry(windows, scored)
    geometry.to_csv(tables / "structure_geometry_summary.csv", index=False)
    spectrum.to_csv(tables / "structure_eigenvalue_spectrum.csv", index=False)
    vif.to_csv(tables / "structure_vif_pooled.csv", index=False)
    vif_summary.to_csv(tables / "structure_vif_monthly_summary.csv", index=False)
    monthly_vif.to_csv(diagnostics / "structure_vif_monthly.csv", index=False, date_format="%Y-%m-%d")

    training = spectrum.loc[spectrum.window.eq("train") & spectrum["sample"].eq("fit_sample")]
    targets = sorted({0.8, 0.9, 0.95, config.pca_variance})
    selected = training.cumulative_variance_share.to_numpy().searchsorted(targets, side="left")
    selected = np.minimum(selected, len(training) - 1)
    thresholds = training.iloc[selected][["component", "cumulative_variance_share"]].rename(
        columns={"component": "components"}
    ).assign(variance_target=targets)
    thresholds.to_csv(tables / "structure_pca_thresholds.csv", index=False)
    train_spearman = matrices["spearman"]["train"]
    tree, clusters, merges = _hierarchy(train_spearman)
    clusters.to_csv(tables / "structure_training_clusters.csv", index=False)
    merges.to_csv(diagnostics / "structure_training_cluster_merges.csv", index=False)
    _write_handoff(diagnostics / "structure_pca_handoff.md", geometry, thresholds, clusters, vif)

    with mpl.rc_context(STYLE):
        plots = {
            "structure_pearson_heatmap": _overlap_figure(matrices["pearson"], "pearson"),
            "structure_spearman_heatmap": _overlap_figure(matrices["spearman"], "spearman"),
            "structure_training_clustered_heatmap": _cluster_figure(tree, train_spearman, clusters.feature.tolist()),
            "structure_training_eigenvalue_spectrum": _spectrum_figure(training, thresholds),
            "structure_correlation_pair_history": _pair_history(monthly),
        }
        for name, figure in plots.items():
            figure.savefig(figures / f"{name}.png", dpi=300)
            figure.savefig(figures / f"{name}.pdf")
