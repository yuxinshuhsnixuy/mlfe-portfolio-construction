"""Render aggregate diagnostics and handoff-ready summaries."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .fundamental_diagnostic_metrics import FACTOR_LABELS, FACTORS


COLORS = ["#205685", "#367f73", "#963e33", "#6a5181", "#986413"]


def _format(value, fmt):
    return format(value, fmt) if pd.notna(value) else "—"


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |", *(
        "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows
    )]


def _rank_headline(tables):
    summary = tables["ic_summary"].query("measure == 'rank_ic'")
    independent = tables["incremental_ic_summary"].query("measure == 'partial_raw_size_ff12'")
    neutral = tables["incremental_ic_summary"].query("measure == 'within_ff12'")
    extra = ["window", "feature", "mean_ic", "p_value_bh_fdr"]
    neutral = neutral[extra].rename(columns={"mean_ic": "within_ff12", "p_value_bh_fdr": "industry_bh"})
    independent = independent[extra].rename(columns={"mean_ic": "partial_rank_ic", "p_value_bh_fdr": "partial_bh"})
    return summary.merge(independent, on=extra[:2], validate="1:1").merge(neutral, on=extra[:2], validate="1:1")


def _write_cover_plot(tables, destination):
    monthly = tables["factor_coverage_monthly"].query("pool == 'eligible'")
    fig, ax = plt.subplots(figsize=(10.5, 4.6), layout="constrained")
    for feature, color in zip(FACTORS, COLORS, strict=True):
        values = monthly.loc[monthly.feature.eq(feature)].sort_values("signal_date")
        ax.plot(values.signal_date, values.coverage * 100, label=FACTOR_LABELS[feature], linewidth=1.35, color=color)
    start = monthly.loc[monthly.split.eq("test"), "signal_date"].min()
    if pd.notna(start):
        ax.axvspan(start, monthly.signal_date.max(), color="#e7ecf0", alpha=0.5)
        ax.text(start, 3, "Test coverage only", fontsize=8, color="#415165")
    ax.set(title="Fundamental coverage in eligible r1 stock-months", ylabel="Available (%)", ylim=(0, 104),
           xlabel="Signal month")
    ax.legend(loc="lower left", ncols=3, frameon=False, bbox_to_anchor=(0, 1))
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def _write_ic_plot(tables, destination):
    monthly = tables["ic_monthly"].query("measure == 'rank_ic'")
    fig, axes = plt.subplots(len(FACTORS), 1, sharex=True, figsize=(10.5, 8), layout="constrained")
    for feature, color, ax in zip(FACTORS, COLORS, axes, strict=True):
        for window in ("train", "validation"):
            rows = monthly.loc[monthly.feature.eq(feature) & monthly.window.eq(window)]
            ax.plot(rows.signal_date, rows.ic, linewidth=0.55, color=color, alpha=0.28)
            ax.plot(rows.signal_date, rows.rolling_12m_mean_ic, color=color, linewidth=1.5,
                    label="12-month calendar mean" if window == "train" else None)
        ax.axhline(0, color="#8994a1", linewidth=0.6)
        ax.set(ylabel="Rank IC", title=FACTOR_LABELS[feature])
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[-1].set_xlabel("Development signal month")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def _write_overlap_plot(tables, destination):
    correlations = tables["structure_correlation_monthly_mean"]
    use = correlations.loc[(correlations.feature_set.str.startswith("D ")) & correlations.feature_b.isin(FACTORS)
                           & ~correlations.feature_a.isin(FACTORS)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), layout="constrained", sharex=True)
    for ax, window in zip(axes, ("train", "validation"), strict=True):
        frame = use.loc[use.window.eq(window)]
        matrix = frame.pivot(index="feature_b", columns="feature_a", values="mean_monthly_spearman")
        matrix = matrix.reindex(index=FACTORS)
        if matrix.empty or not np.isfinite(matrix.to_numpy()).any():
            ax.text(0.5, 0.5, "No complete joint observations", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(window.title(), loc="left")
            continue
        last = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        fig.colorbar(last, ax=ax, fraction=0.03, pad=0.02)
        ax.set_yticks(range(len(FACTORS)), [FACTOR_LABELS[feature] for feature in matrix.index])
        ax.set_xticks(range(len(matrix.columns)), [column.removeprefix("raw_") for column in matrix.columns],
                      rotation=35, ha="right")
        ax.set_title(window.title(), loc="left")
    fig.suptitle("Fundamental and Raw factor overlap on identical stock-months")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def _headline_tables(tables):
    coverage = tables["factor_coverage"].query("pool == 'eligible'").pivot(
        index="feature", columns="split", values="coverage",
    ).reindex(FACTORS)
    coverage_rows = [(FACTOR_LABELS[name], *(_format(row.get(window), ".1%") for window in ("train", "validation", "test")))
                     for name, row in coverage.iterrows()]
    rank_rows = [(row.window, FACTOR_LABELS[row.feature], row.valid_months, _format(row.mean_ic, "+.4f"),
                  f"[{_format(row.ci_95_lower, '+.4f')}, {_format(row.ci_95_upper, '+.4f')}]",
                  _format(row.p_value_bh_fdr, ".3f"), _format(row.partial_rank_ic, "+.4f"),
                  _format(row.partial_bh, ".3f"), _format(row.within_ff12, "+.4f"))
                 for row in _rank_headline(tables).itertuples(index=False)]
    audit_rows = [(row.window, row.sample, f"{row.eligible_rows:,}", f"{row.mature_label_rows:,}",
                   f"{row.lost_mature_labels:,}", row.mature_label_months) for row in
                  tables["matched_sample_audit"].itertuples(index=False)]
    return {
        "coverage": _table(["Factor", "Train", "Validation", "Test coverage only"], coverage_rows),
        "rank": _table(["Window", "Factor", "Months", "Mean rank IC", "HAC 95% CI", "BH q", "Partial IC¹",
                        "Partial BH q", "Within FF12"], rank_rows),
        "samples": _table(["Window", "Matched pool", "Signal rows", "Mature labels", "Labels lost vs r1", "Label months"],
                          audit_rows),
    }


def write_reports(destination, tables, directions, latest_available):
    destination.mkdir(parents=True, exist_ok=True)
    figures = destination / "figures"
    figures.mkdir()
    _write_cover_plot(tables, figures / "fundamental_monthly_coverage.png")
    _write_ic_plot(tables, figures / "fundamental_monthly_rank_ic.png")
    _write_overlap_plot(tables, figures / "fundamental_raw_overlap.png")
    head = _headline_tables(tables)
    early_gap = tables["factor_coverage_monthly"].query("split == 'train' and pool == 'eligible'")
    zero_months = early_gap.groupby("signal_date").finite_rows.sum()
    zero_months = zero_months.index[zero_months.eq(0)]
    coverage_gap = ("No factor has an eligible observation in " + ", ".join(zero_months.strftime("%Y-%m")) +
                    ". Those months remain in the r1 denominator. Their IC estimates and matched samples are unavailable.")
    if zero_months.empty:
        coverage_gap = "At least one factor is available in every initial-training month."
    elif list(zero_months.strftime("%Y-%m")) == ["2006-01", "2006-02", "2006-03", "2006-04"]:
        coverage_gap += (" Early vintages lack the snapshot issuer CIK needed to match original SEC filings under the "
                         "frozen evidence rule. The April month-end snapshot is first eligible after April closes.")
    rank = _rank_headline(tables).query("window == 'validation'")
    significant = rank.loc[rank.partial_bh.le(0.05) & rank.partial_rank_ic.gt(0), "feature"]
    independent = (
        f"Validation Partial Rank IC is positive at BH q ≤ 0.05 for {', '.join(FACTOR_LABELS[x] for x in significant)}."
        if len(significant) else
        "No factor has positive validation Partial Rank IC at BH q ≤ 0.05 after controlling for Raw 13, company size and FF12."
    )
    if rank.partial_rank_ic.isna().all():
        independent = "The matched validation cohort is too sparse to estimate Partial Rank IC with these controls."
    quality = (
        "Interpret all results subject to the archive provenance, availability, linkage and coverage findings in "
        "[Snapshot_Data_Audit.md](Snapshot_Data_Audit.md). The diagnostics are descriptive."
    )
    geometry_rows = [(r.window, r.feature_set, f"{r.common_rows:,}", _format(r.effective_rank_entropy, ".2f"),
                      _format(r.condition_number_design, ".2f"), _format(r.max_vif, ".2f"),
                      " / ".join(_format(value, ".0f") for value in (r.components_80, r.components_90, r.components_95)))
                     for r in tables["structure_geometry"].itertuples(index=False)]
    selection_rows = [(r.window, FACTOR_LABELS[r.feature], r.measure, f"{r.settled_months}/{r.months}",
                       _format(r.mean_return, "+.2%"), _format(r.mean_excluding_3_largest_absolute_months, "+.2%"))
                      for r in tables["selection_returns_summary"].itertuples(index=False)]
    details = [
        "# Fundamental factor diagnostics", "",
        "The analysis uses the r1 stock-month panel. The baseline reproduced 59,049 mature training labels and "
        "23,556 mature validation labels on 119 and 47 signal months. Formal test rows contributed coverage fields.",
        "", quality, "", "## Coverage and preprocessing", "", *head["coverage"], "", coverage_gap, "",
        "Coverage uses all r1 eligible stocks at the intended signal date. The CSVs also report the full r1 and ineligible "
        "denominators, monthly/annual/industry availability, missing reasons, and fiscal age where supplied. Annual and "
        "industry figures use weighted stock-month counts. Each factor uses the project's monthly 1st/99th percentile "
        "winsorization and population z-score on its finite eligible exposures before any outcome restriction. "
        "Missing exposures stay missing. Pre- and post-transform distributions include skew, excess kurtosis, and quantiles.",
        "", "The monthly stability table reports 1-month overlap Rank IC of exposures, the fraction of adjacent matched "
        "raw values that changed, monthly clipped share and share above three standardized units, and an equal-count "
        "Top 50 target replacement proxy. Stock identifiers break ties. Target replacement excludes realized portfolio drift.",
        "", "## Predictive information", "", *head["rank"], "",
        "¹ Partial IC correlates both rank residuals after projecting on rank-transformed Raw 13, log company market cap "
        "and FF12 dummies. It reports a matched unadjusted baseline over the same securities. Additional tables control for "
        "Engineered 8 and industry, company size alone, or the remaining valuation factors. One-sided score residualization "
        "is reported separately. Within-FF12 IC correlates fractional within-industry ranks and uses groups with at least "
        "three observations. Fama–MacBeth uses monthly cross-sectional return regressions and aggregates coefficients with "
        "HAC inference. The factors and numerical controls are monthly standardized for these regressions.", "", independent,
        "", "All directions are frozen in `fundamental_config.toml`. " + ", ".join(
            f"{FACTOR_LABELS[name]} {'higher' if sign == 1 else 'lower'}" for name, sign in directions.items()
        ) + ". IC uses the r1 verified forward return after the applicable maturity cutoff. Months receive equal weight. "
        "The IC tables include three-lag calendar-aware HAC, two-sided normal confidence intervals and p-values, BH "
        "adjustment across the factor family per window and specification, annual estimates, and complete 12-month "
        "rolling averages. Slope comparisons are associations on matched subsets.",
        "", "## Common-sample feature geometry", "", *head["samples"], "",
        "The Snapshot BM + EP sample describes the exploratory vendor-derived data. The separate ordinary Compustat + SEC "
        "proxy and the formal V1–V6 matching contract are documented in [Fundamental_Feature_Handoff.md]"
        "(Fundamental_Feature_Handoff.md).", "",
        "Each A–E comparison uses the complete intersection of Raw 13, Engineered 8 and Fundamental 5. Monthly "
        "winsorization and z-scoring are recomputed on this same intersection. `structure_*` tables report pooled "
        "Pearson and Spearman correlations, average and individual monthly cross-sectional correlations, VIF from OLS, "
        "condition number of the centered design, entropy effective rank, and variance explained by the spectrum. "
        "The PCA spectrum is descriptive and never used to select or fit a model here.",
        "", *_table(["Window", "Features", "Complete rows", "Effective rank", "Condition number", "Max VIF",
                     "PCs at 80 / 90 / 95%"], geometry_rows),
        "", "## Settlement-aware sorts", "",
        "The diagnostic sorts start from all stocks with a finite signal before checking outcomes. A decile or Top 50 "
        "has a result only if every selected leg has an evidenced holding return or the project cash convention covers an "
        "explicitly blocked entry. Approved isolated reviewed holding paths supplement unavailable r1 holding returns when "
        "their audited date falls within the matching label cutoff. Unresolved securities stay in the selection with an "
        "unknown holding return. Each monthly table retains required and settled counts. Top 50, D10−D1, complete curve "
        "monotonicity, up/down-month amplitudes and largest-three-month sensitivity are diagnostics. Trading costs and "
        "portfolio replay belong to 02.",
        "", *_table(["Window", "Factor", "Diagnostic", "Complete months", "Mean outcome",
                     "Mean after removing largest three months"], selection_rows),
        "", "## Historical vintage versus current Compustat", "",
    ]
    if latest_available:
        version = tables["version_summary"]
        version_rows = [(row.window, FACTOR_LABELS[row.feature], row.paired_factor_rows, _format(row.changed_share, ".2%"),
                         _format(row.mean_monthly_rank_order_spearman, ".3f"),
                         _format(row.mean_top_n_replaced_fraction, ".2%"),
                         _format(row.mean_latest_minus_vintage_rank_ic, "+.4f")) for row in version.itertuples(index=False)]
        details.extend(_table(["Window", "Factor", "Paired exposure rows", "Changed", "Rank agreement", "Top 50 replaced",
                               "Latest − vintage IC"], version_rows))
        details.extend(["", "Ordinary Compustat latest observations are ex-post diagnostics on exactly matched stock-months "
                        "and quarter identities. The pair sample for ranking can exceed the mature-outcome pair sample. "
                        "`version_summary.csv` retains HAC uncertainty for the same-outcome latest-minus-vintage comparison."])
        if version.loc[version.feature.eq("gross_profitability"), "paired_factor_rows"].sum() == 0:
            details.append("The ordinary Compustat export lacks COGSQ, so the gross profitability comparison has no paired rows.")
    else:
        details.append("A same-quarter ordinary Compustat comparison needs the independent latest-version sidecar. No version "
                       "performance result was produced for this run.")
    details.extend(["", "## Reproduction", "", "```powershell", "python -m portfolio_fe.fundamental_diagnostics", "```", "",
                    "Input and output fingerprints are recorded in `diagnostics/diagnostic_manifest.json`. Charts are in "
                    "`diagnostics/reports/figures`. Run into a fresh results directory when reproducing a finished study."])
    (destination / "Fundamental_Diagnostics_Report.md").write_text("\n".join(details) + "\n", encoding="utf-8")
    summary = ["# Fundamental factor diagnostics summary", "", independent, "", quality, "", "## Coverage", "",
               *head["coverage"], "", coverage_gap, "", "## Rank IC and incrementality", "", *head["rank"], "",
               "## Matched model samples", "", *head["samples"], "",
               "The Snapshot BM + EP cohort is exploratory. See the [handoff](Fundamental_Feature_Handoff.md) for the "
               "ordinary Compustat + SEC proxy and V1–V6 eligibility.", "",
               "[Full diagnostics report](Fundamental_Diagnostics_Report.md)", ""]
    (destination / "Fundamental_Diagnostics_Summary.md").write_text("\n".join(summary), encoding="utf-8")
