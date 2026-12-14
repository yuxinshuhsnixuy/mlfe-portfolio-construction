"""Build auditable, as-of financial features without opening any model labels."""

import argparse
import csv
import gzip
import json
import logging
import shutil
import tempfile
import tomllib
from bisect import insort
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_sha256
from .fundamental_factors import (
    AMOUNTS, ANCHOR, FACTORS, KEY, TRACE, VALUATION, Settings, ex_post_values, factor_values,
)
from .fundamental_sources import (
    company_market_cap, current_statements, get_calendar, get_filings,
    link_security_months, snapshot_statements, source_paths, validate_extract,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/fundamental_features_v04"
SOURCE_SNAPSHOT = "snapshot_exploratory"
SOURCE_PROXY = "compustat_sec_proxy_ex_post_amounts"
SOURCE_LATEST = "ex_post_latest_compustat"
LOG = logging.getLogger(__name__)
EVIDENCE = ["permco", "ccm_permco", "ccm_status", "ccm_link_evidence", "cap_status",
            "market_equity_usd_m", "company_class_count", "company_class_permnos", "ff12"]
FEATURE_COLUMNS = [
    *KEY, *ANCHOR, "valuation_status", *FACTORS,
    *[f"{name}_status" for name in FACTORS], "source_version",
    "fiscal_age_days", "sec_period_end", "sec_match_type", "pointdate",
    "snapshot_available_date", "version_evidence_date",
    "latest_component_available_date", "revenue_field", *EVIDENCE,
]


def valuation_status(statuses):
    book, earnings = statuses["bm"], statuses["ep"]
    if book == earnings:
        return book
    return f"bm={book}|ep={earnings}"


def month_in_window(signal_date, lo, hi):
    month = signal_date.strftime("%Y-%m")
    return lo <= month <= hi


def serialized(value):
    if pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return value


def output_csv(frame, path):
    frame.to_csv(path, index=False, date_format="%Y-%m-%d",
                 compression={"method": "gzip", "compresslevel": 2, "mtime": 0})


def iterate_as_of(rows, versions):
    """Process only versions whose full evidence is available at each successive signal."""
    versions = versions.sort_values(["version_evidence_date", "pointdate", "datadate"])
    ordered = iter(versions.itertuples(index=False))
    upcoming = next(ordered, None)
    visible, periods = {}, []
    for stock in rows.sort_values("signal_date").itertuples(index=False):
        while upcoming is not None and upcoming.version_evidence_date <= stock.signal_date:
            period = upcoming.datadate
            old = visible.get(period)
            if old is None:
                insort(periods, period)
                visible[period] = upcoming
            elif upcoming.pointdate >= old.pointdate:
                visible[period] = upcoming
            upcoming = next(ordered, None)
        yield stock, [visible[date] for date in reversed(periods[-8:])]


def identity(stock, source):
    return {
        "permno": stock.permno, "signal_date": stock.signal_date,
        "gvkey": stock.gvkey, "source_version": source,
        **{name: getattr(stock, name) for name in EVIDENCE},
    }


def dated_anchor(anchor, signal):
    if anchor is None:
        return {}
    return {
        "fiscal_period_end": anchor.datadate,
        "public_date": anchor.public_date,
        "available_date": anchor.available_date,
        "fiscal_age_days": (signal - anchor.datadate).days,
        "sec_period_end": anchor.sec_period_end,
        "sec_match_type": anchor.sec_match_type,
        "pointdate": anchor.pointdate,
        "snapshot_available_date": anchor.snapshot_available_date,
        "version_evidence_date": anchor.version_evidence_date,
    }


def quarter_trace(stock, quarters, used, source, revenue_field, trace):
    if not used:
        return pd.NaT
    by_offset = {}
    for name, quarter_offsets in used.items():
        for offset in quarter_offsets:
            by_offset.setdefault(offset, []).append(name)
    for offset, names in sorted(by_offset.items()):
        quarter = quarters[offset]
        if not (quarter.datadate <= quarter.public_date < quarter.available_date
                <= quarter.version_evidence_date <= stock.signal_date):
            raise ValueError("Unusable timing evidence in a factor component.")
        if source == SOURCE_SNAPSHOT and not (
            quarter.datadate <= quarter.pointdate < quarter.snapshot_available_date
            <= quarter.version_evidence_date
        ):
            raise ValueError("Unusable vendor timing evidence in a factor component.")
        line = [
            stock.permno, stock.signal_date, stock.gvkey, quarter.datadate,
            "|".join(names), offset, source,
            quarter.fyr, quarter.fyearq, quarter.fqtr, quarter.curcdq, quarter.cik,
            quarter.accession, quarter.filing_form, quarter.sec_period_end, quarter.sec_match_type,
            quarter.filing_date, quarter.acceptance_date,
            quarter.public_date, quarter.available_date, quarter.pointdate,
            quarter.snapshot_available_date, quarter.version_evidence_date,
            quarter.fdateq, quarter.pdateq, quarter.rdq, quarter.updq, quarter.coifnd_id,
            *(getattr(quarter, name) for name in AMOUNTS), stock.market_equity_usd_m, revenue_field,
        ]
        trace.writerow([serialized(value) for value in line])
    return max(quarters[i].version_evidence_date for i in by_offset)


def build_months(universe, versions, seen, rules, study, source, trace, latest=None):
    data = {key: frame for key, frame in versions.groupby("gvkey", sort=False)}
    ordinary = {} if latest is None else {
        key: {q.datadate: q for q in frame.itertuples(index=False)}
        for key, frame in latest.groupby("gvkey", sort=False)
    }
    results, latest_rows, initial_only_growth = [], [], []
    trace.writerow(TRACE)
    members_by_company = universe.assign(universe_position=universe.index).groupby(
        "gvkey", dropna=False, sort=False
    )
    for company, members in members_by_company:
        has_link = pd.notna(company)
        company_history = data.get(company)
        rows = (
            ((stock, []) for stock in members.itertuples(index=False))
            if company_history is None else iterate_as_of(members, company_history)
        )
        comparison = ordinary.get(company, {})
        for stock, quarters in rows:
            signal = stock.signal_date
            anchor = quarters[0] if quarters else None
            timing = dated_anchor(anchor, signal)
            if not has_link or stock.ccm_status != "available":
                failure = stock.ccm_status
            elif company not in seen:
                failure = "no_source_company"
            elif anchor is None:
                failure = "no_asof_quarter"
            elif not 0 <= timing["fiscal_age_days"] <= rules.age_days:
                failure = "stale_or_invalid_anchor"
            else:
                failure = ""
            initial = month_in_window(signal, study["train_start"], study["initial_train_end"])
            if failure:
                values, statuses = dict.fromkeys(FACTORS, np.nan), dict.fromkeys(FACTORS, failure)
                used, revenue_field, ttm_growth = {}, "", np.nan
            else:
                values, statuses, used, revenue_field, ttm_growth = factor_values(
                    quarters, stock.market_equity_usd_m, stock.cap_status, stock.ff12, rules,
                    ttm_growth_check=initial and source == SOURCE_SNAPSHOT,
                )
            if source == SOURCE_PROXY:
                used = {name: offsets for name, offsets in used.items() if name in ("bm", "ep")}
            last_evidence = quarter_trace(stock, quarters, used, source, revenue_field, trace)
            row = {
                "universe_position": stock.universe_position, **identity(stock, source), **timing,
                "valuation_status": valuation_status(statuses), **values,
                **{f"{name}_status": value for name, value in statuses.items()},
                "latest_component_available_date": last_evidence, "revenue_field": revenue_field,
            }
            results.append(row)
            if latest is not None and initial:
                initial_only_growth.append({
                    "signal_date": signal, "quarterly_available": bool(np.isfinite(values["revenue_growth"])),
                    "ttm_available": bool(np.isfinite(ttm_growth)),
                })
            early = initial or month_in_window(signal, study["validation_start"], study["validation_end"])
            if latest is not None and early and used:
                latest_rows.append({
                    **{key: row.get(key) for key in KEY + ["gvkey", "fiscal_period_end"]},
                    "source_version": SOURCE_LATEST,
                    **ex_post_values(quarters, comparison, values, used, stock.market_equity_usd_m,
                                     revenue_field, rules),
                })
    result = pd.DataFrame(results).set_index("universe_position").reindex(universe.index)
    result = result.reindex(columns=FEATURE_COLUMNS)
    if not result[KEY].equals(universe[KEY]) or result.duplicated(KEY).any():
        raise ValueError("Result changed the historical stock-month keys or key order.")
    latest_columns = KEY + ["gvkey", "fiscal_period_end", "source_version", *FACTORS]
    latest_frame = pd.DataFrame(latest_rows, columns=latest_columns)
    if latest_frame.duplicated(KEY).any():
        raise ValueError("Duplicate keys in ex-post comparison.")
    return result, latest_frame, pd.DataFrame(initial_only_growth)


def coverage_summary(features):
    values = features[list(FACTORS)].notna()
    return {
        "rows": len(features), "distinct_companies": int(features.gvkey.nunique()),
        "duplicate_keys": int(features.duplicated(KEY).sum()),
        "all_five_rows": int(values.all(axis=1).sum()),
        "valuation_pair_rows": int(values[["bm", "ep"]].all(axis=1).sum()),
        "available_rows": values.sum().to_dict(),
        "status_counts": {
            name: features[f"{name}_status"].value_counts().to_dict() for name in FACTORS
        },
    }


def write_build(root, args, stage):
    paths = source_paths(root)
    rules = Settings.read(root / "configs/fundamental_v04.toml")
    with (root / "configs/study.toml").open("rb") as reader:
        study = tomllib.load(reader)["study"]
    if rules.age_days != study["valuation_max_age"]:
        raise ValueError("Valuation age disagrees with the existing study.")
    universe = pd.read_csv(paths["universe"], usecols=KEY + ["ff12"], parse_dates=["signal_date"])
    if len(universe) != 132_557 or universe[KEY].isna().any().any() or universe.duplicated(KEY).any():
        raise ValueError("Historical universe key count or uniqueness is unexpected.")
    sessions = get_calendar(paths["calendar"])
    LOG.info("Loading historical company links, company cap, and SEC originals")
    universe = company_market_cap(link_security_months(universe, paths["ccm"]), paths["cap"], rules)
    filings = get_filings(paths["filings"], sessions, rules)
    current, proxy, counts = current_statements(paths["current"], filings, rules)
    evidence = {"proxy_input": dict(counts)}

    build_proxy = args.compustat_only or not args.snapshot_only
    if build_proxy:
        LOG.info("Building ordinary Compustat + SEC proxy")
        with gzip.open(stage / "compustat_sec_proxy_quarter_provenance.csv.gz", mode="wt",
                       encoding="utf-8", newline="", compresslevel=2) as stream:
            features, _, _ = build_months(universe, proxy, set(current.gvkey), rules, study,
                                          SOURCE_PROXY, csv.writer(stream))
        evidence["proxy_valuation"] = coverage_summary(features)
        output_csv(features[VALUATION + ["source_version"]],
                   stage / "valuation_monthly_compustat_sec_proxy.csv.gz")
    if not args.compustat_only:
        if args.pilot:
            evidence["is_pilot"] = True
        else:
            evidence["snapshot_extract_manifest"] = validate_extract(args.snapshot)
        paths["snapshot_extract"] = args.snapshot
        LOG.info("Filtering vendor versions and attaching publication evidence")
        versions, seen, counts = snapshot_statements(args.snapshot, universe, filings, sessions, rules)
        if not args.pilot and counts["input_rows"] != evidence["snapshot_extract_manifest"]["rows_saved"]:
            raise ValueError("Build did not read the confirmed number of extracted records.")
        LOG.info("Building five factor series using %s unambiguous or quarantined version keys", len(versions))
        with gzip.open(stage / "fundamental_quarter_provenance.csv.gz", mode="wt", encoding="utf-8",
                       newline="", compresslevel=2) as stream:
            features, latest, growth = build_months(universe, versions, seen, rules, study,
                                                    SOURCE_SNAPSHOT, csv.writer(stream), latest=current)
        output_csv(features[VALUATION + ["source_version"]], stage / "valuation_monthly.csv.gz")
        output_csv(features, stage / "fundamental_features_monthly.csv.gz")
        output_csv(latest, stage / "latest_compustat_same_quarters.csv.gz")
        counts_by_month = growth.groupby("signal_date").agg(
            universe_rows=("quarterly_available", "size"),
            quarterly_rows=("quarterly_available", "sum"),
            ttm_rows=("ttm_available", "sum"),
        )
        counts_by_month.to_csv(stage / "initial_train_revenue_definition_coverage.csv")
        evidence["snapshot_inputs"] = dict(counts)
        evidence["snapshot_features"] = coverage_summary(features)

    shutil.copyfile(root / "configs/fundamental_v04.toml", stage / "fundamental_config.toml")
    evidence["source_files"] = {k: str(v.relative_to(root)) if v.is_relative_to(root) else str(v)
                                for k, v in paths.items()}
    evidence["input_sha256"] = {k: file_sha256(v) for k, v in paths.items()}
    evidence["code_sha256"] = {
        name: file_sha256(Path(__file__).with_name(name))
        for name in ("fundamental_factors.py", "fundamental_sources.py", "fundamental_build.py")
    }
    evidence["config_sha256"] = file_sha256(stage / "fundamental_config.toml")
    evidence["outputs_sha256"] = {p.name: file_sha256(p) for p in sorted(stage.iterdir())}
    manifest = "compustat_sec_proxy_build_manifest.json" if args.compustat_only else "fundamental_build_manifest.json"
    (stage / manifest).write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Verified unique valuation keys and original order for %s stock-months", len(universe))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--snapshot", type=Path, default=OUTPUT / "snapshot_extract/candidates.csv.gz")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compustat-only", action="store_true")
    mode.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Allow an explicitly isolated smoke-test output")
    options = parser.parse_args(argv)
    if options.pilot and options.output.resolve() == OUTPUT.resolve():
        raise ValueError("Pilot output must be isolated from the official research output directory.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    options.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build_", dir=options.output) as staging:
        stage = Path(staging)
        write_build(options.root, options, stage)
        # Move the manifest last. A failed calculation leaves no partial gzip result.
        for path in sorted(stage.iterdir(), key=lambda x: x.suffix == ".json"):
            path.replace(options.output / path.name)


if __name__ == "__main__":
    main()
