"""Audit the already filtered fundamental snapshot without reading investment labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "results/fundamental_features_v04"
QUARTER = ["gvkey", "datadate"]
VERSION = [*QUARTER, "pointdate"]
QUARTER_TIMESTAMPS = ("rdq", "fdateq", "pdateq")
COMPANY_TIMESTAMPS = ("dldte", "ipodate")
TIMESTAMPS = ("datadate", "pointdate", *QUARTER_TIMESTAMPS, *COMPANY_TIMESTAMPS)
MATCH_FIELDS = ("CEQQ", "NIQ", "ATQ", "LTQ", "CHEQ", "CSHOQ", "PSTKQ", "SALEQ", "SEQQ")
CORE_FIELDS = ("CEQQ", "NIQ", "ATQ", "SALEQ", "REVTQ", "COGSQ")
SLOT_FIELDS = ("fqtr", "fyearq", "fyr", "qtrsback")
LOOKBACK_COUNTS = ("rows", "age_over_185_days", "age_over_five_calendar_years", "datadate_before_2003")
LOOKBACK_AGGREGATION = {**dict.fromkeys(LOOKBACK_COUNTS, "sum"), "maximum_age_days": "max"}
NUMERIC_FIELDS = {
    "CEQQ", "NIQ", "ATQ", "LTQ", "CHEQ", "CSHOQ", "PSTKQ", "SALEQ", "SEQQ",
    "REVTQ", "COGSQ", "MIBQ", "ACTQ", "LCTQ", "DLTTQ", "DLCQ", "INVTQ", "RECTQ",
    "PPENTQ", "IBQ", "OIBDPQ", "OIADPQ", "XSGAQ", "XRDQ", "XINTQ", "EPSPXQ",
    "OANCFY", "CAPXY", "DPCY", "DPQ", "IVNCFY", "FINCFY", "DVY", "FCFQ", "TXDITCQ",
}
EDGAR_CASES = {
    ("001690", "2023-06-30"): {
        "name": "Apple", "cik": "0000320193", "report_end": "2023-07-01",
        "public_date": "2023-08-04", "acceptance": "2023-08-03 18:04:43",
        "url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm",
        "index_url": "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/0000320193-23-000077-index.htm",
        "amounts": {"ATQ": 335038, "LTQ": 274764, "SEQQ": 60274, "CEQQ": 60274,
                    "NIQ": 19881, "SALEQ": 81797, "COGSQ": 45384},
    },
    ("012141", "2017-09-30"): {
        "name": "Microsoft", "cik": "0000789019", "report_end": "2017-09-30",
        "public_date": "2017-10-26", "acceptance": "2017-10-26 16:08:58",
        "url": "https://www.sec.gov/Archives/edgar/data/789019/000156459017020171/msft-10q_20170930.htm",
        "index_url": "https://www.sec.gov/Archives/edgar/data/789019/000156459017020171/0001564590-17-020171-index.htm",
        "amounts": {"ATQ": 249097, "LTQ": 159450, "SEQQ": 89647, "CEQQ": 89647,
                    "NIQ": 6576, "SALEQ": 24538},
    },
    ("030128", "2008-05-31"): {
        "name": "Lehman Brothers", "cik": "0000806085", "report_end": "2008-05-31",
        "public_date": "2008-07-10", "acceptance": "2008-07-10 16:51:37",
        "url": "https://www.sec.gov/Archives/edgar/data/806085/000110465908045115/a08-18147_110q.htm",
        "index_url": "https://www.sec.gov/Archives/edgar/data/806085/000110465908045115/0001104659-08-045115-index.htm",
        "amounts": {"ATQ": 639432, "LTQ": 613156, "SEQQ": 26276, "CEQQ": 19283,
                    "NIQ": -2774},
    },
}


def wrds_path(stem: str) -> Path:
    (path,) = ROOT.glob(f"Team_2-T1_*/WRDS*/*/{stem}")
    return path


def latest_ordinary() -> tuple[pd.DataFrame, dict]:
    data = pd.read_csv(wrds_path("compustat_fundamentals_quarterly*.csv.gz"), dtype={"gvkey": str},
                       parse_dates=["datadate"])
    data = data.loc[data["datafmt"].eq("STD") & data["indfmt"].eq("INDL") & data["consol"].eq("C")]
    comparison_columns = [*QUARTER, "curcdq", *(field.lower() for field in MATCH_FIELDS)]
    unique = data[comparison_columns].drop_duplicates()
    conflicts = unique.duplicated(QUARTER, keep=False)
    counts = {"standard_consolidated_rows": len(data),
              "duplicate_rows_on_comparison_fields": int(len(data) - len(unique)),
              "conflicting_rows_on_comparison_fields": int(conflicts.sum())}
    return unique.loc[~conflicts].set_index(QUARTER), counts


def sec_original() -> pd.Series:
    data = pd.read_csv(wrds_path("wrds_sec_filings_*.csv.gz"), dtype={"gvkey": str, "cik": str, "regcik": str},
                       parse_dates=["fdate", "secadate", "rdate"])
    original = data.loc[data["form"].isin(["10-Q", "10-K", "20-F"])
                        & data["cik"].eq(data["regcik"]) & data["fdate"].notna()
                        & data["secadate"].notna() & data["rdate"].notna()].copy()
    original["sec_public_date"] = original[["fdate", "secadate"]].max(axis=1)
    original = original.rename(columns={"rdate": "datadate"})
    return original.groupby(QUARTER)["sec_public_date"].min()


def firm_batches(path: Path, chunk_size: int, columns: list[str] | None = None):
    """Retain the tail company's complete history across CSV parser chunks."""
    tail = pd.DataFrame()
    prior = ""
    for chunk in pd.read_csv(path, dtype=str, encoding="utf-8-sig", chunksize=chunk_size, usecols=columns,
                             keep_default_na=False, na_values=[""], on_bad_lines="error"):
        ids = chunk["gvkey"]
        if ids.isna().any() or not ids.is_monotonic_increasing or ids.iloc[0] < prior:
            raise ValueError("Audit requires extraction in ascending GVKEY order")
        prior = ids.iloc[-1]
        frame = pd.concat([tail, chunk], ignore_index=True)
        keep = frame["gvkey"].ne(prior)
        if keep.any():
            yield frame.loc[keep].copy()
        tail = frame.loc[~keep].copy()
    if not tail.empty:
        yield tail


def accumulate_counts(counter: Counter, values: pd.Series) -> None:
    counter.update({str(key): int(value) for key, value in values.items()})


def same_amount(x, y):
    return np.isclose(x, y, atol=0.0001, rtol=1e-9)


def classify_conflicts(collisions: pd.DataFrame, amount_fields: list[str]) -> pd.DataFrame:
    categories = {"amount": amount_fields, "currency": ["curcdq"],
                  "fiscal_descriptor": [*SLOT_FIELDS], "quarter_timestamp": [*QUARTER_TIMESTAMPS]}
    source_fields = sorted(set().union(*categories.values()) & set(collisions))
    unique = collisions.groupby(VERSION)[source_fields].nunique(dropna=False)
    result = pd.DataFrame(index=unique.index)
    for name, fields in categories.items():
        result[name] = unique.reindex(columns=fields, fill_value=1).gt(1).any(axis=1)
    return result


def audit_time(frame: pd.DataFrame, counts: Counter) -> pd.DataFrame:
    for name in TIMESTAMPS:
        if name in frame:
            original = frame[name]
            frame[name] = pd.to_datetime(original, format="ISO8601", errors="coerce")
            counts[f"invalid_{name}"] += int((original.notna() & frame[name].isna()).sum())
    counts["pointdate_not_monthend"] += int((~frame["pointdate"].dt.is_month_end).sum())
    counts["quarters_after_pointdate"] += int(frame["datadate"].gt(frame["pointdate"]).sum())
    for name in (*QUARTER_TIMESTAMPS, *COMPANY_TIMESTAMPS):
        if name in frame:
            counts[f"{name}_after_pointdate"] += int(frame[name].gt(frame["pointdate"]).sum())
            if name in QUARTER_TIMESTAMPS:
                counts[f"{name}_before_period_end"] += int(frame[name].lt(frame["datadate"]).sum())
    if "costat" in frame and "dldte" in frame:
        counts["inactive_code_before_dldte"] += int((frame["costat"].eq("I") & frame["dldte"].gt(frame["pointdate"])).sum())
    return frame


def accounting_checks(frame: pd.DataFrame, counts: Counter) -> None:
    if {"ATQ", "LTQ", "SEQQ"} <= set(frame):
        asset, liabilities, equity = (frame[field] for field in ("ATQ", "LTQ", "SEQQ"))
        complete = asset.notna() & liabilities.notna() & equity.notna()
        tolerance = np.maximum(0.1, asset.abs() * 0.001)
        gap = asset - liabilities - equity
        counts["balance_complete"] += int(complete.sum())
        counts["balance_match_0_1pct"] += int((gap.abs() <= tolerance).sum())
        if "MIBQ" in frame:
            minority = frame["MIBQ"]
            counts["balance_minority_complete"] += int((complete & minority.notna()).sum())
            counts["balance_minority_match_0_1pct"] += int(((gap - minority).abs() <= tolerance).sum())
    if {"CEQQ", "SEQQ", "PSTKQ"} <= set(frame):
        common, total, preferred = (frame[field] for field in ("CEQQ", "SEQQ", "PSTKQ"))
        counts["equity_bridge_complete"] += int((common.notna() & total.notna() & preferred.notna()).sum())
        counts["equity_bridge_match_0_1pct"] += int(((total - preferred - common).abs()
                                                     <= np.maximum(0.1, total.abs() * 0.001)).sum())
    if {"SALEQ", "REVTQ"} <= set(frame):
        sales, revenue = frame["SALEQ"], frame["REVTQ"]
        both = sales.notna() & revenue.notna()
        counts["sales_revenue_paired"] += int(both.sum())
        counts["sales_revenue_equal"] += int(same_amount(sales[both], revenue[both]).sum())
        counts["sale_only"] += int((sales.notna() & revenue.isna()).sum())
        counts["revenue_only"] += int((sales.isna() & revenue.notna()).sum())


def study_coverage(monthly: pd.DataFrame) -> pd.DataFrame:
    universe = pd.read_csv(ROOT / "handoff_xinshu/data/universe_monthly.csv.gz", parse_dates=["signal_date"])
    members = pd.read_csv(wrds_path("sp500_membership_intervals_*.csv"), parse_dates=["mbrenddt"])
    exits = members.groupby("permno")["mbrenddt"].max()
    right_edge = universe["signal_date"].max()
    open_ended = set(members.loc[members["mbrenddt"].isna(), "permno"])
    completed_exits = set(exits[exits.lt(right_edge)].index) - open_ended
    delisted = pd.read_csv(ROOT / "handoff_xinshu/data/delisting_events.csv.gz", usecols=["permno"])
    links = pd.read_csv(wrds_path("ccm_unique_links.csv"), dtype={"GVKEY": str})
    links = links.rename(columns={"GVKEY": "gvkey", "LPERMNO": "permno"})
    links["LINKDT"] = pd.to_datetime(links["LINKDT"], errors="coerce").fillna(pd.Timestamp.min)
    links["LINKENDDT"] = pd.to_datetime(links["LINKENDDT"], errors="coerce").fillna(pd.Timestamp.max)
    dates = ["permno", "signal_date"]
    checks = universe[dates].merge(links, on="permno", how="left")
    checks = checks.loc[checks["signal_date"].between(checks["LINKDT"], checks["LINKENDDT"])]
    checks = checks[[*dates, "gvkey"]].drop_duplicates()
    checks = checks.loc[~checks.duplicated(dates, keep=False)]
    grouped = universe.merge(checks, on=dates, how="left", validate="one_to_one")
    grouped["month"] = grouped["signal_date"].dt.strftime("%Y-%m")
    grouped["year"] = grouped["signal_date"].dt.year.astype(str)
    grouped["exited"] = grouped["permno"].isin(completed_exits)
    grouped["delisted"] = grouped["permno"].isin(delisted["permno"])
    grouped["ff12"] = grouped["ff12"].fillna("Unknown")
    grouped = grouped.merge(monthly, how="left", on=["gvkey", "month"], validate="many_to_one")
    flags = {"unique_ccm_link": grouped["gvkey"].notna(),
             "recent_snapshot": grouped["recent_snapshot"].eq(True)}
    for key in ("CEQQ", "NIQ", "ATQ", "SALEQ", "REVTQ", "COGSQ"):
        if key in grouped:
            flags[f"recent_{key}"] = grouped[key].eq(True)
    for key, values in flags.items():
        grouped[key] = values
    all_counts = []
    for dimension in ["month", "year", "ff12", "exited", "delisted", "all"]:
        if dimension == "all":
            grouped[dimension] = "all"
        aggregation = grouped.groupby(dimension, dropna=False)[list(flags)]
        values = aggregation.sum()
        values["stock_months"] = aggregation.size()
        values["unique_permanent_securities"] = grouped.groupby(dimension)["permno"].nunique()
        values["securities_with_recent_snapshot"] = (grouped.loc[grouped["recent_snapshot"]]
                                                          .groupby(dimension)["permno"].nunique())
        values["securities_with_recent_snapshot"] = values["securities_with_recent_snapshot"].fillna(0).astype(int)
        for key in flags:
            values[f"{key}_coverage"] = values[key] / values["stock_months"]
        values = values.reset_index().rename(columns={dimension: "cohort"})
        values.insert(0, "dimension", dimension)
        all_counts.append(values)
    return pd.concat(all_counts, ignore_index=True)


class SnapshotAudit:
    def __init__(self, ordinary: pd.DataFrame, sec: pd.Series):
        self.ordinary = ordinary
        self.sec = sec
        self.missing = Counter()
        self.fields = []
        self.timing = Counter()
        self.group_counts = Counter()
        self.conflict_categories = Counter()
        self.snapshot_dates = Counter()
        self.currencies = Counter()
        self.status = Counter()
        self.history_depth = Counter()
        self.accounting = Counter()
        self.numeric_anomalies = Counter()
        self.financial_samples = defaultdict(list)
        self.revisions = defaultdict(Counter)
        self.revision_delays = defaultdict(list)
        self.revision_amounts = defaultdict(list)
        self.revision_relative = defaultdict(list)
        self.revision_examples = defaultdict(list)
        self.currency_changes = []
        self.fiscal_changes = []
        self.edgar = []
        self.comparisons = defaultdict(Counter)
        self.comparison_differences = defaultdict(list)
        self.coverage = []
        self.ranges = defaultdict(list)
        self.lookback = []

    def ingest(self, raw: pd.DataFrame) -> None:
        self.fields = raw.columns.tolist()
        self.group_counts["rows"] += len(raw)
        self.group_counts["gvkeys"] += raw["gvkey"].nunique()
        accumulate_counts(self.missing, raw.isna().sum())
        frame = audit_time(raw, self.timing)
        self.group_counts["raw_historical_rows_pre_2003"] += int(frame["datadate"].lt("2003-01-01").sum())
        if "qtrsback" in frame:
            self.lookback.append(quarter_lookback_batch(frame))
        accumulate_counts(self.snapshot_dates, frame["pointdate"].dt.strftime("%Y-%m-%d").value_counts())
        accumulate_counts(self.currencies, frame["curcdq"].fillna("<missing>").value_counts())
        if "UPDQ" in frame:
            accumulate_counts(self.status, frame["UPDQ"].fillna("<missing>").value_counts())
        for name in VERSION[-2:]:
            self.ranges[name].extend([frame[name].min(), frame[name].max()])
        frame = frame.loc[frame[VERSION].notna().all(axis=1)]
        self.group_counts["invalid_key_rows"] += len(raw) - len(frame)
        self.group_counts["same_payload_duplicate_rows"] += int(frame.duplicated().sum())
        self.group_counts["repeated_key_excess_rows"] += int(frame.duplicated(VERSION).sum())
        frame = frame.drop_duplicates().copy()
        self.group_counts["conflicting_key_excess_rows"] += int(frame.duplicated(VERSION).sum())
        numeric = sorted(NUMERIC_FIELDS & set(frame))
        before_drop = frame.duplicated(VERSION, keep=False)
        if before_drop.any():
            collisions = frame.loc[before_drop]
            types = classify_conflicts(collisions, numeric)
            accumulate_counts(self.conflict_categories, types.sum())
            conflict = types[["amount", "currency", "fiscal_descriptor"]].any(axis=1)
            self.conflict_categories["any_duplicate_key"] += len(types)
            self.conflict_categories["amount_currency_or_fiscal"] += int(conflict.sum())
            self.group_counts["conflicting_keys"] += int(len(conflict))
            self.group_counts["conflicting_financial_keys"] += int(conflict.sum())
            bad_keys = conflict.loc[conflict].index
            frame = frame.loc[~pd.MultiIndex.from_frame(frame[VERSION]).isin(bad_keys)]
        frame = frame.drop_duplicates(VERSION).sort_values(VERSION).copy()
        self.group_counts["unambiguous_snapshot_rows"] += len(frame)
        self.group_counts["company_quarters"] += len(frame.drop_duplicates(QUARTER))
        self.group_counts["historical_rows_pre_2003"] += int(frame["datadate"].lt("2003-01-01").sum())
        fp = frame.groupby(["gvkey", "pointdate"])["datadate"].nunique()
        accumulate_counts(self.history_depth, fp.value_counts())
        if "qtrsback" in frame:
            slot = pd.to_numeric(frame["qtrsback"], errors="coerce")
            self.group_counts["invalid_lookback_slot"] += int((~slot.between(0, 20) | slot.mod(1).ne(0)).sum())
            self.group_counts["duplicate_lookback_slot"] += int(frame.duplicated(["gvkey", "pointdate", "qtrsback"]).sum())
        for field in numeric:
            numeric_value = pd.to_numeric(frame[field], errors="coerce")
            self.numeric_anomalies[f"{field}_parse_failures"] += int((numeric_value.isna() & frame[field].notna()).sum())
            self.numeric_anomalies[f"{field}_nonfinite"] += int(np.isinf(numeric_value).sum())
            frame[field] = numeric_value.where(np.isfinite(numeric_value))
        if frame.empty:
            return
        accounting_checks(frame, self.accounting)
        last = frame.drop_duplicates(QUARTER, keep="last")
        for field in numeric:
            self.financial_samples[field].append(last[field].dropna().to_numpy())
        self.collect_changes(frame, last)
        self.collect_coverage(frame)
        self.compare_ordinary(frame)
        self.verify_edgar(frame)

    def collect_changes(self, frame: pd.DataFrame, last: pd.DataFrame) -> None:
        for field, target in (("fyr", self.fiscal_changes), ("curcdq", self.currency_changes)):
            if field in frame:
                observations = last.loc[last[field].notna(), [*QUARTER, field]].copy()
                prior = observations.groupby("gvkey")[field].shift()
                changed = prior.notna() & observations[field].ne(prior)
                target.append(observations.loc[changed].assign(prior_value=prior[changed]))
                changed_within_quarter = frame.groupby(QUARTER)[field].nunique().gt(1)
                self.group_counts[f"{field}_changed_within_quarter"] += int(changed_within_quarter.sum())
        revision_fields = sorted((set(MATCH_FIELDS) | set(CORE_FIELDS)) & set(frame))
        g = frame.groupby(QUARTER, sort=False)
        previous = g[revision_fields].shift()
        previous_date = g["pointdate"].shift()
        previous_currency = g["curcdq"].shift()
        quarters_index = [frame["gvkey"], frame["datadate"]]
        for field in revision_fields:
            current = frame[field]
            before = previous[field]
            presence = current.notna().groupby(quarters_index, sort=False).cumsum()
            first = current.notna() & presence.eq(1)
            supplemented = current.notna() & before.isna() & previous_date.notna()
            withdrawn = current.isna() & before.notna()
            comparable = current.notna() & before.notna() & frame["curcdq"].notna() & frame["curcdq"].eq(previous_currency)
            changed = comparable & ~same_amount(current, before)
            later = supplemented & ~first
            version_metrics = self.revisions[field]
            version_metrics.update({"quarters_with_reported_value": int(first.sum()),
                                    "first_value_on_first_row": int((first & previous_date.isna()).sum()),
                                    "first_fill_after_blank_row": int((first & supplemented).sum()),
                                    "later_fill_after_blank_row": int(later.sum()),
                                    "withdrawals": int(withdrawn.sum()),
                                    "comparable_adjacent_versions": int(comparable.sum()),
                                    "changed_adjacent_versions": int(changed.sum()),
                                    "quarters_with_value_change": len(frame.loc[changed, QUARTER].drop_duplicates())})
            for timing in QUARTER_TIMESTAMPS:
                if timing in frame:
                    version_metrics[f"first_value_before_{timing}"] += int((first & frame["pointdate"].lt(frame[timing])).sum())
            elapsed = (frame["pointdate"] - frame["datadate"]).dt.days
            version_metrics["first_value_within_185_days_of_period"] += int((first & elapsed.between(0, 185)).sum())
            if not changed.any():
                continue
            first_observed = frame.loc[first, [*QUARTER, "pointdate"]].set_index(QUARTER)["pointdate"]
            example = frame.loc[changed, [*VERSION, "curcdq", "rdq", "fdateq", "pdateq", field]].copy()
            example["first_observed_for_field"] = pd.MultiIndex.from_frame(example[QUARTER]).map(first_observed)
            example["previous_pointdate"] = previous_date[changed]
            example["previous_value"] = before[changed]
            example = example.rename(columns={field: "updated_value"})
            example["field"] = field
            example["change_abs"] = (example["updated_value"] - example["previous_value"]).abs()
            example["change_relative_floor1"] = example["change_abs"] / example["previous_value"].abs().clip(lower=1)
            example["days_after_first_field_value"] = (example["pointdate"] - example["first_observed_for_field"]).dt.days
            version_metrics["value_changes_over_1pct_floor1"] += int(example["change_relative_floor1"].gt(.01).sum())
            version_metrics["value_changes_more_than_365_days_after_first"] += int(example["days_after_first_field_value"].gt(365).sum())
            self.revision_delays[field].append(example["days_after_first_field_value"].to_numpy())
            self.revision_amounts[field].append(example["change_abs"].to_numpy())
            self.revision_relative[field].append(example["change_relative_floor1"].to_numpy())
            self.revision_examples[field].append(example.nlargest(6, "change_abs"))
            self.revision_examples[field].append(example.nlargest(6, "change_relative_floor1"))

    def collect_coverage(self, frame: pd.DataFrame) -> None:
        recent = frame.loc[(frame["pointdate"] - frame["datadate"]).dt.days.between(0, 185)]
        fields = sorted(set(CORE_FIELDS) & set(recent))
        good = recent[["gvkey", "pointdate"]].copy()
        good[fields] = recent[fields].notna()
        good["recent_snapshot"] = True
        good["month"] = good["pointdate"].dt.strftime("%Y-%m")
        self.coverage.append(good.groupby(["gvkey", "month"])[["recent_snapshot", *fields]].any().reset_index())

    def compare_ordinary(self, frame: pd.DataFrame) -> None:
        for field in sorted(set(MATCH_FIELDS) & set(frame)):
            measured = frame.loc[frame[field].notna(), [*VERSION, "curcdq", field]]
            for vintage, where in (("first_reported", "first"), ("last_reported", "last")):
                present = measured.drop_duplicates(QUARTER, keep=where).set_index(QUARTER)
                compare = present.join(self.ordinary[["curcdq", field.lower()]], rsuffix="_ordinary")
                seen = self.comparisons[(field, vintage)]
                seen["snapshot_company_quarters"] += len(compare)
                valid = compare.loc[compare[field.lower()].notna() & compare["curcdq"].notna()
                                    & compare["curcdq"].eq(compare["curcdq_ordinary"])]
                seen["overlap_same_currency"] += len(valid)
                seen["same_numeric_value"] += int(same_amount(valid[field], valid[field.lower()]).sum())
                self.comparison_differences[(field, vintage)].append((valid[field] - valid[field.lower()]).abs().to_numpy())
                if vintage == "first_reported":
                    compare = present[["pointdate"]].join(self.sec)
                    seen["exact_sec_period_match"] += int(compare["sec_public_date"].notna().sum())
                    seen["snapshot_before_sec_public_date"] += int(compare["pointdate"].lt(compare["sec_public_date"]).sum())
                    seen["snapshot_same_as_sec_public_date"] += int(compare["pointdate"].eq(compare["sec_public_date"]).sum())

    def verify_edgar(self, frame: pd.DataFrame) -> None:
        for (company, raw_period), case in EDGAR_CASES.items():
            if company not in set(frame["gvkey"]):
                continue
            period = pd.Timestamp(raw_period)
            history = frame.loc[frame["gvkey"].eq(company) & frame["datadate"].eq(period)].sort_values("pointdate")
            for field, sec_amount in case["amounts"].items():
                if field not in frame:
                    continue
                present = history.loc[history[field].notna() & history["curcdq"].eq("USD")]
                ordinary_key = (company, period)
                ordinary = self.ordinary.at[ordinary_key, field.lower()] if (
                    field in MATCH_FIELDS and ordinary_key in self.ordinary.index) else np.nan
                record = {k: v for k, v in case.items() if k != "amounts"}
                record.update({"gvkey": company, "compustat_datadate": raw_period, "field": field,
                               "sec_usd_millions": sec_amount, "ordinary_usd_millions": ordinary,
                               "snapshot_nonmissing_versions": len(present)})
                versions = {"first": present.head(1), "last": present.tail(1),
                            "first_on_or_after_public_date": present.loc[present["pointdate"].ge(case["public_date"])].head(1)}
                for label, observations in versions.items():
                    if not observations.empty:
                        val = observations.iloc[0]
                        record[f"{label}_pointdate"] = val["pointdate"]
                        record[f"{label}_value"] = val[field]
                        record[f"{label}_equals_original"] = bool(same_amount(val[field], sec_amount))
                self.edgar.append(record)

    def tables(self) -> dict[str, pd.DataFrame]:
        def counts(counter, name):
            return pd.DataFrame(sorted(counter.items()), columns=[name, "rows_or_groups"])

        def percentile(groups, q):
            values = np.concatenate(groups) if groups else np.array([])
            return float(np.quantile(values, q)) if values.size else np.nan

        field_quality = []
        for field in self.fields:
            record = {"field": field, "missing": self.missing[field],
                      "missing_rate": self.missing[field] / self.group_counts["rows"]}
            if field in self.financial_samples:
                values = np.concatenate(self.financial_samples[field])
                record.update({"nonfinite": self.numeric_anomalies[f"{field}_nonfinite"],
                               "parse_failures": self.numeric_anomalies[f"{field}_parse_failures"],
                               "latest_unique_quarter_numeric_rows": values.size})
                if values.size:
                    for label, q in (("min", 0), ("p01", .01), ("median", .5), ("p99", .99), ("max", 1)):
                        record[label] = float(np.quantile(values, q))
                    record["negative_values"] = int((values < 0).sum())
                    record["zero_values"] = int((values == 0).sum())
            field_quality.append(record)
        revisions = []
        for field, values in sorted(self.revisions.items()):
            group_count = values["quarters_with_reported_value"]
            revisions.append({"field": field, **values,
                              "value_change_quarter_rate": values["quarters_with_value_change"] / group_count if group_count else np.nan,
                              "median_absolute_change": percentile(self.revision_amounts[field], .5),
                              "p90_absolute_change": percentile(self.revision_amounts[field], .9),
                              "median_relative_change_floor1": percentile(self.revision_relative[field], .5),
                              "p90_relative_change_floor1": percentile(self.revision_relative[field], .9),
                              "median_days_after_first_value": percentile(self.revision_delays[field], .5),
                              "p90_days_after_first_value": percentile(self.revision_delays[field], .9)})
        comparisons = []
        for key, values in sorted(self.comparisons.items()):
            field, vintage = key
            denominator = values["overlap_same_currency"]
            comparisons.append({"field": field, "snapshot_vintage": vintage, **values,
                                "same_numeric_value_rate": values["same_numeric_value"] / denominator if denominator else np.nan,
                                "median_abs_difference": percentile(self.comparison_differences[key], .5),
                                "p95_abs_difference": percentile(self.comparison_differences[key], .95)})
        examples = []
        for histories in self.revision_examples.values():
            flat = pd.concat(histories, ignore_index=True).drop_duplicates(VERSION)
            examples.extend([flat.nlargest(6, "change_abs"), flat.nlargest(6, "change_relative_floor1")])
        return {"field_quality": pd.DataFrame(field_quality), "snapshot_dates": counts(self.snapshot_dates, "pointdate"),
                "currency": counts(self.currencies, "curcdq"), "update_codes": counts(self.status, "UPDQ"),
                "quarter_depth": counts(self.history_depth, "distinct_quarters_in_firm_snapshot"),
                "accounting": counts(self.accounting, "check"), "timing": counts(self.timing, "check"),
                "key_conflict_categories": counts(self.conflict_categories, "category"),
                "fiscal_year_changes": concat_or_empty(self.fiscal_changes, [*QUARTER, "fyr", "prior_value"]),
                "currency_changes": concat_or_empty(self.currency_changes, [*QUARTER, "curcdq", "prior_value"]),
                "revisions": pd.DataFrame(revisions), "revision_examples": concat_or_empty(examples, VERSION),
                "quarter_lookback_age": merge_quarter_lookback(self.lookback),
                "ordinary_comparison": pd.DataFrame(comparisons), "sec_original_spot_checks": pd.DataFrame(self.edgar),
                "universe_coverage": study_coverage(pd.concat(self.coverage, ignore_index=True))}


def concat_or_empty(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True).drop_duplicates() if frames else pd.DataFrame(columns=columns)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quarter_lookback_batch(frame: pd.DataFrame) -> pd.DataFrame:
    """Profile the raw quarterly offset separately from elapsed calendar time."""
    recent_date = frame["pointdate"]
    financial_date = frame["datadate"]
    days = (recent_date - financial_date).dt.days
    metrics = pd.DataFrame({"qtrsback": pd.to_numeric(frame["qtrsback"], errors="coerce"), "rows": 1,
                            "age_over_185_days": days.gt(185),
                            "age_over_five_calendar_years": financial_date.lt(recent_date - pd.DateOffset(years=5)),
                            "datadate_before_2003": financial_date.lt("2003-01-01"), "maximum_age_days": days})
    return metrics.groupby("qtrsback", dropna=False).agg(LOOKBACK_AGGREGATION)


def merge_quarter_lookback(tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not tables:
        return pd.DataFrame(columns=["qtrsback", *LOOKBACK_AGGREGATION])
    summary = pd.concat(tables).groupby(level=0, dropna=False).agg(LOOKBACK_AGGREGATION).reset_index()
    for name in LOOKBACK_COUNTS[1:]:
        summary[f"{name}_rate"] = summary[name] / summary["rows"]
    return summary


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    formatted = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in formatted)


def show(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def rate(value) -> str:
    return "—" if pd.isna(value) else f"{value:.2%}"


def describe_lookback(profile: pd.DataFrame) -> str:
    slot_zero = profile.loc[profile["qtrsback"].eq(0)]
    if slot_zero.empty:
        return ""
    rec = slot_zero.iloc[0]
    return (
        f"`qtrsback` 衡量快照中的财季序位。序位 0 的 {show(rec['rows'], 0)} 行中，"
        f"距快照超过 185 天的有 {show(rec['age_over_185_days'], 0)} 行（{rate(rec['age_over_185_days_rate'])}），"
        f"超过五个日历年的有 {show(rec['age_over_five_calendar_years'], 0)} 行（{rate(rec['age_over_five_calendar_years_rate'])}）。"
        f"最旧的序位 0 财季距快照 {show(rec['maximum_age_days'], 0)} 天。"
        "因此所有公司月均须单独检查财报年龄。各序位统计见 `quarter_lookback_age.csv`。"
    )


def describe_early_issuer_identity(path: Path) -> str:
    if not path.exists():
        return ""
    rows = pd.read_csv(path, dtype={"pointdate": str})
    older = rows.loc[rows["pointdate"].le("2006-03-31")]
    first = rows.loc[rows["pointdate"].eq("2006-04-30")].iloc[0]
    return (
        f"2003 年 1 月至 2006 年 3 月有 {older['raw_records'].sum():,} 条快照行，"
        f"其中 {older['nominal_timely_records'].sum():,} 条财报年龄为 0–185 天，但均无有效源 CIK。"
        f"首批 CIK 出现在 2006 年 4 月 30 日，该月 {first['raw_valid_cik']:,}/{first['raw_records']:,} 行具备有效 CIK，"
        f"年龄合格记录为 {first['nominal_timely_with_valid_cik']:,}/{first['nominal_timely_records']:,} 行。"
        "本次以源 CIK 核验证券与 SEC 原报发行人身份，4 月快照在月末后才通过保守时间闸门。"
        "首次能构建快照因子的信号日是 2006 年 5 月 31 日，2006 年 1 至 4 月的 1,978 条成熟初训标签均无该数据源的因子。"
        "处理这段缺口需要有独立历史有效期证据的发行人链接或替代来源。"
        "逐月结果见 `snapshot_identity_early_coverage.csv`，样本核对见 `snapshot_identity_early_cases.csv`。"
    )


def write_report(report: Path, audit: SnapshotAudit, tables: dict, summary: dict) -> None:
    n = audit.group_counts
    timing = audit.timing
    accounting = audit.accounting
    period_start, period_end = summary["date_ranges"]["datadate"]
    snapshot_start, snapshot_end = summary["date_ranges"]["pointdate"]
    pilot = summary["pilot"]
    scope = "抽取预检。结果仅覆盖文件开头命中的公司，不能外推。" if pilot else "完成研究公司和日期范围内的全量审查。"
    identity_note = "" if pilot else describe_early_issuer_identity(report.parent / "snapshot_identity_early_coverage.csv")
    collision_types = audit.conflict_categories
    collisions_note = (
        f"重复键中，{collision_types['amount']:,} 个金额字段不同，"
        f"{collision_types['fiscal_descriptor']:,} 个财季或季度序位字段不同，"
        f"{collision_types['quarter_timestamp']:,} 个有季度日期元数据不同，"
        f"{collision_types['currency']:,} 个币种不同。各分类可重叠。"
    ) if n["conflicting_keys"] else ""
    observed = tables["field_quality"].set_index("field")
    missing_rows = [[field, show(observed.at[field, "missing"]), rate(observed.at[field, "missing_rate"])]
                    for field in CORE_FIELDS if field in observed.index]
    cover = tables["universe_coverage"]
    cohorts = []
    names = {"all": "完整底表", "exited": "期内退出指数", "delisted": "有 CRSP 退市事件"}
    for kind, name in names.items():
        selected = cover.loc[cover["dimension"].eq(kind)]
        if kind != "all":
            selected = selected.loc[selected["cohort"].eq(True)]
        if not selected.empty:
            row = selected.iloc[0]
            cohorts.append([name, show(row["stock_months"]), show(row["unique_permanent_securities"]),
                            show(row["securities_with_recent_snapshot"]), rate(row["recent_snapshot_coverage"])])
    revised = tables["revisions"].set_index("field")
    revision_rows = []
    for field in CORE_FIELDS:
        if field not in revised.index:
            continue
        r = revised.loc[field]
        revision_rows.append([field, show(r["quarters_with_reported_value"]), show(r["first_fill_after_blank_row"]),
                              show(r["quarters_with_value_change"]), rate(r["value_change_quarter_rate"]),
                              show(r["median_absolute_change"]), show(r["median_days_after_first_value"], 0)])
    comp = tables["ordinary_comparison"]
    ordinary_rows = []
    timing_rows = []
    for field in ("CEQQ", "NIQ", "ATQ", "SALEQ"):
        sub = comp.loc[comp["field"].eq(field)].set_index("snapshot_vintage")
        if len(sub) == 2:
            first, last = sub.loc["first_reported"], sub.loc["last_reported"]
            ordinary_rows.append([field, show(first["overlap_same_currency"]), rate(first["same_numeric_value_rate"]),
                                  show(last["overlap_same_currency"]), rate(last["same_numeric_value_rate"])])
            timing_rows.append([field, show(first["exact_sec_period_match"]),
                                show(first["snapshot_before_sec_public_date"]),
                                show(first["snapshot_same_as_sec_public_date"]),
                                show(revised.at[field, "first_value_before_rdq"]),
                                show(revised.at[field, "first_value_before_fdateq"])])
    examples = tables["revision_examples"]
    examples_to_print = []
    for field in ("CEQQ", "NIQ", "SALEQ"):
        if "field" not in examples:
            break
        observed_examples = examples.loc[examples["field"].eq(field) & examples["curcdq"].eq("USD")]
        if not observed_examples.empty:
            row = observed_examples.nlargest(1, "change_abs").iloc[0]
            examples_to_print.append([field, row["gvkey"], str(row["datadate"].date()),
                                      str(row["previous_pointdate"].date()), show(row["previous_value"]),
                                      str(row["pointdate"].date()), show(row["updated_value"])])
    original_rows = []
    standardization_note = ""
    preliminary_note = ""
    if not tables["sec_original_spot_checks"].empty:
        for name, items in tables["sec_original_spot_checks"].groupby("name"):
            representative = items.loc[items["field"].eq("NIQ")].iloc[0]
            equal = items.get("first_on_or_after_public_date_equals_original", pd.Series(False, index=items.index))
            count = int(equal.eq(True).sum())
            original_rows.append([name, representative["report_end"], representative["public_date"],
                                  representative["compustat_datadate"], show(count), show(len(items)),
                                  show(representative["sec_usd_millions"])])
            if name == "Apple":
                cogs = items.loc[items["field"].eq("COGSQ")]
                if not cogs.empty and not bool(cogs.iloc[0].get("first_on_or_after_public_date_equals_original", True)):
                    standardization_note = (
                        "Apple 的标准化 `COGSQ` 为 42,332 百万美元，原报销售成本为 45,384 百万美元。"
                        "差额 3,052 等于快照 `DPQ`，也等于原报中当年九个月累计折旧与摊销 8,866 减上季六个月累计 5,814。"
                        "这一对照支持折旧分列的解释，因子使用 Compustat 风格的毛盈利口径。 "
                        "[Apple 2023 Q2 原报](https://www.sec.gov/Archives/edgar/data/320193/000032019323000064/aapl-20230401.htm)"
                        " · [Apple 2023 Q3 原报](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm)"
                        " · [Compustat 标准化说明](https://www.fidelity.com/learning-center/trading-investing/fundamental-analysis/introduction-to-compustat)"
                    )
            if name == "Lehman Brothers" and representative.get("first_pointdate") == pd.Timestamp("2008-06-30"):
                preliminary_note = (
                    "Lehman 的 2008 年 6 月 30 日快照保留了 6 月 16 日盈利公告中的初步资产 639,000 和净亏损 2,774，"
                    "同时 `CEQQ` 仍为空。7 月 31 日快照改用 7 月 10 日 10-Q 的资产 639,432，普通权益首次补入 19,283。"
                    "金额为百万美元。6 月公告已披露普通权益 19,283，供应商较晚才在该字段收录。"
                    "普通 Compustat 保留后续报表金额。该例同时验证了初步数、后续定稿和字段补入三种状态。 "
                    "[6 月 16 日盈利公告](https://www.sec.gov/Archives/edgar/data/806085/000110465908039972/a08-15739_14ex99d1.htm)"
                    " · [7 月 10 日 10-Q](https://www.sec.gov/Archives/edgar/data/806085/000110465908045115/a08-18147_110q.htm)"
                )

    def accounting_rate(numerator, denominator):
        return rate(accounting[numerator] / accounting[denominator]) if accounting[denominator] else "—"

    text = f"""# Snapshot Data Audit

{scope} 本地文件来自第三方。以下检验分别考察数据内容、历史版本和可用时间。档案来源链和使用授权尚待核实，第三方因子仅供探索性研究。

## 覆盖和主键

- 共 {n['rows']:,} 行、{n['gvkeys']:,} 个 GVKEY、{n['company_quarters']:,} 个无财务冲突的公司财季。快照覆盖 {snapshot_start} 至 {snapshot_end}，共 {len(audit.snapshot_dates):,} 个快照日期。财报期末覆盖 {period_start} 至 {period_end}。提取保留 2003 年前财季 {n['raw_historical_rows_pre_2003']:,} 行，其中 {n['historical_rows_pre_2003']:,} 行进入无财务冲突的审查样本。
- `(gvkey, datadate, pointdate)` 的重复超额行 {n['repeated_key_excess_rows']:,}。同内容重复 {n['same_payload_duplicate_rows']:,} 行，清除完全相同行后仍有 {n['conflicting_key_excess_rows']:,} 个超额行，其中 {n['conflicting_financial_keys']:,} 个键的财务数、币种或季序有冲突。财务冲突键排除出版本比较。{collisions_note}无效日期或公司键 {n['invalid_key_rows']:,} 行。
- 公司快照历史季度数分布见 `quarter_depth.csv`。`qtrsback` 超出 0 至 20 或缺失的行 {n['invalid_lookback_slot']:,}，相同公司快照中的重复序位 {n['duplicate_lookback_slot']:,}。
- 财年末月份 `fyr` 在相同财季的版本之间变化涉及 {n['fyr_changed_within_quarter']:,} 个公司财季。随报告期发生的财年末变化、货币变化和极值见明细表。跨源金额比较仅在两路币种相同的键上进行。

{describe_lookback(tables['quarter_lookback_age'])}

{markdown_table(['字段', '空值行数', '快照行缺失率'], missing_rows)}

覆盖率按当期底表和有效日期内唯一 CCM 连接计算。同日历月快照中至少有一个距快照 0–185 天的公司财季即记为覆盖。这个统计衡量存在性，实际因子覆盖还受披露时间、金额和季度连续性约束。行业及年份明细在 `universe_coverage.csv`。

{markdown_table(['范围', '证券月', '证券数', '有近期快照的证券数', '证券月覆盖率'], cohorts)}

## 内部一致性和标准口径

在 {accounting['balance_complete']:,} 个资产、负债、股东权益齐全的版本中，`ATQ−LTQ−SEQQ` 容差以下比例 {accounting_rate('balance_match_0_1pct', 'balance_complete')}。有少数股东权益 `MIBQ` 的 {accounting['balance_minority_complete']:,} 个版本中，把 `MIBQ` 加入桥接后的通过比例为 {accounting_rate('balance_minority_match_0_1pct', 'balance_minority_complete')}。`SEQQ−PSTKQ−CEQQ` 在 {accounting['equity_bridge_complete']:,} 个完整版本中的通过比例为 {accounting_rate('equity_bridge_match_0_1pct', 'equity_bridge_complete')}。容差为 0.1 个源金额单位和资产或权益绝对值的 0.1% 二者取大。行业口径、少数股东权益、优先股口径和数据错误都可能造成余额差异，明细不参与自动修正。

币种按 `curcdq` 保留。SEC 样本与本地 Compustat 的美元金额口径见下文。季度流量如 `NIQ`、`SALEQ`、`COGSQ` 与存量如 `ATQ`、`CEQQ` 分开。`SALEQ` 与 `REVTQ` 同时有值的 {accounting['sales_revenue_paired']:,} 行中相同率 {accounting_rate('sales_revenue_equal', 'sales_revenue_paired')}，只有 `SALEQ` 或只有 `REVTQ` 的分别为 {accounting['sale_only']:,} 和 {accounting['revenue_only']:,} 行。`OANCFY`、`CAPXY`、`DPCY` 及其他 FYTD 现金流字段不能把四个季度的累计列直接相加。快照缺少 `datafmt`、`indfmt`、`popsrc`、`consol`，无法以官方维度精确确认每一行报表口径。

## 历史金额版本

数字变动指同公司同财季、相邻采集版本、同币种且数值均非空时发生的差异。同一字段从空转非空是补充记录，非空变空另计，短期补充或后续更改需要原始披露才能分类为正式重述。版本变动比例的分母为字段至少曾经有值的公司财季。幅度单位与源币种一致，详细表同时给相对幅度与日期差分布。

{markdown_table(['字段', '有值财季', '首次补入', '金额变动财季', '变动比例', '绝对变动中位数', '距首个有值版本中位天数'], revision_rows)}

{markdown_table(['案例字段', 'GVKEY', '财季结束', '原版本月末', '原金额', '后续版本月末', '后续金额'], examples_to_print)}

普通 Compustat 使用本地合并报表 `STD/INDL/C`，按相同 `GVKEY`、财季和币种比较。首次和末次分别取最早与最晚的非空快照字段值。末次仅表示文件内存留的最后版本。普通表当前金额与部分早期版本不同，在早期信号日使用它们有引入事后信息的可能。信号日选中版本和相同财季的普通最新值比较由因子追溯表和版本敏感性诊断记录。

{markdown_table(['字段', '首次重叠财季', '首次金额相同率', '末次重叠财季', '末次金额相同率'], ordinary_rows)}

## SEC 原报复核及日期语义

现有项目文件记录 Compustat 的标准化期末，与 SEC 原报的实际周历财季期末可能不同。Apple 这一例于 2023 年 8 月 3 日 18:04:43 被接受，EDGAR 申报日为 8 月 4 日，原报期末 7 月 1 日对应标准化 6 月 30 日。Microsoft 样本提供较早的稳定跨源对照。Lehman 用原报的总权益 26,276 减优先股 6,993 得普通权益 19,283，检验已退市公司覆盖。数值来自各自公开原报，披露日及接受戳来自原报索引。

{markdown_table(['公司', '原报期末', 'SEC 申报日', 'Compustat 季末', '首个披露后快照匹配字段数', '比较字段数', '原报 NIQ（百万美元）'], original_rows)}

{standardization_note}

{preliminary_note}

- [Apple 原报](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/aapl-20230701.htm) · [申报索引](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/0000320193-23-000077-index.htm)
- [Microsoft 原报](https://www.sec.gov/Archives/edgar/data/789019/000156459017020171/msft-10q_20170930.htm) · [申报索引](https://www.sec.gov/Archives/edgar/data/789019/000156459017020171/0001564590-17-020171-index.htm)
- [Lehman Brothers 原报](https://www.sec.gov/Archives/edgar/data/806085/000110465908045115/a08-18147_110q.htm) · [申报索引](https://www.sec.gov/Archives/edgar/data/806085/000110465908045115/0001104659-08-045115-index.htm)

| 日期 | 在本研究中的含义 |
| --- | --- |
| `datadate` | 标准化财报期末。连接财季和校验报告年龄。 |
| `rdq` | 季度盈利报告日期。只做辅助交叉检查，盈利公告可能早于完整报表公开。 |
| `pdateq`、`fdateq` | Compustat 初步和最终日期。快照本身的历史发布日期需要独立证据。 |
| SEC Filing / Acceptance | 项目取两者较晚的自然日，再顺延至首个交易日。 |
| `pointdate` | 声称的快照时点。用独立的快照滞后闸门处理，实际发放日期仍未知。 |
| `signal_date` | 项目月末信号交易日。审计按该日分别核对公开可用性、快照版本和证据日期。 |

原始提取中晚于 `pointdate` 的季度期末有 {timing['quarters_after_pointdate']:,} 行，晚于 `pointdate` 的 `rdq`、`pdateq`、`fdateq` 分别有 {timing['rdq_after_pointdate']:,}、{timing['pdateq_after_pointdate']:,}、{timing['fdateq_after_pointdate']:,} 行。公司删除日期 `dldte` 晚于快照的有 {timing['dldte_after_pointdate']:,} 行，其中同时带 `costat=I` 的有 {timing['inactive_code_before_dldte']:,} 行。这些警示字段会随版本带入其他时期的时间信息，不能用来识别当时的公司状态。即使数字口径交叉验证较好，精确发放时间和全体字段历史可得性仍需官方来源材料。

{identity_note}

以下 SEC 对照仅匹配完全同日的财季期末，避免把月历转换不确定性混入披露时序计数。原始快照字段早于 SEC 原报可能来自更早的盈利公告，也可能涉及日期或回填问题。两者须进一步比对实际披露项目。`rdq` 和 `fdateq` 两列使用首个带金额的快照行同列日期，涵盖字段可验证的全部公司财季。

{markdown_table(['字段', 'SEC 原报匹配财季', '首个金额快照早于 SEC', '首个金额快照等于 SEC', '首个金额快照早于 RDQ', '首个金额快照早于 FDATEQ'], timing_rows)}

## 接入结论

1. **内部一致性**以唯一键、财年、币种、报表桥接和覆盖统计为据。会计桥接残差和异常值应保留审计证据。
2. **Compustat 特征**以字段形态、普通 Compustat 同季金额和 SEC 原报样本为据。WRDS 单独列出 `comp_snapshot` 与 `comp_pit`，后缀和表样式无法识别实际导出链。
3. **历史版本**可用同键跨 `pointdate` 的补充、变动及缺失恢复观察。金额变动还需要原报来区分复述、修订、口径变更和异常回填。
4. **PIT 可信度**按探索性代理处理。下一交易日披露闸门和月度快照滞后可减少同月前视，无法独立证明卖家文件记录的可得日期。现金流表、财报修订和后补分类不能自动继承原始 SEC 披露日期。
5. **来源与授权**待核验。向 NYU WRDS 确认产品权限并取得官方字段字典、少量官方跨期版本和发布时间说明，或以可校验的 SEC 原报金额及其提交时间建立 PIT 研究数据。现有授权普通 Compustat 加 SEC 时间可作为项目已有估值代理，披露修订限制。

[WRDS 官方产品目录](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/sp-global-market-intelligence/) · [S&P Compustat Financials](https://www.marketplace.spglobal.com/en/datasets/compustat-financials-(8)) · [CRSP/Compustat 字段说明](https://www.crsp.org/wp-content/uploads/guides/CRSP_Compustat_Merged_Database_Guide_for_SAS_ASCII_R.pdf#page=49) · [SEC 时间戳](https://www.sec.gov/about/webmaster-frequently-asked-questions) · [SEC 申报日期说明](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)

本地审查 CSV 的尺寸和 SHA-256 见 `audit_run.json`。审查读取财报、证券月、链接及退市事件标识用于覆盖判定，未读取模型收益标签。
"""
    report.write_text(text, encoding="utf8")


def run(path: Path, out: Path, chunks: int, pilot: bool) -> None:
    ordinary, ordinary_counts = latest_ordinary()
    audit = SnapshotAudit(ordinary, sec_original())
    for batch in firm_batches(path, chunks):
        audit.ingest(batch)
        print(f"audited_rows={audit.group_counts['rows']:,}  gvkeys={audit.group_counts['gvkeys']:,}", flush=True)
    if not audit.group_counts["rows"]:
        raise ValueError("No candidate rows could be audited")
    manifest_path = path.parent / "manifest.json"
    checksum = file_sha256(path)
    if not pilot:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (not manifest.get("crc_verified") or manifest.get("rows_saved") != audit.group_counts["rows"]
                or manifest.get("gzip_sha256") != checksum):
            raise ValueError("Full extraction manifest or row reconciliation failed")
    out.mkdir(exist_ok=True, parents=True)
    tables = audit.tables()
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    summary = {"input": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
               "input_sha256": checksum, "pilot": pilot,
               "snapshot_counts": dict(audit.group_counts), "ordinary_counts": ordinary_counts,
               "date_ranges": {key: [str(pd.Series(vals).min().date()), str(pd.Series(vals).max().date())]
                               for key, vals in audit.ranges.items()},
               "outputs": {name: {"rows": len(table), "sha256": file_sha256(out / f"{name}.csv")}
                           for name, table in tables.items()}}
    with (out / "audit_run.json").open("w", encoding="utf8") as stream:
        json.dump(summary, stream, indent=2)
    report = out / "Snapshot_Pilot_Data_Audit.md" if pilot else out.parent / "Snapshot_Data_Audit.md"
    write_report(report, audit, tables, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DESTINATION / "snapshot_extract/candidates.csv.gz")
    parser.add_argument("--out", type=Path, default=DESTINATION / "snapshot_audit")
    parser.add_argument("--chunksize", type=int, default=125_000)
    parser.add_argument("--pilot", action="store_true", help="allow incomplete extraction in a separate audit directory")
    args = parser.parse_args()
    if args.pilot and args.out.resolve() == (DESTINATION / "snapshot_audit").resolve():
        parser.error("Specify a separate --out for a pilot run")
    run(args.snapshot.resolve(), args.out, args.chunksize, args.pilot)


if __name__ == "__main__":
    main()
