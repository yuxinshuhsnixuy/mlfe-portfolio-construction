"""Event-level settlement ledger for the pre-existing 84 holding-return gaps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PANEL_FIELDS = [
    "permno", "signal_date", "entry_date", "exit_date", "forward_return",
    "holding_return", "target_rank", "label_known_date", "rank_known_date", "split",
]
EVENT_FIELDS = [
    "permno", "delistingdt", "deldlydt", "delactiontype", "delstatustype",
    "delreasontype", "delpaymenttype", "delpermno", "delret", "delretmisstype",
    "delnextdt", "delnextprc", "delnextprcflg", "delamtdt",
]
BOOKING_KEY = ["permno", "deldlydt"]
PANEL_KEY = ["permno", "signal_date"]
ORIGINAL_DISTRIBUTION = "crsp_distributions_2004_2025.csv.gz"
DAILY_COLUMNS = (
    "PERMNO,DlyCalDt,DlyPrc,DlyClose,DlyRet,DlyRetx,DlyPrcFlg,"
    "TradingStatusFlg,DlyDelFlg,DlyVol,DlyCumFacPr,DlyCumFacShr"
)
DIST_COLUMNS = (
    "PERMNO,DisType,DisExDt,DisPayDt,DisRecordDt,DisPaymentType,DisDetailType,"
    "DisOrigCurType,DisDivAmt,DisFacPr,DisFacShr,DisPERMNO,DisPERMCO,"
    "DelistingDt,DelDlyDt,DelRet,DelAmtDt,DelNextDt,DelNextPrc"
)
SPECIALS = {
    11786: (
        "2023-02-28", "SIVB", "2023-03-10",
        "https://www.sec.gov/Archives/edgar/data/719739/000119312523073665/d485308d8k.htm | "
        "https://infomemo.theocc.com/infomemos?number=52179 | "
        "https://www.finra.org/sites/default/files/2024-11/UPC-82-2024-SIVBQ%2CSIVPQ.pdf",
        "Nasdaq trading halted March 10 and OTC symbol changed March 28. FINRA confirms "
        "common equity extinguishment with no distribution in November 2024, outside the "
        "reviewed holding interval. The March 28 DP reference is neither paid cash nor "
        "an executable close in the supplied data. Keep the ranking label missing.",
    ),
    90090: (
        "2023-02-28", "SBNY", "2023-03-13",
        "https://ir.nasdaq.com/news-releases/news-release-details/nasdaq-halts-signature-bank | "
        "https://infomemo.theocc.com/infomemos?number=52120 | "
        "https://home.treasury.gov/news/press-releases/jy1337",
        "Nasdaq trading halted March 13. OCC kept underlying share deliveries and "
        "described conditional broker-to-broker settlement for options, which does not "
        "evidence cash proceeds for this common share. Keep the ranking label missing.",
    ),
    12448: (
        "2023-03-31", "FRC", "2023-05-01",
        "https://ir.theice.com/press/news-details/2023/NYSE-to-Suspend-Trading-Immediately-in-First-Republic-Bank-FRC-and-Commence-Delisting-Proceedings/default.aspx | "
        "https://infomemo.theocc.com/infomemos?number=52358",
        "NYSE halted the shares May 1. OCC confirms OTC trading began May 3. The delayed "
        "DP reference supports the r1 information date and the vendor terminal return, "
        "with no confirmed May 1 close or cash proceeds. Keep the r1 dates as recorded.",
    ),
}


def _read(path, dates=(), **kwargs):
    return pd.read_csv(path, parse_dates=list(dates), float_precision="round_trip", **kwargs)


def read_settlement_terms(path):
    if path is None or not Path(path).is_file():
        return pd.DataFrame(columns=BOOKING_KEY)
    terms = _read(path, ("deldlydt", "cash_available_date", "stock_available_date"))
    if terms.duplicated(BOOKING_KEY).any():
        raise ValueError("Reviewed settlement terms must have unique event keys.")
    return terms


def _read_local_sources(root, prepared):
    audit = root / "results" / "real_delisting_audit"
    successor = root / "results" / "real_data_successor_audit"
    baseline = _read(
        audit / "label_verified_holding_unresolved_recheck.csv", ("signal_date", "deldlydt"),
        usecols=PANEL_KEY + ["deldlydt", "daily_event_ret", "reconciliation_status"],
    )
    panel = _read(
        prepared / "panel_full.csv",
        ("signal_date", "entry_date", "exit_date", "label_known_date", "rank_known_date"),
        usecols=PANEL_FIELDS,
    )
    gaps = _read(successor / "holding_return_gap_cases.csv", ("signal_date",))
    distributions = _read(successor / "event_distribution_coverage.csv", ("deldlydt",))
    source = next(root.glob("Team*/**/crsp_delistings_2004_2025.csv.gz"))
    events = _read(source, ("delistingdt", "deldlydt", "delnextdt", "delamtdt"), usecols=EVENT_FIELDS)
    return baseline, panel, gaps, distributions, events


def _last_trade(daily: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    ids = rows.permno.unique()
    active = daily.loc[
        daily.permno.isin(ids) & daily.price_flag.eq("TR") & daily.close_usd.gt(0)
        & daily.trading_status.eq("A") & daily.delist_flag.ne("Y"),
        ["permno", "date"],
    ]
    by_id = {key: group.date for key, group in active.groupby("permno", sort=False)}
    return pd.Series(
        [by_id.get(permno, pd.Series([], dtype="datetime64[ns]")).loc[
            lambda dates: dates.le(effective)
        ].max() for permno, effective in zip(rows.permno, rows.delistingdt, strict=True)],
        index=rows.index,
        dtype="datetime64[ns]",
    )


def _successor_anchor_mark(daily, ledger):
    anchors = ledger.delamtdt.fillna(ledger.deldlydt)
    wanted = pd.MultiIndex.from_arrays([ledger.delpermno, anchors], names=["permno", "date"])
    successor_daily = daily.loc[
        daily.permno.isin(ledger.delpermno) & daily.price_flag.eq("TR") & daily.close_usd.gt(0)
        & daily.trading_status.eq("A") & daily.delist_flag.ne("Y"),
        ["permno", "date", "close_usd"],
    ].set_index(["permno", "date"], verify_integrity=True)["close_usd"]
    return pd.Series(successor_daily.reindex(wanted).to_numpy(), index=ledger.index)


def _supplementary_ids(supplementary_market):
    if supplementary_market is None or supplementary_market.empty:
        return set()
    return set(supplementary_market.permno.unique())


def _resolution_note(row):
    if row.resolution_status != "needs_more_data":
        return "Reviewed consideration applied once using the model recognition dates; broker-specific credit not observed."
    if row.delpaymenttype == "PRCF":
        return "A delayed reference price can establish return availability; cash consideration and executable close need separate evidence."
    if not row.planned_successor_covered and row.delpermno > 0:
        return "Missing full successor mark/return path through the scheduled exit."
    if row.delpaymenttype == "SNC":
        return "Non-common security or contingent right needs identifier, units, delivery and an observable valuation path."
    if row.delpaymenttype == "CSHN":
        return "Cash plus non-common consideration needs independent leg valuation, delivery and a realizable cash flow path."
    return "Independent consideration amounts, allocation or availability dates are still required."


def _verified_holding(row, engine) -> float:
    if engine is None:
        return np.nan
    # label()[1] is the holding-return replay; [0] is the separate ranking label.
    return engine.label(int(row.permno), row.entry_date, row.exit_date)[1]


def write_settlement_ledger(
    root: Path, prepared: Path, output: Path, market, *,
    engine=None, reviewed_terms=None, supplementary_market=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep ranking labels unchanged and audit isolated event holding paths."""
    baseline, panel, gaps, distributions, events = _read_local_sources(root, prepared)
    if len(baseline) != 84 or baseline.duplicated(PANEL_KEY).any():
        raise ValueError("The reviewed holding-return gap ledger must contain exactly 84 distinct claims.")
    ledger = baseline.merge(panel, validate="one_to_one", on=PANEL_KEY)
    if len(ledger) != len(baseline) or ledger.holding_return.notna().any() or ledger.target_rank.isna().any():
        raise ValueError("The original holding-return gaps and the r1 label rows no longer match.")
    ledger = ledger.merge(events, validate="many_to_one", on=BOOKING_KEY)
    audit_fields = [
        "planned_successor_covered", "planned_path_return_missing", "planned_path_price_missing",
        "candidate_overlay", "reason",
    ]
    ledger = ledger.merge(gaps[PANEL_KEY + audit_fields], validate="one_to_one", on=PANEL_KEY)
    dist_fields = ["components_cash_value", "components_successor_value", "components_other_property_value",
                   "split_evidence_sums_to_deldlydt_value", "unconfigured_rows"]
    ledger = ledger.merge(distributions[BOOKING_KEY + dist_fields], validate="many_to_one", on=BOOKING_KEY)
    distribution_detail_path = output / "settlement_distribution_evidence.csv"
    if distribution_detail_path.is_file():
        details = _read(distribution_detail_path, ("deldlydt",))
        details = details.rename(columns={
            "review_status": "component_review_status",
            "source": "component_review_source",
            "cash_available_date": "reported_cash_available_date",
            "stock_available_date": "reported_stock_available_date",
        })
        detail_columns = [
            "component_review_status", "component_review_source",
            "reported_cash_available_date", "reported_stock_available_date",
        ]
        ledger = ledger.merge(details[BOOKING_KEY + detail_columns], on=BOOKING_KEY, how="left",
                              validate="many_to_one")
    ratio_path = output / "validation_stock_ratio_evidence.csv"
    if ratio_path.is_file():
        ratios = _read(ratio_path, ("deldlydt", "public_effective_date")).rename(
            columns={"common_stock_ratio": "published_common_stock_ratio"}
        )
        ratio_fields = [
            "implied_archive_successor_units_per_old_share", "published_common_stock_ratio",
            "ratio_difference", "public_effective_date", "public_source",
        ]
        ledger = ledger.merge(ratios[BOOKING_KEY + ratio_fields], on=BOOKING_KEY, how="left",
                              validate="many_to_one")
    terms = reviewed_terms if reviewed_terms is not None else pd.DataFrame(columns=BOOKING_KEY)
    if not terms.empty:
        ledger = ledger.merge(
            terms.rename(columns={"successor_permno": "reviewed_successor_permno"}),
            validate="many_to_one", on=BOOKING_KEY, how="left",
        )
    if len(ledger) != len(baseline):
        raise ValueError("The source event and archive audit joins must retain all 84 gaps.")
    for col in ("cash_available_date", "stock_available_date", "source"):
        if col not in ledger:
            ledger[col] = pd.NaT if col.endswith("_date") else pd.NA
    for col in ("cash_available_date", "stock_available_date"):
        ledger[col] = pd.to_datetime(ledger[col])
    ledger["reported_distribution_date"] = ledger[["cash_available_date", "stock_available_date"]].max(axis=1)
    ledger["cash_recognition_date"] = ledger[["cash_available_date", "deldlydt"]].max(axis=1).where(
        ledger.cash_available_date.notna()
    )
    ledger["stock_recognition_date"] = ledger[["stock_available_date", "deldlydt"]].max(axis=1).where(
        ledger.stock_available_date.notna()
    )
    ledger["last_trading_date"] = _last_trade(market.daily, ledger)
    ledger["successor_anchor_close"] = _successor_anchor_mark(market.daily, ledger)
    ledger["implied_stock_ratio"] = ledger.components_successor_value.where(
        ledger.components_successor_value.gt(0)
    ).div(ledger.successor_anchor_close)
    ledger["corrected_holding_return"] = [_verified_holding(row, engine) for row in ledger.itertuples()]
    ledger["exit_value_per_dollar_invested"] = 1 + ledger.corrected_holding_return
    ready = ledger.corrected_holding_return.notna()
    new_ids = _supplementary_ids(supplementary_market)
    external = ledger.delpermno.isin(new_ids) | ledger.source.fillna("").str.contains(r"https?://", regex=True)
    ledger["resolution_status"] = np.select(
        [ready & external, ready], ["resolved_other_reliable_evidence", "resolved_original_data"],
        default="needs_more_data",
    )
    ledger["settlement_date"] = ledger[["cash_recognition_date", "stock_recognition_date"]].max(axis=1).where(ready)
    ledger["settlement_date_basis"] = np.where(
        ready, "modeled recognition at later of vendor booking and reviewed availability", "unverified",
    )
    ledger["resolution_method"] = np.where(ready, "evidenced_isolated_holding_path", "open")
    verified_stock_only = ledger.stock_available_date.notna() & ledger.cash_available_date.isna()
    ledger["cash_component"] = ledger.components_cash_value.where(
        ledger.cash_available_date.notna() | ledger.components_cash_value.gt(0) | verified_stock_only
    )
    ledger["stock_component"] = ledger.components_successor_value.where(
        ledger.stock_available_date.notna() | ledger.components_successor_value.gt(0)
    )
    ledger["evidence_source"] = (
        "Local CRSP daily and delisting handoff | "
        + ORIGINAL_DISTRIBUTION + " | r1 panel | returned archive audits"
    )
    ledger.loc[ledger.source.notna(), "evidence_source"] += " | " + ledger.source.dropna().astype(str)
    if "public_source" in ledger:
        has_public = ledger.public_source.notna()
        ledger.loc[has_public, "evidence_source"] += (
            " | " + ledger.loc[has_public, "public_source"].astype(str)
        )
    if new_ids:
        supplemented = supplementary_market.groupby("permno")["source"].agg(
            lambda sources: " | ".join(sources.dropna().astype(str).unique())
        )
        source_ids = ledger.delpermno.isin(new_ids)
        ledger.loc[source_ids, "evidence_source"] += (
            " | " + ledger.loc[source_ids, "delpermno"].map(supplemented)
        )
    snc_11552 = ledger.permno.eq(11552)
    ledger.loc[snc_11552, "evidence_source"] += (
        " | https://www.sec.gov/Archives/edgar/data/14272/000114036119021048/form8k.htm"
        " | https://www.sec.gov/Archives/edgar/data/14272/000114036119021048/ex99_1.htm"
        " | https://infomemo.theocc.com/infomemos?number=46027"
    )
    bti_86946 = ledger.permno.eq(86946)
    ledger.loc[bti_86946, "evidence_source"] += (
        " | https://www.sec.gov/Archives/edgar/data/1275283/000119312517234492/d424478dsc13e3a.htm"
        " | https://www.bat.com/content/dam/batcom/global/main-nav/investors-and-reporting/shareholder-information/"
        "acquisition-of-reynolds-american-inc-/REYNOLDS%20AMERICAN%20INC.%20ACQUISITION%20INVESTOR%20FAQ.pdf"
    )
    ledger["delret_counting_method"] = np.where(
        ledger.delret.sub(ledger.daily_event_ret).abs().le(0.00005),
        "Dedicated DlyRet already reflects delret; apply once only.",
        "Event return requires separate reconciliation.",
    )
    ledger["notes"] = [_resolution_note(row) for row in ledger.itertuples()]
    ledger.loc[snc_11552, "notes"] = (
        "SEC filing confirms $50 cash, one Bristol-Myers Squibb share and one tradable CVR "
        "per Celgene share. OCC identifies BMYRT (CUSIP 110122157), and the archived initial "
        "2.25 USD mark is not a subsequent executable price path."
    )
    ledger.loc[bti_86946 & ~ready, "notes"] = (
        "CRSP's July 24 pay field predates legal closing. Issuer estimates book-entry credit "
        "five business days after July 25 and refers street-name holders to their brokers. "
        "Obtain dated custody cash/ADS credit and full US ADS marks through execution."
    )
    ledger.loc[bti_86946 & ~ready, ["cash_recognition_date", "stock_recognition_date"]] = pd.NaT
    ledger = ledger.rename(columns={
        "holding_return": "original_holding_return", "delistingdt": "delisting_date",
        "delactiontype": "event_type", "delpaymenttype": "consideration_type",
        "delpermno": "successor_permno",
    })
    lead = [
        "signal_date", "permno", "split", "entry_date", "exit_date", "delisting_date",
        "last_trading_date", "deldlydt", "event_type", "delreasontype", "consideration_type",
        "delret", "daily_event_ret", "cash_component", "stock_component", "successor_permno",
        "successor_anchor_close", "implied_stock_ratio", "cash_available_date",
        "stock_available_date", "reported_distribution_date", "settlement_date", "settlement_date_basis",
        "cash_recognition_date", "stock_recognition_date", "forward_return",
        "original_holding_return", "corrected_holding_return", "label_known_date", "rank_known_date",
        "evidence_source", "resolution_status", "resolution_method", "notes",
    ]
    ledger = ledger[lead + [col for col in ledger.columns if col not in lead]].sort_values(
        ["signal_date", "permno"], ignore_index=True
    )
    specials = _special_rows(panel, events, market.daily)
    requests = _data_requests(ledger, specials)
    output.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output / "settlement_audit_ledger.csv", index=False)
    specials.to_csv(output / "special_event_evidence.csv", index=False)
    requests.to_csv(output / "remaining_event_data_requests.csv", index=False)
    return ledger, specials, requests


def _special_rows(panel, events, daily):
    selected = panel.loc[
        [permno in SPECIALS and date == pd.Timestamp(SPECIALS[permno][0])
         for permno, date in zip(panel.permno, panel.signal_date, strict=True)]
    ].merge(events, on="permno", validate="one_to_one")
    selected["last_trading_date"] = _last_trade(daily, selected)
    selected["ticker"] = selected.permno.map(lambda value: SPECIALS[value][1])
    selected["exchange_halt_date"] = selected.permno.map(lambda value: SPECIALS[value][2])
    selected["evidence_source"] = selected.permno.map(lambda value: SPECIALS[value][3])
    selected["notes"] = selected.permno.map(lambda value: SPECIALS[value][4])
    selected["resolution_status"] = "needs_more_data"
    selected["resolution_method"] = "event_evidence_only"
    march_rank = panel.loc[
        panel.signal_date.eq(pd.Timestamp("2023-03-31")) & panel.target_rank.notna(), "rank_known_date"
    ]
    if (
        len(selected) != len(SPECIALS)
        or selected.loc[selected.permno.isin([11786, 90090]), [
            "forward_return", "holding_return", "target_rank", "label_known_date", "rank_known_date",
        ]].notna().any().any()
        or not selected.loc[selected.permno.eq(12448), ["label_known_date", "rank_known_date"]]
            .eq(pd.Timestamp("2023-05-03")).all().all()
        or not selected.loc[selected.permno.eq(12448), "exit_date"].eq(pd.Timestamp("2023-05-01")).all()
        or len(march_rank) != 501
        or not march_rank.eq(pd.Timestamp("2023-05-03")).all()
    ):
        raise ValueError("The three audited r1 special events differ from their expected labels or dates.")
    return selected.rename(columns={"holding_return": "original_holding_return", "delistingdt": "delisting_date"})


def _data_requests(ledger, specials):
    requests = []
    for row in ledger.loc[ledger.resolution_status.eq("needs_more_data")].itertuples():
        is_successor_gap = row.successor_permno > 0 and not row.planned_successor_covered
        security = row.successor_permno if is_successor_gap else row.permno
        item = {
            "priority": "validation" if row.split == "validation" else f"event_review_{row.split}",
            "original_permno": row.permno,
            "requested_security_id": security,
            "start_date_inclusive": row.deldlydt if is_successor_gap else row.delisting_date,
            "end_date_inclusive": max(row.exit_date, row.delnextdt) if pd.notna(row.delnextdt) else row.exit_date,
            "data_table": "WRDS CRSP U.S. Stock CIZ Daily Stock File (StkDlySecurityData)" if is_successor_gap
                          else "WRDS CRSP CIZ StkDistributions and Delisting supplementary evidence",
            "fields": DAILY_COLUMNS if is_successor_gap else DIST_COLUMNS,
            "purpose": row.notes,
        }
        if row.permno == 11552:
            item.update({
                "requested_security_id": "BMYRT / CUSIP 110122157 (NYSE CVR)",
                "start_date_inclusive": row.deldlydt,
                "data_table": "CRSP CIZ Security Name History and StkDlySecurityData; WRDS TAQ NYSE or licensed CVR file if unmatched",
                "fields": DAILY_COLUMNS + ",cusip,ticker,exchange,first_executable_close_after_exit",
                "alternate_source": "https://data.intrinio.com/security/BMYr%3AUN",
            })
        if row.permno == 86946:
            item.update({
                "data_table": "CRSP CIZ StkDlySecurityData (NYSE BTI ADS) and DTC/broker custody event notice",
                "fields": DAILY_COLUMNS + ",cusip,confirmed_cash_credit_date,confirmed_ads_credit_date",
            })
        requests.append(item)
    for row in specials.itertuples():
        if row.permno == 12448:
            continue  # The same case already appears in the 84-gap ledger.
        requests.append({
            "priority": "event_review_test",
            "original_permno": row.permno,
            "requested_security_id": row.ticker,
            "start_date_inclusive": row.deldlydt,
            "end_date_inclusive": row.exit_date,
            "data_table": "CRSP historical OTC/quoted security cross-reference and daily data; public notices",
            "fields": DAILY_COLUMNS + ",cusip,ticker,exchange,executable_price_source,confirmed_equity_proceeds",
            "purpose": "Establish executable OTC close and mark timing or confirmed share consideration. Keep r1 labels missing.",
        })
    return pd.DataFrame(requests).sort_values(["priority", "start_date_inclusive", "original_permno"])


def main(argv=None):
    """Regenerate the evidence ledger without writing to model data or predictions."""
    from .data import load_market
    from .returns import MarketEngine
    from .settlement import add_successor_history, read_settlements

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--terms", type=Path, required=True)
    parser.add_argument("--successor-market", type=Path)
    args = parser.parse_args(argv)

    market = load_market(args.data)
    supplement = None
    if args.successor_market is not None:
        market = add_successor_history(market, args.successor_market)
        supplement = pd.read_csv(args.successor_market)
    engine = MarketEngine(
        market, settlement_instructions=read_settlements(args.terms, market.events),
        require_verified_settlements=True,
    )
    ledger, _, _ = write_settlement_ledger(
        args.root, args.prepared, args.out, market, engine=engine,
        reviewed_terms=read_settlement_terms(args.terms), supplementary_market=supplement,
    )
    audit = args.root / "results" / "real_delisting_audit"
    successor = args.root / "results" / "real_data_successor_audit"
    implementation = Path(__file__).parent
    inputs = [
        args.prepared / "panel_full.csv", args.prepared / "manifest.json", args.terms,
        Path(__file__), *(implementation / name for name in ("data.py", "returns.py", "settlement.py")),
        *market.paths.values(), audit / "label_verified_holding_unresolved_recheck.csv",
        successor / "holding_return_gap_cases.csv", successor / "event_distribution_coverage.csv",
        next(args.root.glob("Team*/**/crsp_delistings_2004_2025.csv.gz")),
        next(args.root.glob(f"Team*/**/{ORIGINAL_DISTRIBUTION}")),
    ]
    if args.successor_market is not None:
        inputs.append(args.successor_market)
    for name in ("settlement_distribution_evidence.csv", "validation_stock_ratio_evidence.csv"):
        detail = args.out / name
        if detail.exists():
            inputs.append(detail)
    outputs = [args.out / name for name in (
        "settlement_audit_ledger.csv", "special_event_evidence.csv", "remaining_event_data_requests.csv",
    )]
    root = args.root.resolve()
    payload = {
        "input_sha256": {relative_path(path, root): _sha256(path) for path in inputs},
        "output_sha256": {path.name: _sha256(path) for path in outputs},
        "case_counts": ledger.groupby(["split", "resolution_status"], observed=True).size()
            .unstack(fill_value=0).to_dict(orient="index"),
    }
    (args.out / "settlement_ledger_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(ledger.groupby(["split", "resolution_status"], observed=True).size().to_string())


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_path(path, root):
    resolved = path.resolve()
    return (resolved.relative_to(root) if resolved.is_relative_to(root) else resolved).as_posix()


if __name__ == "__main__":
    main()
