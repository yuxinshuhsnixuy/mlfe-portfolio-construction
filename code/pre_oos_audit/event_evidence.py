"""Check event evidence and schedule coverage without building portfolios."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FACTS = Path(__file__).with_name("event_facts.json")
DEFAULT_OUT = ROOT / "results/pre_oos_audit_v04"
ORDINARY_MERGERS = {83111, 12650}
RIGHTS_MERGERS = {75107, 19502}
BANKS = {12448, 11786, 90090}
LABEL_MUST_REMAIN_MISSING = {11786, 90090}
DAILY_FIELDS = (
    "PERMNO, Header CUSIP, Ticker, PrimaryExch, DlyCalDt, DlyClose, DlyPrc, "
    "DlyRet, DlyRetx, DlyPrcFlg, TradingStatusFlg, DlyDelFlg, DlyVol, "
    "DlyOrdDivAmt, DlyNonOrdDivAmt, DlyFacPrc, DlyCumFacPr, DlyCumFacShr"
)
CUSTODY_FIELDS = (
    "CUSIP, DTC corporate-action event ID, official effective timestamp, record date, "
    "participant settlement date/time, position credit timestamp, credited share/right units, "
    "first sellable date/time, cash credit and usable date/time, cash amount and currency, "
    "fraction amount and price, reversals/corrections"
)
OTC_FIELDS = (
    "CUSIP, ticker/date crosswalk, venue/MPID, sale date/time and timezone, sale condition, "
    "price, size, aggregate volume, correction/cancellation flags, quote time, bid/ask and size, "
    "last eligible close and method, trading halt/start timestamps, settlement eligibility"
)
RIGHTS_FIELDS = (
    "right identifier, legal terms/version, registered units and effective date, "
    "milestone or divestiture notices with timestamp, holder entitlement, valuation as-of and "
    "input source, payable date, cash credit/value date and amount, withholding, reversals, final expiry"
)
VALIDATION_REQUESTS = (
    {
        "priority": "P1 validation comparator only",
        "original_permno": 86946,
        "requested_security_or_right": "Reynolds America to BTI U.S. ADS PERMNO 59504, CUSIP 110448107",
        "start_date_inclusive": "2017-07-25",
        "end_date_inclusive": "2017-08-08",
        "recommended_source": "DTC participant, holder broker or merger exchange agent",
        "required_fields": CUSTODY_FIELDS,
        "reason_and_acceptance": "The official closing and listed ADS prices are available. Verify the holder's separate cash and ADS availability and extend date coverage until first eligible close if sold later.",
    },
    {
        "priority": "P1 validation comparator only",
        "original_permno": 11552,
        "requested_security_or_right": "Celgene cash, BMY common PERMNO 19393 and BMYRT CVR CUSIP 110122157",
        "start_date_inclusive": "2019-11-21",
        "end_date_inclusive": "2019-12-02",
        "recommended_source": "DTC participant, holder broker or paying/exchange agent and NYSE TAQ",
        "required_fields": CUSTODY_FIELDS + ", ordinary stock and CVR positions by separate CUSIP, executable close, disposition and proceeds",
        "reason_and_acceptance": "Confirm all three legs separately. Existing TAQ closing prints provide security-level CVR marks. Continue through actual first eligible close if delivery was later.",
    },
)


def match_one(root: Path, pattern: str) -> Path:
    hits = tuple(sorted(root.glob(pattern)))
    if len(hits) != 1:
        raise ValueError(f"expected one source for {pattern}; found {hits}")
    return hits[0]


def source_paths(root: Path) -> dict[str, Path]:
    shared = match_one(root, "Team_2-T1*/WRDS*")
    return {
        "policy_facts": FACTS,
        "event_audit_code": Path(__file__).resolve(),
        "raw_security_names": match_one(shared, "**/crsp_security_name_history.csv.gz"),
        "raw_daily": match_one(shared, "**/crsp_stock_daily_2004_2025.csv.gz"),
        "raw_distributions": match_one(shared, "**/crsp_distributions_2004_2025.csv.gz"),
        "raw_delistings": match_one(shared, "**/crsp_delistings_2004_2025.csv.gz"),
        "xinshu_market": root / "handoff_xinshu/data/daily_market.csv.gz",
        "xinshu_delistings": root / "handoff_xinshu/data/delisting_events.csv.gz",
        "r1_label_metadata": root / "results/real_data_prepared_v04_r1/panel_full.csv",
        "exchange_calendar": root / "handoff_xinshu/data/benchmark_daily.csv.gz",
        "stage13_reviewed_terms": root / "results/team_integration/settlement_reconciliation/reviewed_terms_overlay.csv",
        "stage13_successor_marks": root / "results/team_integration/settlement_reconciliation/successor_market_overlay.csv",
        "prior_legal_event_evidence": root / "results/settlement_review_v04/special_event_evidence.csv",
        "prior_requests": root / "results/settlement_review_v04/remaining_event_data_requests.csv",
    }


def filter_ids(path: Path, id_col: str, fields: list[str], ids: set[int]) -> pd.DataFrame:
    reader = pd.read_csv(path, usecols=[id_col, *fields], chunksize=250_000, low_memory=False)
    return pd.concat((part.loc[part[id_col].isin(ids)] for part in reader), ignore_index=True)


def latest_active_close(dates: pd.DataFrame) -> str:
    active = (
        dates["active"].eq("A")
        & dates["flag"].eq("TR")
        & dates["close"].gt(0)
        & dates["volume"].gt(0)
    )
    close_dates = dates.loc[active, "date"]
    return str(close_dates.max()) if not close_dates.empty else ""


def legacy_preclose(terms: pd.DataFrame, permno: int, booking: str) -> bool:
    terms = terms.loc[terms.permno.eq(permno) & terms.deldlydt.eq(booking)]
    availability = terms[["cash_available_date", "stock_available_date"]].stack()
    return bool(availability.lt(booking).any())


def check_deferred_reference(event: pd.Series, price_rows: list[pd.DataFrame], booking: str) -> bool:
    """Match a CIZ reference across feeds without treating it as a close."""
    if event.delnextprcflg != "DP" or pd.isna(event.delnextprc):
        return False
    reference = float(event.delnextprc)
    for instrument in price_rows:
        flagged = instrument.loc[instrument.date.eq(booking) & instrument.flag.eq("DP")]
        if flagged.empty or not flagged.close.isna().all():
            return False
        if not flagged.mark.sub(reference).abs().le(1e-9).all():
            return False
    return True


def validate_r1_key(permno: int, label: pd.Series, planned_exit: str) -> None:
    if label["split"] != "test" or not label["eligible"] or label["exit_date"] != planned_exit:
        raise ValueError(f"{permno}: unexpected eligibility or execution schedule")
    if pd.notna(label["holding_return"]) or label["exit_executable"]:
        raise ValueError(f"{permno}: expected original holding evidence to remain unresolved")
    if permno == 12448:
        if label["label_known_date"] != "2023-05-03" or label["rank_known_date"] != "2023-05-03":
            raise ValueError("FRC: expected frozen r1 maturity date 2023-05-03")
    if permno in LABEL_MUST_REMAIN_MISSING:
        if label[["label_known_date", "rank_known_date", "target_rank"]].notna().any():
            raise ValueError(f"{permno}: expected both r1 labels and ranks to stay missing")


def event_requests(event: dict) -> list[dict]:
    def row(security: str, start: str, end: str, source: str, fields: str, reason: str) -> dict:
        return {
            "priority": "P0 if path exposed",
            "original_permno": event["permno"],
            "requested_security_or_right": security,
            "start_date_inclusive": start,
            "end_date_inclusive": end,
            "recommended_source": source,
            "required_fields": fields,
            "reason_and_acceptance": reason,
        }

    identity = f'{event["issuer"]}, CUSIP {event["cusip"]}. {event["successor"]}'
    start = event["last_trade"]
    end = event["followup_end"]
    target = event["planned_exit"]
    if event["permno"] in ORDINARY_MERGERS:
        return [
            row(
                f'{event["successor"]}, PERMNO {event["successor_permno"]}', start, end,
                "WRDS CRSP CIZ StkDlySecurityData and U.S. listing-specific exchange data",
                DAILY_FIELDS, f"Audit the booking anchor and close through {target}; if blocked extend through first actual eligible close.",
            ),
            row(
                identity, start, end, "DTC participant, clearing broker or paying/exchange agent",
                CUSTODY_FIELDS, "Prove separate cash, whole-share/ADS and fractional deliverables plus any security election. Extend if delivery or fractional payment is later.",
            ),
        ]
    if event["permno"] in RIGHTS_MERGERS:
        return [
            row(
                identity, start, end, "DTC participant and transaction depositary; CRSP StkDistributions",
                CUSTODY_FIELDS + ", DisSeqNbr, DisExDt, DisPayDt, DisPaymentType, DisDetailType, DisDivAmt",
                f"Confirm credited cash and exact right units through {target}; continue until first cash/rights credit.",
            ),
            row(
                identity, event["booking_date"], "2026-12-10",
                "Appointed rights agent, issuer materials, merger filings and any independent dated valuation",
                RIGHTS_FIELDS, f"Confirm supported as-of value at {target}; track notices to review date and continue through final payment/expiry. Keep later information dated.",
            ),
        ]
    result = [
        row(
            identity, start, end,
            "FINRA OTC Reporting Facility licensed last-sale history, OTC Markets historical data, broker and CRSP OTC cross-reference",
            OTC_FIELDS, f"Validate official 2023 venue transition, mark and planned exit {target}; extend to first eligible close if delayed.",
        ),
        row(
            identity, event["booking_date"], end,
            "Broker/DTC participant, FDIC receiver or bankruptcy claims/transfer agent",
            CUSTODY_FIELDS + ", court/receiver treatment and effective date, claim priority, ordinary-share proceeds",
            "Distinguish market capability, participant trade eligibility, actual cash availability and ultimate disposition.",
        ),
    ]
    if event["permno"] == 11786:
        result.append(row(
            identity, "2024-11-07", "2024-11-08", "FINRA, DTC participant and bankruptcy transfer agent",
            "CUSIP, effective date, common equity cancellation date, final ordinary-share cash or distributed instrument, account write-off timestamp",
            "Confirm final common extinguishment only at its 2024 effective date. No backdating to March 2023.",
        ))
    return result


def audit(root: Path, out: Path) -> None:
    paths = source_paths(root)
    facts = json.loads(paths["policy_facts"].read_text(encoding="utf-8"))
    events = facts["events"]
    originals = {e["permno"] for e in events}
    successors = {e["successor_permno"] for e in events if e["successor_permno"] is not None}
    if len(events) != 7 or originals != ORDINARY_MERGERS | RIGHTS_MERGERS | BANKS:
        raise ValueError("unexpected event universe")
    ids = originals | successors
    raw_daily = filter_ids(
        paths["raw_daily"], "PERMNO",
        ["DlyCalDt", "DlyPrcFlg", "TradingStatusFlg", "DlyClose", "DlyVol", "DlyPrc"], ids,
    ).rename(columns={
        "PERMNO": "permno", "DlyCalDt": "date", "DlyPrcFlg": "flag",
        "TradingStatusFlg": "active", "DlyClose": "close", "DlyVol": "volume", "DlyPrc": "mark",
    })
    market_daily = filter_ids(
        paths["xinshu_market"], "permno",
        ["date", "price_flag", "trading_status", "close_usd", "volume_shares", "price_usd"], ids,
    ).rename(columns={
        "price_flag": "flag", "trading_status": "active", "close_usd": "close", "volume_shares": "volume",
        "price_usd": "mark",
    })
    r1 = filter_ids(paths["r1_label_metadata"], "permno", [
        "signal_date", "split", "eligible", "exit_date", "holding_return", "label_known_date",
        "label_status", "exit_executable", "target_rank", "rank_known_date",
    ], originals)
    names = pd.read_csv(paths["raw_security_names"], usecols=["permno", "ticker", "cusip", "secinfoenddt"])
    distributions = pd.read_csv(paths["raw_distributions"])
    raw_events = pd.read_csv(paths["raw_delistings"])
    handoff_events = pd.read_csv(paths["xinshu_delistings"])
    calendar = pd.read_csv(paths["exchange_calendar"], usecols=["date"])["date"]
    legacy_terms = pd.read_csv(paths["stage13_reviewed_terms"])
    review, checks, requests, public = [], [], [], []
    for event in events:
        permno, date = event["permno"], event["booking_date"]
        successor = event["successor_permno"]
        exit_date = event["planned_exit"]
        label = r1.loc[r1.permno.eq(permno) & r1.signal_date.eq(event["signal"])].squeeze()
        if not isinstance(label, pd.Series):
            raise ValueError(f"{permno}: unique r1 row required")
        validate_r1_key(permno, label, exit_date)
        legal_row = raw_events.loc[raw_events.permno.eq(permno) & raw_events.deldlydt.eq(date)].squeeze()
        handoff_row = handoff_events.loc[handoff_events.permno.eq(permno) & handoff_events.deldlydt.eq(date)].squeeze()
        if not isinstance(legal_row, pd.Series) or not isinstance(handoff_row, pd.Series):
            raise ValueError(f"{permno}: unique CRSP and handoff event rows required")
        if pd.notna(legal_row.delret) != (permno not in LABEL_MUST_REMAIN_MISSING):
            raise ValueError(f"{permno}: unexpected availability of the vendor event return")
        exact_event = handoff_row.reconciliation_status == "reflected_exact"
        if exact_event:
            if abs(float(legal_row.delret) - float(handoff_row.daily_event_ret)) > 1e-9:
                raise ValueError(f"{permno}: mismatched embedded return")
        elif permno not in LABEL_MUST_REMAIN_MISSING:
            raise ValueError(f"{permno}: expected event return already embedded")
        last_trade = event["last_trade"]
        original = raw_daily.loc[raw_daily.permno.eq(permno)]
        handoff = market_daily.loc[market_daily.permno.eq(permno)]
        if latest_active_close(original) != last_trade or latest_active_close(handoff) != last_trade:
            raise ValueError(f"{permno}: last active close mismatch")
        if not names.loc[names.permno.eq(permno), "cusip"].eq(event["cusip"][:8]).any():
            raise ValueError(f"{permno}: original common security identity mismatch")
        legs = distributions.loc[distributions.permno.eq(permno) & distributions.disexdt.eq(date)]
        unknown_right = legs.loc[legs.dispaymenttype.eq("OP") & legs.disdivamt.isna()]
        inherited_preclose = legacy_preclose(legacy_terms, permno, date)
        if permno in ORDINARY_MERGERS:
            if int(legal_row.delpermno) != successor or len(legs) != 2 or not inherited_preclose:
                raise ValueError(f"{permno}: original successor or pre-close availability evidence changed")
        if permno in RIGHTS_MERGERS and len(unknown_right) != 1:
            raise ValueError(f"{permno}: expected separate unpriced other-property leg")
        dp_crosscheck = None
        if permno in BANKS:
            dp_crosscheck = check_deferred_reference(legal_row, [original, handoff], date)
            if not dp_crosscheck:
                raise ValueError(f"{permno}: missing or mismatched CRSP reference-price fields")
        if permno == 12448:
            last_close = original.loc[original.date.eq(last_trade), "close"].item()
            implied_ref_ret = float(legal_row.delnextprc) / last_close - 1
            if abs(implied_ref_ret - float(legal_row.delret)) > 1e-6:
                raise ValueError("FRC: reference-to-last-close ratio does not reproduce the vendor event return")
        exact_sessions = int(calendar.between(date, exit_date).sum()) if successor else None
        raw_succ = raw_daily.loc[raw_daily.permno.eq(successor)] if successor else pd.DataFrame()
        handoff_succ = market_daily.loc[market_daily.permno.eq(successor)] if successor else pd.DataFrame()
        raw_window = int(raw_succ.date.between(date, exit_date).sum()) if successor else None
        handoff_window = int(handoff_succ.date.between(date, exit_date).sum()) if successor else None
        if successor and (raw_window or handoff_window):
            raise ValueError(f"{permno}: newly available successor bars require adjudication")

        maturity = label["label_known_date"] if pd.notna(label["label_known_date"]) else "missing"
        rank_maturity = label["rank_known_date"] if pd.notna(label["rank_known_date"]) else "missing"
        review.append({
            "original_permno": permno, "original_issuer": event["issuer"], "original_cusip": event["cusip"],
            "successor_permno": successor or "", "successor_or_right": event["successor"],
            "event_type": event["event_type"], "signal_date_eligible": event["signal"],
            "last_active_exchange_close": last_trade, "vendor_event_booking_date": date,
            "planned_exit": exit_date, "timeline": event["timeline"], "documented_terms": event["terms"],
            "valuation_evidence": event["valuation_evidence"], "public_sources": " | ".join(event["public_sources"].values()),
            "missing_evidence": event["missing"], "recommended_accounting": event["accounting"],
            "executability": event["execution"], "label_status_r1": label["label_status"],
            "label_known_date_r1": maturity, "rank_known_date_r1": rank_maturity,
            "realized_holding_path_certified": False, "strict_event_gate": "block if held from first unsupported mark/event",
            "fallback_approved": False, "sensitivity": event["sensitivity"],
            "effect_on_formal_run": "No fit/predict blocker. If live exposure is observed later, blocks full strict replay certification of affected strategy or EW path only.",
            "status": event["status"],
        })
        checks.append({
            "permno": permno, "successor_permno": successor or "", "market_eligible_on_signal": True,
            "label_populated": bool(pd.notna(label["label_known_date"])), "rank_populated": bool(pd.notna(label["target_rank"])),
            "original_exit_executable": bool(label["exit_executable"]),
            "original_holding_return_populated": bool(pd.notna(label["holding_return"])),
            "vendor_event_return_populated": bool(pd.notna(legal_row.delret)), "embedded_return_exact_match": exact_event,
            "raw_distributions_on_booking": len(legs), "unpriced_other_property_legs": len(unknown_right),
            "deferred_reference_price_flag": legal_row.delnextprcflg if permno in BANKS else "",
            "deferred_reference_source_date": legal_row.delnextdt if permno in BANKS else "",
            "reference_agrees_across_raw_and_handoff_price_fields": dp_crosscheck,
            "verified_original_last_close": last_trade,
            "expected_successor_sessions_including_booking": exact_sessions,
            "successor_rows_entire_raw_archive": len(raw_succ) if successor else None,
            "successor_rows_entire_xinshu_market": len(handoff_succ) if successor else None,
            "successor_rows_booking_through_exit_raw": raw_window,
            "successor_rows_booking_through_exit_xinshu": handoff_window,
            "legacy_terms_imply_preclose_availability": inherited_preclose,
        })
        requests.extend(event_requests(event))
        public.extend(
            {"original_permno": permno, "source": source, "url": url, "evidence_checked": facts["review_date"]}
            for source, url in event["public_sources"].items()
        )

    out.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "OOS_Event_Review.csv": review,
        "OOS_Event_Local_Checks.csv": checks,
        "Remaining_Data_Requests.csv": [*requests, *VALIDATION_REQUESTS],
        "OOS_Event_Public_Sources.csv": public,
    }
    for filename, records in artifacts.items():
        pd.DataFrame.from_records(records).fillna("").to_csv(
            out / filename, index=False, encoding="utf-8-sig", lineterminator="\n",
        )
    digests = []
    for label, path in {**paths, **{name: out / name for name in artifacts}}.items():
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        digests.append({
            "role": label, "path": path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path),
            "sha256": digest, "bytes": path.stat().st_size,
            "version_owner": (
                "Phase 14 (derived audit)" if label in artifacts or label in {"policy_facts", "event_audit_code"}
                else "Stage 13 team integration" if label.startswith("stage13")
                else "Xinshu/shared CRSP handoff" if label.startswith("xinshu") or label == "exchange_calendar"
                else "Shared licensed CRSP snapshot" if label.startswith("raw") else "Rui verified archive"
            ),
        })
    pd.DataFrame(digests).to_csv(out / "OOS_Event_Evidence_SHA256.csv", index=False, lineterminator="\n")
    print(
        f"Reviewed {len(review)} events and {len(requests)} formal-period data requests, "
        f"plus {len(VALIDATION_REQUESTS)} validation-only custody requests. "
        "Strict approvals: 0. Fallback approvals: 0."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    audit(args.root.resolve(), args.out.resolve())
