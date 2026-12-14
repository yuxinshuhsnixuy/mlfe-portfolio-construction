"""Read the independently reconciled 14G candidate with dated event and leg checks."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import csv
import json
import math
import re

import pandas as pd


_EVENT_FLAGS = (
    "academic_crsp_eligible", "conditional_research_supported", "custody_only_gap", "strict_complete",
    "vendor_return_amount_independently_reconciled", "raw_prior_basis_matches", "raw_and_handoff_dlyret_match_delret",
    "holder_election_required", "conflicting_crsp_daily_rows_or_values", "explicit_successor_id_conflict",
    "fixed_cash_value_conflict", "special_dividend_inclusion_or_entitlement_unresolved",
)
_EVENT_DATES = (
    "booking_date", "delisting_date", "legal_effective_date", "vendor_value_date", "crsp_delnext_date",
)
_LEG_DATES = (
    "phase14g_legal_effective_date", "phase14g_value_known_date", "phase14g_market_quote_date",
    "phase14g_terms_published_by", "phase14g_actual_available_date", "phase14g_first_executable_date",
    "phase14g_entitlement_record_date", "phase14g_announced_payable_date",
)
_LEG_NUMBERS = (
    "phase14g_cash_per_share", "phase14g_exchange_ratio", "phase14g_anchor_price_usd_per_successor_share",
    "phase14g_priced_usd_per_predecessor_share",
)
_STOCK_TYPES = {"successor_equity", "successor_listed_security"}
_FRACTION_TYPES = {"fractional_cash", "conditional_cash_in_lieu"}
_RIGHT_SOURCES = {
    "75107_2022-12-22": ("cvr", "Special_Event_Sources:ABMD_SEC_75107", "$380 + 1 CVR"),
    "19502_2025-08-28": ("dap", "Special_Event_Sources:WBA_SEC_19502", "$11.45 + 1 DAP"),
}
_ORDINARY_ROUTE = "documented_candidate_review_policy_and_clock"
_CLOCK_BLOCKERS = {
    "holder_election_required": "unverified_holder_election",
    "separate_known_dividends_verify_entitlement_clock": "unverified_separate_dividend_entitlement",
    "independent_booking_anchor_with_vendor_clock_conflict": "vendor_clock_conflicting_with_booking_quote",
    "delayed_mark_only_keep_common_claim_locked": "delayed_reference_existing_frc_control",
    "deleted_listing_retained_common_stress_only": "missing_terminal_existing_bank_stress_control",
}


def _flag(value):
    value = value.casefold()
    if value not in ("true", "false"):
        raise ValueError("Every evidence eligibility flag must be explicit")
    return value == "true"


def _date(value):
    if not value:
        return None
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError(f"Expected ISO calendar date, received {value!r}")
    return pd.Timestamp(value)


def _number(value):
    if not value:
        return None
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Expected decimal evidence, received {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Evidence number is not finite: {value!r}")
    return result


def _permno(value):
    result = _number(value)
    if result is None:
        return None
    if result != result.to_integral_value() or result <= 0:
        raise ValueError(f"Invalid evidence PERMNO: {value!r}")
    return int(result)


def _csv(data):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames
    if not fields or not all(fields) or len(fields) != len(set(fields)):
        raise ValueError("Evidence CSV has missing or duplicate column names")
    rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Evidence CSV is empty or has a malformed data row")
    return set(fields), rows


def _require_fields(fields, expected):
    if missing := set(expected).difference(fields):
        raise ValueError(f"Evidence CSV is missing columns {sorted(missing)}")


def _key(row):
    permno, booking = _permno(row["permno"]), _date(row["booking_date"])
    if permno is None or booking is None or row["event_id"] != f"{permno}_{booking:%Y-%m-%d}":
        raise ValueError(f"Invalid evidence event key {row['event_id']!r}")
    return permno, booking


def _reconciles(left, right):
    return math.isclose(float(left), float(right), rel_tol=0.00005, abs_tol=0.01)


def _leg_terms_date(raw):
    dates = [_date(raw[field]) for field in ("phase14g_terms_published_by", "phase14g_value_known_date")]
    return max((date for date in dates if date is not None), default=None)


@dataclass(frozen=True)
class EvidenceLeg:
    id: str
    kind: str
    raw: Mapping[str, str]


@dataclass(frozen=True)
class EventEvidence:
    id: str
    permno: int
    booking: pd.Timestamp
    raw: Mapping[str, str]
    legs: tuple[EvidenceLeg, ...]
    sources: tuple[Mapping[str, str], ...]
    academic_eligible: bool
    conditional_research_supported: bool
    strict_complete: bool
    legacy_proxy_eligible: bool

    @property
    def gate(self):
        return self.raw["phase14g_replay_gate"]


class IntegratedEvidence:
    """87 itemized claims with independent 60-event adjudication, for explicit binding."""

    def __init__(self, events, digests, counts):
        self.events = MappingProxyType(events)
        self.groups = MappingProxyType({(event.permno, event.booking): event for event in events.values()})
        self.sha256 = MappingProxyType(digests)
        self.counts = MappingProxyType(counts)

    def allocate(self, key, date, terminal_return, *, observed_close):
        """Try an economic booking with currently visible evidence; never establish custody."""
        event = self.groups.get(key)
        if event is None:
            return None, "missing_event_level_evidence"
        return _allocate(event, pd.Timestamp(date), terminal_return, observed_close)


def _allocate(event, date, terminal_return, observed_close):
    if date < event.booking:
        return None, "before_vendor_booking"
    if blocker := _CLOCK_BLOCKERS.get(event.gate):
        return None, blocker

    raw = event.raw
    zero_right = event.gate == "v2_cash_plus_explicit_zero_open_right_only"
    prior_dividend = event.gate == "retain_separate_already_embedded_dividend"
    if event.gate == "v2_dated_standalone_stock_leg_proxy_candidate":
        return None, "missing_verified_successor_mark_or_standalone_proxy_adjudication"
    if not (zero_right or prior_dividend or (
        event.academic_eligible and event.conditional_research_supported
        and event.gate in {_ORDINARY_ROUTE, "stock_entitlement_evidence_only"}
    )):
        return None, "terminal_mark_only_no_verified_allocation" if event.academic_eligible else "no_supported_allocation"
    if not raw["predecessor_cusip"] or not raw["predecessor_issuer_and_class"] or any(_flag(raw[field]) for field in (
        "holder_election_required", "conflicting_crsp_daily_rows_or_values", "explicit_successor_id_conflict",
        "fixed_cash_value_conflict", "special_dividend_inclusion_or_entitlement_unresolved",
    )):
        return None, "conflicting_or_unverified_entitlement"

    legal, known = (_date(raw[field]) for field in ("legal_effective_date", "vendor_value_date"))
    if legal is None or known is None:
        return None, "unverified_terminal_value_date"
    if date < max(legal, known):
        return None, "terminal_value_not_yet_known"
    independent_vendor_total = _flag(raw["vendor_return_amount_independently_reconciled"])
    valid_cash_only_right_split = zero_right and event.conditional_research_supported and raw["raw_y_rows"] == "1"
    if (not (independent_vendor_total or valid_cash_only_right_split)
            or not all(_flag(raw[field]) for field in ("raw_prior_basis_matches", "raw_and_handoff_dlyret_match_delret"))):
        return None, "vendor_terminal_not_independently_reconciled"

    price, vendor_return, audited_terminal = (_number(raw[field]) for field in (
        "last_basis_usd", "delret", "vendor_terminal_usd_per_predecessor",
    ))
    if price is None or price <= 0 or audited_terminal is None or vendor_return is None or vendor_return <= -1:
        return None, "missing_vendor_economic_value"
    if terminal_return is not None and not math.isclose(
        terminal_return, float(vendor_return), rel_tol=0, abs_tol=0.000005,
    ):
        return None, "conflicting_current_vendor_terminal"
    vendor_total = price * (1 + vendor_return)
    if not _reconciles(vendor_total, audited_terminal):
        return None, "inconsistent_vendor_basis"

    prepared = []
    cash_per_share = Decimal(0)
    stock_count = 0
    right_count = 0
    for leg in event.legs:
        # Do not add cash for the same fraction held through the theoretical-share route.
        # Account-specific paid fractions need proof of quantity and cash; the 05 pack has none.
        if leg.kind in _FRACTION_TYPES:
            continue
        if leg.raw["phase14g_evidence_status"] == "aggregate_component_bridge_only":
            continue
        if leg.kind == "cash_dividend":
            if prior_dividend and _flag(raw["prior_ordinary_dividend_already_embedded_in_dlyret"]):
                continue
            return None, "unverified_separate_dividend_entitlement"
        if leg.kind in {"non_tradeable_CVR", "non_transferable_DAP"} and zero_right:
            amount, terms, detail = _zero_open_right(event, leg)
            right_count += 1
        elif leg.kind == "cash":
            amount, terms, detail = _cash_component(leg)
            if amount is not None:
                cash_per_share += amount
        elif leg.kind in _STOCK_TYPES:
            amount, terms, detail = _stock_component(event, leg, date, observed_close)
            stock_count += 1
        else:
            return None, "unverified_leg_type_or_ownership"
        if amount is None:
            return None, detail
        if terms is None:
            return None, "unverified_leg_terms_date"
        if terms > date:
            return None, "leg_terms_not_yet_known"
        known_leg = max(known, terms, legal, event.booking)
        raw_effective = _date(leg.raw["phase14g_legal_effective_date"])
        effective = raw_effective or legal
        if effective > date:
            return None, "leg_not_yet_effective"
        if effective > event.booking:
            return None, "economic_legs_effective_after_vendor_booking"
        available = _date(leg.raw["phase14g_actual_available_date"])
        first_trade = _date(leg.raw["phase14g_first_executable_date"])
        # The frozen release has no independently known custody or trade clocks.
        if available is not None or first_trade is not None:
            return None, "custody_or_sale_fact_requires_independent_visibility_date"
        row = dict(
            permno=event.permno, booked_date=event.booking, leg_id=leg.id,
            effective_date=effective, value_known_date=known_leg, available_date=None, first_trade_date=None,
            evidence_status="verified", allocation_complete=True,
            source=f"{event.id} / {leg.id}: {raw['phase14g_event_source_ids']}",
            predecessor_price=float(price), verified_terminal_return=float(vendor_return), **detail,
        )
        row.setdefault("successor_permno", None)
        prepared.append((amount, row))

    official_cash, official_ratio = (_number(raw[field]) for field in (
        "official_cash_usd_per_old_share", "official_exchange_ratio",
    ))
    if official_cash is None or not _reconciles(official_cash, cash_per_share):
        return None, "fixed_cash_components_do_not_reconcile"
    if (stock_count != int(official_ratio is not None and official_ratio > 0)
            or right_count != int(zero_right)):
        return None, "unclosed_economic_legs"
    total = sum((amount for amount, _ in prepared), Decimal(0))
    if total <= 0 or not _reconciles(total, vendor_total):
        return None, "native_legs_do_not_reconcile_to_vendor_terminal"
    return [dict(row, fraction=float(amount / total)) for amount, row in prepared], ""


def _cash_component(leg):
    raw = leg.raw
    cash = _number(raw["phase14g_cash_per_share"])
    terms = _leg_terms_date(raw)
    evidence_currency = raw["phase14g_cash_currency"] or raw["currency"]
    if cash is None or cash < 0 or evidence_currency != "USD":
        return None, None, "unverified_usd_cash_per_predecessor"
    return cash, terms, dict(
        kind="cash", embedded_in_terminal=True, nontransferable=False, cash_per_predecessor_share=float(cash),
    )


def _stock_component(event, leg, date, observed_close):
    raw = leg.raw
    verified_prior_dividend = (
        event.gate == "retain_separate_already_embedded_dividend"
        and _flag(event.raw["prior_ordinary_dividend_already_embedded_in_dlyret"])
    )
    successor = _permno(raw["phase14g_successor_permno"])
    event_successor = _permno(event.raw["successor_permno"])
    if successor is None and verified_prior_dividend and any(
        source["source_id"] == "Priority_Event_Official_Sources:E051"
        and source["source_type"] == "SEC issuer filing"
        and _date(source["published_at"]) <= date
        and source["value_or_ratio"] == "11 RKT Class A common per COOP common share"
        for source in event.sources
    ):
        successor = event_successor
    quantity = _number(raw["phase14g_exchange_ratio"])
    anchor = _number(raw["phase14g_anchor_price_usd_per_successor_share"])
    quote = _date(raw["phase14g_market_quote_date"])
    terms = _leg_terms_date(raw)
    leg_cusip = raw["phase14g_successor_cusip"][:8]
    event_cusip = event.raw["successor_cusip8"]
    if (successor is None or successor != event_successor or successor == event.permno
            or quantity is None or quantity <= 0 or quantity != _number(event.raw["official_exchange_ratio"])
            or not _flag(event.raw["successor_identity_agrees"])
            or (leg_cusip != event_cusip)):
        return None, None, "unverified_successor_identity_units_or_ratio"
    if verified_prior_dividend and quote is None and anchor is None and date == event.booking:
        # The separate dividend is known from the earlier CIZ return. The
        # booking-day native share value still requires an observed new mark.
        observed = observed_close(successor, date)
        if observed is None or not math.isfinite(observed) or observed <= 0:
            return None, None, "current_successor_mark_missing_or_conflicting"
        anchor = Decimal(str(observed))
        quote = date
    if quote is None or quote != date or anchor is None or anchor <= 0:
        return None, None, "missing_contemporaneous_successor_anchor"
    observed = observed_close(successor, date)
    if observed is None or not math.isfinite(observed) or not _reconciles(anchor, observed):
        return None, None, "current_successor_mark_missing_or_conflicting"
    return quantity * anchor, max(terms, quote) if terms is not None else None, dict(
        kind="ads" if "ads" in raw["phase14g_unit"].casefold() else "stock",
        successor_permno=successor, anchor_price=float(anchor), exchange_ratio=float(quantity),
        units_per_predecessor_share=float(quantity), embedded_in_terminal=True, nontransferable=False,
    )


def _zero_open_right(event, leg):
    support = _RIGHT_SOURCES.get(event.id)
    if support is not None:
        kind, source_id, contractual_term = support
        expected_leg_kind = {"cvr": "non_tradeable_CVR", "dap": "non_transferable_DAP"}[kind]
        for source in event.sources:
            if (source["source_id"] == source_id and source["source_type"] == "public primary"
                    and leg.kind == expected_leg_kind and contractual_term in source["value_or_ratio"]):
                return Decimal(0), _date(source["published_at"]), dict(
                    kind=kind, embedded_in_terminal=False, nontransferable=True, units_per_predecessor_share=1.0,
                )
    return None, None, "unverified_independent_right_ownership_or_disclosure"


def load_integrated_evidence(overlay_path, reconciliation_path, *, baseline_path, manifest_path,
                             source_register_path=None, expected_hashes=None):
    """Verify frozen file bytes, original leg values, and the event-to-leg/source joins."""
    paths = {path.name: path for path in map(Path, (overlay_path, reconciliation_path, baseline_path, manifest_path))}
    overlay_name, reconciliation_name, baseline_name, manifest_name = map(
        lambda path: Path(path).name, (overlay_path, reconciliation_path, baseline_path, manifest_path),
    )
    sources_path = (Path(source_register_path) if source_register_path is not None
                    else Path(reconciliation_path).with_name("Evidence_Source_Register.csv"))
    if len(paths) != 4 or sources_path.name in paths:
        raise ValueError("Evidence source filenames must be distinct")
    paths[sources_path.name] = sources_path
    payloads = {name: path.read_bytes() for name, path in paths.items()}
    digests = {name: sha256(data).hexdigest() for name, data in payloads.items()}
    manifest = json.loads(payloads[manifest_name].decode("utf-8-sig"))
    for name in (overlay_name, reconciliation_name, sources_path.name):
        if manifest["outputs_sha256"].get(name) != digests[name]:
            raise ValueError(f"Evidence digest differs from 05 delivery manifest: {name}")
    originals = manifest["protected_source_sha256_unchanged"]
    if originals.get(f"results/evidence_reconciliation_v04/{baseline_name}") != digests[baseline_name]:
        raise ValueError("Historical Phase 14C leg digest does not match the 05 delivery")
    for name, digest in (expected_hashes or {}).items():
        if digests.get(name) != digest:
            raise ValueError(f"Evidence digest differs from candidate binding: {name}")

    base_fields, base = _csv(payloads[baseline_name])
    overlay_fields, overlay = _csv(payloads[overlay_name])
    event_fields, events = _csv(payloads[reconciliation_name])
    source_fields, sources = _csv(payloads[sources_path.name])
    _require_fields(overlay_fields, base_fields | set(_LEG_DATES) | set(_LEG_NUMBERS) | {
        "phase14g_event_gate", "phase14g_event_source_ids", "phase14g_origin", "phase14g_strict_evidence_complete",
        "phase14g_policy_binding_approved", "phase14g_successor_permno", "phase14g_unit",
    })
    _require_fields(event_fields, set(_EVENT_FLAGS) | set(_EVENT_DATES) | {
        "event_id", "permno", "phase14g_replay_gate", "phase14g_event_source_ids",
    })
    _require_fields(source_fields, {"event_id", "source_id", "source_type", "published_at", "value_or_ratio"})
    source_keys = {(row["event_id"], row["source_id"]): MappingProxyType(row) for row in sources}
    if len(source_keys) != len(sources) or any(not row["source_id"] for row in sources):
        raise ValueError("Evidence source IDs must be unique within their stated event scope")

    baseline = {}
    for row in base:
        _key(row)
        key = row["event_id"], row["consideration_leg_id"]
        if key in baseline or not key[1]:
            raise ValueError("Phase 14C leg keys must be unique")
        baseline[key] = row

    adjudications = {}
    for row in events:
        key = _key(row)
        if row["event_id"] in adjudications or not row["phase14g_replay_gate"]:
            raise ValueError("Event-level adjudications must carry unique, explicitly routed event keys")
        for field in _EVENT_DATES:
            _date(row[field])
        for field in _EVENT_FLAGS:
            _flag(row[field])
        selected = []
        for ref in row["phase14g_event_source_ids"].split(" | "):
            entry = source_keys.get((row["event_id"], ref)) or source_keys.get(("", ref))
            if entry is None:
                raise ValueError(f"Unresolved evidence source ID for {row['event_id']}: {ref}")
            selected.append(entry)
        adjudications[row["event_id"]] = (row, key, tuple(selected))

    grouped = {event_id: [] for event_id in adjudications}
    seen = set()
    for row in overlay:
        event_id, leg_id = row["event_id"], row["consideration_leg_id"]
        key = _key(row)
        if not leg_id or (event_id, leg_id) in seen or event_id not in adjudications:
            raise ValueError("Evidence overlay requires unique leg keys and a matching event-level adjudication")
        seen.add((event_id, leg_id))
        event, expected, _ = adjudications[event_id]
        if (key != expected or row["phase14g_event_gate"] != event["phase14g_replay_gate"]
                or row["phase14g_event_source_ids"] != event["phase14g_event_source_ids"]
                or _flag(row["phase14g_strict_evidence_complete"]) != _flag(event["strict_complete"])
                or _flag(row["phase14g_policy_binding_approved"])):
            raise ValueError(f"Conflicting event-vs-leg identity or binding status: {event_id}")
        historical = baseline.get((event_id, leg_id))
        origin = "phase14c_preserved" if historical is not None else "phase14g_new_leg"
        if row["phase14g_origin"] != origin or (historical and any(row[field] != value for field, value in historical.items())):
            raise ValueError(f"A preserved Phase 14C leg changed or has ambiguous origin: {event_id} / {leg_id}")
        for field in _LEG_DATES:
            _date(row[field])
        for field in _LEG_NUMBERS:
            value = _number(row[field])
            if value is not None and value < 0:
                raise ValueError(f"Evidence leg has a negative amount: {event_id} / {leg_id}")
        _permno(row["phase14g_successor_permno"])
        grouped[event_id].append(EvidenceLeg(leg_id, row["consideration_type"], MappingProxyType(row)))
    if not set(baseline).issubset(seen) or any(not legs for legs in grouped.values()):
        raise ValueError("A historical leg or complete event group is missing from the integrated overlay")

    result = {
        event_id: EventEvidence(
            event_id, key[0], key[1], MappingProxyType(row), tuple(grouped[event_id]), references,
            _flag(row["academic_crsp_eligible"]), _flag(row["conditional_research_supported"]),
            _flag(row["strict_complete"]),
            all(_flag(leg.raw["research_proxy_eligible"]) for leg in grouped[event_id]),
        )
        for event_id, (row, key, references) in adjudications.items()
    }
    values = tuple(result.values())
    counts = dict(
        event_count=len(values), preserved_leg_count=len(baseline), updated_leg_count=len(seen),
        added_leg_count=len(seen) - len(baseline), source_rows=len(sources),
        strict_complete=sum(event.strict_complete for event in values),
        conditional_research_supported=sum(event.conditional_research_supported for event in values),
        academic_crsp_eligible=sum(event.academic_eligible for event in values),
        academic_and_conditional=sum(event.academic_eligible and event.conditional_research_supported for event in values),
        legacy_all_legs_proxy_eligible=sum(event.legacy_proxy_eligible for event in values),
        legacy_and_conditional=sum(event.legacy_proxy_eligible and event.conditional_research_supported for event in values),
    )
    if not manifest["counts"]["no_policy_binding"] or any(
        manifest["counts"][name] != count for name, count in counts.items() if name in manifest["counts"]
    ):
        raise ValueError("Linked evidence counts or binding status differ from the 05 delivery")
    return IntegratedEvidence(result, digests, counts)
