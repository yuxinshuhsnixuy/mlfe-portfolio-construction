"""Dated settlement for formal replay. Model labels do not use this module."""

from dataclasses import dataclass, field, replace
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .returns import DailyOutcome, MarketEngine
from .settlement_evidence import EvidenceAdjudication


VERSION = "phase14b_settlement_v2"
MODES = {"strict_v1", "research_v2"}
SECURITIES = {"stock", "ads", "continuation"}
RIGHTS = {"cvr", "dap", "right"}
KINDS = SECURITIES | RIGHTS | {"cash", "extinguished", "rights_payment"}
EVENT_LEDGER_COLUMNS = [
    "date", "signal_date", "permno", "booked_date", "leg_id", "kind", "action",
    "value_before", "value_after", "cash_flow", "successor_permno", "effective_date",
    "value_known_date", "terminal_value_known_date", "available_date", "first_trade_date", "evidence_status",
    "source", "assumption", "evidence_available_date", "evidence_first_trade_date",
    "exchange_ratio", "predecessor_units", "entitlement_units", "contractual_cash_amount",
    "mode", "scenario",
    "weight_before", "weight_verified",
]
OVERLAY_FIELDS = {
    "permno", "booked_date", "leg_id", "kind", "fraction", "effective_date",
    "value_known_date", "available_date", "first_trade_date", "successor_permno",
    "evidence_status", "source", "allocation_complete", "embedded_in_terminal",
    "nontransferable",
}


def _date(value):
    if pd.isna(value) or value == "":
        return None
    result = pd.Timestamp(value)
    if result.tz is not None or result != result.normalize():
        raise ValueError("Settlement dates must be timezone-free calendar dates")
    return result


def _identifier(value):
    result = int(value)
    if result <= 0 or float(value) != result:
        raise ValueError("Invalid settlement security identifier")
    return result


def _flag(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError("Expected an explicit settlement flag")


def _number(value, name):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid settlement {name}")
    return result


@dataclass(frozen=True)
class Leg:
    id: str
    kind: str
    fraction: float
    effective: pd.Timestamp
    known: pd.Timestamp
    available: pd.Timestamp | None
    first_trade: pd.Timestamp | None
    successor: int | None
    status: str
    source: str
    complete: bool
    embedded: bool
    nontransferable: bool
    assumption: str = ""
    parent: str = ""
    anchor_price: float | None = None
    verified_terminal_return: float | None = None
    evidence_available: pd.Timestamp | None = None
    evidence_first_trade: pd.Timestamp | None = None
    exchange_ratio: float | None = None
    full_discharge: bool = False
    predecessor_price: float | None = None
    cash_per_predecessor_share: float | None = None
    units_per_predecessor_share: float | None = None
    available_known: pd.Timestamp | None = None
    first_trade_known: pd.Timestamp | None = None
    payment_reference: str = ""
    integrated: bool = False

    @property
    def is_security(self):
        return self.kind != "cash" and self.successor is not None

    def custody_as_of(self, date):
        """Expose a custody date only once the independent fact was available."""
        available = self.available if self.available_known is None or self.available_known <= date else None
        first_trade = self.first_trade if self.first_trade_known is None or self.first_trade_known <= date else None
        return replace(self, available=available, first_trade=first_trade,
                       evidence_available=available, evidence_first_trade=first_trade)


@dataclass(frozen=True)
class PostedEvent:
    permno: int
    booked: pd.Timestamp
    value_return: float
    legs: tuple[Leg, ...]
    source: str
    value_known_date: pd.Timestamp | None = None
    vendor_reference_return: float | None = None


@dataclass
class Claim:
    event: PostedEvent
    leg: Leg
    value: float
    principal: float
    recognised: pd.Timestamp
    uncertain: bool = False
    paid: set[str] = field(default_factory=set)
    paid_facts: set[tuple] = field(default_factory=set)
    conflicting_payments: set[str] = field(default_factory=set)


@dataclass
class PostedPosition:
    event: PostedEvent
    principal: float
    recognised: pd.Timestamp
    uncertain: bool
    recorded_legs: set[str]


def read_evidence(overlay):
    """Normalize an independently sourced, event-keyed leg supplement.

    `fraction` allocates the reconciled terminal value. A separately dated
    rights-payment fraction instead scales the original pre-event position.
    Evidence must enumerate all legs of an event, including unvalued rights.
    An explicitly incomplete group is traceable but never authorizes posting.
    """
    if overlay is None:
        return {}
    frame = (pd.read_csv(Path(overlay), keep_default_na=False)
             if not isinstance(overlay, pd.DataFrame) else overlay)
    if missing := OVERLAY_FIELDS.difference(frame.columns):
        raise ValueError(f"Settlement evidence is missing columns: {sorted(missing)}")
    events = {}
    identifiers = set()
    for row in frame.to_dict("records"):
        permno, booked = _identifier(row["permno"]), _date(row["booked_date"])
        leg_id, kind = str(row["leg_id"]).strip(), str(row["kind"]).strip().lower()
        status, source = str(row["evidence_status"]).strip(), str(row["source"]).strip()
        effective, known = _date(row["effective_date"]), _date(row["value_known_date"])
        available, first_trade = _date(row["available_date"]), _date(row["first_trade_date"])
        available_known = _date(row.get("available_known_date")) or known
        first_trade_known = _date(row.get("first_trade_known_date")) or known
        next_id = row["successor_permno"]
        successor = None if pd.isna(next_id) or next_id == "" else _identifier(next_id)
        anchor = row.get("anchor_price")
        anchor = None if pd.isna(anchor) or anchor == "" else _number(anchor, "initial market price")
        terminal = row.get("verified_terminal_return")
        terminal = None if pd.isna(terminal) or terminal == "" else float(terminal)
        ratio = row.get("exchange_ratio")
        ratio = None if pd.isna(ratio) or ratio == "" else _number(ratio, "exchange ratio")
        per_share = {}
        for field_name in ("predecessor_price", "cash_per_predecessor_share", "units_per_predecessor_share"):
            value = row.get(field_name)
            if not pd.isna(value) and value != "":
                per_share[field_name] = _number(value, field_name)
                if field_name != "cash_per_predecessor_share" and not per_share[field_name]:
                    raise ValueError(f"{field_name} must be positive")
        currency = row.get("currency", "")
        currency = "" if pd.isna(currency) else str(currency).strip().upper()
        discharge = row.get("full_discharge", False)
        discharge = False if pd.isna(discharge) or discharge == "" else _flag(discharge)
        fraction = _number(row["fraction"], "allocation")
        complete, embedded, nontransferable = (_flag(row[name]) for name in (
            "allocation_complete", "embedded_in_terminal", "nontransferable",
        ))
        parent = row.get("parent_leg_id", "")
        parent = "" if pd.isna(parent) else str(parent).strip()
        payment_reference = row.get("payment_reference", "")
        payment_reference = "" if pd.isna(payment_reference) else str(payment_reference).strip()
        key = (permno, booked, leg_id)
        if (key in identifiers or not leg_id or not source or source.lower() == "nan"
                or kind not in KINDS or status not in {"verified", "research_terms"}
                or booked is None or effective is None or known is None
                or (kind != "rights_payment" and effective > booked and complete)
                or (available is not None and available < effective)
                or (first_trade is not None and first_trade < effective)
                or (kind in SECURITIES and successor is None)
                or (successor is not None and kind not in SECURITIES | RIGHTS)
                or (successor == permno and kind != "continuation")
                or (kind == "continuation" and successor != permno)
                or (successor is None and first_trade is not None)
                or (nontransferable and kind not in RIGHTS)
                or (nontransferable and successor is not None)
                or (anchor is not None and (not anchor or successor is None))
                or (ratio is not None and (not ratio or successor is None))
                or currency not in ("", "USD")
                or (terminal is not None and (not math.isfinite(terminal) or terminal < -1
                    or status != "verified" or kind == "rights_payment"))
                or (kind != "rights_payment" and fraction > 1)
                or (kind == "rights_payment" and (not parent or embedded or available is None))
                or (payment_reference and kind != "rights_payment")
                or (discharge and kind != "rights_payment")
                or (kind != "rights_payment" and parent)
                or (kind in {"cash", *SECURITIES} and not embedded)
                or (kind == "extinguished" and (fraction != 0 or embedded))):
            raise ValueError(f"Invalid, duplicate or unsupported settlement leg: {key}")
        identifiers.add(key)
        events.setdefault(key[:2], []).append(Leg(
            leg_id, kind, fraction, effective, known, available, first_trade,
            successor, status, source, complete, embedded, nontransferable,
            parent=parent, anchor_price=anchor, verified_terminal_return=terminal,
            evidence_available=available, evidence_first_trade=first_trade,
            exchange_ratio=ratio, full_discharge=discharge,
            available_known=available_known, first_trade_known=first_trade_known,
            payment_reference=payment_reference, **per_share,
        ))
    for key, records in events.items():
        bases = {leg.id for leg in records if leg.kind in RIGHTS and leg.nontransferable}
        if any(leg.parent not in bases for leg in records if leg.kind == "rights_payment"):
            raise ValueError(f"Settlement payment has no original right: {key}")
    return {key: tuple(sorted(records, key=lambda leg: leg.id)) for key, records in events.items()}


def legs_conserve_terminal(legs, terminal, *, observed_close=None, date=None):
    """Check stated USD/native-unit amounts against their embedded allocation.

    A fraction-only allocation does not invent held units. When per-share
    terms exist, all material embedded legs need a common predecessor price
    and compatible native values. The 05 crosswalk allows a one-cent
    discrepancy per old share or 0.5 bp.
    """
    embedded = tuple(leg for leg in legs if leg.embedded)
    quantified = any(leg.predecessor_price is not None or leg.cash_per_predecessor_share is not None
                     or (leg.is_security and (leg.units_per_predecessor_share is not None
                                              or leg.exchange_ratio is not None)) for leg in embedded)
    if not quantified:
        return True
    predecessor_prices = {leg.predecessor_price for leg in embedded}
    if len(predecessor_prices) != 1 or None in predecessor_prices:
        return False
    expected = next(iter(predecessor_prices)) * (1 + terminal)
    native_values = []
    for leg in embedded:
        if leg.kind == "cash":
            native = leg.cash_per_predecessor_share
            if leg.units_per_predecessor_share is not None:
                return False
        elif leg.is_security:
            ratio = leg.units_per_predecessor_share or leg.exchange_ratio
            if (ratio is None or leg.anchor_price is None or leg.cash_per_predecessor_share is not None
                    or (leg.exchange_ratio is not None and not math.isclose(leg.exchange_ratio, ratio, rel_tol=1e-10))):
                return False
            if observed_close is not None and date is not None:
                mark = observed_close(leg.successor, date)
                if mark is not None and np.isfinite(mark) and not math.isclose(
                        leg.anchor_price, mark, abs_tol=0.01, rel_tol=0.00005):
                    return False
            native = ratio * leg.anchor_price
        else:
            return False
        if native is None or not math.isclose(native, expected * leg.fraction, abs_tol=0.01, rel_tol=0.00005):
            return False
        native_values.append(native)
    return math.isclose(math.fsum(native_values), expected, abs_tol=0.01, rel_tol=0.00005)


def read_legacy_consideration(terms):
    """Use only the identified consideration and never inherited custody dates."""
    if terms is None:
        return {}
    if not isinstance(terms, pd.DataFrame):
        terms = pd.read_csv(terms)
    result = {}
    for row in terms.itertuples(index=False):
        key = _identifier(row.permno), _date(row.deldlydt)
        payment = str(row.settlement_type).strip().lower()
        cash = _number(row.cash_fraction, "cash share")
        successor = None if pd.isna(row.successor_permno) else _identifier(row.successor_permno)
        source = str(row.source).strip()
        if (key in result or key[1] is None or not source or source.lower() == "nan"
                or successor == key[0] or not (
                    (payment == "cash" and cash == 1 and successor is None)
                    or (payment == "stock" and cash == 0 and successor is not None)
                    or (payment == "mixed" and 0 < cash < 1 and successor is not None)
                )):
            raise ValueError(f"Invalid legacy consideration: {key}")
        result[key] = cash, successor, source
    return result


def _event_key(record):
    date = _date(record["booked_date"])
    if date is None:
        raise ValueError("Every policy event must have an exact CRSP booking date")
    return _identifier(record["permno"]), date


class FormalSettlementEngine:
    """Select formal settlement using only information available at each mark."""

    def __init__(self, market, policy, *, mode, scenario="base", overlay=None, legacy_terms=None,
                 validation_engine=None, integrated_evidence=None):
        if policy.get("policy_version") != VERSION or mode not in MODES:
            raise ValueError("A Phase 14B policy and a recognized settlement mode are required")
        allowed = {"base"} if mode == "strict_v1" else set(policy["research_scenarios"])
        if scenario not in allowed:
            raise ValueError("This settlement scenario is not available in the selected mode")
        if integrated_evidence is not None:
            controls = policy.get("integration_controls", {})
            if (controls.get("decision") != "2-T1-01-14FG"
                    or controls.get("activation") not in {"development_candidate", "reviewed_formal"}
                    or controls.get("locked_terminal_value") is not True
                    or controls.get("theoretical_fractional_shares") is not True):
                raise ValueError("Integrated evidence requires the Phase 14H controls")
        self.market = market if isinstance(market, MarketEngine) else MarketEngine(market)
        self.calendar, self.benchmark = self.market.calendar, self.market.benchmark
        self.mode, self.scenario = mode, scenario
        frame = (pd.read_csv(overlay, keep_default_na=False,
                             dtype={"successor_cusip": str, "currency": str, "unit": str})
                 if isinstance(overlay, (str, Path)) else overlay)
        if frame is not None and any(str(column).startswith("phase14g_") for column in frame.columns):
            raise ValueError("Phase 14G candidate columns require the integrated evidence binding")
        raw_adjudication = frame is not None and "consideration_leg_id" in frame.columns
        self.adjudication = EvidenceAdjudication(frame, getattr(market, "daily", None)) if raw_adjudication else None
        self.evidence = {} if raw_adjudication else read_evidence(frame)
        self.integrated = integrated_evidence if mode == "research_v2" else None
        if self.integrated is not None and overlay is not None:
            raise ValueError("Use one independent settlement overlay at a time")
        self.legacy = read_legacy_consideration(legacy_terms) if mode == "research_v2" else {}
        legacy_cutoff = _date(policy.get("legacy_consideration_cutoff"))
        if legacy_cutoff is not None:
            self.legacy = {key: terms for key, terms in self.legacy.items() if key[1] <= legacy_cutoff}
        self.history_engine = validation_engine
        self.approved = {}
        for row in policy.get("approved_generic_estimates", ()):
            key = _event_key(row)
            if (key in self.approved or row.get("booking_date_verified") is not True
                    or row.get("consideration_unrecoverable") is not True
                    or not str(row.get("source", "")).strip()):
                raise ValueError(f"Invalid generic estimate approval {key}")
            self.approved[key] = row["source"]
        self.controls = {}
        for row in policy.get("event_controls", ()):
            key = _event_key(row)
            if key in self.controls or row["action"] not in {"withhold", "bank_write_down", "delayed_dp"}:
                raise ValueError(f"Invalid or duplicate event-specific settlement control {key}")
            if row["action"] != "withhold" and (
                not str(row.get("source", "")).strip() or _date(row.get("value_known_date")) is None
            ):
                raise ValueError(f"Event-specific valuation needs a dated source: {key}")
            self.controls[key] = row
        original = {
            (permno, self.calendar[plan.booked]): plan
            for permno, plans in self.market._events.items() for plan in plans if plan.booked is not None
        }
        evidence_keys = set(self.evidence) | (set(self.adjudication.groups) if self.adjudication else set())
        if self.integrated is not None:
            evidence_keys.update(self.integrated.groups)
        source_keys = set(original)
        if getattr(market, "events", None) is not None and evidence_keys:
            source_keys.update((int(permno), _date(booked)) for permno, booked in
                               market.events[["permno", "deldlydt"]].dropna().itertuples(index=False, name=None))
        if evidence_keys.difference(source_keys):
            raise ValueError("Settlement evidence does not match a dated original event")
        for key in self.approved:
            dated_terms = any(leg.known <= key[1] and leg.kind != "rights_payment"
                              for leg in self.evidence.get(key, ()))
            raw_terms = self.adjudication is not None and self.adjudication.has_visible_terms(key, key[1])
            integrated_terms = self.integrated is not None and key in self.integrated.groups
            if (key not in original or not original[key].estimate_eligible or dated_terms
                    or raw_terms or integrated_terms or key in self.controls):
                raise ValueError(f"Generic assumption is ineligible for this booking: {key}")

    def new_claim_book(self):
        return ClaimBook(self)

    def can_trade(self, permno, date):
        if not self.market.can_trade(permno, date):
            return False
        # Event-side marks and eligibility are distinct. A symbol's executable
        # prior close does not make it tradeable during a pending conversion.
        relevant = self._event_at(permno, date)
        if relevant is None:
            return True
        plan, key, control, _ = relevant
        if key is not None and date < key[1]:
            legal_effective = _date(control.get("effective_date"))
            return date < legal_effective if legal_effective is not None else date <= plan.effective_date
        return self._released_continuation(relevant, date)

    def _released_continuation(self, relevant, date):
        _, key, _, posting = relevant
        return posting is not None and any(
            leg.kind == "continuation" and leg.status == "verified" and leg.complete
            and leg.known <= date
            and leg.available is not None and leg.first_trade is not None
            and date >= max(posting, leg.available, leg.first_trade)
            for leg in (term.custody_as_of(date) for term in self.evidence.get(key, ()))
        )

    def observed_successor_return(self, permno, date, continuation):
        value = self.market.observed_mark_return(permno, date)
        if value is None:
            return None
        if continuation:
            return value
        result = self.market.realized(permno, date, estimate=None)
        return result.return_ if not result.terminal and result.reason == "ordinary" else None

    def _event_at(self, permno, date):
        for plan in reversed(self.market._events.get(int(permno), ())):
            if date < plan.effective_date:
                continue
            if plan.booked is None:
                return plan, None, None, None
            booked = self.calendar[plan.booked]
            key = int(permno), booked
            control = self.controls.get(key, {})
            policy_known = _date(control.get("value_known_date")) or booked
            source_known = plan.label_value_known_date or booked
            if self.mode == "research_v2" and control.get("action") == "bank_write_down":
                return plan, key, control, max(booked, policy_known)
            return plan, key, control, max(booked, policy_known, source_known)
        return None

    def _proxy_legs(self, plan, key):
        if key not in self.legacy:
            return ()
        cash_fraction, successor, source = self.legacy[key]
        _, booked = key
        legs = []
        if cash_fraction:
            legs.append(Leg("cash", "cash", cash_fraction, plan.effective_date, booked,
                            None, None, None, "research_terms", source, True, True, False))
        if successor is not None:
            legs.append(Leg("successor", "stock", 1 - cash_fraction, plan.effective_date, booked,
                            None, None, successor, "research_terms", source, True, True, False))
        return tuple(legs)

    def _allocated(self, legs, date, terminal):
        if not legs or not all(leg.complete for leg in legs):
            return ()
        if any(leg.kind == "extinguished" for leg in legs):
            if (len(legs) == 1 and legs[0].status == "verified" and terminal == -1
                    and legs[0].known <= date):
                return legs
            return ()
        if terminal == -1 or not math.isclose(sum(leg.fraction for leg in legs if leg.embedded), 1.0,
                                               rel_tol=0, abs_tol=1e-10):
            return ()
        if not legs_conserve_terminal(legs, terminal, observed_close=self.market.observed_close, date=date):
            return ()
        resolved = []
        for source_leg in legs:
            leg = source_leg.custody_as_of(date)
            strict = self.mode == "strict_v1"
            if strict and leg.status != "verified":
                return ()
            if leg.kind in RIGHTS and not leg.is_security:
                if not leg.nontransferable or strict:
                    return ()
                if leg.embedded and leg.fraction > 0:
                    resolved.append(replace(leg, assumption="allocated_private_right_value_only_at_booking"))
                    continue
                if leg.embedded or leg.fraction:
                    return ()
                resolved.append(replace(leg, assumption="zero_initial_nontransferable_right"))
                continue
            if leg.kind == "cash" or leg.is_security:
                if leg.is_security and not leg.embedded:
                    return ()
                available = leg.available or (None if strict else date)
                available = max(available, date) if available is not None else None
                assumption = "booking_date_custody_proxy" if not strict and leg.available is None else ""
                if leg.kind == "cash":
                    resolved.append(replace(leg, available=available, assumption=assumption))
                    continue
                first_trade = leg.first_trade if strict else (leg.first_trade or available)
                if not strict and leg.first_trade is None and not assumption:
                    assumption = "first_executable_close_proxy"
                anchor = self.market.observed_close(leg.successor, date) is not None or (
                    leg.anchor_price is not None and leg.known == date and leg.status == "verified"
                )
                if not anchor:
                    if strict or leg.kind in RIGHTS or leg.kind == "continuation":
                        return ()
                    # Apply only at conversion, from the sourced embedded leg
                    # valuation. No later return can select this disposition.
                    release = max(available, date, first_trade)
                    resolved.append(replace(leg, kind="cash", available=release,
                                            assumption="known_stock_leg_cash_proxy"))
                    continue
                resolved.append(replace(leg, available=available, first_trade=first_trade,
                                        assumption=assumption))
        return tuple(resolved)

    def _integrated_terminal(self, key, date, terminal, vendor_reference):
        rows, reason = self.integrated.allocate(key, date, terminal, observed_close=self.market.observed_close)
        if not rows:
            return None, reason or "integrated_economic_evidence_incomplete"
        if any(row["kind"] == "fractional_cash" for row in rows):
            return None, "integrated_fractional_cash_cannot_duplicate_theoretical_shares"
        evidence = read_evidence(pd.DataFrame(rows))
        if set(evidence) != {key}:
            raise ValueError("Integrated allocation has a different event key")
        legs = evidence[key]
        if any(leg.known > date or leg.effective > date or not leg.complete or leg.status != "verified"
               for leg in legs):
            return None, "integrated_economic_evidence_not_known"
        sourced = tuple(leg.verified_terminal_return for leg in legs if leg.verified_terminal_return is not None)
        expected = terminal if terminal is not None else sourced[0] if sourced else None
        if expected is None or any(not math.isclose(value, expected, rel_tol=0,
                                                    abs_tol=self.market._return_tolerance) for value in sourced):
            return None, "integrated_terminal_value_unverified_or_conflicting"
        if vendor_reference is not None and not math.isclose(
                expected, vendor_reference, rel_tol=0, abs_tol=self.market._return_tolerance):
            return None, "integrated_terminal_value_unverified_or_conflicting"
        if expected == -1 and len(legs) == 1 and legs[0].kind == "extinguished":
            return PostedEvent(*key, -1, legs, "integrated_verified_extinguishment", value_known_date=date), ""

        amounts, predecessor_prices = [], set()
        for leg in legs:
            if leg.embedded:
                predecessor_prices.add(leg.predecessor_price)
            if leg.kind == "cash" and leg.embedded and leg.cash_per_predecessor_share is not None:
                amount = leg.cash_per_predecessor_share
            elif leg.is_security and leg.embedded and leg.exchange_ratio and leg.anchor_price:
                if leg.units_per_predecessor_share != leg.exchange_ratio:
                    return None, "integrated_successor_units_do_not_reconcile"
                # The provider's independently verified anchor is dated in its
                # allocation. Any observed market mark must agree with it.
                mark = self.market.observed_close(leg.successor, date)
                if mark is None and leg.known != date:
                    return None, "integrated_successor_anchor_missing"
                amount = leg.exchange_ratio * leg.anchor_price
            elif leg.kind in RIGHTS and leg.nontransferable and not leg.embedded and leg.fraction == 0:
                amount = 0.0
            else:
                return None, "integrated_economic_leg_unreconciled"
            amounts.append(amount)
        total = math.fsum(amounts)
        if (total <= 0 or len(predecessor_prices) != 1 or None in predecessor_prices
                or not math.isclose(math.fsum(leg.fraction for leg in legs if leg.embedded), 1,
                                    abs_tol=1e-10, rel_tol=0)
                or not legs_conserve_terminal(legs, expected, observed_close=self.market.observed_close, date=date)):
            return None, "integrated_native_terms_do_not_reconcile_to_vendor"
        predecessor_price = next(iter(predecessor_prices))
        resolved = tuple(replace(
            leg, integrated=True, fraction=amount / total,
            assumption=("theoretical_fractional_successor" if leg.is_security else
                        "zero_initial_nontransferable_right" if leg.kind in RIGHTS else ""),
        ) for leg, amount in zip(legs, amounts, strict=True))
        # Retain exact native units and amounts, without compounding rounded
        # CRSP returns or adding a second amount for the same stock rights.
        return PostedEvent(*key, total / predecessor_price - 1, resolved,
                           "integrated_reconciled_terminal_value", value_known_date=date,
                           vendor_reference_return=vendor_reference), ""

    def _exception(self, plan, key, control, terminal):
        action = control.get("action")
        if self.mode != "research_v2" or action not in {"bank_write_down", "delayed_dp"}:
            return None
        permno, booked = key
        source = control["source"]
        known = _date(control["value_known_date"])
        effective = _date(control.get("effective_date")) or plan.effective_date
        if action == "bank_write_down" and terminal is None:
            loss = -0.30 if self.scenario == "banks_minus_30" else -1.0
            # The remaining legal claim survives the write-down, even at zero.
            held = Leg("remaining_equity", "right", 1, effective, known, None, None,
                       None, "research_terms", source, True, False, True,
                       "unextinguished_bank_equity_write_down")
            return PostedEvent(permno, booked, loss, (held,), source, value_known_date=known)
        if action == "delayed_dp" and terminal is not None:
            held = Leg("same_common", "continuation", 1, effective, known, None, None,
                       permno, "research_terms", source, True, True, False,
                       "delayed_dp_valuation_only")
            return PostedEvent(permno, booked, terminal, (held,), source, value_known_date=known)
        return None

    def _dated_payments(self, key, legs):
        names = {leg.id for leg in legs if leg.kind in RIGHTS}
        return tuple(leg for leg in self.evidence.get(key, ()) if leg.kind == "rights_payment"
                     and leg.status == "verified" and leg.complete and leg.parent in names)

    def _generic_estimate(self, plan, key, date):
        source = self.approved.get(key)
        if self.mode != "research_v2" or source is None:
            return None
        loss = {"generic_minus_10": -0.10, "generic_minus_100": -1.0}.get(self.scenario, -0.30)
        permno, booked = key
        observed, _, dedicated = self.market._observations(permno, self.market._days[date])
        if not dedicated and np.isfinite(observed):
            loss = (1 + observed) * (1 + loss) - 1
        leg = Leg("estimated_value", "cash", 1, plan.effective_date, date, date, None, None,
                  "research_terms", source, True, True, False, "approved_generic_delisting_value_proxy")
        return PostedEvent(permno, booked, loss, (leg,), source, value_known_date=date)

    def _pending_mark(self, permno, date, key, control):
        # The supplier's booking-day DlyRet can already include the terminal
        # value. Only an independent predecessor mark before booking is safe.
        if date < key[1]:
            ordinary = self.market.observed_mark_return(permno, date)
            if ordinary is not None:
                return DailyOutcome(ordinary)
        if self.mode == "research_v2" and control.get("action") in {"bank_write_down", "delayed_dp"}:
            return DailyOutcome(0.0, reason="freeze_last_verified_close_until_value_known")
        reason = "pending_delisting_missing_market_mark" if date < key[1] else "pending_terminal_value_not_yet_known"
        return DailyOutcome(None, reason=reason)

    def _visible_legs(self, key, date):
        return tuple(leg for leg in self.evidence.get(key, ())
                     if leg.kind != "rights_payment" and max(leg.known, leg.effective) <= date)

    def _late_legs(self, position, date):
        key = position.event.permno, position.event.booked
        legs = self._visible_legs(key, date)
        if self.adjudication is not None and key in self.adjudication.groups:
            predecessor_price = next((leg.predecessor_price for leg in position.event.legs
                                      if leg.predecessor_price), None)
            raw = (*self.adjudication.late_rights(key, position.recognised, date, mode=self.mode,
                                                 predecessor_price=predecessor_price),
                   *self.adjudication.late_corrections(key, position.recognised, date, mode=self.mode))
            if len(raw):
                legs += read_evidence(pd.DataFrame(raw))[key]
        return tuple(leg for leg in legs if leg.id not in position.recorded_legs)

    def resolve(self, permno, date, *, previously_posted=()):
        """Return an ordinary outcome or a complete, dated terminal event."""
        relevant = self._event_at(permno, date)
        if self.history_engine is not None and self.mode == "strict_v1" and (
                relevant is None or relevant[1] is None or (
                    relevant[3] <= relevant[1][1] and not relevant[0].requires_reference_date)):
            return self.history_engine.realized(permno, date, estimate=None), None
        if relevant is None:
            return self.market.realized(permno, date, estimate=None), None
        plan, key, control, posting_date = relevant
        if key is None:
            return DailyOutcome(None, True, reason="unverified_event_date"), None
        if date < posting_date:
            return self._pending_mark(permno, date, key, control), None
        if plan.outcome.reason == "conflicting_same_booking_event":
            return plan.outcome, None
        if key in previously_posted:
            if self._released_continuation(relevant, date):
                value = self.observed_successor_return(permno, date, True)
                return DailyOutcome(value, reason="observed_continuation"), None
            return DailyOutcome(None, True, reason="already_settled_predecessor"), None
        # The source may become observable after booking. Resolve only on or
        # after its dated close and never revise earlier unresolved NAV.
        source_known = plan.label_value_known_date or key[1]
        undated_reference = (plan.requires_reference_date and plan.label_value_known_date is None
                             and control.get("action") != "delayed_dp")
        terminal = plan.outcome.return_ if date >= source_known and not undated_reference else None
        if self.integrated is not None and key in self.integrated.groups:
            special = self._exception(plan, key, control, terminal)
            if special is not None:
                return plan.outcome, special
            integrated, reason = self._integrated_terminal(key, date, terminal, plan.outcome.return_)
            if integrated is not None:
                return plan.outcome, integrated
            return DailyOutcome(None, True, reason=reason), None
        independent = self._visible_legs(key, date)
        adjudicated = self.adjudication is not None and self.adjudication.has_visible_terms(key, date)
        if adjudicated and terminal is not None:
            allocations = self.adjudication.allocate(key, date, terminal, mode=self.mode)
            if allocations is not None:
                independent = read_evidence(allocations)[key]
        sourced_values = [leg.verified_terminal_return for leg in independent
                          if leg.verified_terminal_return is not None]
        if sourced_values:
            reference = terminal if terminal is not None else sourced_values[0]
            if any(not math.isclose(value, reference, rel_tol=0, abs_tol=self.market._return_tolerance)
                   for value in sourced_values):
                return DailyOutcome(None, True, reason="conflicting_visible_terminal_valuation"), None
        if terminal is None and sourced_values:
            terminal = sourced_values[0]
        if terminal is not None:
            candidates = independent
            if not candidates and not control and not adjudicated and self.mode == "research_v2":
                candidates = self._proxy_legs(plan, key)
            resolved = self._allocated(candidates, date, terminal)
            if resolved:
                source = "independently_reconciled_terminal" if sourced_values else plan.outcome.reason
                known_dates = [leg.known for leg in resolved if leg.embedded or leg.kind == "extinguished"]
                value_known = max(posting_date, *known_dates) if known_dates else posting_date
                return plan.outcome, PostedEvent(*key, terminal, resolved, source, value_known_date=value_known)
            if sourced_values and plan.outcome.return_ is None:
                return DailyOutcome(None, True, reason="unresolved_verified_value_allocation"), None
        event = self._exception(plan, key, control, terminal)
        if undated_reference and terminal is None and event is None:
            return DailyOutcome(None, True, reason="unverified_terminal_value_date"), None
        event = event or self._generic_estimate(plan, key, date)
        if event is not None:
            return plan.outcome, event
        return DailyOutcome(None, True, reason="unresolved_settlement_terms_or_valuation"), None


def formal_engine(market, policy, *, mode, scenario="base", overlay=None, legacy_terms=None,
                  validation_engine=None, integrated_evidence=None):
    return FormalSettlementEngine(market, policy, mode=mode, scenario=scenario, overlay=overlay,
                                  legacy_terms=legacy_terms, validation_engine=validation_engine,
                                  integrated_evidence=integrated_evidence)


class ClaimBook:
    """Amounts are determined by actual path value, including portfolio drift."""

    def __init__(self, engine):
        self.engine = engine
        self.active = []
        self.closed_rights = []
        self.posted = {}
        self.ledger = []

    def resolve(self, permno, date):
        return self.engine.resolve(permno, date, previously_posted=self.posted)

    @property
    def cash_receivable(self):
        return sum(claim.value for claim in self.active if claim.leg.kind == "cash")

    @property
    def locked_value(self):
        return sum(claim.value for claim in self.active if claim.leg.kind != "cash")

    def _record(self, claim, leg, date, signal, action, before, after, cash, nav, verified):
        predecessor_units = claim.principal / leg.predecessor_price if leg.predecessor_price else None
        self.ledger.append(dict(
            date=date, signal_date=signal, permno=claim.event.permno, booked_date=claim.event.booked,
            leg_id=leg.id, kind=leg.kind, action=action, value_before=before, value_after=after,
            cash_flow=cash, successor_permno=leg.successor, effective_date=leg.effective,
            value_known_date=leg.known, terminal_value_known_date=claim.event.value_known_date,
            available_date=leg.available, first_trade_date=leg.first_trade,
            evidence_status=leg.status, source=leg.source, assumption=leg.assumption,
            evidence_available_date=leg.evidence_available, evidence_first_trade_date=leg.evidence_first_trade,
            exchange_ratio=leg.exchange_ratio, predecessor_units=predecessor_units,
            entitlement_units=(predecessor_units * leg.units_per_predecessor_share
                               if predecessor_units is not None and leg.units_per_predecessor_share is not None else None),
            contractual_cash_amount=(predecessor_units * leg.cash_per_predecessor_share
                                     if predecessor_units is not None and leg.cash_per_predecessor_share is not None else None),
            mode=self.engine.mode, scenario=self.engine.scenario,
            weight_before=claim.principal / nav if nav > 0 else np.nan, weight_verified=verified,
        ))

    def book(self, event, before, date, signal, nav, uncertain):
        key = event.permno, event.booked
        if key in self.posted:
            raise ArithmeticError(f"Terminal value may be booked only once: {key}")
        self.posted[key] = PostedPosition(event, before, date, uncertain, {leg.id for leg in event.legs})
        after = before * (1 + event.value_return)
        for leg in event.legs:
            value = after * leg.fraction
            claim = Claim(event, leg, value, before, date, uncertain)
            if leg.kind != "extinguished":
                self.active.append(claim)
            shown = leg.custody_as_of(date) if leg.integrated else leg
            self._record(claim, shown, date, signal, "book", 0.0, value, 0.0, nav, not uncertain)

    def _recognise_late_legs(self, date, signal, nav, verified):
        valid = True
        for position in self.posted.values():
            if position.recognised >= date:
                continue
            for term in self.engine._late_legs(position, date):
                position.recorded_legs.add(term.id)
                leg = term.custody_as_of(date)
                is_independent_right = (leg.kind in RIGHTS and leg.nontransferable and leg.complete
                                        and not leg.embedded and leg.fraction == 0)
                if is_independent_right and self.engine.mode == "research_v2":
                    leg = replace(leg, assumption="zero_initial_nontransferable_right")
                    claim = Claim(position.event, leg, 0.0, position.principal, date, position.uncertain)
                    self.active.append(claim)
                    self._record(claim, leg, date, signal, "right_disclosed", 0.0, 0.0, 0.0,
                                 nav, verified and not claim.uncertain)
                    continue
                claim = Claim(position.event, leg, 0.0, position.principal, date, uncertain=True)
                action = "unresolved_new_right" if is_independent_right else "late_revised_terms_unresolved"
                if is_independent_right:
                    self.active.append(claim)
                # A correction is a new evidentiary conflict at this date; it
                # cannot retrospectively rewrite the economically posted event.
                valid = False
                self._record(claim, leg, date, signal, action, 0.0, 0.0, 0.0, nav, False)
        return valid

    def _refresh_custody(self, claim, date):
        # The disposition taken on contemporaneous research information is
        # irreversible. Newly learned dates clear only independently marked
        # claims which are still in custody, at or after disclosure.
        leg = claim.leg
        if leg.integrated:
            current = leg.custody_as_of(date)
            available = (max(current.available, leg.available_known, claim.recognised)
                         if current.available is not None else None)
            first_trade = (max(current.first_trade, leg.first_trade_known, claim.recognised)
                           if current.first_trade is not None else None)
            return replace(current, available=available, first_trade=first_trade)
        if leg.assumption or leg.available is not None and (not leg.is_security or leg.first_trade is not None):
            return leg
        key = claim.event.permno, claim.event.booked
        source = next((term for term in self.engine.evidence.get(key, ()) if term.id == leg.id), None)
        if source is None and self.engine.adjudication is not None:
            custody = self.engine.adjudication.custody_as_of(key, leg.id, date)
            if custody is not None:
                available, first_trade = custody
                source = replace(leg, available=available, first_trade=first_trade)
        if source is not None:
            current = source.custody_as_of(date)
            available, first_trade = current.available, current.first_trade
            claim.leg = replace(
                leg,
                available=leg.available or (max(available, date) if available is not None else None),
                first_trade=leg.first_trade or (max(first_trade, date) if first_trade is not None else None),
                evidence_available=current.evidence_available, evidence_first_trade=current.evidence_first_trade,
            )
        return claim.leg

    def _due_payments(self, claim, date):
        key = claim.event.permno, claim.event.booked
        payments = [term.custody_as_of(date) for term in self.engine._dated_payments(key, (claim.leg,))
                    if term.id not in claim.paid and term.id not in claim.conflicting_payments and term.known <= date]
        return sorted((term for term in payments if term.available is not None
                       and max(term.effective, term.available) <= date),
                      key=lambda term: (max(term.effective, term.available), term.full_discharge, term.id))

    def _verify_rights_cash(self, claim, payment):
        if payment.cash_per_predecessor_share is None:
            return payment
        anchor = next((leg.predecessor_price for leg in claim.event.legs if leg.predecessor_price is not None),
                      claim.leg.predecessor_price)
        stated = payment.predecessor_price
        tolerance = self.engine.market._return_tolerance
        if anchor is not None and stated is not None and not math.isclose(stated, anchor, rel_tol=tolerance):
            return None
        price = anchor if anchor is not None else stated
        if price is None or not math.isclose(payment.fraction, payment.cash_per_predecessor_share / price,
                                             rel_tol=0, abs_tol=tolerance):
            return None
        return replace(payment, predecessor_price=price)

    def _post_rights_payments(self, claim, due, date, signal, nav, verified, *, closed=False):
        cash_rows = []
        valid = True
        for payment in due:
            if closed:
                claim.paid.add(payment.id)
                self._record(claim, payment, date, signal, "post_discharge_payment_rejected",
                             0.0, 0.0, 0.0, nav, False)
                continue
            checked = self._verify_rights_cash(claim, payment)
            if checked is None:
                claim.conflicting_payments.add(payment.id)
                valid, claim.uncertain = False, True
                self._record(claim, payment, date, signal, "conflicting_rights_payment_amount",
                             claim.value, claim.value, 0.0, nav, False)
                continue
            payment = checked
            claim.paid.add(payment.id)
            economic_key = (("receipt", payment.payment_reference) if payment.payment_reference else
                            ("terms", payment.effective, payment.available, payment.fraction, payment.full_discharge))
            if economic_key in claim.paid_facts:
                self._record(claim, payment, date, signal, "duplicate_rights_payment_rejected",
                             0.0, 0.0, 0.0, nav, False)
                continue
            claim.paid_facts.add(economic_key)
            value = claim.principal * payment.fraction
            previous_right_mark = claim.value if payment.full_discharge else 0.0
            if payment.full_discharge:
                closed, claim.value = True, 0.0
            self._record(claim, payment, date, signal, "actual_rights_payment",
                         previous_right_mark, 0.0, value, nav, verified and not claim.uncertain)
            cash_rows.append((claim.event.permno, value, claim.uncertain, payment.available,
                              "actual_rights_payment"))
        return closed, cash_rows, valid

    def advance(self, date, signal, nav, verified, *, new=False):
        """Recognize available cash and independently mark pending security legs."""
        keep, released, valid, cash_rows = [], [], True, []
        if not new:
            valid = self._recognise_late_legs(date, signal, nav, verified)
            for closed in self.closed_rights:
                due = self._due_payments(closed, date)
                self._post_rights_payments(closed, due, date, signal, nav, verified, closed=True)
        for claim in self.active:
            if (claim.recognised == date) != new:
                keep.append(claim)
                continue
            event, before = claim.event, claim.value
            leg = self._refresh_custody(claim, date)
            if leg.kind == "cash" and leg.available is not None and date >= leg.available:
                action = "cash_proxy_released" if leg.assumption and not leg.integrated else "actual_cash_released"
                self._record(claim, leg, date, signal, action, before, 0.0, before, nav, verified)
                cash_rows.append((event.permno, before, claim.uncertain, leg.available, action))
                continue
            if leg.is_security:
                continuation = leg.kind == "continuation"
                if date > claim.recognised:
                    value_return = self.engine.observed_successor_return(leg.successor, date, continuation)
                    if value_return is None:
                        valid, claim.uncertain = False, True
                        self._record(claim, leg, date, signal, "unresolved_successor_mark", before, before,
                                     0.0, nav, False)
                        keep.append(claim)
                        continue
                    claim.value *= 1 + value_return
                    self._record(claim, leg, date, signal, "successor_mark", before, claim.value,
                                 0.0, nav, verified and not claim.uncertain)
                if (claim.value > 0 and leg.available is not None and leg.first_trade is not None
                        and date >= max(leg.available, leg.first_trade)
                        and self.engine.can_trade(leg.successor, date)):
                    released.append((leg.successor, claim.value, claim.uncertain))
                    self._record(claim, leg, date, signal, "stock_released", claim.value, 0.0,
                                 0.0, nav, verified and not claim.uncertain)
                    continue
            if leg.kind in RIGHTS:
                due = self._due_payments(claim, date)
                needs_residual_mark = claim.value > 0 and (
                    (date > claim.recognised and leg.assumption == "allocated_private_right_value_only_at_booking")
                    or bool(due)
                )
                closed, paid, valid_payments = self._post_rights_payments(claim, due, date, signal, nav, verified)
                valid = valid and valid_payments
                cash_rows.extend(paid)
                if closed:
                    self.closed_rights.append(claim)
                    continue
                if needs_residual_mark:
                    # Keep the legal right open. Its original mark has expired
                    # and cannot be added to the proceeds of a partial receipt.
                    expired, claim.value = claim.value, 0.0
                    valid, claim.uncertain = False, True
                    self._record(claim, leg, date, signal, "unresolved_right_mark", expired, 0.0, 0.0, nav, False)
            keep.append(claim)
        self.active = keep
        return cash_rows, released, valid
