"""Adapt Phase 14C evidence to allocations after contemporaneous value checks."""

import math

import numpy as np
import pandas as pd


CASH = {"cash", "fractional_cash"}
SECURITIES = {"successor_equity", "successor_listed_security"}
RIGHTS = {"non_tradeable_CVR": "cvr", "non_transferable_DAP": "dap"}
CASH_UNITS = {"usd_per_predecessor_share", "usd per old common share"}
SHARE_UNITS = {
    "successor_shares_per_predecessor_share", "azn u.s. ads per old common share",
    "cp common shares per old common share",
}
EMBEDDED_RIGHT_TERMS = {"allocate_once_from_embedded_terminal_value", "embedded_in_terminal",
                        "verified_embedded_private_right"}
FIELDS = {
    "event_id", "permno", "booking_date", "legal_effective_date", "consideration_leg_id",
    "consideration_type", "cash_per_share", "exchange_ratio", "successor_permno", "currency", "unit",
    "value_known_date", "actual_available_date", "first_executable_date", "evidence_source",
    "evidence_reference", "strict_eligible", "research_proxy_eligible",
}


def _flag(column):
    values = column.astype(str).str.lower()
    if not values.isin(("true", "false")).all():
        raise ValueError("Phase 14C evidence has an invalid eligibility flag")
    return values.eq("true")


def _date(value):
    if pd.isna(value) or value == "":
        return None
    result = pd.Timestamp(value)
    if result.tz is not None or result != result.normalize():
        raise ValueError("Evidence dates must be timezone-free calendar dates")
    return result


def _as_positive(value):
    if pd.isna(value) or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) and result > 0 else None


def _security_id(value):
    number = _as_positive(value)
    if number is None or not number.is_integer():
        raise ValueError("Evidence successor PERMNO must be a positive integer")
    return int(number)


def _candidate(row, mode):
    return row.strict_eligible if mode == "strict_v1" else row.research_proxy_eligible


class EvidenceAdjudication:
    """Incomplete adjudications block legacy migration for the exact event key."""

    def __init__(self, frame, daily=None):
        if missing := FIELDS.difference(frame.columns):
            raise ValueError(f"Phase 14C evidence missing columns: {sorted(missing)}")
        frame = frame.copy()
        permno = pd.to_numeric(frame.permno, errors="raise")
        if not (permno.gt(0) & permno.mod(1).eq(0)).all():
            raise ValueError("Phase 14C evidence has an invalid PERMNO")
        frame["permno"] = permno.astype("int64")
        frame["booking_date"] = pd.to_datetime(frame.booking_date, format="%Y-%m-%d", errors="raise")
        expected = frame.permno.astype(str) + "_" + frame.booking_date.dt.strftime("%Y-%m-%d")
        label_columns = ["consideration_leg_id", "evidence_source", "evidence_reference"]
        blanks = frame[label_columns].fillna("").apply(lambda values: values.astype(str).str.strip().eq(""))
        if (not frame.event_id.eq(expected).all() or blanks.any().any()
                or frame.duplicated(["event_id", "consideration_leg_id"]).any()):
            raise ValueError("Phase 14C evidence must carry unique, sourced and exact event-leg keys")
        for column in ("strict_eligible", "research_proxy_eligible"):
            frame[column] = _flag(frame[column])
        has_successor = frame.successor_permno.notna() & frame.successor_permno.ne("")
        frame["successor_permno"] = frame.successor_permno.map(
            lambda value: None if pd.isna(value) or value == "" else _security_id(value),
        )
        if frame.loc[has_successor, "successor_permno"].eq(frame.loc[has_successor, "permno"]).any():
            raise ValueError("A successor leg cannot deliver the predecessor security")
        self.groups = {key: tuple(rows.itertuples(index=False)) for key, rows in
                       frame.groupby(["permno", "booking_date"], sort=False)}
        # This retains only the original local market reference. Price
        # verification is performed on the implicated security at exposure.
        self.daily = daily
        self.price_cache = {}

    def _closes(self, permno, *, executable):
        if self.daily is None:
            return pd.Series([], dtype=float)
        cache_key = permno, executable
        if cache_key not in self.price_cache:
            rows = self.daily.loc[self.daily.permno.eq(permno),
                                  ["date", "close_usd", "price_flag", "trading_status", "delist_flag"]]
            observed = rows.price_flag.eq("TR") & rows.delist_flag.ne("Y")
            if executable:
                observed &= rows.trading_status.eq("A")
            positive = np.isfinite(rows.close_usd) & rows.close_usd.gt(0)
            self.price_cache[cache_key] = rows.loc[observed & positive].set_index("date").close_usd.sort_index()
        return self.price_cache[cache_key]

    def _leg(self, row, key, date, *, mode, successor=None, ratio=None, anchor=None, cash=None):
        """Crosswalk the evidence without inferring units or dates from row order."""
        permno, booked = key
        kind = row.consideration_type
        unit = str(row.unit).strip().casefold()
        return dict(
            permno=permno, booked_date=booked, leg_id=row.consideration_leg_id,
            kind=RIGHTS.get(kind, "ads" if unit == "azn u.s. ads per old common share"
                            else "stock" if kind in SECURITIES else "cash"),
            effective_date=_date(row.legal_effective_date), value_known_date=_date(row.value_known_date) or date,
            available_date=_date(row.actual_available_date), first_trade_date=_date(row.first_executable_date),
            available_known_date=_date(getattr(row, "actual_available_known_date", None)),
            first_trade_known_date=_date(getattr(row, "first_executable_known_date", None)),
            successor_permno=successor, evidence_status="verified" if mode == "strict_v1" else "research_terms",
            source=f"{row.evidence_source}; {row.evidence_reference}", allocation_complete=True,
            embedded_in_terminal=kind not in RIGHTS, nontransferable=kind in RIGHTS,
            exchange_ratio=ratio if successor is not None else None,
            anchor_price=anchor, cash_per_predecessor_share=cash,
            units_per_predecessor_share=ratio,
        )

    @staticmethod
    def _embedded_right(row):
        return str(getattr(row, "terminal_value_treatment", "")).strip().casefold() in EMBEDDED_RIGHT_TERMS

    def _late_independent_right(self, row, booked):
        return (row.consideration_type in RIGHTS and _date(row.value_known_date) is not None
                and _date(row.value_known_date) > booked and not self._embedded_right(row))

    def late_rights(self, key, recognised, date, *, mode, predecessor_price=None):
        """Dated unembedded additions, only after a prior allocation reconciled."""
        result = []
        for row in self.groups.get(key, ()):
            known = _date(row.value_known_date)
            if (not self._late_independent_right(row, recognised) or known > date or not _candidate(row, mode)
                    or _date(row.legal_effective_date) is None or _date(row.legal_effective_date) > date):
                continue
            ratio = _as_positive(row.exchange_ratio)
            if ratio is None:
                continue
            leg = self._leg(row, key, date, mode=mode, ratio=ratio)
            result.append(dict(leg, fraction=0.0, predecessor_price=predecessor_price))
        return tuple(result)

    def late_corrections(self, key, recognised, date, *, mode):
        """Surface newly visible terms that cannot amend a prior booking."""
        additions = {leg["leg_id"] for leg in self.late_rights(key, recognised, date, mode=mode)}
        result = []
        for row in self.groups.get(key, ()):
            known = _date(row.value_known_date)
            effective = _date(row.legal_effective_date)
            if (known is None or not recognised < known <= date
                    or (effective is not None and effective > date)
                    or row.consideration_leg_id in additions):
                continue
            context = self._leg(row, key, date, mode=mode)
            result.append(dict(context, kind="right", fraction=0.0, allocation_complete=False,
                               embedded_in_terminal=True, nontransferable=False,
                               effective_date=effective or key[1], available_date=None, first_trade_date=None))
        return tuple(result)

    def visible_rows(self, key, date):
        # Missing timestamps remain unresolved rather than omitted. Explicitly
        # later disclosures cannot veto a fully reconciled contemporaneous base.
        return tuple(row for row in self.groups.get(key, ()) if (
            _date(row.value_known_date) is None or _date(row.value_known_date) <= date
        ))

    def has_visible_terms(self, key, date):
        return bool(self.visible_rows(key, date))

    def custody_as_of(self, key, leg_id, date):
        """Return independently supplied custody facts visible at a later close."""
        for row in self.groups.get(key, ()):
            if row.consideration_leg_id != leg_id:
                continue
            known = _date(row.value_known_date)
            cash_known = _date(getattr(row, "actual_available_known_date", None)) or known
            trade_known = _date(getattr(row, "first_executable_known_date", None)) or known
            return (
                _date(row.actual_available_date) if cash_known is not None and cash_known <= date else None,
                _date(row.first_executable_date) if trade_known is not None and trade_known <= date else None,
            )
        return None

    def allocate(self, key, date, terminal, *, mode):
        """Check USD per-share consideration against the embedded terminal value."""
        if terminal in (None, -1) or key not in self.groups:
            return None
        rows = self.visible_rows(key, date)
        if not rows or not all(_candidate(row, mode) for row in rows):
            return None
        if any(row.consideration_type not in CASH | SECURITIES | RIGHTS.keys() for row in rows):
            # Includes alternative elections and unverified fractional cash.
            return None
        permno, booked = key
        ledger = []
        effective_dates = set()
        amounts = []
        for row in rows:
            kind = row.consideration_type
            effective = _date(row.legal_effective_date)
            known = _date(row.value_known_date)
            if effective is None or effective > date or (known is not None and known > date):
                return None
            effective_dates.add(effective)
            successor = None
            ratio = None
            anchor = None
            cash_per_share = None
            unit = str(row.unit).strip().casefold()
            currency = "" if pd.isna(row.currency) else str(row.currency).strip().upper()
            if kind in CASH:
                cash_per_share = amount = _as_positive(row.cash_per_share)
                if currency != "USD" or unit not in CASH_UNITS or known is None:
                    return None
                if kind == "fractional_cash":
                    # An account-specific cash-in-lieu rule is not a stated
                    # amount per predecessor share. Do not round model shares.
                    if getattr(row, "terminal_value_treatment", "") != "verified_embedded_fractional_cash_per_predecessor_share":
                        return None
                if not pd.isna(row.cash_per_share) and row.cash_per_share != "" and float(row.cash_per_share) == 0:
                    cash_per_share = amount = 0.0
            elif kind in SECURITIES:
                if (pd.isna(row.successor_permno) or row.successor_permno == "" or known is None
                        or unit not in SHARE_UNITS
                        or currency not in ("", "USD")):
                    return None
                successor = _security_id(row.successor_permno)
                ratio = _as_positive(row.exchange_ratio)
                closes = self._closes(successor, executable=False)
                if _as_positive(closes.get(booked)) is None:
                    # A quote observed on a later session cannot stand in for
                    # the missing base of the vendor booking's stock value.
                    return None
                anchor = _as_positive(closes.get(date))
                if anchor is None or ratio is None:
                    return None
                amount = ratio * anchor
            else:
                ratio = _as_positive(row.exchange_ratio)
                if mode == "strict_v1" or ratio is None or self._embedded_right(row):
                    return None
                # The reconciliation below must independently account for the
                # full booked value using the priced legs before this zero is used.
                amount = 0.0
            if amount is None:
                return None
            amounts.append(amount)
            ledger.append(self._leg(row, key, date, mode=mode, successor=successor,
                                    ratio=ratio, anchor=anchor, cash=cash_per_share))
        if len(effective_dates) != 1 or not any(amounts):
            return None
        predecessor = self._closes(permno, executable=True)
        if predecessor.empty:
            return None
        effective = next(iter(effective_dates))
        predecessor = predecessor.loc[(predecessor.index < booked) & (predecessor.index <= effective)]
        if predecessor.empty:
            return None
        total = sum(amounts)
        predecessor_price = float(predecessor.iloc[-1])
        terminal_value = predecessor_price * (1 + terminal)
        if not math.isclose(total, terminal_value, rel_tol=0.00005, abs_tol=0.01):
            return None
        for row, amount in zip(ledger, amounts, strict=True):
            row["fraction"] = amount / total
            row["predecessor_price"] = predecessor_price
        return pd.DataFrame(ledger)
