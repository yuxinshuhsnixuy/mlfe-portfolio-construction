"""Synthetic break diagnostics from sealed trade and settlement ledgers."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from portfolio_fe.replay_checkpoints import bind_path
from portfolio_fe.settlement_v2 import formal_engine
from pre_oos_audit.replay import run_path
from tests.test_settlement_policy_v2 import DAYS, POLICY, SCHEDULE, leg, sample

from .comparison import FEES, PAIRS, MonthlyLedger, compare_ledgers, load_ledger


class StopReasonTests(TestCase):
    def test_settlement_only_failure_is_retained_in_pair_summary(self):
        stock = {
            **leg("delayed_share", "stock", 1, successor=2), "predecessor_price": 10,
            "exchange_ratio": 0.8, "units_per_predecessor_share": 0.8, "anchor_price": 10,
        }

        class SyntheticEvidence:
            groups = {(1, DAYS[2]): [stock]}

            def allocate(self, key, date, terminal_return, *, observed_close):
                return self.groups[key], ""

        policy = {**POLICY, "integration_controls": {
            "decision": "2-T1-01-14FG", "activation": "reviewed_formal", "locked_terminal_value": True,
            "theoretical_fractional_shares": True,
        }}
        engine = formal_engine(sample(future_successor_missing=True), policy, mode="research_v2",
                               integrated_evidence=SyntheticEvidence())
        targets = SCHEDULE[["signal_date"]].assign(permno=[1, 3], target_weight=1.0)
        pins = {name: sha256(name.encode()).hexdigest() for name in
                ("predictions_sha256", "market_sha256", "settlement_sha256", "policy_sha256")}
        binding = bind_path(model_id="E1", training_scheme="fixed", weighting_scheme="equal", pool="full",
                            pool_keys=targets, schedule=SCHEDULE, targets=targets, fee_bps=0,
                            scenario="base", fallback=-0.30, request=pins, **pins)
        with TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "path"
            sealed = run_path(path, targets, SCHEDULE, engine, 0, "base", -0.30, binding=binding)
            ledger = load_ledger(path, sealed)
        self.assertEqual(ledger.first_unverified_date, DAYS[3].strftime("%Y-%m-%d"))
        self.assertEqual(ledger.first_unverified_reason, "unresolved_successor_mark")
        valid = MonthlyLedger(SCHEDULE.assign(net_return=0.0, cost=0.0, turnover_half=0.0,
                                             entry_nav=1.0, exit_nav=1.0, nav_valid=True))
        engineered = {(e, fee): valid for e, _ in PAIRS for fee in FEES}
        raw = {(r, fee): valid for _, r in PAIRS for fee in FEES}
        engineered["E1", 0] = ledger
        _, summary = compare_ledgers(engineered, raw, SCHEDULE)
        first = summary.loc[summary.engineered_model.eq("E1") & summary.fee_bps.eq(0)].iloc[0]
        self.assertEqual(first.common_months, 0)
        self.assertEqual(first.first_break_reason,
                         f"engineered:unverified_nav@{DAYS[3]:%Y-%m-%d}:unresolved_successor_mark")

    def test_same_day_direct_causes_are_combined_and_seal_is_enforced(self):
        date = "2019-09-03"
        files = {
            "monthly.csv": b"signal_date,entry_date,exit_date\n2019-08-29,2019-08-30,2019-09-06\n",
            "trades_and_events.csv": (
                b"date,kind,reason\n2019-09-02,unresolved_return,earlier_only\n"
                b"2019-09-03,unresolved_delisting,contract_event_missing\n2019-09-03,book,no_break\n"
            ),
            "settlement.csv": (
                b"date,action\n2019-09-02,unresolved_right_mark\n"
                b"2019-09-03,unresolved_successor_mark\n2019-09-03,duplicate_rights_payment_rejected\n"
            ),
        }
        sealed = {
            "audit": {"first_unverified_date": date},
            "artifact_sha256": {name: sha256(data).hexdigest() for name, data in files.items()},
        }
        with TemporaryDirectory() as directory:
            path = Path(directory).resolve()
            for name, data in files.items():
                (path / name).write_bytes(data)
            self.assertEqual(load_ledger(path, sealed).first_unverified_reason,
                             "contract_event_missing|unresolved_successor_mark")
            (path / "settlement.csv").write_bytes(files["settlement.csv"] + b"2019-09-03,unresolved_right_mark\n")
            with self.assertRaisesRegex(ValueError, "settlement.csv"):
                load_ledger(path, sealed)
