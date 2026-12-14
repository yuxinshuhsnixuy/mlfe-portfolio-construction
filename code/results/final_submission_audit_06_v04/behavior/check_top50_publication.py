"""Probe consistency of the strict Top50 staging result with synthetic data only."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from results.oos_engineered_top50_replay_candidate_v04 import replay as entry
from results.oos_engineered_top50_replay_candidate_v04.test_top50_replay import (
    SyntheticMarket, predictions_for, schedule_for,
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    schedule = schedule_for(3)
    forecasts, pool = predictions_for(schedule)
    market = SyntheticMarket(schedule)
    output = entry.RELEASE_DIR / "synthetic_top50_publish_check_06"
    relative = Path("runs/E1/5bps/base/monthly.csv")
    with TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        forecast = root / "forecast.csv"
        forecasts.to_csv(forecast, index=False)
        binding = {name + "_sha256": sha256(name.encode()).hexdigest() for name in ("market", "settlement", "policy")}
        binding["predictions_sha256"] = digest(forecast)
        control_root = root / "synthetic_control"
        raw = {}
        for _, model in entry.PAIRS:
            for fee in entry.FEES:
                folder = control_root / "runs" / model / f"{fee}bps" / "base"
                folder.mkdir(parents=True)
                monthly = folder / "monthly.csv"
                schedule.assign(nav_valid=True, entry_nav=1.0, exit_nav=1.0, net_return=0.0, cost=0.0,
                                turnover_half=0.0).to_csv(monthly, index=False)
                raw[model, fee] = {"artifact_sha256": {"monthly.csv": digest(monthly)},
                                   "audit": {"first_unverified_date": None}}
        context = ({"e_predictions": forecast}, pool, schedule, root, {}, {}, root, control_root, raw)
        review = entry.CANDIDATE_DIR / "reviews" / "synthetic.json"
        approval = entry.CANDIDATE_DIR / "approvals" / "synthetic.json"
        for target in (review, approval):
            (root / target.parent).mkdir(parents=True, exist_ok=True)
        (root / review).write_text(json.dumps(entry.expected_record("review_engineered_top50_equal_replay", "06", "passed",
                                                                 binding)), encoding="utf-8")
        record = entry.expected_record("authorize_engineered_top50_equal_replay", "01", "active", binding)
        record.update(actions=["replay_equal"], approval_id="synthetic-only", output_dir=output.as_posix(),
                      review_sha256=digest(root / review))
        (root / approval).write_text(json.dumps(record), encoding="utf-8")
        stages = []
        changes = {}
        replay = entry.replay_ledgers
        compare = entry.compare_ledgers

        def track_stage(staging, *args):
            stages.append(staging)
            return replay(staging, *args)

        def change_after_pairing(*args):
            result = compare(*args)
            staged = stages[0] / relative
            data = pd.read_csv(staged, float_precision="round_trip")
            changes["original_sha256"] = digest(staged)
            changes["original_monthly_return"] = float(data.loc[0, "net_return"])
            data.loc[0, "net_return"] = 0.2345
            data.to_csv(staged, index=False)
            changes["changed_sha256"] = digest(staged)
            return result

        with (
            patch.object(entry, "specification", return_value=({"output_dir": output.as_posix()}, "synthetic")),
            patch.object(entry, "_audit", return_value=(binding, context)),
            patch.object(entry, "load_market", return_value=market),
            patch.object(entry, "_checked_bundle", return_value=market),
            patch.object(entry, "add_successor_history", return_value=market),
            patch.object(entry, "load_bound_events", return_value={}),
            patch.object(entry, "formal_engine", return_value=market),
            patch.object(entry, "replay_ledgers", side_effect=track_stage),
            patch.object(entry, "compare_ledgers", side_effect=change_after_pairing),
        ):
            try:
                entry.execute(root, output=output, approval=approval, approval_sha256=digest(root / approval), review=review)
            except ValueError as error:
                if not changes:
                    raise
                assert not (root / output).exists() and not any(stage.exists() for stage in stages)
                return {"status": "rejected", "reason": str(error), **changes}
        destination = root / output
        current = digest(destination / relative)
        root_claim = json.loads((destination / "manifest.json").read_bytes())["artifact_sha256"][relative.as_posix()]
        path_claim = json.loads((destination / relative.parent / "manifest.json").read_bytes())["artifact_sha256"]["monthly.csv"]
        assert current == root_claim == changes["changed_sha256"] != path_claim == changes["original_sha256"]
        compared = pd.read_csv(destination / "paired_top50_monthly.csv", float_precision="round_trip")
        first = compared.loc[compared.engineered_model.eq("E1") & compared.fee_bps.eq(5)].iloc[0]
        assert first.engineered_net_return == changes["original_monthly_return"]
        published = pd.read_csv(destination / relative).loc[0, "net_return"]
        return {"status": "inconsistent_synthetic_staging_published", "artifact": relative.as_posix(),
                "adjusted_monthly_return": float(published), "paired_monthly_return": float(first.engineered_net_return),
                "root_manifest_sha256_for_monthly": root_claim, "path_manifest_sha256_for_monthly": path_claim}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
