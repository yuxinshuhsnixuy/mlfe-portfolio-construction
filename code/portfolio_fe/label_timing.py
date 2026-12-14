"""Apply the source-verified timing exception documented in Master Plan v0.4."""

import pandas as pd


def apply_label_timing_correction(panel: pd.DataFrame, events: pd.DataFrame) -> dict | None:
    """Update the evidence availability dates for the First Republic event."""
    permno = 12448
    signal = pd.Timestamp("2023-03-31")
    booked = pd.Timestamp("2023-05-01")
    available = pd.Timestamp("2023-05-03")
    month = panel.signal_date.eq(signal)
    target = month & panel.permno.eq(permno)
    if not target.any():
        return None

    expected_event = (
        events.permno.eq(permno)
        & events.delistingdt.eq(pd.Timestamp("2023-04-28"))
        & events.deldlydt.eq(booked)
        & events.delpaymenttype.eq("PRCF")
        & events.delret.eq(-0.904843)
    )
    if "delnextdt" in events:
        expected_event &= events.delnextdt.eq(available)
    if expected_event.sum() != 1:
        raise ValueError("The reviewed PERMNO 12448 delisting event no longer matches the handoff.")

    ranked = month & panel.eligible & panel.target_rank.notna()
    # The general PRCF rule may already have enforced the reviewed availability dates.
    old_label_date = panel.loc[target, "label_known_date"]
    old_rank_date = panel.loc[ranked, "rank_known_date"]
    needs_update = old_label_date.eq(booked).all() and old_rank_date.eq(booked).all()
    already_correct = old_label_date.eq(available).all() and old_rank_date.eq(available).all()
    if (
        target.sum() != 1
        or not ranked.loc[target].all()
        or not panel.loc[target, "exit_date"].eq(booked).all()
        or not (needs_update or already_correct)
        or ranked.sum() != 501
    ):
        raise ValueError("The reviewed PERMNO 12448 label or March 2023 rank cohort changed.")

    panel.loc[target, "label_known_date"] = available
    panel.loc[ranked, "rank_known_date"] = panel.loc[ranked, "label_known_date"].max()
    return {
        "permno": permno,
        "signal_date": signal,
        "exit_date": booked,
        "prior_label_known_date": booked,
        "label_known_date": available,
        "label_rows_updated": int(needs_update),
        "rank_rows_updated": int(ranked.sum()) if needs_update else 0,
        "evidence": "Master Plan v0.4, PERMNO 12448 OTC reference price",
    }
