"""Compare each Buffer Zone path with its own sealed strict Top 50 path."""

import numpy as np
import pandas as pd

from portfolio_fe.oos_evaluation import _holding_grid, hac_t
from results.oos_engineered_top50_replay_candidate_v04.comparison import (
    FEES,
    PAIRS,
    _align_arm,
    _break_reason,
    _require,
)


MODELS = tuple(engineered for engineered, _ in PAIRS)
RETAIN_THRESHOLDS = (80, 60)
BASELINE_RETAIN_N = 50
PRIMARY_RETAIN_N = 80
PRIMARY_FEE_BPS = 5
MEASURES = {
    "net_return": "net",
    "gross_return": "gross",
    "cost": "cost",
    "cash_cost": "cash_cost",
    "half_turnover": "half_turnover",
}


def _window(calendar, arms, *, name):
    """Describe the opening certified prefix, including the reason it stops."""
    valid = pd.Series(True, index=calendar.index)
    for _, aligned, _ in arms:
        valid &= aligned.status.eq("ok")
    prefix = valid.cummin()
    certified = calendar.loc[prefix]
    first_break = calendar.loc[~prefix].head(1)
    reason = None
    if not first_break.empty:
        date = first_break.iloc[0].exit_date
        index = first_break.index[0]
        reason = "; ".join(
            _break_reason(label, aligned.loc[index, "status"], ledger, date)
            for label, aligned, ledger in arms
            if aligned.loc[index, "status"] != "ok"
        )
    return prefix, {
        "scheduled_months": len(calendar),
        f"{name}_months": len(certified),
        f"{name}_first_entry": certified.entry_date.min(),
        f"{name}_last_exit": certified.exit_date.max(),
        "first_break_signal_date": first_break.signal_date.min(),
        "first_break_entry_date": first_break.entry_date.min(),
        "first_break_exit_date": first_break.exit_date.min(),
        "first_break_reason": reason,
    }


def _coverage(calendar, role, model, retain_n, fee, aligned, ledger):
    _, window = _window(calendar, [(role, aligned, ledger)], name="certified")
    return {
        "model_id": model, "retain_n": retain_n, "fee_bps": fee, "path_role": role,
        "first_unverified_date": ledger.first_unverified_date,
        "first_unverified_reason": ledger.first_unverified_reason,
        **window,
    }


def _pair(calendar, model, retain_n, fee, buffer, baseline, buffer_zero, baseline_zero):
    alternative, alternative_ledger = buffer
    control, control_ledger = baseline
    common, window = _window(calendar, [
        ("buffer", alternative, alternative_ledger),
        ("baseline", control, control_ledger),
    ], name="common")
    gross_comparable = common & (
        buffer_zero.status.eq("ok") & baseline_zero.status.eq("ok")
    ).cummin()
    context = {
        "model_id": model, "retain_n": retain_n, "baseline_retain_n": BASELINE_RETAIN_N,
        "fee_bps": fee, "primary_comparison": retain_n == PRIMARY_RETAIN_N and fee == PRIMARY_FEE_BPS,
    }
    detail = calendar.assign(
        **context, common_month=common, gross_comparable=gross_comparable,
        buffer_status=alternative.status, baseline_status=control.status,
        buffer_gross_status=buffer_zero.status, baseline_gross_status=baseline_zero.status,
    )
    for value, suffix in MEASURES.items():
        if value == "gross_return":
            left = buffer_zero.net_return.where(gross_comparable)
            right = baseline_zero.net_return.where(gross_comparable)
        else:
            left = alternative[value].where(common)
            right = control[value].where(common)
        detail[f"buffer_{value}"] = left
        detail[f"baseline_{value}"] = right
        detail[f"{suffix}_difference"] = left - right

    prefix = detail.loc[common]
    gross_months = int(gross_comparable.sum())
    inference = hac_t(prefix.net_difference, prefix.signal_date, lags=3)
    row = {
        **context, **window, "gross_comparable_months": gross_months,
        **{field: inference[field] for field in (
            "hac_lags", "hac_se", "ci95_lower", "ci95_upper", "inference_status",
        )},
    }
    for value, suffix in MEASURES.items():
        # Report gross means only when both 0 bps companions span the fee comparison.
        usable = value != "gross_return" or gross_months == len(prefix)
        for field in (f"buffer_{value}", f"baseline_{value}", f"{suffix}_difference"):
            row[f"mean_{field}"] = prefix[field].mean() if usable else np.nan
    return detail, row


def compare_buffer_ledgers(buffer, baseline, schedule):
    """Return monthly pairs, pair summaries and separate certified path coverage."""
    calendar = _holding_grid(schedule)
    periods = pd.PeriodIndex(calendar.signal_date, freq="M")
    _require(periods.equals(pd.period_range(periods[0], periods[-1], freq="M")),
             "Nonconsecutive signal months in Buffer Zone execution calendar")
    required_buffer = {
        (model, retain_n, fee) for model in MODELS for retain_n in RETAIN_THRESHOLDS for fee in FEES
    }
    required_baseline = {(model, fee) for model in MODELS for fee in FEES}
    _require(set(buffer) == required_buffer and set(baseline) == required_baseline,
             "Buffer Zone comparison requires the full 24 Buffer and 12 strict paths")

    buffer_aligned = {key: _align_arm(ledger, calendar) for key, ledger in buffer.items()}
    baseline_aligned = {key: _align_arm(ledger, calendar) for key, ledger in baseline.items()}
    monthly, summaries, coverage = [], [], []
    for model in MODELS:
        for fee in FEES:
            baseline_key = model, fee
            control = baseline_aligned[baseline_key], baseline[baseline_key]
            coverage.append(_coverage(calendar, "baseline", model, BASELINE_RETAIN_N, fee, *control))
            for retain_n in RETAIN_THRESHOLDS:
                buffer_key = model, retain_n, fee
                alternative = buffer_aligned[buffer_key], buffer[buffer_key]
                coverage.append(_coverage(calendar, "buffer", model, retain_n, fee, *alternative))
                detail, summary = _pair(
                    calendar, model, retain_n, fee, alternative, control,
                    buffer_aligned[model, retain_n, 0], baseline_aligned[model, 0],
                )
                monthly.append(detail)
                summaries.append(summary)
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(coverage)
