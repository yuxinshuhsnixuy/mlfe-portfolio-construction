"""Precommitted design for the independent Project 2 feature engineering experiment."""

from .factor_engineering_daily import DAILY_CANDIDATES
from .factor_engineering_transforms import DERIVED_CANDIDATES
from .features import FEATURES


NEW = (*DAILY_CANDIDATES, *DERIVED_CANDIDATES)
CANDIDATES = (*FEATURES, *NEW)
TRAIN_BLOCKS = (
    ("B1", "2006-01", "2008-06"), ("B2", "2008-07", "2010-12"),
    ("B3", "2011-01", "2013-06"), ("B4", "2013-07", "2015-11"),
)
CORE = {
    "medium_horizon_momentum": ("mom_6_1", "mom_3_1", "mom_12_1"),
    "short_term_reversal": ("rev_21d",),
    "idiosyncratic_risk": ("idio_vol_252d", "vol_252d"),
    "volatility_stress": ("vol_stress_21_252", "vol_63d"),
    "trading_activity": ("share_turnover_21d", "dollar_volume_size_resid", "avg_dollar_volume_21d"),
    "size": ("log_market_cap",),
    "market_risk": ("beta_252d",),
    "industry_relative": ("sector_mom_6_1_resid", "sector_mom_6_1", "sector_relative_6m"),
}
OPTIONAL = ("amihud_21d", "ma50_200_resid", "high52w_distance", "downside_vol_63d")
THRESHOLDS = {
    "coverage": 0.98, "min_monthly_coverage": 0.95, "max_abs_spearman": 0.75,
    "min_abs_partial_ic": 0.008, "min_abs_partial_t": 1.25,
    "min_aligned_blocks": 3, "max_optional": 3,
}
PARENT_MAP = {
    "rev_21d": ("mom_3m", "mom_6m"),
    "mom_3_1": ("mom_3m", "rev_21d"),
    "mom_6_1": ("mom_6m", "rev_21d"),
    "risk_adj_mom_6_1": ("mom_6_1", "vol_63d"),
    "residual_mom_6_1": ("mom_6_1", "beta_252d"),
    "amihud_21d": ("avg_dollar_volume_21d", "log_market_cap"),
    "share_turnover_21d": ("avg_dollar_volume_21d", "log_market_cap"),
    "abnormal_turnover": ("relative_volume", "share_turnover_21d"),
    "downside_vol_63d": ("vol_63d", "beta_252d", "idio_vol_252d"),
    "high52w_distance": ("mom_6m", "mom_12_1"),
    "log_market_cap": ("avg_dollar_volume_21d",),
    "vol_stress_21_252": ("vol_21d", "vol_252d"),
    "sector_mom_6_1": ("mom_6_1", "sector_relative_6m"),
    "sector_mom_6_1_resid": ("mom_6_1", "sector_relative_6m"),
    "ma50_200_resid": ("mom_6m", "ma20_60"),
    "dollar_volume_size_resid": ("log_market_cap", "share_turnover_21d"),
}
PAIRS = {
    "mom_3_1": "mom_3m", "mom_6_1": "mom_6m", "risk_adj_mom_6_1": "mom_6m",
    "residual_mom_6_1": "mom_6m", "vol_stress_21_252": "vol_21d",
    "share_turnover_21d": "avg_dollar_volume_21d", "dollar_volume_size_resid": "avg_dollar_volume_21d",
    "abnormal_turnover": "relative_volume", "sector_mom_6_1": "sector_relative_6m",
    "sector_mom_6_1_resid": "sector_relative_6m", "ma50_200_resid": "ma50_200", "downside_vol_63d": "vol_63d",
}
SENSITIVITY = ("mom_6_1", "vol_stress_21_252", "share_turnover_21d", "amihud_21d", "avg_dollar_volume_21d")
FORMULA_VERSION = "engineering-v04.1"


def protocol():
    return {
        "formula_version": FORMULA_VERSION, "daily_candidates": DAILY_CANDIDATES,
        "derived_candidates": DERIVED_CANDIDATES, "core_priority": CORE, "optional_priority": OPTIONAL,
        "thresholds": THRESHOLDS, "blocks": TRAIN_BLOCKS, "parent_map": PARENT_MAP, "paired_raw": PAIRS,
        "preprocessing_sensitivity": SENSITIVITY,
    }
