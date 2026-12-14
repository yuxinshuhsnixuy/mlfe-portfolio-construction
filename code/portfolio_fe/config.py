"""Study dates, execution settings, and the frozen experiment matrix."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

import pandas as pd


@dataclass(frozen=True)
class StudyConfig:
    train_start: str = "2006-01"
    initial_train_end: str = "2015-11"
    validation_start: str = "2016-01"
    validation_end: str = "2019-11"
    test_start: str = "2020-01"
    test_end: str = "2025-10"
    initial_fit_date: str = "2016-01-29"
    final_fit_date: str = "2020-01-31"
    seed: int = 42
    lightgbm_threads: int = 4
    candidate_budget: int = 8
    pca_variance: float = 0.90
    minimum_peers: int = 3
    winsor_limits: tuple[float, float] = (0.01, 0.99)
    valuation_max_age: int = 185
    top_n: int = 50
    cost_bps: tuple[float, ...] = (0, 5, 10, 25)
    main_cost_bps: float = 5
    fallback_delret: float = -0.30
    fallback_sensitivity: tuple[float, ...] = (-0.10, -1.00)
    hac_lags: int = 3
    annual_days: int = 252

    def __post_init__(self):
        months = [
            pd.Period(getattr(self, key), freq="M")
            for key in (
                "train_start", "initial_train_end", "validation_start",
                "validation_end", "test_start", "test_end",
            )
        ]
        start, initial_end, validate_start, validate_end, test_start, test_end = months
        if not start <= initial_end < validate_start <= validate_end < test_start <= test_end:
            raise ValueError("Training, validation, and test months must be chronological.")
        if not initial_end + 1 < validate_start or not validate_end + 1 < test_start:
            raise ValueError("Leave an embargo month before validation and test.")
        fit_months = tuple(
            pd.Timestamp(date).to_period("M")
            for date in (self.initial_fit_date, self.final_fit_date)
        )
        if fit_months != (validate_start, test_start):
            raise ValueError("Fit dates must be in the first validation and test months.")
        if self.candidate_budget != 8 or not 0 < self.pca_variance <= 1:
            raise ValueError("Expected eight candidates and a valid PCA variance threshold.")
        if not 0 <= self.winsor_limits[0] < self.winsor_limits[1] <= 1:
            raise ValueError("Invalid winsor quantiles.")
        if self.top_n < 1 or self.minimum_peers < 1 or self.lightgbm_threads < 1:
            raise ValueError("Top N, peer count, and thread count must be positive.")
        if self.valuation_max_age < 1 or self.annual_days < 1 or self.hac_lags < 0:
            raise ValueError("Invalid valuation age, annualization or HAC setting.")
        if any(not 0 <= cost < 10000 for cost in self.cost_bps) or self.main_cost_bps not in self.cost_bps:
            raise ValueError("Invalid execution cost grid.")
        if len(set(self.cost_bps)) != len(self.cost_bps) or 0 not in self.cost_bps:
            raise ValueError("Costs must be unique and include zero for gross replay.")
        if any(not -1 <= value <= 0 for value in (self.fallback_delret, *self.fallback_sensitivity)):
            raise ValueError("Fallback delisting scenarios must be between -100% and zero.")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("winsor_limits", "cost_bps", "fallback_sensitivity"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


def load_config(path: Path) -> StudyConfig:
    with path.open("rb") as file:
        return StudyConfig.from_dict(tomllib.load(file)["study"])


@dataclass(frozen=True)
class Experiment:
    model_kind: str
    pool: str = "full"
    pca: bool = False
    valuation: bool = False


EXPERIMENTS = {
    "M1": Experiment("ridge"),
    "M2": Experiment("lightgbm"),
    "M3": Experiment("ridge", pca=True),
    "M4": Experiment("lightgbm", pca=True),
    "M5": Experiment("random_forest"),
    "M6": Experiment("random_forest", pca=True),
    "V1": Experiment("ridge", pool="valuation"),
    "V2": Experiment("random_forest", pool="valuation"),
    "V3": Experiment("lightgbm", pool="valuation"),
    "V4": Experiment("ridge", pool="valuation", valuation=True),
    "V5": Experiment("random_forest", pool="valuation", valuation=True),
    "V6": Experiment("lightgbm", pool="valuation", valuation=True),
}
RAW_IDS = ("M1", "M2", "M5")


def assign_split(signal_date, config):
    months = signal_date.dt.to_period("M")
    split = pd.Series("embargo", index=signal_date.index, dtype="string")
    split.loc[months.between(config.train_start, config.initial_train_end)] = "train"
    split.loc[months.between(config.validation_start, config.validation_end)] = "validation"
    split.loc[months.between(config.test_start, config.test_end)] = "test"
    return split
