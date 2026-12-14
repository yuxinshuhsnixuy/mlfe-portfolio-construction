"""Frozen grids, chronological model fitting, and prediction artifacts."""

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import logging
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .features import FEATURES
from .metrics import monthly_rank_ic
from .trade_calendar import validate_holding_intervals

if TYPE_CHECKING:
    from .config import StudyConfig

LOGGER = logging.getLogger(__name__)

MODEL_GRIDS = {
    "ridge": tuple(
        {"lambda": value} for value in (0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10)
    ),
    "random_forest": tuple(
        {"max_depth": depth, "min_samples_leaf": leaf, "max_features": fraction}
        for depth, leaf, fraction in product((5, 10), (200, 1000), (0.33, 0.67))
    ),
    "lightgbm": tuple(
        {"num_leaves": leaves, "min_child_samples": child, "n_estimators": trees}
        for leaves, child, trees in product((7, 15), (200, 1000), (100, 300))
    ),
}
PREDICTION_COLUMNS = [
    "model_id", "training_scheme", "signal_date", "permno", "prediction", "split", "fit_date"
]
MODEL_METADATA = {
    "permno", "signal_date", "entry_date", "exit_date", "eligible", "forward_return",
    "target_rank", "label_known_date", "rank_known_date", "split",
}
NON_FEATURE_COLUMNS = MODEL_METADATA | {
    "holding_return", "entry_executable", "exit_executable", "label_status",
    "prediction", "fit_date", "model_id", "training_scheme",
}
LABEL_DATES = ("label_known_date", "rank_known_date")
APPROVED_FEATURES = frozenset((*FEATURES,
    "bm_z", "ep_z", "ordinary_bm_z", "ordinary_ep_z", "snapshot_bm_z", "snapshot_ep_z", "snapshot_gp_z",
    "vol_stress_21_252", "sector_relative_6m_resid",
    "eng_mom_6_1", "eng_rev_21d", "eng_idio_vol_252d", "eng_vol_stress_21_252",
    "eng_share_turnover_21d", "eng_log_market_cap", "eng_beta_252d", "eng_sector_mom_6_1_resid",
))


@dataclass
class FitTrace:
    """One trace row per training window plus input-matrix diagnostics."""

    audit: list[dict] = field(default_factory=list)
    ridge: list[dict] = field(default_factory=list)
    pca: list[dict] = field(default_factory=list)
    loadings: list[dict] = field(default_factory=list)

    @property
    def fit_audit(self) -> pd.DataFrame:
        return pd.DataFrame(self.audit)

    @property
    def ridge_diagnostics(self) -> pd.DataFrame:
        return pd.DataFrame(self.ridge)

    @property
    def pca_diagnostics(self) -> pd.DataFrame:
        return pd.DataFrame(self.pca)

    @property
    def pca_loadings(self) -> pd.DataFrame:
        return pd.DataFrame(self.loadings)


@dataclass
class TuningResult(FitTrace):
    selected_params: dict = field(default_factory=dict)
    validation_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    validation_monthly: pd.DataFrame = field(default_factory=pd.DataFrame)
    validation_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    repeat_max_abs_diff: float | None = None
    ridge_coefficients: pd.DataFrame = field(default_factory=pd.DataFrame)
    tree_feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    estimator_parameters: list[dict] = field(default_factory=list)


@dataclass
class ModelResult(TuningResult):
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)


def make_estimator(kind: str, params: dict, n_rows: int, config: "StudyConfig"):
    """Fit-ready regressors with the same squared-error prediction target."""
    if kind == "ridge":
        return Ridge(alpha=n_rows * params["lambda"], fit_intercept=True, solver="cholesky")
    if kind == "random_forest":
        return RandomForestRegressor(
            **params, n_estimators=200, bootstrap=True, criterion="squared_error",
            random_state=config.seed, n_jobs=1,
        )
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            **params, learning_rate=0.03, reg_lambda=1, objective="regression_l2",
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
            random_state=config.seed, device_type="cpu", deterministic=True,
            force_col_wise=True, n_jobs=config.lightgbm_threads, verbosity=-1,
        )
    raise ValueError(f"Unknown model kind: {kind!r}")


def _validated_panel(
    panel: pd.DataFrame, features: tuple[str, ...], *, schedule=None, approved_features=None,
) -> pd.DataFrame:
    required = MODEL_METADATA - {"split"}
    allowed = APPROVED_FEATURES if approved_features is None else frozenset(approved_features)
    if not features or len(set(features)) != len(features) or set(features) - (allowed - NON_FEATURE_COLUMNS):
        raise ValueError("Use only unique feature columns from the approved model feature schema")
    missing = (required | set(features)) - set(panel.columns)
    if missing:
        raise ValueError(f"Model panel is missing columns: {sorted(missing)}")
    if panel[["signal_date", "permno", "eligible"]].isna().any().any():
        raise ValueError("Signal keys and signal-date eligibility may not be missing")
    if not pd.api.types.is_bool_dtype(panel["eligible"]):
        raise ValueError("eligible must use a boolean dtype")
    if panel.duplicated(["signal_date", "permno"]).any():
        raise ValueError("Model panel has duplicate signal_date, permno keys")
    validate_holding_intervals(panel, schedule)

    ordered = panel.sort_values(["signal_date", "permno"], ignore_index=True)
    if not np.isfinite(ordered.loc[ordered.eligible, list(features)].to_numpy(float)).all():
        raise ValueError("Eligible rows must have finite features before model fitting")
    return ordered


def _validate_ranked(panel: pd.DataFrame) -> None:
    ranked = panel.loc[panel.eligible & panel.target_rank.notna()]
    validate_holding_intervals(ranked)
    if ranked[list(LABEL_DATES) + ["exit_date"]].isna().any().any():
        raise ValueError("Ranked labels require both availability dates and the scheduled exit date")
    if not ranked.target_rank.between(0, 1).all() or not np.isfinite(
        ranked.forward_return.to_numpy(float)
    ).all():
        raise ValueError("Ranked rows require target ranks in [0, 1] and finite realized returns")
    if (ranked.label_known_date < ranked.exit_date).any():
        raise ValueError("A label cannot mature before its holding-period exit date")
    latest_in_month = ranked.groupby("signal_date").label_known_date.transform("max")
    if not ranked.rank_known_date.eq(latest_in_month).all():
        raise ValueError("A month's ranks must mature together at its latest ranked label date")


def _months(panel: pd.DataFrame) -> pd.Series:
    return panel.signal_date.dt.to_period("M")


def _sample_fingerprint(rows: pd.DataFrame) -> str:
    keys = pd.util.hash_pandas_object(rows[["signal_date", "permno"]], index=False)
    return sha256(keys.to_numpy(dtype="<u8").tobytes()).hexdigest()


def _refit_rows(
    panel: pd.DataFrame, start, end, fit_date: pd.Timestamp, model_id: str, phase: str,
    trace: FitTrace,
) -> pd.DataFrame:
    monthly = panel.loc[_months(panel).between(pd.Period(start, "M"), pd.Period(end, "M"))]
    _validate_ranked(monthly)
    candidates = monthly.loc[monthly.eligible & monthly.target_rank.notna()]
    mature = candidates.label_known_date.le(fit_date) & candidates.rank_known_date.le(fit_date)
    train = candidates.loc[mature]
    if train.empty:
        raise ValueError(f"{model_id} {phase}: no mature training labels available at {fit_date.date()}")
    if not (train.signal_date.lt(fit_date) & train.exit_date.le(fit_date)).all():
        raise ValueError(f"{model_id} {phase}: a holding interval extends beyond the fit cutoff")
    trace.audit.append({
        "model_id": model_id, "phase": phase, "fit_date": fit_date,
        "first_signal_date": train.signal_date.min(), "last_signal_date": train.signal_date.max(),
        "max_label_known_date": train.label_known_date.max(),
        "max_rank_known_date": train.rank_known_date.max(),
        "train_limit_month": str(end), "training_rows": len(train),
        "training_months": train.signal_date.nunique(),
        "excluded_ineligible_rows": int((~monthly.eligible).sum()),
        "excluded_missing_rank_rows": int((monthly.eligible & monthly.target_rank.isna()).sum()),
        "excluded_immature_rows": int((~mature).sum()),
        "excluded_immature_months": candidates.loc[~mature, "signal_date"].nunique(),
        "sample_sha256": _sample_fingerprint(train),
    })
    LOGGER.info("%s %s window at %s: %s", model_id, phase, fit_date.date(), trace.audit[-1])
    return train


@dataclass
class FeatureTransform:
    names: tuple[str, ...]
    pca: PCA | None = None
    n_retained: int = 0

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        values = rows.loc[:, list(self.names)]
        if self.pca is None:
            return values
        if rows.empty:
            components = np.empty((0, self.n_retained))
        else:
            components = self.pca.transform(values)[:, :self.n_retained]
        columns = [f"pc_{i:02d}" for i in range(1, self.n_retained + 1)]
        return pd.DataFrame(components, columns=columns, index=rows.index)


def _feature_transform(
    train: pd.DataFrame, features: tuple[str, ...], model_kind: str, use_pca: bool,
    variance: float, trace: FitTrace,
) -> tuple[FeatureTransform, pd.DataFrame]:
    meta = {key: trace.audit[-1][key] for key in ("model_id", "phase", "fit_date")}
    transform = FeatureTransform(features)
    if use_pca:
        x = train.loc[:, list(features)]
        if len(x) < 2 or not x.nunique().gt(1).any():
            raise ValueError(f"{meta['model_id']}: PCA requires nonzero training variance")
        pca = PCA(svd_solver="full", whiten=False).fit(x)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        # Use the first component count reaching the threshold, including exact equality.
        n = min(len(cumulative), int(np.searchsorted(cumulative, variance, side="left")) + 1)
        transform = FeatureTransform(features, pca, n)
        for index, ratio in enumerate(pca.explained_variance_ratio_):
            trace.pca.append({
                **meta, "component": index + 1, "retained": index < n, "n_retained": n,
                "input_dimensions": len(features), "explained_variance": pca.explained_variance_[index],
                "explained_variance_ratio": ratio, "cumulative_variance_ratio": cumulative[index],
            })
        for index, loading in enumerate(pca.components_[:n], start=1):
            for name, value in zip(features, loading, strict=True):
                trace.loadings.append({**meta, "component": index, "feature": name, "loading": value})

    x_train = transform.transform(train)
    if model_kind == "ridge":
        centered = x_train.to_numpy() - x_train.mean(axis=0).to_numpy()
        gram = centered.T @ centered / len(centered)
        eigenvalues = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
        LOGGER.info("%s %s centered X'X/N spectrum: %s", meta["model_id"], meta["phase"], eigenvalues)
        for index, value in enumerate(eigenvalues, start=1):
            for params in MODEL_GRIDS["ridge"]:
                penalty = params["lambda"]
                trace.ridge.append({
                    **meta, "direction": index, "eigenvalue": value, "lambda": penalty,
                    "alpha": len(train) * penalty, "shrinkage": value / (value + penalty),
                })
    return transform, x_train


def _predict(
    estimator, matrix: pd.DataFrame, rows: pd.DataFrame, model_id: str,
    fit_date: pd.Timestamp, split: str, scheme: str,
) -> pd.DataFrame:
    predictions = rows[["signal_date", "permno"]].copy()
    predictions["prediction"] = estimator.predict(matrix) if len(rows) else np.empty(0)
    if not np.isfinite(predictions.prediction).all():
        raise ValueError(f"{model_id} produced a nonfinite prediction for an eligible row")
    predictions["fit_date"] = fit_date
    predictions["model_id"] = model_id
    predictions["split"] = split
    predictions["training_scheme"] = scheme
    if (predictions.signal_date < fit_date).any():
        raise ValueError("A model cannot score a signal dated before it was fitted")
    return predictions[PREDICTION_COLUMNS].reset_index(drop=True)


def tune_experiment(
    panel: pd.DataFrame, *, model_id: str, model_kind: str, features,
    config: "StudyConfig", pca: bool = False, check_repeat: bool = False,
    capture_diagnostics: bool = False, approved_features=None,
) -> TuningResult:
    """Select hyperparameters from the common chronological validation slice."""
    features = tuple(features)
    initial_fit = pd.Timestamp(config.initial_fit_date)
    latest_scoring = pd.Timestamp(config.final_fit_date)

    # Validate only pretest rows. Test features and targets cannot affect selection.
    last_validation = pd.Period(config.validation_end, "M")
    history = _validated_panel(
        panel.loc[_months(panel).le(last_validation)], features, approved_features=approved_features,
    )
    trace = TuningResult()
    train = _refit_rows(
        history, config.train_start, config.initial_train_end, initial_fit, model_id, "initial", trace
    )
    validate = history.loc[
        _months(history).between(pd.Period(config.validation_start, "M"), last_validation)
    ]
    _validate_ranked(validate)
    rows = validate.loc[validate.eligible]
    if rows.empty:
        raise ValueError(f"{model_id}: no eligible validation rows")
    all_dates = validate.signal_date.unique()
    mature = rows.label_known_date.le(latest_scoring) & rows.rank_known_date.le(latest_scoring)
    labels = rows["forward_return"].where(mature).to_numpy()
    scoring_rows = rows.loc[np.isfinite(labels)]
    trace.audit[-1].update(
        validation_prediction_rows=len(rows),
        validation_scoring_rows=len(scoring_rows),
        validation_months=len(all_dates),
        validation_score_cutoff=latest_scoring,
        validation_max_label_known_date=scoring_rows.label_known_date.max(),
        validation_max_rank_known_date=scoring_rows.rank_known_date.max(),
        validation_sample_sha256=_sample_fingerprint(scoring_rows),
        validation_prediction_sample_sha256=_sample_fingerprint(rows),
        validation_rows_unavailable=int((rows.forward_return.notna() & ~mature).sum()),
    )

    transform, x_train = _feature_transform(
        train, features, model_kind, pca, config.pca_variance, trace
    )
    x_validation = transform.transform(rows)
    grid = MODEL_GRIDS[model_kind]
    if len(grid) != config.candidate_budget:
        raise ValueError("Each experiment must run the full frozen candidate budget")

    monthly = []
    trials = []
    predictions = []
    all_coefficients = []
    all_importances = []
    for number, params in enumerate(grid, start=1):
        estimator = make_estimator(model_kind, params, len(train), config)
        start = perf_counter()
        estimator.fit(x_train, train.target_rank.to_numpy())
        fit_seconds = perf_counter() - start
        predicted = _predict(estimator, x_validation, rows, model_id, initial_fit, "validation", "fixed")
        scored = predicted.assign(forward_return=labels)
        scores = monthly_rank_ic(scored, date_grid=all_dates)
        scores["candidate"] = number
        scores["selection_ic"] = scores.rank_ic.mask(scores.status.eq("constant_prediction"), 0.0)
        monthly.append(scores)
        predicted_count = int(scores.rank_ic.notna().sum())
        selection_count = int(scores.selection_ic.notna().sum())
        effective = scores.selection_ic.dropna()
        ic_std = effective.std(ddof=1)
        trial = {
            "model_id": model_id, "candidate": number, **params,
            "mean_rank_ic": effective.mean(), "rank_ic_std": ic_std,
            "icir": effective.mean() / ic_std if pd.notna(ic_std) and ic_std > 0 else np.nan,
            "positive_ic_ratio": float(effective.gt(0).mean()),
            "scoring_months": selection_count,
            "valid_rank_ic_months": predicted_count,
            "constant_prediction_months": int(scores.status.eq("constant_prediction").sum()),
            "missing_months": len(scores) - selection_count,
        }
        if capture_diagnostics:
            trial["fit_seconds"] = fit_seconds
            train_scored = train[["signal_date", "forward_return"]].assign(prediction=estimator.predict(x_train))
            train_monthly = monthly_rank_ic(train_scored)
            effective_training = train_monthly.rank_ic.mask(train_monthly.status.eq("constant_prediction"), 0.0)
            trial["training_mean_rank_ic"] = effective_training.mean()
            trial["training_scoring_months"] = int(effective_training.notna().sum())
            trace.estimator_parameters.append({
                "model_id": model_id, "candidate": number,
                "grid_params": dict(params), "estimator_params": estimator.get_params(),
            })
            if model_kind == "ridge":
                all_coefficients.extend({
                    "model_id": model_id, "candidate": number, "lambda": params["lambda"],
                    "alpha": estimator.alpha, "intercept": estimator.intercept_,
                    "feature": name, "coefficient": coef,
                } for name, coef in zip(x_train.columns, estimator.coef_, strict=True))
            else:
                vectors = {"mdi": estimator.feature_importances_} if model_kind == "random_forest" else {
                    kind: estimator.booster_.feature_importance(importance_type=kind) for kind in ("gain", "split")
                }
                all_importances.extend({
                    "model_id": model_id, "candidate": number, "importance_type": kind,
                    "feature": name, "importance": value,
                } for kind, values in vectors.items() for name, value in zip(x_train.columns, values, strict=True))
        trials.append(trial)
        predictions.append(predicted)
        LOGGER.info("%s candidate %d/%d fit %.3fs, validation mean Rank IC %.6f",
                    model_id, number, len(grid), fit_seconds, trial["mean_rank_ic"])

        if check_repeat and model_kind == "lightgbm" and number == 1:
            repeat = make_estimator(model_kind, params, len(train), config)
            repeat.fit(x_train, train.target_rank.to_numpy())
            trace.repeat_max_abs_diff = float(
                np.max(np.abs(repeat.predict(x_validation) - predicted.prediction.to_numpy()))
            )

    comparison_dates = monthly[0].loc[monthly[0].selection_ic.notna(), "signal_date"]
    if comparison_dates.empty:
        raise ValueError(f"{model_id}: no common dates with a verifiable validation Rank IC")
    for table in monthly[1:]:
        dates = table.loc[table.selection_ic.notna(), "signal_date"]
        if not dates.reset_index(drop=True).equals(comparison_dates.reset_index(drop=True)):
            raise ValueError("Candidate configurations have different validation dates")
    trace.validation_scores = pd.DataFrame(trials)
    best = int(trace.validation_scores.mean_rank_ic.idxmax())
    trace.validation_scores["selected"] = trace.validation_scores.index == best
    trace.validation_monthly = pd.concat(monthly, ignore_index=True).assign(model_id=model_id)
    trace.selected_params = dict(grid[best])
    trace.validation_predictions = predictions[best]
    for field, values in (("ridge_coefficients", all_coefficients), ("tree_feature_importance", all_importances)):
        if values:
            frame = pd.DataFrame(values)
            frame["selected"] = frame.candidate.eq(best + 1)
            setattr(trace, field, frame)
    return trace


def predict_experiment(
    panel: pd.DataFrame, tuning: TuningResult | dict, *, model_id: str, model_kind: str,
    features, config: "StudyConfig", pca: bool = False, annual: bool = False, approved_features=None,
) -> ModelResult:
    """Refit frozen selections and score the eligible rows in each deployment window."""
    tune_trace = tuning if isinstance(tuning, TuningResult) else TuningResult(selected_params=tuning)
    result = ModelResult(
        audit=list(tune_trace.audit), ridge=list(tune_trace.ridge), pca=list(tune_trace.pca),
        loadings=list(tune_trace.loadings), selected_params=dict(tune_trace.selected_params),
        validation_scores=tune_trace.validation_scores, validation_monthly=tune_trace.validation_monthly,
        validation_predictions=tune_trace.validation_predictions,
        repeat_max_abs_diff=tune_trace.repeat_max_abs_diff,
    )
    if result.selected_params not in MODEL_GRIDS[model_kind]:
        raise ValueError(f"{model_id}: final fit requires a frozen grid selection")
    if annual and (pca or model_id not in {"M1", "M2", "M5"}):
        raise ValueError("Annual refits are defined for M1, M2 and M5 only")

    features = tuple(features)
    final_fit = pd.Timestamp(config.final_fit_date)
    test_start = pd.Period(config.test_start, "M")
    test_end = pd.Period(config.test_end, "M")
    ordered = _validated_panel(
        panel.loc[_months(panel).le(test_end)], features, approved_features=approved_features,
    )
    test_calendar = ordered.loc[_months(ordered).between(test_start, test_end), "signal_date"]
    test = ordered.loc[ordered.eligible & _months(ordered).between(test_start, test_end)]

    def refit_and_score(fit_date, training_end, phase, rows, scheme):
        history = _refit_rows(
            ordered, config.train_start, training_end, fit_date, model_id, phase, result
        )
        transform, x_train = _feature_transform(
            history, features, model_kind, pca, config.pca_variance, result
        )
        model = make_estimator(model_kind, result.selected_params, len(history), config)
        model.fit(x_train, history.target_rank.to_numpy())
        return _predict(model, transform.transform(rows), rows, model_id, fit_date, "test", scheme)

    fixed = refit_and_score(final_fit, config.validation_end, "final", test, "fixed")
    paths = [fixed]
    if annual:
        first_year = fixed.signal_date.dt.year.eq(test_start.year)
        paths.append(fixed.loc[first_year].assign(training_scheme="annual"))
        for year in range(test_start.year + 1, test_end.year + 1):
            january = test_calendar.loc[test_calendar.dt.year.eq(year) & test_calendar.dt.month.eq(1)]
            signal = january.unique()
            if len(signal) != 1:
                raise ValueError(f"Annual fit for {year} requires the January month-end signal")
            fit_date = pd.Timestamp(signal[0])
            last_candidate = fit_date.to_period("M") - 1
            rows = test.loc[test.signal_date.dt.year.eq(year)]
            paths.append(refit_and_score(fit_date, last_candidate, "annual", rows, "annual"))

    result.predictions = pd.concat(paths, ignore_index=True)
    return result


def fit_experiment(
    panel: pd.DataFrame, *, model_id: str, model_kind: str, features, config: "StudyConfig",
    pca: bool = False, annual: bool = False, check_repeat: bool = False, approved_features=None,
) -> ModelResult:
    """Convenience entry point for synthetic workflows and a single experiment."""
    options = {
        "model_id": model_id, "model_kind": model_kind, "features": features,
        "config": config, "pca": pca, "approved_features": approved_features,
    }
    tuning = tune_experiment(panel, check_repeat=check_repeat, **options)
    return predict_experiment(panel, tuning, annual=annual, **options)
