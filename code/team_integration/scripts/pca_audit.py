"""Audit the Xinshu validation handoff using Rui's r1 labels and frozen grids."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portfolio_fe.config import EXPERIMENTS, load_config
from portfolio_fe.engineered_valuation_factorial import holm_adjust
from portfolio_fe.features import FEATURES
from portfolio_fe.metrics import FORECAST_KEYS as KEYS, HOLDING_KEYS, hac_mean, prediction_metrics
from portfolio_fe.models import MODEL_GRIDS

HANDOFF = ROOT / 'team_contributions/Xinshu_Yu/2026-12-10'
PCA = HANDOFF / '01_pca_r1'
PREPARED = ROOT / 'results/real_data_prepared_v04_r1'
RAW = ROOT / 'results/raw_models_validation_v04'
DELIVERY = ROOT / 'results/delivery/Xinshu_Validation_r1.zip'
CONFIG = ROOT / 'configs/study.toml'
PAIRS = {'M3': 'M1', 'M4': 'M2', 'M6': 'M5'}
DATES = [*HOLDING_KEYS, 'label_known_date', 'rank_known_date']
RISK = ['beta_252d', 'vol_252d', 'idio_vol_252d', 'avg_dollar_volume_21d']
FLOAT_ATOL = 1e-12


def require(condition, description):
    if not condition:
        raise ValueError(description)


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return digest(stream)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def fingerprint(frame):
    keyed = pd.util.hash_pandas_object(frame[KEYS], index=False).to_numpy(dtype='<u8')
    return hashlib.sha256(keyed.tobytes()).hexdigest()


def same_keys(left, right, keys):
    return left[keys].sort_values(keys, ignore_index=True).equals(
        right[keys].sort_values(keys, ignore_index=True)
    )


def verify_provenance():
    inventory = read_csv(HANDOFF / 'inventory_sha256.csv').fillna('')
    pca_source = next((HANDOFF / 'originals').glob('*PCA*.zip'))
    rows = inventory.loc[inventory.source.eq(pca_source.name)]
    require(not rows.empty, 'PCA archive absent from inventory')
    actual_archive_hash = file_hash(pca_source)
    require(rows.loc[rows.member.eq(''), 'sha256'].tolist() == [actual_archive_hash],
            'Original PCA archive does not match handoff inventory')
    with ZipFile(pca_source) as archive:
        members = rows.loc[rows.member.ne('')]
        require(set(members.member) == {item.filename for item in archive.infolist() if not item.is_dir()},
                'Handoff inventory does not cover all PCA archive members')
        for item in members.itertuples(index=False):
            with archive.open(item.member) as stream:
                require(digest(stream) == item.sha256, f'PCA archive member differs: {item.member}')
            if item.destination.startswith('01_pca_r1/'):
                require(file_hash(HANDOFF / item.destination) == item.sha256,
                        f'Extracted PCA file differs: {item.destination}')
        require(archive.read('rui_r1/portfolio_fe/models.py') == (ROOT / 'portfolio_fe/models.py').read_bytes()
                and archive.read('rui_r1/portfolio_fe/features.py') == (ROOT / 'portfolio_fe/features.py').read_bytes(),
                'PCA handoff model or feature source differs from Rui shared source')
        require(archive.read('rui_r1/configs/study.toml') == CONFIG.read_bytes(), 'Frozen study config differs')
        require(archive.read('rui_r1/results/raw_models_validation_v04/tune/predictions.csv')
                == (RAW / 'tune/predictions.csv').read_bytes(), 'Packaged Rui baseline predictions differ')
    before = read_json(PCA / 'checks/inputs_before.json')
    after = read_json(PCA / 'checks/inputs_after.json')
    require(before == after and file_hash(DELIVERY) == before['archive_sha256'],
            'Reported frozen r1 archive or before/after inventory differs')
    with ZipFile(DELIVERY) as archive:
        require(set(before['member_sha256']) == {item.filename for item in archive.infolist() if not item.is_dir()},
                'Reported list differs from r1 archive members')
        for member, expected in before['member_sha256'].items():
            with archive.open(member) as stream:
                require(digest(stream) == expected, f'Frozen r1 archive member differs: {member}')

    prepared_hash = file_hash(PREPARED / 'manifest.json')
    hashes = {
        'prepared_manifest_sha256': prepared_hash,
        'pca_handoff_archive_sha256': actual_archive_hash,
        'rui_frozen_archive_sha256': before['archive_sha256'],
    }
    prepared = read_json(PREPARED / 'manifest.json')
    require(prepared_hash == before['member_sha256'][(PREPARED / 'manifest.json').relative_to(ROOT).as_posix()],
            'Local r1 prepared manifest differs from frozen r1 archive')
    for filename in ('panel_full.csv', 'schedule.csv'):
        path = PREPARED / filename
        actual = file_hash(path)
        expected = before['member_sha256'][path.relative_to(ROOT).as_posix()]
        require(actual == expected == prepared['artifact_sha256'][filename], f'Prepared input differs: {filename}')
        hashes[filename] = actual
    for name, run in {'rui_raw': RAW / 'tune', 'xinshu_m1': PCA / 'm1', 'pca': PCA / 'pca'}.items():
        manifest = read_json(run / 'manifest.json')
        actual = file_hash(run / 'predictions.csv')
        require(manifest['stage'] == 'tune' and manifest['origin'] == 'handoff'
                and manifest['prepared_manifest_sha256'] == prepared_hash
                and manifest['predictions_sha256'] == actual,
                f'Model predictions or prepared ancestry differs: {name}')
        hashes[f'{name}_predictions_sha256'] = actual
    return hashes, len(members), len(before['member_sha256'])


def masks_and_dates(config):
    first = pd.Period(config.train_start, 'M')
    last_train = pd.Period(config.initial_train_end, 'M')
    first_val = pd.Period(config.validation_start, 'M')
    last_val = pd.Period(config.validation_end, 'M')
    fit = pd.Timestamp(config.initial_fit_date)
    cutoff = pd.Timestamp(config.final_fit_date)
    panel_path = PREPARED / 'panel_full.csv'
    columns = [*KEYS, 'month', *DATES[1:], 'ff12', 'eligible', 'forward_return', 'target_rank',
               'holding_return', 'entry_executable', 'signal_market_cap_usd', 'split', *FEATURES,
               *(f'raw_{feature}' for feature in FEATURES)]

    # Inspect only row dates to find the pre-validation prefix. The artifact hash covers all bytes.
    row_periods = pd.PeriodIndex(read_csv(panel_path, usecols=['month']).month, freq='M')
    require(row_periods.is_monotonic_increasing, 'Prepared rows are not ordered by month')
    prefix = int(row_periods.searchsorted(last_val, side='right'))
    panel = read_csv(panel_path, usecols=columns, nrows=prefix, parse_dates=DATES)
    panel = panel.sort_values(KEYS, ignore_index=True)
    month = panel.signal_date.dt.to_period('M')
    require(month.eq(pd.PeriodIndex(panel.month, freq='M')).all(), 'Signal month metadata mismatch')
    candidate_train = panel.loc[month.between(first, last_train)]
    candidate_val = panel.loc[month.between(first_val, last_val)]
    history = pd.concat([candidate_train, candidate_val])
    require(not history.duplicated(KEYS).any() and history[KEYS].notna().all().all()
            and pd.api.types.is_bool_dtype(history.eligible), 'Invalid prepared keys or eligibility')
    require(candidate_train['split'].eq('train').all() and candidate_val['split'].eq('validation').all(),
            'Invalid split metadata')

    schedule = read_csv(PREPARED / 'schedule.csv', parse_dates=HOLDING_KEYS)
    schedule = schedule.loc[schedule.signal_date.dt.to_period('M').isin(history.signal_date.dt.to_period('M'))]
    require(same_keys(history[HOLDING_KEYS].drop_duplicates(), schedule, HOLDING_KEYS)
            and schedule.signal_date.is_unique and schedule.signal_date.lt(schedule.entry_date).all()
            and schedule.entry_date.lt(schedule.exit_date).all(), 'Entry/exit calendar differs')
    schedules = [group[HOLDING_KEYS].drop_duplicates().sort_values('signal_date')
                 for group in (candidate_train, candidate_val)]
    for date_table, start, end in zip(schedules, (first, first_val), (last_train, last_val), strict=True):
        require(pd.PeriodIndex(date_table.signal_date, freq='M').equals(pd.period_range(start, end))
                and np.array_equal(date_table.exit_date.iloc[:-1], date_table.entry_date.iloc[1:]),
                'Expected every configured training/validation month')
    verified = history.loc[history.eligible & np.isfinite(history.forward_return)].copy()
    monthly = verified.groupby('signal_date')
    percentile = (monthly.forward_return.rank() - 1) / (monthly.forward_return.transform('size') - 1)
    require(np.allclose(percentile, verified.target_rank, atol=FLOAT_ATOL, rtol=0)
            and verified.label_known_date.ge(verified.exit_date).all()
            and verified.rank_known_date.eq(monthly.label_known_date.transform('max')).all()
            and history.drop(index=verified.index).target_rank.isna().all(), 'Targets or maturity dates differ')
    eligible = history.loc[history.eligible]
    raw_cols = [f'raw_{feature}' for feature in FEATURES]
    scaled_cols = list(FEATURES)
    max_scale_error = 0.0
    for _, group in eligible.groupby('signal_date'):
        raw = group[raw_cols].to_numpy()
        require(np.isfinite(raw).all(), 'An eligible raw feature is not finite')
        bounded = np.clip(raw, *np.quantile(raw, config.winsor_limits, axis=0))
        scale = bounded.std(axis=0)
        z = np.divide(bounded - bounded.mean(axis=0), scale, out=np.zeros_like(bounded), where=scale > 0)
        actual = group[scaled_cols].to_numpy()
        require(np.isfinite(actual).all(), 'A standardized eligible feature is not finite')
        max_scale_error = max(max_scale_error, float(np.max(np.abs(z - actual))))
    require(max_scale_error <= 1e-10, 'Independent 1%/99% winsorization and z-score differs')

    train = candidate_train.loc[candidate_train.eligible & candidate_train.target_rank.notna()
                                & candidate_train.label_known_date.le(fit) & candidate_train.rank_known_date.le(fit)]
    require(train.signal_date.lt(fit).all() and train.exit_date.le(fit).all(), 'Training includes future outcomes')
    val = candidate_val.loc[candidate_val.eligible].copy()
    mature = val.label_known_date.le(cutoff) & val.rank_known_date.le(cutoff)
    val['forward_return'] = val.forward_return.where(mature)
    val['holding_return'] = val.holding_return.mask(val.label_known_date.gt(cutoff))
    scored = val.loc[np.isfinite(val.forward_return)]
    require((len(train), len(val), len(scored), scored.signal_date.nunique()) == (59049, 23566, 23556, 47),
            'Training, validation or maturity sample counts differ from frozen protocol')
    return train, val, scored, schedules[1], max_scale_error


def check_forecasts(run, ids, validation, fit):
    forecasts = read_csv(run / 'predictions.csv', parse_dates=['signal_date', 'fit_date'])
    require(set(forecasts.model_id) == set(ids) and forecasts.training_scheme.eq('fixed').all()
            and forecasts['split'].eq('validation').all() and forecasts.fit_date.eq(fit).all()
            and not forecasts.duplicated(['model_id', *KEYS]).any() and np.isfinite(forecasts.prediction).all(),
            f'Invalid validation prediction metadata: {run}')
    for model_id, group in forecasts.groupby('model_id'):
        require(same_keys(group, validation, KEYS), f'Forecast grid differs for {model_id}: {run}')
    return forecasts


def verify_selections(run, ids, train, val, scored, fit, cutoff, config):
    fit_audit = read_csv(run / 'fit_audit.csv').set_index('model_id', verify_integrity=True)
    manifest = read_json(run / 'manifest.json')
    require(manifest['seed'] == config.seed and manifest['candidate_budget_per_model'] == config.candidate_budget,
            f'Seed or candidate budget differs: {run}')
    require(set(fit_audit.index) == set(ids) == set(manifest['params']), f'Fit records differ: {run}')
    expected = {
        'phase': 'initial', 'fit_date': fit.date().isoformat(),
        'first_signal_date': train.signal_date.min().date().isoformat(),
        'last_signal_date': train.signal_date.max().date().isoformat(),
        'max_label_known_date': train.label_known_date.max().date().isoformat(),
        'max_rank_known_date': train.rank_known_date.max().date().isoformat(),
        'training_rows': len(train), 'training_months': train.signal_date.nunique(),
        'sample_sha256': fingerprint(train), 'validation_prediction_rows': len(val),
        'validation_scoring_rows': len(scored), 'validation_months': val.signal_date.nunique(),
        'validation_score_cutoff': cutoff.date().isoformat(),
        'validation_max_label_known_date': scored.label_known_date.max().date().isoformat(),
        'validation_max_rank_known_date': scored.rank_known_date.max().date().isoformat(),
        'validation_sample_sha256': fingerprint(scored), 'validation_prediction_sample_sha256': fingerprint(val),
    }
    for field, value in expected.items():
        require(fit_audit[field].eq(value).all(), f'Fit audit differs on {field}: {run}')

    scores = read_csv(run / 'validation_scores.csv')
    months = read_csv(run / 'validation_monthly.csv', parse_dates=['signal_date'])
    require(set(scores.model_id) == set(months.model_id) == set(ids), 'Unexpected model in candidate files')
    counts = val.groupby('signal_date').size().rename('prediction_rows').to_frame()
    counts['rank_ic_observations'] = scored.groupby('signal_date').size()
    require(len(months) == len(ids) * len(counts) * config.candidate_budget
            and len(scores) == len(ids) * config.candidate_budget, 'Unexpected candidate record totals')
    for model_id in ids:
        model_scores = scores.loc[scores.model_id.eq(model_id)].set_index('candidate', verify_integrity=True)
        model_months = months.loc[months.model_id.eq(model_id)]
        grid = MODEL_GRIDS[EXPERIMENTS[model_id].model_kind]
        require(set(model_scores.index) == set(range(1, 1 + len(grid))), f'Candidate IDs differ for {model_id}')
        for candidate, params in enumerate(grid, 1):
            row = model_scores.loc[candidate]
            trial = model_months.loc[model_months.candidate.eq(candidate)].set_index('signal_date').sort_index()
            require(trial[list(counts)].equals(counts) and trial.status.eq('ok').all(),
                    f'Candidate dates or scoring observations differ for {model_id}/{candidate}')
            require(all(row[key] == val for key, val in params.items()), f'Grid differs for {model_id}/{candidate}')
            require(row.scoring_months == len(counts) and row.valid_rank_ic_months == len(counts)
                    and row.constant_prediction_months == 0 and row.missing_months == 0,
                    f'Candidate scoring coverage differs for {model_id}/{candidate}')
            actual = [trial.selection_ic.mean(), trial.selection_ic.std(), trial.selection_ic.gt(0).mean()]
            require(np.allclose(actual, row[['mean_rank_ic', 'rank_ic_std', 'positive_ic_ratio']].astype(float),
                                atol=FLOAT_ATOL, rtol=0)
                    and np.isclose(actual[0] / actual[1], row.icir, atol=FLOAT_ATOL, rtol=0)
                    and np.allclose(trial.rank_ic, trial.selection_ic, atol=FLOAT_ATOL, rtol=0),
                    f'Candidate score aggregation differs for {model_id}/{candidate}')
        winner = model_scores.mean_rank_ic.idxmax()
        require(model_scores.index[model_scores.selected].tolist() == [winner]
                and grid[winner - 1] == manifest['params'][model_id], f'Incorrect winner for {model_id}')
    selected = scores.loc[scores.selected, ['model_id', 'candidate', 'mean_rank_ic', 'rank_ic_std', 'icir',
                                            'positive_ic_ratio', 'scoring_months']].copy()
    selected['parameters'] = selected.model_id.map(lambda model: json.dumps(manifest['params'][model], sort_keys=True))
    return expected, selected, months.merge(selected[['model_id', 'candidate']], validate='m:1'), scores


def variance_check(train, fit, threshold):
    values = train[list(FEATURES)].to_numpy()
    mean = values.mean(axis=0)
    centered = values - mean
    variance, vectors = np.linalg.eigh(centered.T @ centered / (len(values) - 1))
    variance, vectors = variance[::-1], vectors[:, ::-1].T
    sign = np.sign(vectors[np.arange(len(vectors)), np.argmax(np.abs(vectors), axis=1)])
    vectors = vectors * sign[:, None]
    ratio = variance / variance.sum()
    cumulative = np.cumsum(ratio)
    retained = int(np.searchsorted(cumulative, threshold, side='left') + 1)
    components = pd.DataFrame({
        'model_id': 'shared', 'phase': 'initial', 'fit_date': fit, 'component': np.arange(1, len(variance) + 1),
        'retained': np.arange(len(variance)) < retained, 'n_retained': retained, 'input_dimensions': len(FEATURES),
        'explained_variance': variance, 'explained_variance_ratio': ratio, 'cumulative_variance_ratio': cumulative,
    })
    loadings = pd.DataFrame(vectors[:retained], columns=FEATURES, index=np.arange(1, retained + 1))
    loadings = loadings.rename_axis('component').reset_index().melt('component', var_name='feature', value_name='loading')
    loadings = loadings.assign(model_id='shared', phase='initial', fit_date=fit)
    diagnostics = read_csv(PCA / 'pca/pca_diagnostics.csv', parse_dates=['fit_date'])
    handoff_loadings = read_csv(PCA / 'pca/pca_loadings.csv', parse_dates=['fit_date'])
    require(set(diagnostics.model_id) == set(handoff_loadings.model_id) == set(PAIRS), 'PCA models differ')
    errors = {}
    diagnostic_cols = ['explained_variance', 'explained_variance_ratio', 'cumulative_variance_ratio']
    for model_id in PAIRS:
        rows = diagnostics.loc[diagnostics.model_id.eq(model_id)].sort_values('component', ignore_index=True)
        require(rows.drop(columns=['model_id', *diagnostic_cols]).equals(
            components.drop(columns=['model_id', *diagnostic_cols])), f'PCA metadata differs: {model_id}')
        require(np.allclose(rows[diagnostic_cols], components[diagnostic_cols], atol=1e-10, rtol=0),
                f'PCA spectrum differs: {model_id}')
        source = handoff_loadings.loc[handoff_loadings.model_id.eq(model_id)]
        require(source.fit_date.eq(fit).all() and source.phase.eq('initial').all()
                and set(source.feature) == set(FEATURES), f'PCA loading metadata or feature order differs: {model_id}')
        actual = source.pivot(index='component', columns='feature', values='loading').reindex(columns=FEATURES).to_numpy()
        require(actual.shape == (retained, len(FEATURES)), f'Unexpected loading dimensions: {model_id}')
        aligned = vectors[:retained] * np.sign(np.sum(vectors[:retained] * actual, axis=1))[:, None]
        error = float(np.max(np.abs(actual - aligned)))
        require(error <= 1e-10, f'PCA loading directions differ: {model_id}')
        errors[model_id] = error
    return components, loadings, vectors[:retained], mean, retained, errors


def check_ridge(train, val, forecasts, components, mean, penalty):
    # A closed-form check of the archived selected M3 fit. No model search or holdout fit.
    x_train = (train[list(FEATURES)].to_numpy() - mean) @ components.T
    x_val = (val[list(FEATURES)].to_numpy() - mean) @ components.T
    x_mean = x_train.mean(axis=0)
    y_train = train.target_rank.to_numpy()
    y_mean = y_train.mean()
    centered = x_train - x_mean
    coefficients = np.linalg.solve(centered.T @ centered + len(train) * penalty * np.eye(components.shape[0]),
                                   centered.T @ (y_train - y_mean))
    reproduced = (x_val - x_mean) @ coefficients + y_mean
    source = val[KEYS].merge(forecasts.loc[forecasts.model_id.eq('M3'), [*KEYS, 'prediction']],
                            on=KEYS, validate='1:1').prediction.to_numpy()
    error = float(np.max(np.abs(reproduced - source)))
    require(error <= FLOAT_ATOL, 'Selected M3 forecasts differ from independent unwhitened projection/Ridge check')
    return error


def compare_m1(raw, replica):
    original = raw.loc[raw.model_id.eq('M1'), [*KEYS, 'prediction']]
    comparison = original.merge(replica[[*KEYS, 'prediction']], on=KEYS, validate='1:1', suffixes=('_rui', '_xinshu'))
    delta = (comparison.prediction_xinshu - comparison.prediction_rui).abs()
    ranks = comparison.groupby('signal_date')[['prediction_rui', 'prediction_xinshu']].rank()
    changes = int(ranks.prediction_rui.ne(ranks.prediction_xinshu).sum())
    require(delta.max() <= FLOAT_ATOL and changes == 0, 'M1 replica forecast exceeds tolerance or changes rank')
    return {'rows': len(comparison), 'exact_rows': int(delta.eq(0).sum()), 'roundoff_rows': int(delta.ne(0).sum()),
            'max_abs_error': float(delta.max()), 'mean_abs_error': float(delta.mean()), 'rank_changes': changes}


def scoring(predictions, val, schedule, reported, config):
    rf = read_csv(RAW / 'diagnostics/validation_risk_free.csv', parse_dates=HOLDING_KEYS)
    require(same_keys(rf, schedule, HOLDING_KEYS) and np.isfinite(rf.rf_return).all(), 'Risk-free calendar differs')
    monthly, summary = prediction_metrics(predictions, val, rf_monthly=rf, date_grid=schedule.signal_date,
                                          hac_lags=config.hac_lags)
    monthly = monthly.sort_values(['model_id', 'signal_date'], ignore_index=True)
    monthly = monthly.merge(schedule, on='signal_date', validate='m:1')

    # A separate SciPy calculation checks the rank basis independently of portfolio_fe.
    predictions_and_labels = predictions.merge(val[[*KEYS, 'forward_return']], on=KEYS, validate='m:1')
    independent = predictions_and_labels.dropna(subset=['forward_return']).groupby(['model_id', 'signal_date'])
    independently_scored = pd.DataFrame([
        {'model_id': model, 'signal_date': date, 'independent_rank_ic': spearmanr(group.prediction, group.forward_return).statistic}
        for (model, date), group in independent
    ])
    checked = monthly.merge(reported[['model_id', 'signal_date', 'rank_ic']], on=['model_id', 'signal_date'],
                            suffixes=('', '_reported'), validate='1:1').merge(independently_scored, validate='1:1')
    require(len(checked) == len(reported) == len(monthly)
            and np.allclose(checked.rank_ic, checked.rank_ic_reported, atol=FLOAT_ATOL, rtol=0)
            and np.allclose(checked.independent_rank_ic, checked.rank_ic_reported, atol=FLOAT_ATOL, rtol=0),
            'Selected forecasts do not reproduce the reported monthly score')
    checked['absolute_report_difference'] = (checked.independent_rank_ic - checked.rank_ic_reported).abs()
    report_differences = checked.groupby('model_id', as_index=False).agg(
        max_monthly_rank_ic_report_difference=('absolute_report_difference', 'max'),
    )
    monthly['positive_ic'] = monthly.rank_ic.gt(0)
    monthly['rolling_12m_rank_ic'] = monthly.groupby('model_id').rank_ic.transform(lambda x: x.rolling(12).mean())
    monthly['cumulative_rank_ic'] = monthly.groupby('model_id').rank_ic.cumsum()
    monthly['year'] = monthly.signal_date.dt.year
    annual = monthly.groupby(['model_id', 'year'], as_index=False).agg(
        mean_rank_ic=('rank_ic', 'mean'), scoring_months=('rank_ic', 'count'),
        positive_ic_ratio=('positive_ic', 'mean'), decile_spread=('decile_spread', 'mean'),
        decile_verified_months=('decile_spread', 'count'),
    )
    summary = summary.merge(monthly.groupby('model_id', as_index=False).agg(
        rank_ic_std=('rank_ic', 'std'), positive_ic_ratio=('positive_ic', 'mean'),
    ), validate='1:1').merge(report_differences, on='model_id', validate='1:1')
    summary['rank_ic_ci_lower'] = summary.rank_ic_mean - norm.ppf(0.975) * summary.rank_ic_hac_se
    summary['rank_ic_ci_upper'] = summary.rank_ic_mean + norm.ppf(0.975) * summary.rank_ic_hac_se
    summary = summary.assign(scoring_months=summary.rank_ic_months, scored_rows=summary.rank_ic_observations)
    return monthly, summary, annual


def paired_scores(monthly, lags):
    values = monthly.pivot(index=HOLDING_KEYS, columns='model_id', values='rank_ic').sort_index()
    dates = values.index.get_level_values('signal_date')
    rows, differences = [], []
    for pca, raw in PAIRS.items():
        diff = values[pca] - values[raw]
        stat = hac_mean(diff, dates, lags=lags)
        width = norm.ppf(0.975) * stat['hac_se']
        rows.append({'pca_model': pca, 'raw_model': raw, 'common_months': stat['observations'],
                     'scheduled_months': len(dates), 'missing_months': len(dates) - stat['observations'],
                     'first_common_signal': dates[diff.notna()].min(), 'last_common_signal': dates[diff.notna()].max(),
                     'mean_difference': stat['mean'], 'hac_lags': lags, 'hac_se': stat['hac_se'], 'hac_t': stat['t_stat'],
                     'ci_lower_95': stat['mean'] - width, 'ci_upper_95': stat['mean'] + width,
                     'p_value': 2 * norm.sf(abs(stat['t_stat']))})
        differences.append(values[[raw, pca]].rename(columns={raw: 'raw_rank_ic', pca: 'pca_rank_ic'}).assign(
            pca_model=pca, raw_model=raw, rank_ic_difference=diff).reset_index())
    summary = pd.DataFrame(rows)
    summary['holm_adjusted_p_value'] = holm_adjust(summary.p_value)
    return summary, pd.concat(differences, ignore_index=True)


def target_exposures(forecasts, val, top_n):
    fields = ['ff12', 'signal_market_cap_usd', *RISK]
    panel = val[[*KEYS, *fields]].copy()
    panel['log_market_cap'] = np.log(panel.signal_market_cap_usd.where(panel.signal_market_cap_usd.gt(0)))
    targets = forecasts.sort_values(['model_id', 'signal_date', 'prediction', 'permno'], ascending=[True, True, False, True])
    targets = targets.groupby(['model_id', 'signal_date']).head(top_n).merge(panel, on=KEYS, validate='m:1')
    targets['ff12'] = targets.ff12.astype('string').fillna('Unknown')
    risk_fields = ['log_market_cap', *RISK]
    exposure = targets.groupby(['model_id', 'signal_date'], as_index=False)[risk_fields].mean()
    industry = targets.groupby(['model_id', 'signal_date']).ff12.value_counts(normalize=True).rename('target_weight').reset_index()
    rows = []
    for pca, raw in PAIRS.items():
        pca_x = exposure.loc[exposure.model_id.eq(pca)].set_index('signal_date')[risk_fields]
        raw_x = exposure.loc[exposure.model_id.eq(raw)].set_index('signal_date')[risk_fields]
        pca_inds = industry.loc[industry.model_id.eq(pca)].pivot(index='signal_date', columns='ff12', values='target_weight')
        raw_inds = industry.loc[industry.model_id.eq(raw)].pivot(index='signal_date', columns='ff12', values='target_weight')
        industry_distance = pca_inds.fillna(0).subtract(raw_inds.fillna(0), fill_value=0).abs().sum(axis=1) / 2
        pca_set = targets.loc[targets.model_id.eq(pca), KEYS]
        raw_set = targets.loc[targets.model_id.eq(raw), KEYS]
        overlap = pca_set.merge(raw_set, how='inner').groupby('signal_date').size().reindex(pca_x.index, fill_value=0)
        delta = (pca_x - raw_x).add_prefix('pca_minus_raw_').assign(
            pca_model=pca, raw_model=raw, top50_overlap=overlap, industry_weight_distance=industry_distance)
        rows.append(delta.reset_index())
    return pd.concat(rows, ignore_index=True), industry


def audit(output):
    config = load_config(CONFIG)
    fit, cutoff = pd.to_datetime([config.initial_fit_date, config.final_fit_date])
    hashes, handoff_members, r1_members = verify_provenance()
    train, val, scored, schedule, scaling_max_error = masks_and_dates(config)
    runs = [(RAW / 'tune', tuple(PAIRS.values())), (PCA / 'pca', tuple(PAIRS)), (PCA / 'm1', ('M1',))]
    datasets, selected, reported, candidates, fit_metadata = [], [], [], [], None
    origins = ('Rui raw archive', 'Xinshu PCA handoff', 'Xinshu M1 replica')
    for (run, ids), origin in zip(runs, origins, strict=True):
        datasets.append(check_forecasts(run, ids, val, fit))
        metadata, choices, trials, scores = verify_selections(run, ids, train, val, scored, fit, cutoff, config)
        selected.append(choices)
        reported.append(trials)
        candidates.append(scores.drop(columns=['fit_seconds', 'training_mean_rank_ic', 'training_scoring_months'],
                                      errors='ignore').assign(source=origin))
        if fit_metadata is not None:
            require(fit_metadata == metadata, 'Independent fit metadata differs across sources')
        fit_metadata = metadata
    raw, pca, replica = datasets
    comparison_m1 = compare_m1(raw, replica)
    raw_m1_candidates = read_csv(RAW / 'tune/validation_scores.csv').query('model_id == "M1"').set_index('candidate')
    teammate_candidates = read_csv(PCA / 'm1/validation_scores.csv').set_index('candidate')
    require(np.allclose(raw_m1_candidates.mean_rank_ic, teammate_candidates.mean_rank_ic, atol=FLOAT_ATOL, rtol=0),
            'M1 cross-platform candidate scores differ')
    require(selected[0].loc[selected[0].model_id.eq('M1'), 'parameters'].tolist() == selected[2].parameters.tolist(),
            'M1 cross-platform winner differs')

    components, loadings, vectors, mean, retained, loading_errors = variance_check(train, fit, config.pca_variance)
    penalty = read_json(PCA / 'pca/manifest.json')['params']['M3']['lambda']
    ridge_error = check_ridge(train, val, pca, vectors, mean, penalty)
    combined = pd.concat([raw, pca], ignore_index=True)
    monthly, summary, annual = scoring(combined, val, schedule, pd.concat(reported[:2]), config)
    paired, pair_monthly = paired_scores(monthly, config.hac_lags)
    exposures, industry = target_exposures(combined, val, config.top_n)
    summary = summary.merge(pd.concat(selected[:2])[['model_id', 'candidate', 'parameters']], validate='1:1')
    raw_diagnostics = read_csv(RAW / 'diagnostics/validation_selected_summary.csv')
    raw_compared = summary.merge(raw_diagnostics, on='model_id', suffixes=('', '_archive'), validate='1:1')
    for field in ('rank_ic_mean', 'rank_ic_hac_se', 'rank_ic_t', 'rank_ic_std', 'rank_ic_ir', 'positive_ic_ratio',
                  'decile_spread_mean', 'decile_spread_months'):
        require(np.allclose(raw_compared[field], raw_compared[f'{field}_archive'], rtol=0, atol=FLOAT_ATOL),
                f'Rui archived score differs for {field}')
    team_report = read_csv(PCA / 'checks/validation_comparison.csv')
    results = summary.set_index('model_id')
    for row in team_report.itertuples(index=False):
        for model_id, ic, positive in ((row.pca_model, row.pca_mean_rank_ic, row.pca_positive_ic_share),
                                      (row.raw_model, row.raw_mean_rank_ic, row.raw_positive_ic_share)):
            require(abs(results.at[model_id, 'rank_ic_mean'] - ic) <= FLOAT_ATOL
                    and abs(results.at[model_id, 'positive_ic_ratio'] - positive) <= FLOAT_ATOL,
                    f'Handoff report differs from independent score: {model_id}')
        require(abs(paired.set_index('pca_model').at[row.pca_model, 'mean_difference']
                    - row.paired_mean_ic_difference) <= FLOAT_ATOL, f'Handoff pair delta differs: {row.pca_model}')
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        'pca_components': components, 'pca_loadings': loadings, 'validation_monthly': monthly,
        'validation_annual': annual, 'validation_summary': summary.sort_values('model_id'),
        'paired_ic': paired, 'paired_ic_monthly': pair_monthly, 'top50_target_exposure_monthly': exposures,
        'top50_target_industry_weights': industry, 'candidate_audit': pd.concat(candidates, ignore_index=True),
    }
    for name, frame in tables.items():
        frame.to_csv(output / f'{name}.csv', index=False)
    code_inputs = [Path(__file__).resolve(), CONFIG, *(ROOT / 'portfolio_fe' / source for source in (
        'config.py', 'models.py', 'features.py', 'metrics.py', 'engineered_valuation_factorial.py',
    ))]
    audit_result = {
        'status': 'accepted', **hashes,
        'pca_handoff_members_verified': handoff_members, 'rui_r1_archive_members_verified': r1_members,
        'fit_metadata': fit_metadata, 'features': list(FEATURES),
        'max_scaling_error': scaling_max_error, 'pca_variance_threshold': config.pca_variance,
        'retained_components': retained, 'retained_cumulative_variance': float(components.cumulative_variance_ratio.iloc[retained - 1]),
        'prior_cumulative_variance': float(components.cumulative_variance_ratio.iloc[retained - 2]) if retained >= 2 else 0.0,
        'max_loading_error_after_sign_alignment': loading_errors, 'm3_closed_form_prediction_max_abs_error': ridge_error,
        'm1_replica_comparison': comparison_m1, 'stored_tree_forecasts_retrained': False,
        'training_scores_missing_holding_return': int(train.holding_return.isna().sum()),
        'validation_scores_missing_holding_return': int(scored.holding_return.isna().sum()),
        'runtime': {'platform': platform.platform(), 'python': platform.python_version(),
                    'packages': {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm')}},
        'source_sha256': {path.relative_to(ROOT).as_posix(): file_hash(path) for path in code_inputs},
        'output_sha256': {f'{name}.csv': file_hash(output / f'{name}.csv') for name in tables},
    }
    (output / 'audit.json').write_text(json.dumps(audit_result, indent=2) + '\n', encoding='utf-8')
    print(f"PCA acceptance passed for {len(PAIRS)} models. Retained {retained} components; {len(monthly)} model-month scores checked.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/team_integration/pca_validation')
    audit(parser.parse_args().output)
