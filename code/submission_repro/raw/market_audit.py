"""Audit the CRSP CIZ market extract without imputing, fitting, or trading."""
import argparse
from pathlib import Path
from collections import Counter, defaultdict
import json

import numpy as np
import pandas as pd

from .paths import OUTPUT, PANEL, RAW

# Preserve the literal CRSP flag "NA" (not applicable). Empty numeric cells remain null.
READ = dict(keep_default_na=False, na_values=[''])
FLAGS = ['DlyPrcFlg','DlyRetMissFlg','DlyDelFlg','TradingStatusFlg']
DAILY_VALUES = [
    'DlyPrc','DlyRet','DlyRetx','DlyVol','DlyCap','DlyDelFlg','DlyOrdDivAmt',
    'DlyNonOrdDivAmt','DlyCumFacPr','DlyCumFacShr','DlyFacPrc','DlyClose',
    'DlyHigh','DlyLow','DlyBid','DlyAsk','DlyOpen','DlyPrcVol','ShrOut','DlyPrcFlg','DlyRetMissFlg'
]
MONTH_VALUES = ['MthPrc','MthRet','MthRetx','MthVol','MthCap','ShrOut','MthDelFlg','MthRetFlg','MthPrcFlg']

def read(raw_root, pattern, **kwargs):
    paths = list(raw_root.glob(pattern))
    assert len(paths) == 1, paths
    return pd.read_csv(paths[0], **READ, **kwargs)

def save(out, name, data):
    pd.DataFrame(data).to_csv(out / ('market_' + name + '.csv'), index=False, lineterminator='\n')

def parse_iso_dates(values, name, *, nullable):
    """Keep genuine missing dates distinct from malformed nonempty dates."""
    text = values.astype("string").replace("", pd.NA)
    iso_shape = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    parsed = pd.to_datetime(text.where(iso_shape), format="%Y-%m-%d", errors="coerce")
    invalid = text.notna() & parsed.isna()
    if invalid.any():
        examples = text.loc[invalid].drop_duplicates().head(5).tolist()
        raise ValueError(f"{name} contains invalid ISO dates: {examples}")
    if not nullable and parsed.isna().any():
        raise ValueError(f"{name} contains missing dates.")
    return parsed

def delisting_timing(labels):
    """Classify events with typed comparisons while preserving source strings."""
    delisting = parse_iso_dates(labels.delistingdt, "delistingdt", nullable=True)
    signal = parse_iso_dates(labels.signal_date, "signal_date", nullable=False)
    on_or_before_signal = delisting.le(signal)
    in_target_month = delisting.dt.strftime("%Y-%m").eq(labels.target_month)
    timing = np.select(
        [delisting.isna(), on_or_before_signal, in_target_month],
        ["no_observed_delisting", "on_or_before_signal", "in_target_month"],
        default="later_than_target_month",
    )
    return timing, on_or_before_signal

def key_stats(df, keys, values):
    repeat = df[df.duplicated(keys, keep=False)]
    distinct = repeat.drop_duplicates(keys).shape[0]
    conflict = repeat[keys + values].drop_duplicates().duplicated(keys,keep=False)
    return {
        'rows':len(df),'unique_keys':len(df)-len(repeat)+distinct,
        'keys_with_repeats':distinct,'extra_rows':len(repeat)-distinct,
        'exact_duplicate_extra_rows':int(df.duplicated().sum()),
        'keys_conflict_any_market_field':len(repeat[keys+values].drop_duplicates()
                                              .loc[conflict,keys].drop_duplicates())
    }

def stock_blocks(raw_root):
    """Keep neighboring PERMNOs together, without holding the large daily table in RAM."""
    last = None
    last_permno = -1
    for chunk in read(raw_root, '02*/*stock_daily_*', chunksize=140000, dtype={'HdrCUSIP':'string'}):
        if last is not None:
            chunk = pd.concat([last,chunk],ignore_index=True)
        if not chunk.PERMNO.is_monotonic_increasing or chunk.PERMNO.iat[0] <= last_permno:
            raise ValueError("Source order changed: sort by PERMNO before reducing blocks.")
        last = chunk[chunk.PERMNO.eq(chunk.PERMNO.iat[-1])].copy()
        block = chunk.iloc[:-len(last)]
        if len(block):
            yield block
            last_permno = block.PERMNO.iat[-1]
    if last is not None:
        yield last

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, default=OUTPUT / "audit")
    args = parser.parse_args(argv)
    raw_root, out = args.raw_root, args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty audit output directory: {out}")
    out.mkdir(exist_ok=True, parents=True)
    m = read(raw_root, '01*/*constituents_daily_*',usecols=['permno','dlycaldt','mbrstartdt','mbrenddt'])
    invariant = {
        'outside_membership_bounds':int((m.dlycaldt.lt(m.mbrstartdt)|m.dlycaldt.gt(m.mbrenddt)).sum()),
        'duplicate_member_dates':int(m.duplicated(['permno','dlycaldt']).sum()),
    }
    intervals = (m.groupby(['permno','mbrstartdt','mbrenddt']).dlycaldt.agg(['min','max']).reset_index())
    invariant['intervals']=len(intervals)
    invariant['interval_end_after_last_member_observation']=int(intervals['max'].lt(intervals.mbrenddt).sum())
    dates = pd.Series(sorted(m.dlycaldt.unique()), name='market_date')
    end = dates.groupby(dates.str[:7]).max()
    member_count=m.groupby('dlycaldt').permno.nunique()
    members=m.loc[m.dlycaldt.isin(end),['dlycaldt','permno']].rename(columns={'dlycaldt':'signal_date','permno':'PERMNO'})
    in_dates=m.groupby('permno').dlycaldt.apply(set).to_dict()
    del m
    members['month']=members.signal_date.str[:7]
    members['target_month']=(pd.PeriodIndex(members.month,freq='M')+1).astype(str)
    months = members.groupby('month').PERMNO.apply(set).to_dict()
    event = read(raw_root, '02*/*delistings*').rename(columns={'permno':'PERMNO'})
    assert not event.duplicated('PERMNO').any()
    for field in ('delistingdt', 'deldlydt'):
        parse_iso_dates(event[field], field, nullable=True)
        event[field] = event[field].astype(object)
    names=read(raw_root, '01*/*name_history*',dtype={'cusip':'string'})
    names=names[(names.secinfostartdt<='2025-12-31')&(names.secinfoenddt>='2004-01-01')]
    ticker_counts=names.groupby('permno').ticker.nunique()
    reused=names.dropna(subset=['ticker']).groupby('ticker').permno.nunique()
    monthly=read(raw_root, '02*/*stock_monthly*',dtype={'HdrCUSIP':'string','CUSIP':'string'})
    ms=key_stats(monthly,['PERMNO','MthCalDt'],MONTH_VALUES)
    all_history_ids=set(monthly.PERMNO.unique())
    # In a revised history file, header-type fields may reveal an eventual outcome.
    mapped=monthly[['PERMNO','MthCalDt','DelActionType','DelReasonType','SecurityEndDt']].merge(
        event[['PERMNO','delistingdt','delactiontype']],on='PERMNO',how='inner',validate='m:1')
    archive_month = parse_iso_dates(mapped.MthCalDt, 'MthCalDt', nullable=False)
    archive_event = parse_iso_dates(mapped.delistingdt, 'delistingdt', nullable=True)
    retrospective=mapped[archive_month.lt(archive_event)&mapped.DelActionType.eq(mapped.delactiontype)]
    retrospective=retrospective.drop_duplicates(['PERMNO','MthCalDt'])
    invariant['pre_delisting_security_months_with_eventual_action_code']=len(retrospective)
    invariant['delisted_ids_with_prior_visible_terminal_action']=int(retrospective.PERMNO.nunique())
    save(out, 'retrospective_header_examples',retrospective.groupby('PERMNO',sort=True).head(1).head(12))
    monthly=monthly[['PERMNO','MthCalDt']+MONTH_VALUES].drop_duplicates()
    assert not monthly.duplicated(['PERMNO','MthCalDt']).any()
    monthly['month']=monthly.MthCalDt.str[:7]
    assert not monthly.duplicated(['PERMNO','month']).any()
    member_month=members.merge(monthly,how='left',on=['PERMNO','month'],validate='1:1')
    months_next=monthly[['PERMNO','month','MthRet','MthRetFlg','MthDelFlg']].rename(columns={
        'month':'target_month','MthRet':'next_ret','MthRetFlg':'next_ret_flag','MthDelFlg':'next_delist_flag'})
    labels=member_month.merge(months_next,how='left',on=['PERMNO','target_month'],indicator='next_quote',validate='1:1')
    next_key=members[['month','PERMNO']].rename(columns={'month':'target_month'}).assign(next_member=True)
    labels=labels.merge(next_key,how='left',on=['target_month','PERMNO'],validate='1:1')
    labels=labels.merge(event[['PERMNO','delistingdt','deldlydt','delactiontype','delret','delretmisstype']],
                        how='left',on='PERMNO',validate='m:1')
    labels['terminal']=labels.target_month.gt(end.index.max())
    labels['leaves_next_pool']=labels.next_member.isna() & ~labels.terminal
    labels['label_status']=np.select([labels.terminal,labels.next_quote.eq('left_only'),labels.next_ret.isna()],
                                       ['beyond_sample','no_next_month_quote','missing_return'],default='available')
    labels['delisting_timing'], on_or_before_signal = delisting_timing(labels)
    result=[]
    previous=None
    for mo,g in labels.groupby('month',sort=True):
        univ=months[mo]
        adds=len(univ-previous) if previous is not None else None
        exits=len(previous-univ) if previous is not None else None
        size_change=(len(univ)-len(previous)) if previous is not None else None
        result.append(dict(month=mo,last_trading_date=end[mo],members=len(univ),joined=adds,left=exits,
                           net_change=size_change,roster_churn=(adds+exits if previous is not None else None),
                           review_flag=(previous is not None and (abs(size_change)>=3 or adds+exits>=15)),
                           daily_members_min=int(member_count[member_count.index.str.startswith(mo)].min()),
                           daily_members_max=int(member_count[member_count.index.str.startswith(mo)].max()),
                           member_quote_rows=int(g.MthCalDt.notna().sum()),member_returns=int(g.MthRet.notna().sum()),
                           observed_next_returns=int(g.next_ret.notna().sum()),leaves_next_pool=int(g.leaves_next_pool.sum()),
                           exits_with_next_return=int((g.leaves_next_pool & g.next_ret.notna()).sum()),
                           missing_target_within_sample=int((~g.terminal & g.next_ret.isna()).sum()),
                           terminal=int(g.terminal.sum())))
        previous=univ
    month_stats=pd.DataFrame(result)
    save(out, 'monthly_universe',month_stats)
    missing=labels[(~labels.terminal) & labels.next_ret.isna()].copy()
    # At signal date we do not know whether a stock will subsequently drop out.
    # This retrospective comparison measures the bias of requiring next-month membership.
    eligible=labels.loc[~labels.terminal]
    exit_quality=eligible.groupby('leaves_next_pool').next_ret.agg(['size','count'])
    exit_quality['missing']=exit_quality['size']-exit_quality['count']
    exit_quality['missing_fraction']=exit_quality['missing']/exit_quality['size']
    save(out, 'label_exit_selection',exit_quality.reset_index())
    save(out, 'label_event_crosstab',labels.groupby(['label_status','leaves_next_pool','delisting_timing'],observed=True)
             .size().rename('rows').reset_index())
    # Independently compare every identifier, signal date, and return of the previously prepared panel.
    stored=pd.read_csv(args.panel,**READ)
    compared=labels.merge(stored[['signal_date','permno','ret_next_month','ret_this_month','label_status']]
                          .rename(columns={'permno':'PERMNO','label_status':'old_status'}),
                          on=['signal_date','PERMNO'],how='outer',indicator='old_match',validate='1:1')
    invariant['basepanel_one_sided_rows']=int(compared.old_match.ne('both').sum())
    invariant['basepanel_return_mismatch']=int((~np.isclose(compared.next_ret,compared.ret_next_month,equal_nan=True)|
                                              ~np.isclose(compared.MthRet,compared.ret_this_month,equal_nan=True)).sum())
    invariant['basepanel_status_mismatch']=int(compared.label_status.ne(compared.old_status).sum())

    distributions=read(raw_root, '02*/*distributions*')
    dist=distributions.rename(columns={'permno':'PERMNO','disexdt':'DlyCalDt'}).copy()
    dist['events_on_day']=dist.groupby(['PERMNO','DlyCalDt']).PERMNO.transform('size')
    # Isolate single ordinary dividends and straightforward forward/reverse splits.
    sample_events=dist.loc[dist.events_on_day.eq(1) & (
        dist.distype.eq('FRS') | (dist.distype.eq('CD') & dist.disordinaryflg.eq('Y') & dist.disorigcurtype.eq('USD')))]
    duplicate=Counter()
    stats=Counter()
    flags=defaultdict(Counter)
    date_obs=[]
    delist_daily=[]
    action_tests=[]
    audit_examples=[]
    ranges=defaultdict(list)
    # Store no more than eight examples per diagnostic. Counts cover the entire extract.
    def record_examples(table,kind,mask,cols):
        limit=8-sum(r['rule']==kind for r in audit_examples)
        if limit>0:
            sample=table.loc[mask,cols].head(limit)
            audit_examples.extend(dict(rule=kind,**r) for r in sample.to_dict('records'))
    def market_stats(table,frequency,price,ret,volume):
        for name,col,fn in [
            ('missing_price',price,lambda x:x.isna()),('negative_price',price,lambda x:x.lt(0)),
            ('zero_price',price,lambda x:x.eq(0)),('missing_return',ret,lambda x:x.isna()),
            ('return_below_minus_one',ret,lambda x:x.lt(-1)),('complete_loss',ret,lambda x:x.eq(-1)),
            ('absolute_return_above_50pct',ret,lambda x:x.abs().gt(.5)),('return_above_100pct',ret,lambda x:x.gt(1)),
            ('missing_volume',volume,lambda x:x.isna()),('zero_volume',volume,lambda x:x.eq(0)),
            ('negative_volume',volume,lambda x:x.lt(0))]:
            mask=fn(table[col])
            stats[frequency+'_'+name]+=int(mask.sum())
        for col in [price,ret,volume]:
            ranges[col].extend([table[col].min(),table[col].max()])
    market_stats(monthly,'monthly','MthPrc','MthRet','MthVol')
    for col in ['MthDelFlg','MthRetFlg','MthPrcFlg']:
        flags[col].update(monthly[col].fillna('<blank>').value_counts().to_dict())
    flag_event_date=event.rename(columns={'deldlydt':'DlyCalDt'})
    statuses=[]
    for group in stock_blocks(raw_root):
        keys=['PERMNO','DlyCalDt']
        duplicate.update(key_stats(group,keys,DAILY_VALUES))
        # Reductions operate on individual securities/dates after testing market-field consistency.
        data=group.drop_duplicates(keys).sort_values(keys).copy()
        assert data[['PERMNO','DlyCalDt']].reset_index(drop=True).notna().all().all()
        market_stats(data,'daily','DlyPrc','DlyRet','DlyVol')
        for col in FLAGS:
            flags[col].update(data[col].fillna('<blank>').value_counts().to_dict())
        for status,cm in data.groupby('TradingStatusFlg',dropna=False):
            stats['daily_zero_vol_status_'+str(status)]+=int(cm.DlyVol.eq(0).sum())
        stats['daily_high_below_low']+=int(data.DlyHigh.lt(data.DlyLow).sum())
        stats['daily_bid_above_ask']+=int(data.DlyBid.gt(data.DlyAsk).sum())
        stats['daily_nonpositive_price_factor']+=int(data.DlyCumFacPr.le(0).sum())
        stats['daily_nonpositive_shares_factor']+=int(data.DlyCumFacShr.le(0).sum())
        stats['daily_nonpositive_shrout']+=int(data.ShrOut.le(0).sum())
        stats['daily_zero_price_with_DA_and_DlyDelFlg_Y']+=int(
            (data.DlyPrc.eq(0) & data.DlyPrcFlg.eq('DA') & data.DlyDelFlg.eq('Y')).sum())
        record_examples(data,'daily_zero_price',data.DlyPrc.eq(0),keys+['DlyPrc','DlyPrcFlg','DlyDelFlg','DlyRet'])
        record_examples(data,'daily_abs_return_gt_50pct',data.DlyRet.abs().gt(.5),keys+['DlyRet','DlyRetx','DlyDelFlg','DlyPrc','DlyPrcFlg'])
        record_examples(data,'daily_zero_volume',data.DlyVol.eq(0),keys+['DlyVol','DlyRet','TradingStatusFlg','DlyPrcFlg'])
        record_examples(data,'daily_negative_price',data.DlyPrc.lt(0),keys+['DlyPrc','DlyPrcFlg'])
        record_examples(data,'daily_high_below_low',data.DlyHigh.lt(data.DlyLow),keys+['DlyHigh','DlyLow'])
        record_examples(data,'daily_crossed_quote',data.DlyBid.gt(data.DlyAsk),keys+['DlyBid','DlyAsk','TradingStatusFlg'])
        # Match membership without extrapolating an interval around a halt or exit.
        for pid,g in data.groupby('PERMNO',sort=False):
            membership_dates=in_dates.get(pid,set())
            active=g.DlyCalDt.isin(membership_dates)
            stats['matched_member_days']+=int(active.sum())
            stats['member_days_missing_return']+=int((active & g.DlyRet.isna()).sum())
            stats['member_days_halted_suspended']+=int((active & g.TradingStatusFlg.isin(['H','S'])).sum())
            stats['member_days_price_flag_BA']+=int((active & g.DlyPrcFlg.eq('BA')).sum())
            stats['member_days_zero_volume']+=int((active & g.DlyVol.eq(0)).sum())
        data['month']=data.DlyCalDt.str[:7]
        data['growth']=1+data.DlyRet
        data['halt_status']=data.TradingStatusFlg.isin(['H','S'])
        grouped=data.groupby(['PERMNO','month'],sort=False)
        per_month=grouped.agg(days=('DlyRet','size'),valid_returns=('DlyRet','count'),growth=('growth','prod'),
                              volume=('DlyVol','sum'),valid_volume=('DlyVol','count'),
                              halted_days=('halt_status','sum'),last_observation=('DlyCalDt','max')).reset_index()
        date_obs.append(per_month)
        affected=missing[['PERMNO','signal_date','target_month']]
        key_day=data[keys+['DlyRet','DlyDelFlg','DlyPrcFlg','TradingStatusFlg','DlyVol']]
        statuses.append(affected.merge(key_day,left_on=['PERMNO','signal_date'],right_on=keys,how='inner'))
        de=flag_event_date.merge(key_day,on=keys,how='inner')
        if len(de):delist_daily.append(de)
        # Event-day factor compared to source adjustment, return decomposition compared with ordinary dividend.
        data['previous_price']=data.groupby('PERMNO',sort=False).DlyPrc.shift()
        data['previous_cum_factor']=data.groupby('PERMNO',sort=False).DlyCumFacPr.shift()
        fields=keys+['DlyPrc','previous_price','DlyRet','DlyRetx','DlyOrdDivAmt','DlyFacPrc','DlyCumFacPr','previous_cum_factor']
        action_tests.append(sample_events.merge(data[fields],on=keys,how='inner'))
    dm=pd.concat(date_obs,ignore_index=True)
    if duplicate['keys_conflict_any_market_field']:
        raise ValueError('Conflicting same-day market fields require explicit resolution before reductions.')
    monthly_cross=monthly.merge(dm,on=['PERMNO','month'],how='left',validate='1:1')
    fullret=monthly_cross.MthRet.notna() & monthly_cross.valid_returns.eq(monthly_cross.days)
    delta=(monthly_cross.growth-1-monthly_cross.MthRet).abs()
    # Six-decimal source rounding can accumulate in the daily chain; use 0.5 bp absolute tolerance.
    vol_ok=monthly_cross.MthVol.notna() & monthly_cross.volume.gt(0)
    confirmed=monthly_cross.MthRetFlg.eq('CR') & fullret
    stats.update({'monthly_compound_comparable_no_missing_daily':int(fullret.sum()),
                  'monthly_compound_within_0.5bp':int((fullret & delta.le(.00005)).sum()),
                  'monthly_regular_CR_comparable':int(confirmed.sum()),
                  'monthly_regular_CR_above_0.5bp':int((confirmed & delta.gt(.00005)).sum()),
                  'monthly_volume_comparable':int(vol_ok.sum()),
                  'monthly_volume_mismatches':int((vol_ok & monthly_cross.MthVol.ne(monthly_cross.volume)).sum())})
    save(out, 'monthly_compounding_exceptions',monthly_cross.loc[fullret & delta.gt(.00005),
         ['PERMNO','month','MthRet','growth','MthRetFlg','MthDelFlg','days','valid_returns']].assign(absolute_return_difference=delta))
    missed_daily=dm.rename(columns={'month':'target_month','days':'next_daily_rows','halted_days':'next_halt_rows'})
    missing=missing.merge(missed_daily[['PERMNO','target_month','next_daily_rows','next_halt_rows','valid_returns']],
                          on=['PERMNO','target_month'],how='left',validate='1:1')
    missing=missing.merge(pd.concat(statuses),on=['PERMNO','signal_date','target_month'],how='left',validate='1:1')
    save(out, 'missing_labels_in_sample',missing[['PERMNO','signal_date','target_month','label_status','leaves_next_pool',
         'delisting_timing','delistingdt','deldlydt','delactiontype','delret','delretmisstype','MthDelFlg','MthRetFlg',
         'next_delist_flag','next_ret_flag','DlyPrcFlg','DlyDelFlg','TradingStatusFlg','next_daily_rows','next_halt_rows','valid_returns']])
    delz=event.merge(pd.concat(delist_daily)[['PERMNO','DlyCalDt','DlyRet','DlyDelFlg','DlyPrcFlg']],
                     on='PERMNO',how='left',validate='1:1')
    delz['difference']=(delz.delret-delz.DlyRet).abs()
    # Compare at source precision, not binary floating-point boundaries.
    delz['difference']=delz.difference.round(10)
    delz['return_month']=delz.deldlydt.astype('string').str[:7]
    mz=monthly[['PERMNO','month','MthDelFlg','MthRetFlg','MthRet']].rename(columns={'month':'return_month'})
    delz=delz.merge(mz,on=['PERMNO','return_month'],how='left',validate='m:1')
    save(out, 'delisting_reconciliation',delz[['PERMNO','delistingdt','deldlydt','delactiontype','delreasontype','delret','delretmisstype',
         'DlyDelFlg','DlyPrcFlg','DlyRet','difference','MthDelFlg','MthRetFlg','MthRet']])
    a=pd.concat(action_tests,ignore_index=True)
    split=a.distype.eq('FRS') & a.disfacpr.notna() & a.DlyFacPrc.notna()
    a['split_factor_difference']=(a.DlyFacPrc-(1+a.disfacpr)).where(split)
    a['cum_factor_ratio_diff']=(a.previous_cum_factor/a.DlyCumFacPr-(1+a.disfacpr)).where(split)
    dividend=a.distype.eq('CD') & a.previous_price.gt(0) & a.DlyRet.notna() & a.DlyRetx.notna() & a.disdivamt.notna()
    a['dividend_amount_diff']=(a.DlyOrdDivAmt-a.disdivamt).where(dividend).round(10)
    a['dividend_return_diff']=(a.DlyRet-a.DlyRetx-a.DlyOrdDivAmt/a.previous_price).where(dividend)
    summary_actions={
        'all_company_action_counts':distributions.distype.value_counts().to_dict(),
        'single_event_FRS_days_matched_comparable':int(split.sum()),
        'single_event_FRS_factor_matches_abs_tol_1e-6':int(a.split_factor_difference.abs().le(1e-6).sum()),
        'single_event_FRS_cumfactor_comparable':int(a.cum_factor_ratio_diff.notna().sum()),
        'single_event_FRS_cumfactor_matches_abs_tol_1e-6':int(a.cum_factor_ratio_diff.abs().le(1e-6).sum()),
        'single_USD_ordinary_divs_price_and_returns_comparable':int(dividend.sum()),
        'single_USD_ordinary_amount_match_abs_tol_1e-6':int(a.dividend_amount_diff.abs().le(1e-6).sum()),
        'single_USD_dividend_return_match_abs_tol_2e-6':int(a.dividend_return_diff.abs().le(2e-6).sum())}
    chosen=a[(a.PERMNO.eq(14593)&a.distype.eq('FRS'))|a.dividend_return_diff.abs().gt(2e-6)|
             a.dividend_amount_diff.abs().gt(1e-6)|a.split_factor_difference.abs().gt(1e-6)]
    save(out, 'corporate_action_examples',pd.concat([a[split].head(3),a[dividend].head(3),chosen]).drop_duplicates()[[
        'PERMNO','DlyCalDt','distype','disdivamt','disfacpr','previous_price','DlyPrc','DlyFacPrc','previous_cum_factor',
        'DlyCumFacPr','DlyOrdDivAmt','DlyRet','DlyRetx','split_factor_difference','cum_factor_ratio_diff',
        'dividend_amount_diff','dividend_return_diff']])
    save(out, 'anomaly_examples',audit_examples)
    # CRSP can recognize next-month delisting value in the delisting month's aggregate.
    event_month = delz.delistingdt.astype('string').str[:7]
    cross=delz.loc[event_month.ne(delz.return_month).fillna(False),
                   ['PERMNO','delistingdt','deldlydt','delret','DlyRet']].copy()
    cross['month']=cross.delistingdt.str[:7]
    cross=cross.merge(monthly_cross[['PERMNO','month','growth','MthRet','MthRetFlg','MthDelFlg','days','valid_returns']],
                      on=['PERMNO','month'],how='left',validate='1:1')
    cross['complete_daily']=cross.days.notna() & cross.days.eq(cross.valid_returns)
    cross['calendar_only_error']=(cross.growth-1-cross.MthRet).abs()
    cross['with_payout_error']=(cross.growth*(1+cross.DlyRet)-1-cross.MthRet).abs()
    cross=cross.merge(members[['PERMNO','month','signal_date']],on=['PERMNO','month'],how='left',validate='1:1')
    save(out, 'cross_month_delisting',cross)
    exceptions=monthly_cross.loc[fullret & delta.gt(.00005),['PERMNO','month']]
    explain=exceptions.merge(cross,on=['PERMNO','month'],how='left',validate='1:1')
    missing_quote=missing[missing.label_status.eq('no_next_month_quote')]
    boundary={
        'cross_calendar_month_events':len(cross),
        'cross_month_and_in_index_on_last_trading_day':int(cross.signal_date.notna().sum()),
        'cross_month_complete_compounding_cases':int(cross.complete_daily.sum()),
        'all_daily_vs_monthly_mismatches_over_0.5bp':len(explain),
        'mismatches_resolved_by_next_month_dedicated_payout':int(explain.with_payout_error.le(.00005).sum()),
        'no_next_quote_last_trade_on_signal':int(missing_quote.delistingdt.eq(missing_quote.signal_date).sum()),
        'no_next_quote_dedicated_delist_row_on_signal':int(missing_quote.DlyDelFlg.eq('Y').sum()),
        'no_next_quote_single_nonmissing_day_following_month':int((missing_quote.next_daily_rows.eq(1)&
                                                                 missing_quote.valid_returns.eq(1)).sum()),
    }
    summary={
        'row_basis':'market diagnostics use unique PERMNO-date securities; observations outside membership are included except member_*.',
        'thresholds':{'absolute_return':.5,'net_membership_change':3,'gross_membership_change':15},
        'membership':dict(invariant,all_ever_members=len(in_dates),month_end_ever_members=members.PERMNO.nunique(),
            month_end_rows=len(members),daily_member_rows=sum(map(len,in_dates.values())),months=len(end),trading_days=len(dates),
            last_month_members=len(previous),former_members=len(set(in_dates)-previous),
            min_daily_members=int(member_count.min()),max_daily_members=int(member_count.max()),
            min_month_end_members=int(month_stats.members.min()),max_month_end_members=int(month_stats.members.max()),
            anomaly_months=month_stats.loc[month_stats.review_flag,'month'].tolist(),
            total_delisted_in_history=len(set(in_dates)&set(event.PERMNO)),selected_ids_in_stock_history=len(set(in_dates)&all_history_ids),
            in_month_end_portfolio_dates=int(on_or_before_signal.sum())),
        'label_status':labels.label_status.value_counts().to_dict(),
        'in_sample_missing':missing.delisting_timing.value_counts().to_dict(),
        'in_sample_missing_from_next_month_exit':int(missing.leaves_next_pool.sum()),
        'exit_next_month_comparable':int(labels.leaves_next_pool.sum()),
        'exit_next_month_observed_return':int((labels.leaves_next_pool & labels.next_ret.notna()).sum()),
        'missing_with_halted_signal_or_next_daily':int((missing.TradingStatusFlg.isin(['H','S']) | missing.next_halt_rows.gt(0)).sum()),
        'delist_event':{'events':len(event),'nonmissing_delret':int(event.delret.notna().sum()),'action_types':event.delactiontype.value_counts().to_dict(),
            'reasons':event.delreasontype.value_counts().to_dict(),'DlyDelFlg_Y_on_declared_DelDlyDt':int(delz.DlyDelFlg.eq('Y').sum()),
            'DlyRet_and_DelRet_nonmissing':int(delz.difference.notna().sum()),'equal_to_1e-6':int(delz.difference.le(1e-6).sum())},
        'identifiers':{'name_history_rows_intersecting_window':len(names),'permnos_with_multiple_tickers':int(ticker_counts.gt(1).sum()),
            'tickers_shared_by_multiple_permnos':int(reused.gt(1).sum())},
        'daily_key_check':dict(duplicate),'monthly_key_check':ms,
        'flags':{k:dict(v) for k,v in flags.items()},'quality_counts':dict(stats),
        'observed_ranges':{k:[float(np.nanmin(v)),float(np.nanmax(v))] for k,v in ranges.items()},
        'corporate_actions':summary_actions,'timing_boundary':boundary,
        'sources':{
          'official_crsp_ciz':'https://indexes.morningstar.com/docs/guide/crsp-us-stock-databases-guide-for-flat-file-format-2-0?isRdp=true',
          'official_ciz_flags_p63':'https://assets.contentstack.io/v3/assets/bltabf2a7413d5a8f05/bltb7f7b7bd614e55a3/6a71c517e35d02a71403136d/CRSP_US_Stock_Databases_Guide_for_Flat_File_Format_2_0.pdf#page=63',
          'official_crsp_calculations_pp5_7_10_12':'https://indexes.morningstar.com/api/docs/6a454f3183e511651648cf28'}
    }
    with (out/'market_summary.json').open('w',encoding='utf-8',newline='\n') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2,default=lambda v:v.item())
        f.write('\n')
    print('Market audit',summary['membership'],summary['in_sample_missing'],summary['delist_event'])

if __name__=='__main__':
    main()
