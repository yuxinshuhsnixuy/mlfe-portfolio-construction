# Draws the four report figures from sealed result CSVs (read-only).
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':'#e3e3e3','grid.linewidth':0.6,'axes.edgecolor':'#555','legend.frameon':False})
import sys, os
# Run from the report/ folder: python make_figures.py
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")+os.sep
os.makedirs("fig",exist_ok=True)
A=R+"final_submission_audit_06_v04/"
C={'Ridge':'#257de0','LightGBM':'#f47230','RF':'#00b894'}
spec={'M1':('M1 Ridge','Ridge','-'),'M2':('M2 LightGBM','LightGBM','-'),'M5':('M5 Random Forest','RF','-'),
      'M3':('M3 PCA Ridge','Ridge','--'),'M4':('M4 PCA LightGBM','LightGBM','--'),'M6':('M6 PCA Random Forest','RF','--')}
n=pd.read_csv(A+"core/Core_Verified_NAV.csv",parse_dates=['date'])
# Fig1 cumulative
fig,ax=plt.subplots(figsize=(6.6,3.5))
for m in ['M1','M2','M5','M3','M4','M6']:
    x=n[(n.model_id==m)&(n.cost_bps==5)]
    lab,f,ls=spec[m]; ax.plot(x.date,x.nav,ls,color=C[f],lw=1.4,label=lab)
x=n[n.model_id=='SP500_TR']; ax.plot(x.date,x.nav,color='#222',lw=1.6,label='S&P 500 TR (no fees)')
x=n[n.model_id=='EW']; ax.plot(x.date,x.nav,':',color='#555',lw=2.2,zorder=5,label='Same-pool EW, 5 bps (first 9 months)')
ax.axvline(pd.Timestamp('2025-08-01'),color='#aaa',lw=0.7); ax.text(pd.Timestamp('2025-07-20'),0.62,'M6 ends\n2025-08-01',ha='right',fontsize=7,color='#555')
ax.set_ylabel('Growth of \\$1'); ax.set_xlim(pd.Timestamp('2020-01-15'),pd.Timestamp('2026-01-10'))
ax.legend(ncol=2,fontsize=7.2,loc='upper left')
fig.tight_layout(); fig.savefig('fig/cumulative.pdf'); plt.close()
# Fig2 PCA
d=pd.read_csv(R+"formal_oos_v04/core_03/fits/M3/pca_diagnostics.csv")
L=pd.read_csv(R+"formal_oos_v04/core_03/fits/M3/pca_loadings.csv")
W=L.pivot(index='feature',columns='component',values='loading')
order=['mom_3m','mom_6m','mom_12_1','ma20_60','ma50_200','sector_relative_6m','vol_21d','vol_63d','vol_252d','idio_vol_252d','beta_252d','avg_dollar_volume_21d','relative_volume']
W=W.loc[order]
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.8,3.3),gridspec_kw={'width_ratios':[1,1.15]})
k=d.component.values; ev=d.explained_variance_ratio.values*100; cv=d.cumulative_variance_ratio.values*100
a1.bar(k,ev,color=['#257de0' if r else '#b6d5f8' for r in d.retained],width=0.7)
a1.plot(k,cv,'-o',color='#222',ms=3,lw=1.2); a1.axhline(90,color='#999',lw=0.7,ls='--')
a1.text(13.3,91.5,'90% rule',fontsize=7,ha='right',color='#555')
a1.annotate('6 PCs: 90.93%',(6,cv[5]),xytext=(7.5,70),fontsize=7.5,arrowprops=dict(arrowstyle='-',color='#555',lw=0.6))
a1.set_xticks(k); a1.set_xlabel('Component'); a1.set_ylabel('% of standardized feature variance'); a1.set_ylim(0,105)
a1.set_title('(a) Scree, final training set',fontsize=9)
cm=LinearSegmentedColormap.from_list('d',['#1757ac','#f5f5f5','#c4501a'])
im=a2.imshow(W.values,cmap=cm,vmin=-0.85,vmax=0.85,aspect='auto')
a2.set_xticks(range(6)); a2.set_xticklabels([f'PC{i}' for i in range(1,7)]); a2.set_yticks(range(13)); a2.set_yticklabels(order,fontsize=7)
a2.grid(False)
for i in range(13):
    for j in range(6):
        v=W.values[i,j]; a2.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=5.6,color='white' if abs(v)>0.5 else '#222')
a2.set_title('(b) Loadings of retained components',fontsize=9)
fig.tight_layout(); fig.savefig('fig/pca.pdf'); plt.close()
# Fig3 costs & turnover
p=pd.read_csv(A+"core/Core_Performance.csv")
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.8,2.9))
for m in ['M1','M2','M5','M3','M4','M6']:
    x=p[p.model_id==m].sort_values('cost_bps'); lab,f,ls=spec[m]
    a1.plot(x.cost_bps,x.net_cagr*100,ls,marker='o',ms=3,color=C[f],lw=1.3,label=lab)
a1.set_xticks([0,5,10,25]); a1.set_xlabel('One-way cost (bps)'); a1.set_ylabel('Net CAGR (%)')
a1.set_title('(a) Net CAGR by cost level',fontsize=9); a1.legend(fontsize=6.5,ncol=1,loc='lower left')
ms=['M1','M3','M2','M4','M5','M6']
x=p[(p.cost_bps==5)].set_index('model_id').loc[ms]
cols=[C[spec[m][1]] for m in ms]
bars=a2.bar(range(6),x.mean_monthly_turnover_half*100,color=cols,width=0.65)
for b,m in zip(bars,ms):
    if spec[m][2]=='--': b.set_hatch('////'); b.set_edgecolor('white')
for i,v in enumerate(x.mean_monthly_turnover_half*100): a2.text(i,v+1,f'{v:.1f}',ha='center',fontsize=7)
a2.set_xticks(range(6)); a2.set_xticklabels(ms); a2.set_ylabel('Mean monthly half-turnover (%)'); a2.set_ylim(0,72)
a2.set_title('(b) Turnover at 5 bps (hatched = PCA)',fontsize=9)
fig.tight_layout(); fig.savefig('fig/costs.pdf'); plt.close()

# Fig4
ic=pd.read_csv(A+"core/Core_Monthly_Rank_IC.csv",parse_dates=['signal_date'])
fig,ax=plt.subplots(figsize=(6.6,2.8))
for m in ['M1','M2','M5','M3','M4','M6']:
    x=ic[ic.model_id==m].sort_values('signal_date'); lab,f,ls=spec[m]
    ax.plot(x.signal_date,x.rank_ic.cumsum(),ls,color=C[f],lw=1.3,label=lab)
ax.axhline(0,color='#555',lw=0.7); ax.set_ylabel('Cumulative monthly Rank IC'); ax.set_xlabel('Signal month')
ax.legend(ncol=3,fontsize=7,loc='lower left')
fig.tight_layout(); fig.savefig('fig/rank_ic.pdf'); plt.close()
