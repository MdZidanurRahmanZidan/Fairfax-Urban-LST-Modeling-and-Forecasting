"""New renderings of the archived results. No training or internet required."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
out = root/'figures'
out.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(root/'reference'/(name+'.csv'))
def save(fig, label):
    fig.savefig(out/f'figure_{label}.png', bbox_inches='tight', dpi=300)
    plt.close(fig)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
colors = ['#165879','#b34b13','#087965']
names = ['XGBoost','Spatial Attention LSTM','ResNet–Transformer']
models = ['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
x = read('core__paper__SHAP_ranking').iloc[::-1]
fig,ax = plt.subplots(figsize=(7,4))
ax.barh(x.feature.str.replace('_shap','').str.replace('_',' '),x.mean_absolute_group_shap,color=colors[0])
ax.set_xlabel('Mean absolute grouped SHAP value (°C)')
save(fig,4)
x = read('spatial__coverage_annual')
fig,(a,b) = plt.subplots(2,1,figsize=(8,5),sharex=True,layout='constrained')
a.plot(x.year,100*x.coverage,'o-',color=colors[0],label='All sites')
a.plot(x.year,100*x.hot_coverage,'^-',color=colors[1],label='Hottest 10%')
a.axhline(95,ls='--',color='gray',label='95% target')
a.legend(frameon=False,ncol=3,loc='lower left')
a.set_ylim(40,102)
a.set_ylabel('A   Coverage (%)')
b.plot(x.year,x.halfwidth,'o-',color=colors[2])
b.set_ylabel('B   Half-width (°C)')
b.set_xticks(x.year)
save(fig,6)
def bars(x,label,title):
    fig,ax=plt.subplots(figsize=(8,len(x)*.56+1))
    x[models].rename(columns=dict(zip(models,names))).plot.barh(ax=ax,color=colors,width=.76)
    ax.axvline(0,color='0.3',lw=.8)
    ax.set_xlabel(title)
    ax.set_ylabel('')
    ax.invert_yaxis()
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False)
    save(fig,label)
x = read('matching__figure_means').set_index('Unnamed: 0')
x.index=['A   Matched low','Matched moderate','Matched high','B   Development low','Development moderate','Development high','C   Integrated greening','Integrated urbanization']
bars(x,7,'Mean change in summer LST (°C)')
x=read('core__paper__annual_sample').query('year>=2013')
f=read('forecast__future_means')
trend=read('core__paper__outlook').query("series=='recent' and model=='Linear trend'")
fig,ax=plt.subplots(figsize=(9,4))
ax.axvspan(2025.5,2030.5,color='#eef3f5')
ax.plot(x.year,x.mean_c,'o-',color='#243641',label='Observed')
for m,n,c,style in zip(models,names,colors,['s-','^--','D-.']):
    ax.plot(f.year,f[m],style,color=c,label=n)
ax.plot(trend.year,trend.mean_c,'--',color='#905512',label='Linear trend')
ax.set_ylabel('Mean summer LST (°C)')
ax.set_xticks([2013,2015,2017,2019,2021,2023,2025,2027,2030])
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
save(fig,8)
x=read('core__paper__cover_errors').query("year=='Pooled' and test=='spatiotemporal'")
bars(x.pivot(index='cover',columns='model',values='MAE'),'S2','Mean absolute error (°C)')
