from diagnose import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from pathlib import Path
dir=Path('plots');dir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','text.color':'#162B3C','axes.labelcolor':'#162B3C','axes.edgecolor':'#87939a','axes.titleweight':'bold','axes.titlesize':11,'xtick.color':'#3A505E','ytick.color':'#3A505E','pdf.fonttype':42})
def save(fig,name):
 for suffix in ['png','pdf']:fig.savefig(dir/(name+'.'+suffix),dpi=340,bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
def trend():
 q=pd.read_csv('results/annual_scores.csv').query("test=='spatiotemporal' and subset=='all'")
 fig,ax=plt.subplots(figsize=(9,2.65))
 for m,name,marker,color in zip(M,['XGBoost','Attention LSTM','ResNet–Transformer'],['o','s','^'],['#00655c','#ad4615','#5067a3']):
    a=q[q.model==m]
    ax.plot(a.year,a.r2,marker=marker,lw=1.8,c=color,label=name,ms=5)
 ax.set_ylabel('Geographic R²');ax.set_xticks(a.year);ax.grid(axis='y',alpha=.25);ax.set_ylim(.56,.91)
 ax.legend(loc='lower right',ncol=3,frameon=False,fontsize=9)
 save(fig,'annual')
def mapline():
 g=data.query("test=='spatiotemporal' and year==2025")
 xx=g.easting_m.values/1000;yy=g.northing_m.values/1000
 fig,axes=plt.subplots(1,3,figsize=(9,3.75))
 for i,(ax,what,v) in enumerate(zip(axes,['Landsat LST','XGBoost estimate','Estimate − Landsat'],[g.LST_C,g[M[0]],g[M[0]]-g.LST_C])):
    a=ax.scatter(xx,yy,s=3.5,c=v,cmap='inferno' if i<2 else 'RdBu_r',vmin=27 if i<2 else -5,vmax=45 if i<2 else 5,lw=0)
    ax.set_aspect('equal');ax.set_title(what)
    ax.axis('off')
    cb=fig.colorbar(a,ax=ax,orientation='horizontal',pad=.02,shrink=.84,aspect=22,extend='both',ticks=[27,33,39,45] if i<2 else [-5,0,5])
    cb.ax.tick_params(labelsize=9)
    if i==0:
        ax.plot([xx.min()+1,xx.min()+11],[yy.min()+1]*2,color='k',lw=2)
        ax.text(xx.min()+6,yy.min()+2.4,'10 km',ha='center',fontsize=8)
 save(fig,'temperature')
def forecast():
 hist=pd.read_csv('paper/annual_sample.csv');future=pd.read_csv('paper/outlook.csv').query("series=='all'")
 f,ax=plt.subplots(figsize=(9,3.1))
 ax.axvspan(2025.5,2030.5,color='#eef2f6');ax.plot(hist.year,hist.mean_c,'o-',c='#273952',ms=4,label='Observed sample mean')
 for m,c in zip(['Linear trend','Damped Holt','Five-year mean','Random forest'],['#b34411','#116957','#4B65B0','#9b718d']):
    a=future[future.model==m];ax.plot(a.year,a.mean_c,'o-',label=m,color=c,ms=4)
 ax.set_xlim(1999.6,2030.6);ax.set_ylabel('Summer LST (°C)');ax.grid(axis='y',alpha=.2)
 ax.set_xticks([2000,2005,2010,2015,2020,2025,2030]);ax.legend(fontsize=8.5,ncol=3,frameon=False,loc='upper left')
 save(f,'outlook')
def extras():
 g=data.query("test=='spatiotemporal' and year==2025")
 s=pd.read_csv('paper/scenario_sites.csv.gz')
 v=pd.read_csv('paper/interval_sites.csv.gz').query("test=='spatiotemporal' and year==2025")
 r=pd.read_csv('paper/seed_predictions.csv.gz').query("test=='spatiotemporal' and year==2025 and model=='XGBoost-15'")
 fig,axes=plt.subplots(1,3,figsize=(9,3.75))
 for ax,title,df,var,cm,lo,hi in zip(axes,['Run-to-run SD','Interval half-width','Greener profile ΔLST'],[r,v,s[s.scenario=='analog']],['prediction_sd','halfwidth','delta_c'],['viridis','cividis','RdBu_r'],[0,v.halfwidth.min(),-2.5],[.6,v.halfwidth.max(),2.5]):
    p=g[['site','easting_m','northing_m']].merge(df[['site',var]],on='site')
    a=ax.scatter(p.easting_m/1000,p.northing_m/1000,s=4,c=p[var],lw=0,cmap=cm,vmin=lo,vmax=hi)
    ax.set_aspect('equal');ax.set_title(title);ax.axis('off')
    cb=fig.colorbar(a,ax=ax,orientation='horizontal',pad=.02,shrink=.85,aspect=22,extend='both');cb.locator=MaxNLocator(nbins=4);cb.update_ticks()
 save(fig,'uncertainty')
if __name__=='__main__':
 import sys
 if 'extras' in sys.argv:extras()
 else:trend();mapline();forecast()
