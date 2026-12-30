import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
models=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
pretty=['XGBoost','Spatial Attention LSTM','ResNet–Transformer']
tags=['G5','G10','G15','D5','D10','D15','IG','ID']
def combine(q):return pd.concat([pd.read_csv('study/more/'+q+str(i)+'.csv') for i in range(5)],ignore_index=True)
g=combine('test');flag=combine('flags')
assert len(g)==8*2907*3 and not g.duplicated(['model','site','scenario']).any() and g.site.nunique()==2907
assert g.groupby(['site','model']).baseline.nunique().max()==1 and np.allclose(g.estimate-g.baseline,g.delta)
assert len(flag)==2907*8 and not flag.duplicated(['site','scenario']).any()
s=g.pivot_table(index='scenario',columns='model',values='delta').loc[tags,models]
outside=flag.groupby('scenario').outside.mean().loc[tags]*100
print(s.to_string());print(outside)
g.merge(flag,on=['scenario','site'],validate='many_to_one').to_csv('scenario_sites.csv.gz',index=False)
s.assign(outside_percent=outside).to_csv('scenario_means.csv')
labels=['Vegetation +0.05','Vegetation +0.10','Vegetation +0.15','Development +0.05, +5 pp','Development +0.10, +10 pp','Development +0.15, +15 pp','Integrated greening','Integrated urbanization']
fig,ax=plt.subplots(figsize=(8.2,4.6));y=np.arange(8)*1.05
for j,col in enumerate(['#135b80','#c4510f','#12745f']):
 ax.barh(y+(j-1)*.26,s.iloc[:,j],height=.245,color=col,label=pretty[j])
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_axisbelow(True);ax.grid(axis='x',color='#dddddd',lw=.65)
ax.axvline(0,color='black',lw=.85);ax.set_xlabel('Mean change in estimated summer LST (°C)',fontsize=11)
ax.legend(loc='lower center',bbox_to_anchor=(.27,1.01),frameon=False,ncol=3,fontsize=10,columnspacing=1.5,handlelength=1.6)
ax.spines[['top','left','right']].set_visible(False);ax.tick_params(axis='y',length=0,pad=6)
fig.tight_layout(pad=.45);fig.savefig('scenario_plot.png',dpi=450)
