import pandas as pd
a=pd.read_csv('paper/experiments_annual.csv')
a=a[(a.test=='spatiotemporal')&a.variant.str.isnumeric()]
x=a.groupby(['year','model'])[['r2','hot_mae_c']].mean()
print(x.unstack().round(4).to_string())
r=[]
for y in range(2018,2026):
 s=x.drop(y,level=0).groupby('model').mean()
 for m,v in s.iterrows():r.append([y,m,v.r2,v.hot_mae_c,s.r2.idxmax(),s.hot_mae_c.idxmin()])
t=pd.DataFrame(r,columns=['omitted','model','r2','hot_mae','r2_leader','hot_mae_leader'])
print(t.iloc[::3].to_string(index=False));t.to_csv('omit.csv',index=False)
v=pd.read_csv('results/annual_scores.csv').query('test=="spatiotemporal" and subset=="all"').pivot(index='year',columns='model',values='r2')
q=[]
for y in range(2021,2026):
 m=v.loc[:y-1].mean().idxmax()
 q.append([y,m,v.loc[y,m]])
print(q)
print('ablation');print(pd.read_csv('paper/experiments_annual.csv').query("test=='spatiotemporal' and model=='XGBoost-15'").pivot(index='year',columns='variant',values='r2')[['590','coords','neighbors']])
from zipfile import ZipFile
from pathlib import Path
import numpy as np
z=ZipFile(next(Path('.').glob('Fairfax_UrbanHeat*.zip')))
obs=pd.concat([pd.read_csv(z.open(f)).drop_duplicates() for f in z.namelist() if f.endswith('.csv') and int(f[-8:-4])>=2018])
g=pd.read_csv('paper/seed_predictions.csv.gz').query('test=="spatiotemporal"').merge(obs[['year','longitude','latitude','LST_OBS_COUNT','easting_m','northing_m','LST_C']],on=['year','longitude','latitude'],validate='m:1')
assert len(g)==3*36213 and np.allclose(g.LST_C_x,g.LST_C_y)
g['LST_C']=g.LST_C_x
g['core']=((g[['easting_m','northing_m']]%4000-2000).abs()<=1000).all(axis=1)
out=[]
for lab,df in [('original',g),('3+ observations',g[g.LST_OBS_COUNT>=3]),('center 2 km of block',g[g.core])]:
 for (m,y),grp in df.groupby(['model','year']):
    o=grp.LST_C
    e=grp.filter(regex='^seed').sub(o,axis=0)
    def hot(k):return e.loc[o.nlargest(int(np.ceil(len(o)*k)),keep='last').index].abs().mean().mean()
    out.append([lab,m,y,len(o),1-e.pow(2).mean().mean()/o.var(ddof=0),e.abs().mean().mean(),hot(.1),hot(.05)])
b=pd.DataFrame(out,columns=['filter','model','year','n','r2','mae','hot10','hot5'])
b.to_csv('checks.csv',index=False)
print(b.groupby(['filter','model']).agg(dict(n='sum',r2='mean',mae='mean',hot10='mean',hot5='mean')).round(4).to_string())
