from pathlib import Path
import pandas as pd,numpy as np
a=pd.read_csv('coverage.csv')
y=a.pivot(index='site',columns='year',values='LST_C')
annual=y.mean()
models=sorted(p.stem[:-2] for p in Path('runs').glob('*_1.npz'))
assert len(models)==20
out=[]
panel=[]
for h in range(1,6):
 yr=2020+h
 ids=np.load(f'runs/{models[0]}_{h}.npz')['site']
 obs=y.loc[ids,yr];valid=obs.notna()
 frame=pd.DataFrame({'observed':obs,'year':yr})
 for name in models+['2020 value','2016–20 mean','Linear trend']:
  if name in models:
   z=np.load(f'runs/{name}_{h}.npz'); assert np.array_equal(ids,z['site'])
   pred=z['pred'].astype(float);n=int(z['n'])
  else:
   n=None
   if name=='Linear trend':pred=np.full(len(ids),np.polyval(np.polyfit(np.arange(2013,2021),annual.loc[2013:2020],1),yr))
   else:pred=y.loc[ids,2020].values if name=='2020 value' else y.loc[ids,2016:2020].mean(1).values
  frame[name]=pred
  err=frame[name]-obs
  assert err.count()==valid.sum()
  out.append([name,yr,n,valid.sum(),obs.mean(),frame.loc[valid,name].mean(),abs(err.mean()),abs(err).mean(),annual[yr],pred.mean(),abs(pred.mean()-annual[yr])])
 panel.append(frame)
pd.concat(panel).to_csv('site_predictions.csv.gz')
df=pd.DataFrame(out,columns=['model','year','training_pairs','paired_sites','observed_paired','predicted_paired','paired_mean_AE','site_MAE','observed_all','predicted_origin_sample','all_mean_AE'])
df.to_csv('annual.csv',index=False)
s=df.groupby('model')[['paired_mean_AE','site_MAE','all_mean_AE']].mean().sort_values('paired_mean_AE')
s.to_csv('summary.csv');print(s.round(4))
print(df[df.model=='XGBoost-15'].round(2).to_string(index=False))
