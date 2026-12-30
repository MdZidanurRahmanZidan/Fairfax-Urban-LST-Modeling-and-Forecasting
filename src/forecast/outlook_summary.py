import numpy as np,pandas as pd
models=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
out=[]
for h in range(1,6):
 z=pd.DataFrame()
 for name in models:
  a=np.load(f'future/{name}_{h}.npz')
  if z.empty:z['site']=a['site']
  assert len(z)==4288 and np.array_equal(z.site,a['site']) and np.isfinite(a['pred']).all()
  z[name]=a['pred'].astype(float)
 z['year']=2025+h
 out.append(z)
df=pd.concat(out);df.to_csv('future_sites.csv.gz',index=False)
m=df.groupby('year')[models].mean();m.to_csv('future_means.csv');print(m.to_string())
