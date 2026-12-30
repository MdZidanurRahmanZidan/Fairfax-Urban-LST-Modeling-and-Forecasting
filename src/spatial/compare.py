import pandas as pd, numpy as np
p=pd.read_csv('predictions.csv.gz')
q=pd.read_csv('far/predictions.csv.gz')
assert p[['year','site','LST_C']].equals(q[['year','site','LST_C']])
a=pd.read_csv('annual.csv')
b=pd.read_csv('far/annual.csv').query('side=="all"').drop(columns='side').assign(design='far')
c=pd.read_csv('benchmark.csv').assign(model='Air plus class offset')
s=pd.concat([a,b,c],ignore_index=True)
cols=['R2','MAE','RMSE','bias','hot_MAE','hot_bias']
s.groupby(['design','model'])[cols].mean().to_csv('comparison.csv')
r=[]
for d,f in s.query('design!="calibration"').groupby('design'):
 for metric in ['R2','hot_MAE','MAE']:
    v=f.pivot(index='year',columns='model',values=metric)
    for y in [0]+list(v.index):
        t=v if y==0 else v.drop(y)
        mean=t.mean()
        leader=mean.idxmax() if metric=='R2' else mean.idxmin()
        r.append(dict(design=d,metric=metric,omitted=y,leader=leader,**mean.to_dict()))
pd.DataFrame(r).to_csv('ranking_sensitivity.csv',index=False)
for df in [p,q]:
 for m in ['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']:
    for y,v in df.groupby('year'):
        err=v[m]-v.LST_C
        g=s.query('year==@y and model==@m').set_index('design').loc['wide' if df is p else 'far']
        assert abs(g.R2-(1-np.sum(err**2)/np.sum((v.LST_C-v.LST_C.mean())**2)))<1e-10
        hot=v.LST_C.rank(method='first',ascending=True)>len(v)-np.ceil(.1*len(v))
        assert abs(g.hot_MAE-abs(err[hot]).mean())<1e-10
print('Verified all new main annual R2 and hottest-decile MAE values')
print(s.groupby(['design','model'])[cols].mean().round(4).to_string())
print(pd.DataFrame(r).query('omitted!=0').groupby(['design','metric','leader']).size())
