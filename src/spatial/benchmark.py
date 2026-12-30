from split import *
import base_split,far.split as distant
r=[]
for design,fn,k in [('base',base_split.split,5),('wide',split,5),('far',distant.split,2)]:
 for y in range(2018,2026):
    obs=rows.LST_C.values
    est=np.full(len(obs),np.nan)
    for f in range(k):
        ref,t=fn(y,f)[2:]
        d=rows.iloc[ref].assign(offset=offset[ref]).groupby('LANDCOVER').offset.mean()
        est[t]=rows.LANDCOVER.iloc[t].map(d).fillna(offset[ref].mean()).values+air[t]
    o=obs[years==y];e=est[years==y]-o
    assert np.isfinite(e).all()
    hot=np.argsort(o,kind='stable')[-int(np.ceil(len(o)*.1)):]
    r.append([design,y,1-np.mean(e**2)/o.var(),abs(e).mean(),np.sqrt(np.mean(e**2)),e.mean(),abs(e[hot]).mean(),e[hot].mean()])
b=pd.DataFrame(r,columns='design year R2 MAE RMSE bias hot_MAE hot_bias'.split())
print(b.groupby('design').mean().round(5))
b.to_csv('benchmark.csv',index=False)
