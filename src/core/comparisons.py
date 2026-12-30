from diagnose import *
from itertools import combinations
# Conditional paired intervals. Resample the same blocks across years, holding hotspot membership fixed.
def boot(d,vals):
    block=(d.easting_m//4000)*10000+(d.northing_m//4000)
    a=pd.DataFrame(vals,index=d.index)
    a['n']=1.
    s=a.groupby([block,d.year]).sum().unstack(fill_value=0)
    draws=np.random.default_rng(590).multinomial(len(s),[1/len(s)]*len(s),size=2000)
    r=(draws@s.values).reshape(len(draws),len(vals)+1,-1)
    assert (r[:,-1]>0).all()
    means=(r[:,:-1]/r[:,[-1]]).mean(-1)
    avg=a.groupby(d.year).mean().mean()
    return dict(zip(vals,[(avg[k],*np.quantile(means[:,i],[.025,.975])) for i,k in enumerate(vals)]))
g=data.query('test=="spatiotemporal"').copy()
g['hot']=g.groupby('year').LST_C.transform(lambda s:s.rank(method='first',ascending=False)<=np.ceil(len(s)*.1))
out=[]
for mode,q in [('all',g),('hot',g[g.hot])]:
    diffs={a+' minus '+b:abs(q[a]-q.LST_C)-abs(q[b]-q.LST_C) for a,b in combinations(M,2)}
    for name,(value,lo,hi) in boot(q,diffs).items():out.append([mode,name,value,lo,hi])
r=pd.DataFrame(out,columns=['sites','MAE_difference','value','lower','upper'])
r.to_csv('paper/paired_MAE.csv',index=False);print(r)
g['sensor_error']=g['XGBoost-15']-g.LST_C
g['bx']=g.easting_m//4000;g['by']=g.northing_m//4000
g.groupby(['year','bx','by']).agg(n=('site','size'),bias=('sensor_error','mean'),mae=('sensor_error',lambda x:x.abs().mean())).to_csv('paper/error_blocks.csv')
print('Indices outside [-1,1]',((rows[['NDVI','NDBI']].abs()>1).any(axis=1)).sum())
if __name__=='__main__':
 import sys
 if 'scenario' in sys.argv:
    s=pd.read_csv('paper/scenario_sites.csv.gz')
    s['model']='XGBoost'
    nn=pd.concat([pd.read_csv(f'more/nn_effects_{i}.csv') for i in range(5)])
    x=nn.merge(s[['site','scenario','fold']],on=['site','scenario','fold'],validate='m:1')
    assert len(x)==2*len(s)
    z=pd.concat([s[x.columns],x]).merge(rows.loc[years==2025,['site','easting_m','northing_m','year']],on='site',validate='m:1')
    assert not z.duplicated(['model','scenario','site']).any()
    z.to_csv('paper/scenario_three_models.csv.gz',index=False)
    out=[]
    for (label,m),q in z.groupby(['scenario','model']):
        estimate,lo,hi=boot(q,{'change':q.delta_c})['change']
        out.append([label,m,len(q),estimate,lo,hi,q.delta_c.median(),(q.delta_c<-.01).mean(),(q.delta_c>.01).mean()])
    a=pd.DataFrame(out,columns=['scenario','model','n','mean','lo','hi','median','cool_fraction','warm_fraction'])
    a.to_csv('paper/scenario_comparison.csv',index=False)
    print(a.round(3).to_string(index=False))
