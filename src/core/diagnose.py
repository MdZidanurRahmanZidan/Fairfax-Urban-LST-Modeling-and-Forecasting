from split import *
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from summarize import metrics
from statsmodels.stats.multitest import multipletests
M=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
C={11:'Open water',21:'Developed open space',22:'Low intensity',23:'Medium intensity',24:'High intensity',31:'Barren',41:'Deciduous forest',42:'Evergreen forest',43:'Mixed forest',52:'Shrub/scrub',71:'Grassland',81:'Pasture/hay',82:'Cultivated crops',90:'Woody wetlands',95:'Emergent wetlands'}
cols=['year','grid_x','grid_y','latitude','longitude','test','fold','LST_C',*M]
data=pd.read_csv('results/predictions.csv.gz',usecols=cols).merge(rows[['year','grid_x','grid_y','site','LANDCOVER','LST_OBS_COUNT','easting_m','northing_m','AIR_2M_C']],on=['year','grid_x','grid_y'],how='left',validate='m:1')
assert data.LANDCOVER.notna().all()
data['cover']=data.LANDCOVER.map(C)
assert data.cover.notna().all()
data['count_bin']=pd.cut(data.LST_OBS_COUNT,[0,1,2,5,100],labels=['1','2','3-5','6+'])
def aggregate():
 for fld in ['cover','count_bin']:
    rows_out=[]
    for (test,cat),gg in data.groupby(['test',fld],observed=True):
        for period,g in [('Pooled',gg),*gg.groupby('year')]:
            obs=g.LST_C.values
            for m in M:
                e=g[m].values-obs
                r2=1-np.mean(e**2)/np.var(obs) if len(obs)>=30 and np.var(obs)>0 else np.nan
                rows_out.append([test,cat,period,m,len(g),g.site.nunique(),obs.mean(),np.abs(e).mean(),np.sqrt((e**2).mean()),e.mean(),r2])
    pd.DataFrame(rows_out,columns=['test',fld,'year','model','n','sites','obs_mean','MAE','RMSE','bias','r2']).to_csv(f'paper/{fld}_errors.csv',index=False)
def moran():
 res=[]
 rng=np.random.default_rng(590)
 for year,g in data.query("test=='spatiotemporal'").groupby('year'):
    xy=g[['easting_m','northing_m']].values
    dist,idx=cKDTree(xy).query(xy,k=9)
    W=csr_matrix((np.ones(len(xy)*8), (np.repeat(np.arange(len(xy)),8),idx[:,1:].ravel())), shape=(len(xy),len(xy)))
    W=W.maximum(W.T);W=W.multiply(1/np.asarray(W.sum(axis=1))).tocsr()
    assert W.diagonal().sum()==0
    for m in M:
        e=(g[m]-g.LST_C).values
        z=e-e.mean()
        value=(z@(W@z))/(z@z)
        ge=0
        for _ in range(27):
            a=rng.permuted(np.tile(z,(37,1)),axis=1)
            ge+=np.sum((a*(W@a.T).T).sum(1)/(z@z)>=value)
        res.append([int(year),m,len(g),np.median(dist[:,-1]),value,(ge+1)/1000])
 r=pd.DataFrame(res,columns=['year','model','n','median_8th_neighbor_m','Moran_I','positive_p'])
 r['FDR_p']=multipletests(r.positive_p,method='fdr_bh')[1]
 r.to_csv('paper/moran.csv',index=False)
 print(r.groupby('model').Moran_I.agg(['min','mean','max']))
def baseline():
 out=[]
 for y in range(2018,2026):
    for design,ff in [('temporal',[-1]),('spatiotemporal',range(5))]:
        pred=np.zeros((len(rows),3))
        for f in ff:
            ref,t=split(y,f)[2:]
            pred[t,0]=rows.LST_C.values[ref].mean()
            pred[t,1]=offset[ref].mean()+air[t]
            d=rows.iloc[ref].assign(offset=offset[ref]).groupby('LANDCOVER').offset.mean()
            pred[t,2]=rows.LANDCOVER.iloc[t].map(d).fillna(offset[ref].mean()).values+air[t]
        for k,m in enumerate(['Training mean','Air plus mean offset','Air plus class offset']):
            out.append(dict(year=y,test=design,model=m,**metrics(rows.LST_C.values[years==y],pred[years==y,k])))
 pd.DataFrame(out).to_csv('paper/simple_baselines.csv',index=False)
if __name__=='__main__':aggregate();baseline();moran()
