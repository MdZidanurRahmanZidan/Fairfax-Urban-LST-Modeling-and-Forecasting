from split import *
from scipy.spatial import cKDTree
models=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
panel=rows.loc[years>=2018,['year','site','LST_C','easting_m','northing_m','LANDCOVER','LST_OBS_COUNT']].copy()
panel['fold']=folds[panel.index]
assert len(panel)==36213
audit=[];fitlog=[]
for y in range(2018,2026):
 for f in range(2):
    tr,va,re,te=split(y,f)
    assert np.all(years[tr]<y-1) and np.all(years[va]==y-1) and np.all(years[re]<y)
    assert not np.intersect1d(sites[te],sites[re]).size
    g=cKDTree(coords[re]).query(coords[te],p=np.inf)[0]
    assert g.min()>14000
    panel.loc[te,'gap_m']=g
    audit.append([y,f,len(tr),len(va),len(re),len(te),g.min(),np.median(g)])
    for m in models:
        v=np.load(f'runs/{m}_{y}_{f}.npz')
        assert (v['index']==te).all() and np.array_equal(v['counts'],list(map(len,[tr,va,re,te])))
        panel.loc[te,m]=v['prediction']
        fitlog.append([y,f,m,v['steps'].item(),v['validation_mae'].item()])
pd.DataFrame(audit,columns='year fold train validation refit test refit_test_min_m refit_test_median_m'.split()).to_csv('audit.csv',index=False)
pd.DataFrame(fitlog,columns='year fold model duration validation_mae'.split()).to_csv('fitlog.csv',index=False)
assert not panel.isna().any().any()
panel.to_csv('predictions.csv.gz',index=False)
stats=[]
for year,d in panel.groupby('year'):
 for side,df in [('all',d),('west',d[d.fold==0]),('east',d[d.fold==1])]:
    o=df.LST_C
    hot=o.nlargest(int(np.ceil(len(o)*.1)),keep='last').index
    for m in models:
        e=df[m]-o
        stats.append([year,side,m,len(e),1-e.pow(2).mean()/o.var(ddof=0),e.abs().mean(),np.sqrt(e.pow(2).mean()),e.mean(),e.loc[hot].abs().mean(),e.loc[hot].mean()])
s=pd.DataFrame(stats,columns='year side model n R2 MAE RMSE bias hot_MAE hot_bias'.split())
s.to_csv('annual.csv',index=False)
u=s.groupby(['side','model']).mean(numeric_only=True).drop(columns=['year','n'])
u.to_csv('means.csv')
print(u.round(5).to_string())
print(s[s.side=='all'].pivot(index='year',columns='model',values='R2').round(4))
print('gaps',panel.gap_m.describe())
