from split import *
from scipy.spatial import cKDTree
from itertools import combinations
models=['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']
a=pd.read_csv('base.csv.gz')
panel=rows.loc[years>=2018,['year','site','LST_C','easting_m','northing_m','LANDCOVER','LST_OBS_COUNT']].copy()
panel['fold']=folds[panel.index]
assert len(panel)==36213
audit=[];fitlog=[]
def gap(u,v):
 return cKDTree(coords[u]).query(coords[v],p=np.inf)[0]
for y in range(2018,2026):
 for f in range(5):
    tr,va,re,te=split(y,f)
    assert np.all(years[tr]<y-1) and np.all(years[va]==y-1) and np.all(years[re]<y)
    assert not np.intersect1d(sites[te],sites[re]).size
    assert not np.intersect1d(sites[tr],sites[va]).size
    g=gap(re,te)
    gaps=[gap(tr,va).min(),gap(va,te).min(),g.min()]
    assert min(gaps)>1500
    panel.loc[te,'gap_m']=g
    audit.append([y,f,len(tr),len(va),len(re),len(te),*gaps,np.median(g)])
    for m in models:
        v=np.load(f'runs/{m}_{y}_{f}.npz')
        assert (v['index']==te).all() and np.array_equal(v['counts'],list(map(len,[tr,va,re,te])))
        panel.loc[te,m]=v['prediction']
        fitlog.append([y,f,m,v['steps'].item(),v['validation_mae'].item()])
    c=np.load(f'runs/cal_{y}_{f}.npz')
    assert np.array_equal(c['test'],te) and np.array_equal(c['val'],va)
    h=np.sort(abs(c['cal_error']))[int(np.ceil(.95*(len(va)+1)))-1]
    panel.loc[te,'fixed200']=c['est']
    panel.loc[te,'halfwidth']=float(h)
    panel.loc[te,'lower']=c['est']-float(h)
    panel.loc[te,'upper']=c['est']+float(h)
pd.DataFrame(audit,columns='year fold train validation refit test train_val_min_m val_test_min_m refit_test_min_m refit_test_median_m'.split()).to_csv('audit.csv',index=False)
pd.DataFrame(fitlog,columns='year fold model duration validation_mae'.split()).to_csv('fitlog.csv',index=False)
assert not panel.isna().any().any()
for m in models:
 b=panel[['year','site','LST_C']].merge(a.query('model==@m'),on=['year','site'],how='left',validate='1:1')
 assert np.allclose(b.LST_C_x,b.LST_C_y)
 panel['base_'+m]=b.seed590.values
panel['covered']=panel.LST_C.between(panel.lower,panel.upper)
panel['hot']=False
stats=[];cover=[]
for year,df in panel.groupby('year'):
 o=df.LST_C
 hot=o.nlargest(int(np.ceil(len(o)*.1)),keep='last').index
 panel.loc[hot,'hot']=True
 for design in ['base','wide','calibration']:
    for m in (['fixed200'] if design=='calibration' else models):
        e=df[('base_' if design=='base' else '')+m]-o
        stats.append([year,design,m,len(e),1-e.pow(2).mean()/o.var(ddof=0),e.abs().mean(),np.sqrt(e.pow(2).mean()),e.mean(),e.loc[hot].abs().mean(),e.loc[hot].mean()])
 cover.append([year,len(df),len(hot),df.covered.mean(),df.loc[hot,'covered'].mean(),df.halfwidth.mean(),(o<df.lower).mean(),(o>df.upper).mean()])
s=pd.DataFrame(stats,columns='year design model n R2 MAE RMSE bias hot_MAE hot_bias'.split())
k=pd.DataFrame(cover,columns='year n hot_n coverage hot_coverage halfwidth below above'.split())
panel.to_csv('predictions.csv.gz',index=False)
s.to_csv('annual.csv',index=False); k.to_csv('coverage_annual.csv',index=False)
u=s.groupby(['design','model']).mean(numeric_only=True).drop(columns=['year','n'])
u.to_csv('means.csv')
print(u.round(5).to_string());print(k.round(4));print(k.mean())
print(s[s.design=='wide'].pivot(index='year',columns='model',values='R2').round(4))
print('gaps',panel.gap_m.describe())
print('change in R2',s[s.design=='wide'].set_index(['year','model']).R2-s[s.design=='base'].set_index(['year','model']).R2)
