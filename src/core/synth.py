from diagnose import *
from pathlib import Path
from scipy.stats import spearmanr
def effects():
    effect=pd.concat([pd.read_csv(f'more/effects_{f}.csv') for f in range(5)])
    assert len(effect)==4288 and effect.site.is_unique
    assert np.max(abs(effect.baseline-effect.intercept-effect.filter(regex='_shap$').sum(axis=1)-effect.AIR_2M_C))<.001
    effect.to_csv('paper/SHAP_2025.csv.gz',index=False)
    imp=effect.filter(regex='_shap$').abs().mean().sort_values(ascending=False).rename('mean_absolute_group_shap').to_frame()
    imp.index.name='feature'
    imp.to_csv('paper/SHAP_ranking.csv')
    print(imp)
    scenarios=pd.concat([pd.read_csv(f'more/scenarios_{f}.csv') for f in range(5)])
    scenarios['cover']=scenarios.LANDCOVER.map(C)
    assert scenarios.groupby('scenario').site.nunique().eq(rows.query("year==2025 and 21<=LANDCOVER<=24").shape[0]).all()
    scenarios.to_csv('paper/scenario_sites.csv.gz',index=False)
    stats=[]
    for case,g in scenarios.groupby('scenario'):
        for group,sub in [('all',g),*g.groupby('cover')]:
            d=sub.delta_c
            stats.append([case,group,len(sub),sub.baseline.mean(),d.mean(),d.median(),d.quantile(.1),d.quantile(.9),100*(d<-.01).mean(),100*(d>.01).mean(),sub.cells_changed.mean(),sub.delta_ndvi_patch_mean.mean(),sub.delta_imp_patch_mean.mean()])
    s=pd.DataFrame(stats,columns=['scenario','cover','n','baseline','mean','median','p10','p90','cool_pct','warm_pct','changed_cells','patch_ndvi','patch_impervious'])
    s.to_csv('paper/scenario_summary.csv',index=False)
    print(s.query("cover=='all'").round(4).to_string(index=False))
def interval():
    out=[]
    for y in range(2018,2026):
        for f in range(-1,5):
            e=np.load(f'more/cal_{y}_{f}.npz')
            old=np.load(f'runs/XGBoost-15_{y}_{f}.npz')
            t=old['index']
            assert np.array_equal(e['indices'],split(y,f)[1])
            v=abs(e['errors'])
            q=np.sort(v)[int(np.ceil(.95*(len(v)+1)))-1]
            df=rows.iloc[t][['year','site','longitude','latitude','LANDCOVER','LST_C']].copy()
            df['test']='temporal' if f==-1 else 'spatiotemporal'
            df['fold']=f
            df['pred']=old['prediction'];df['halfwidth']=q
            df['lower']=df.pred-q;df['upper']=df.pred+q
            df['covered']=abs(df.pred-df.LST_C)<=q
            out.append(df)
    a=pd.concat(out)
    assert len(a)==72426
    a['hot']=a.groupby(['test','year']).LST_C.transform(lambda x:x.rank(method='first',ascending=False)<=np.ceil(.1*len(x)))
    a.to_csv('paper/interval_sites.csv.gz',index=False)
    z=a.groupby(['test','year']).agg(n=('site','size'),coverage=('covered','mean'),mean_halfwidth=('halfwidth','mean'))
    z['hot_coverage']=a[a.hot].groupby(['test','year']).covered.mean()
    z.to_csv('paper/interval_year.csv')
    print(z.round(3),z.groupby(level=0).mean())
    a.groupby(['test','LANDCOVER']).agg(n=('site','size'),coverage=('covered','mean'),mean_halfwidth=('halfwidth','mean')).to_csv('paper/interval_cover.csv')
def repeat():
    records=[];detail=[]
    for y in range(2018,2026):
        for test,ff in [('spatiotemporal',range(5)),('temporal',[-1])]:
            ids=np.flatnonzero(years==y)
            obs=rows.LST_C.values[ids]
            for m in M:
                mat=np.full((8,len(rows)),np.nan)
                for f in ff:
                    t=split(y,f)[3]
                    old=np.load(f'runs/{m}_{y}_{f}.npz')
                    assert np.array_equal(t,old['index'])
                    mat[0,t]=old['prediction']
                    prefix='' if m=='XGBoost-15' else m[:-2]+'_'
                    for k,lab in enumerate(['full','neighbors','coords','point']):
                        run=np.load(f'more/{prefix}{lab}_{y}_{f}.npz')
                        assert np.array_equal(run['index'],t)
                        if not k:
                            for j,seed in enumerate([42,100,2025,123]):mat[j+1,t]=run[str(seed)]
                        else:mat[k+4,t]=run['590']
                mat=mat[:,ids]
                assert np.isfinite(mat).all()
                for lab,p in zip(['590','42','100','2025','123','neighbors','coords','point','ensemble'],[*mat,mat[:5].mean(0)]):
                    records.append(dict(model=m,year=y,test=test,variant=lab,**metrics(obs,p)))
                df=rows.iloc[ids][['year','site','latitude','longitude','LANDCOVER','LST_C']].copy()
                df['model']=m;df['test']=test
                df[['seed590','seed42','seed100','seed2025','seed123','neighbors','coords','point']]=mat.T
                df['prediction_sd']=mat[:5].std(0,ddof=1)
                detail.append(df)
    a=pd.DataFrame(records)
    a.to_csv('paper/experiments_annual.csv',index=False)
    b=a.groupby(['test','model','variant']).mean(numeric_only=True).drop(columns='year').reset_index()
    b.to_csv('paper/experiments_summary.csv',index=False)
    z=b[b.variant.str.isnumeric()].groupby(['test','model'])[['r2','mae_c','rmse_c','bias_c','hot_mae_c']].agg(['mean','std','min','max'])
    z.columns=['_'.join(c) for c in z.columns]
    z.to_csv('paper/seed_stability.csv')
    print(z.round(5).to_string())
    print(b.query("test=='spatiotemporal'").pivot(index='model',columns='variant',values='r2').round(5).to_string())
    df=pd.concat(detail)
    df.to_csv('paper/seed_predictions.csv.gz',index=False)
    assert not df.duplicated(['site','year','test','model']).any()
    for m in M:
        g=df.loc[df.model==m].merge(data[['year','site','test',m]],on=['site','year','test'],validate='1:1')
        assert len(g)==72426 and np.allclose(g.seed590,g[m])
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:dict(effects=effects,interval=interval,repeat=repeat)[name]()
