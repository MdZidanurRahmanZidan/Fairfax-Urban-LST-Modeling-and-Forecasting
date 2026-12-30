"""Audit every fold and compare matched test predictions, weighting summers equally."""
import numpy as np
import pandas as pd
from split import rows, years, sites, split, folds, Path

out = Path('results')
families=['XGBoost','CNN','CNN-LSTM','ConvLSTM','SpatialAttention-LSTM','ResNet-Transformer']
widths=[5,9,15]
models=[f'{m}-{w}' for m in families for w in widths]+['LSTM','GRU']
valid = np.load('history.npy')
def metrics(observed,predicted):
    errors = predicted-observed
    hottest = np.argsort(observed,kind='stable')[-int(np.ceil(len(observed)*.1)):]
    return dict(r2=1-np.sum(errors**2)/np.sum((observed-observed.mean())**2),
                mae_c=np.mean(abs(errors)),rmse_c=np.sqrt(np.mean(errors**2)),
                bias_c=np.mean(errors),hot_mae_c=np.mean(abs(errors[hottest])),
                hot_bias_c=np.mean(errors[hottest]))

def main():
    audit,records,frames,coverage=[],[],[],[]
    for year in range(2018,2026):
        indices=np.flatnonzero(years==year)
        complete=valid[year-2015:year-2012,sites[indices]].all(0)
        coverage.append(dict(year=year,eligible=len(indices),all_three=int(complete.sum()),
                             missing_history=int((~complete).sum())))
        observed=rows.LST_C.to_numpy()[indices]
        for design,groups in [('temporal',[-1]),('spatiotemporal',list(range(5)))]:
            frame=rows.loc[indices,['year','grid_x','grid_y','latitude','longitude','LST_C']].copy()
            frame['test']=design
            frame['fold']=folds[indices] if design=='spatiotemporal' else -1
            frame['complete_history']=complete
            for model in models:
                predictions=np.full(len(rows),np.nan)
                for f in groups:
                    path=Path(f'runs/{model}_{year}_{f}.npz')
                    with np.load(path) as run:
                        train,val,refit,test=split(year,f)
                        assert np.array_equal(test,run['index'])
                        assert np.isnan(predictions[test]).all()
                        assert np.array_equal(run['counts'],[len(train),len(val),len(refit),len(test)])
                        predictions[test]=run['prediction']
                        audit.append(dict(model=model,test=design,year=year,fold=f,
                            validation_year=year-1,train_n=len(train),validation_n=len(val),
                            refit_n=len(refit),test_n=len(test),selected_epochs_or_trees=int(run['steps']),
                            validation_mae_c=float(run['validation_mae'])))
                assert np.array_equal(np.flatnonzero(np.isfinite(predictions)),indices)
                frame[model]=predictions[indices]
                for subset,keep in [('all',np.ones(len(indices),bool)),('complete_history',complete)]:
                    records.append(dict(subset=subset,model=model,test=design,year=year,n=int(keep.sum()),
                                        **metrics(observed[keep],predictions[indices][keep])))
            frames.append(frame)
    scores=pd.DataFrame(records)
    assert len(audit)==48*len(models) and len(scores)==32*len(models)
    df=pd.concat(frames,ignore_index=True)
    assert not df.duplicated(['year','grid_x','grid_y','test']).any()
    assert df.groupby('test').size().nunique()==1
    df.to_csv(out/'predictions.csv.gz',index=False,compression='gzip')
    scores.to_csv(out/'annual_scores.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'training_audit.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    summaries=[]
    for period,selection in [('2018-2024',scores.year<2025),('2025',scores.year==2025),
                             ('2018-2025',scores.year>=2018)]:
        table=scores.loc[selection].groupby(['subset','test','model'])[
            ['r2','mae_c','rmse_c','bias_c','hot_mae_c','hot_bias_c']].mean().reset_index()
        table['period']=period
        table['rank_by_r2']=table.groupby(['subset','test']).r2.rank(ascending=False)
        summaries.append(table.sort_values(['subset','test','rank_by_r2']))
    summary=pd.concat(summaries,ignore_index=True)
    summary.to_csv(out/'summary.csv',index=False)
    selection=summary.query("subset=='all' and test=='spatiotemporal' and period=='2018-2024'").set_index('model')
    by_size=[]
    for family in families:
        for width in widths:
            label=f'{family}-{width}'
            row=dict(family=family,width=width,selection_r2=selection.loc[label,'r2'])
            for period,design,key in [('2018-2025','spatiotemporal','geo'),('2018-2025','temporal','year_only'),
                                      ('2025','spatiotemporal','geo_2025')]:
                sel=summary.query("subset=='all' and test==@design and period==@period and model==@label").iloc[0]
                for metric in ('r2','mae_c','rmse_c','hot_mae_c','bias_c'):
                    row[key+'_'+metric]=sel[metric]
            by_size.append(row)
    comparison=pd.DataFrame(by_size)
    comparison['selected_within_family']=comparison.selection_r2==comparison.groupby('family').selection_r2.transform('max')
    comparison.to_csv(out/'patch_comparison.csv',index=False)
    print(comparison.round(5).to_string(index=False))
    print('Matched test rows per design',len(df)//2)
if __name__=='__main__':
    main()
