from pathlib import Path
import pandas as pd
import numpy as np
x = pd.read_csv('paper/seed_predictions.csv.gz')
assert len(x)==3*2*36213
ann=pd.read_csv('paper/experiments_annual.csv').set_index(['test','model','year','variant'])
assert len(ann)==432 and ann.index.is_unique
for (test,model,year),g in x.groupby(['test','model','year']):
    hot=g.LST_C.nlargest(int(np.ceil(len(g)/10)),keep='last').index
    for v in ['590','42','100','2025','123','ensemble','coords','point','neighbors']:
        k=ann.loc[(test,model,year,v)]
        r=g.filter(regex='^seed').mean(axis=1) if v=='ensemble' else g['seed'+v if v.isnumeric() else v]
        err=r-g.LST_C
        assert abs(k.r2-(1-err.pow(2).mean()/g.LST_C.var(ddof=0)))<1e-8
        assert abs(abs(err).mean()-k.mae_c)<1e-8
        assert abs(abs(err[hot]).mean()-k.hot_mae_c)<1e-8
        assert abs(np.sqrt((err**2).mean())-k.rmse_c)<1e-8
        assert abs(err.mean()-k.bias_c)<1e-8
print('432 annual records verified directly from predictions')
v=pd.read_csv('paper/interval_sites.csv.gz')
assert np.array_equal(v.LST_C.between(v.lower,v.upper).values, v.covered.values)
assert len(v)==72426
print('Both sets of interval classifications verified')
assert len(pd.read_csv('paper/scenario_three_models.csv.gz'))==2907*6*3
assert len(pd.read_csv('paper/forecast_trials.csv'))==385
print('Scenario and forecast counts verified')
