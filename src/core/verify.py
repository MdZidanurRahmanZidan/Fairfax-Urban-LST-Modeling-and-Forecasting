"""Independent distance and score checks. Run after summarize.py."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from split import coords,rows,split,folds
from summarize import models

for year in range(2018,2026):
    for f in range(5):
        train,val,refit,test=split(year,f)
        for a,b in [(train,val),(refit,test),(val,test)]:
            distance = cKDTree(coords[a]).query(coords[b],p=np.inf)[0]
            assert distance.min() > 450
            assert set(folds[a]).isdisjoint(set(folds[b]))
print('Spatial separation verified for training, validation and test patches.',flush=True)
data = pd.read_csv('results/predictions.csv.gz')
annual = pd.read_csv('results/annual_scores.csv').query("subset=='all'")
assert len(data)==2*36213
for (design,year),g in data.groupby(['test','year']):
    assert len(g)==len(rows[rows.year==year])

    assert np.allclose(g.LST_C,rows.loc[rows.year==year,'LST_C'],atol=1e-9,rtol=0)
    for name in models:
        score=annual[(annual.year==year)&(annual.test==design)&(annual.model==name)].iloc[0]
        error=g[name]-g.LST_C
        assert np.isclose(1-(error**2).mean()/g.LST_C.var(ddof=0),score.r2)
        assert np.isclose(error.abs().mean(),score.mae_c)
        assert np.isclose((error**2).mean()**.5,score.rmse_c)
        assert np.isclose(error.mean(),score.bias_c)
        assert np.isfinite(g[name]).all()
print('Recalculated scores and verified all model-year counts against matched rows.')
