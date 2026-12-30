"""Paired spatial block bootstrap conditional on the fitted models and observed summers."""
import numpy as np
import pandas as pd
from summarize import models,families,widths

data = pd.read_csv('results/predictions.csv.gz').query("test=='spatiotemporal' and year<2025").copy()
data['bx'] = (data.grid_x*30 - 2415585)//4000
data['by'] = (3314805-data.grid_y*30)//4000
by = ['bx','by','year']
# Reuse the same set of resampled blocks in each summer and for all models.
for name in models:
    data[name] = (data[name]-data.LST_C)**2
data['n']=1
data['sq']=data.LST_C**2
values=data.groupby(by)[['n','LST_C','sq',*models]].sum().unstack('year',fill_value=0)
rng=np.random.default_rng(590)
nblock=len(values)
weights=rng.multinomial(nblock,np.ones(nblock)/nblock,size=2000)
stats = (weights @ values.to_numpy()).reshape(2000,3+len(models),7)
total = stats[:,2] - stats[:,1]**2/stats[:,0]
assert (total>0).all()
boot = (1-stats[:,3:]/total[:,None,:]).mean(axis=2)
summary=pd.read_csv('results/summary.csv')
scores=summary.query("period=='2018-2024' and test=='spatiotemporal' and subset=='all'").sort_values('rank_by_r2').set_index('model')
winner=scores.index[0]
pairs=[(winner,other) for other in scores.index[1:]]
for family in families:
    for width in (5,15):
        pairs.append((f'{family}-{width}',f'{family}-9'))
diffs=[]
for leader,other in pairs:
    delta=boot[:,models.index(leader)] - boot[:,models.index(other)]
    low,high=np.quantile(delta,[.025,.975])
    diffs.append(dict(leader=leader,other=other,blocks=nblock,draws=len(boot),
                      difference=scores.r2[leader]-scores.r2[other],lower=low,upper=high))
result=pd.DataFrame(diffs)
print(result.round(4).to_string(index=False))
result.to_csv('results/paired_spatial_bootstrap.csv',index=False)
