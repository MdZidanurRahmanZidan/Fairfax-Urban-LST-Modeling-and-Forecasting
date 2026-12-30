import pandas as pd, numpy as np, gzip,zipfile
g=pd.concat([pd.read_csv(f'more/match{i}.csv') for i in range(5)],ignore_index=True)
assert len(g)==2907*3*3 and not g.duplicated(['level','model','site']).any()
assert np.allclose(g.estimate-g.baseline,g.delta) and g.groupby(['model','site']).matched_pixels.nunique().max()==1
u=g.groupby(['model','level'])
s=u.delta.agg(['mean','median','size'])
s['changed_sites']=u.matched_pixels.apply(lambda x:sum(x>0))
s['percent_developed_cells_matched']=100*u.matched_pixels.sum()/u.developed_pixels.sum()
for c in ['ndvi','evi','ndbi','impervious']:s['matched_mean_'+c]=u[c].sum()/u.matched_pixels.sum()
print(s.round(4).to_string())
s.to_csv('matched_summary.csv')
g.to_csv('matched_sites.csv.gz',index=False)
with zipfile.ZipFile('../Fairfax_Scenario_Checks.zip') as z:
 old=pd.read_csv(gzip.GzipFile(fileobj=z.open('scenario_sites.csv.gz')))
 oldmean=pd.read_csv(z.open('scenario_means.csv'),index_col=0)
oldbase=old[old.scenario=='G5'][['site','model','baseline']]
comp=g.merge(oldbase,on=['site','model'],validate='many_to_one')
assert len(comp)==len(g) and (comp.baseline_x-comp.baseline_y).abs().max()<1e-4
assert np.allclose(old.pivot_table(index='scenario',columns='model',values='delta').loc[oldmean.index,oldmean.columns[:3]],oldmean.iloc[:,:3])
new=oldmean.iloc[:,:3].copy()
new.iloc[:3,:]=g.pivot_table(index='level',columns='model',values='delta').loc[[1,2,3],new.columns].values
new.index=['Matched low','Matched moderate','Matched high',*new.index[3:]]
new.to_csv('figure_means.csv')
print(new)
