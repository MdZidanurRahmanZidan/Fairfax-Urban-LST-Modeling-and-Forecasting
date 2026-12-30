from split import *
from scipy.spatial import cKDTree
import pandas as pd
Path('paper').mkdir(exist_ok=True)
assert not rows.duplicated(['site','year']).any()
assert (rows.impervious_source_year==years).all()
assert (rows.LST_OBS_COUNT==rows.PAIRED_AIR_OBS_COUNT).all()
delta=rows.LST_MINUS_AIR_C-(rows.LST_C-rows.AIR_2M_C);print(delta.abs().describe(),(delta.abs()>.0001).sum());rows.assign(delta=delta.abs()).groupby('year').delta.agg(['count','mean','median','max']).to_csv('paper/offset_check.csv')
assert np.allclose(coords[:,0],rows.grid_x*30-2415585,atol=.01,rtol=0)
assert np.allclose(coords[:,1],3314805-rows.grid_y*30,atol=.01,rtol=0)
assert np.allclose(grid[years-2013,sites,:,7,7],rows[['NDVI','NDBI','EVI','LANDCOVER','IMPERVIOUS_PCT','ELEVATION_M','SLOPE_DEG']],atol=.0001,rtol=0)
out=[]
for y in range(2018,2026):
 for f in range(-1,5):
    a,b,c,d=split(y,f)
    assert years[a].max()==y-2 and (years[b]==y-1).all() and years[c].max()==y-1 and (years[d]==y).all()
    assert np.isin(b,c).all() and np.isin(a,c).all() and not np.isin(c,d).any()
    def dist(x,z):return cKDTree(coords[x]).query(coords[z],p=np.inf)[0].min()
    sep=[dist(a,b),dist(c,d),dist(b,d)]
    same=np.isin(sites[d],sites[c]).sum()
    if f>=0:assert min(sep)>450 and same==0
    out.append([y,f,len(a),len(b),len(c),len(d),same,*sep])
q=pd.DataFrame(out,columns=['year','fold','train','validate','refit','test','same_site_count','train_val_gap','refit_test_gap','val_test_gap'])
print(q.query('fold==-1').sum(),q.query('fold>=0').min())
q.to_csv('paper/split_checks.csv',index=False)
print(rows.query('year>=2018').site.nunique())
