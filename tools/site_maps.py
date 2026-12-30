"""New point maps for Figures 5 and S1. Requires completed spatial analysis."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
data=Path(sys.argv[1]) if len(sys.argv)>1 else root/'work/spatial'
dest=root/'figures'
dest.mkdir(exist_ok=True)
def points(path):
    return pd.read_csv(path).query('year==2025').set_index('site').sort_index()
x=points(data/'predictions.csv.gz')
y=points(data/'far/predictions.csv.gz')
assert len(x)==4288 and x.index.equals(y.index) and x.LST_C.equals(y.LST_C)
base=x['base_XGBoost-15']
for label,values,titles in [
 ('5',[x.LST_C,base,base-x.LST_C],['Landsat','XGBoost (4 km)','Signed error']),
 ('S1',[base-x.LST_C,x['XGBoost-15']-x.LST_C,y['XGBoost-15']-y.LST_C],['4 km','8 km','East–west'])]:
    fig,axes=plt.subplots(1,3,figsize=(11,4),layout='constrained')
    for i,(ax,value,title) in enumerate(zip(axes,values,titles)):
        err=label=='S1' or i==2
        cmap,lo,hi=('RdBu_r',-5,5) if err else ('inferno',26,46)
        p=ax.scatter(x.easting_m,x.northing_m,c=value,s=2,lw=0,cmap=cmap,vmin=lo,vmax=hi)
        ax.set_aspect('equal')
        ax.set_axis_off()
        ax.set_title('ABC'[i]+'   '+title)
        fig.colorbar(p,ax=ax,orientation='horizontal',label='°C',extend='both',shrink=.85)
    fig.savefig(dest/f'figure_{label}.png',dpi=300)
    plt.close(fig)
