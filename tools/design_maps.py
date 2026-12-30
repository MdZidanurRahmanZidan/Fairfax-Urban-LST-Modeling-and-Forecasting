"""New schematic views of the sample and the geographic validation splits."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
out=root/'figures'
out.mkdir(exist_ok=True)
d=pd.read_csv(root/'work/check/coverage.csv')
d=d[d['15'] & (d.year==2025)]
assert len(d)==4288
xy=d[['easting_m','northing_m']].to_numpy()/1000
fig,ax=plt.subplots(figsize=(6,6))
dev=d.LANDCOVER.between(21,24).to_numpy()
for mask,label,color in [(~dev,'Other','#148362'),(dev,'Developed','#b44917')]:
    ax.scatter(*xy[mask].T,s=4,lw=0,c=color,label=f'{label} ({mask.sum():,})')
ax.legend(frameon=False)
ax.set(title='Fairfax County • 2025 sample',xlabel='Easting (km)',ylabel='Northing (km)',aspect='equal')
fig.savefig(out/'figure_1_sites.png',dpi=300,bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,4.7))
for ax,k,buf in zip(axes,[4,8,None],[.45,1.5,14]):
    if k:
        b=np.floor(xy/k)
        test=(b[:,0]+2*b[:,1])%5==0
        excluded=np.zeros(len(xy),dtype=bool)
        for dx in [-1,0,1]:
            for dy in [-1,0,1]:
                n=b+[dx,dy]
                close=(abs(xy-(n+.5)*k)<=k/2+buf).all(axis=1)
                excluded |= close & ((n[:,0]+2*n[:,1])%5==0)
        ax.set_title(f'{k} km blocks • fold 0')
    else:
        test=xy[:,0]>=1600
        excluded=xy[:,0]>=1586
        ax.set_title('East held out')
    for mask,color,label in [(~excluded,'#21627d','Eligible area'),(excluded & ~test,'#baaa98','Buffer'),(test,'#c34520','Test')]:
        ax.scatter(*xy[mask].T,s=3,lw=0,c=color,label=label)
    ax.set_aspect('equal')
    ax.axis('off')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False,markerscale=3)
fig.savefig(out/'figure_3_design.png',dpi=300,bbox_inches='tight')
