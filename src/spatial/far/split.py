from pathlib import Path
import numpy as np
import pandas as pd

Path('runs').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
rows = pd.read_csv('coverage.csv')
rows = rows.loc[rows['15']].reset_index(drop=True)
assert len(rows)==57085
years = rows.year.to_numpy()
sites = rows.site.to_numpy()
coords = rows[['easting_m','northing_m']].to_numpy()
air = rows.AIR_2M_C.to_numpy()
offset = (rows.LST_C.to_numpy()-air).astype('float32')
grid = np.load('grid15.npy',mmap_mode='r')
folds=(coords[:,0]>=1600000).astype(int)
def split(year,f):
    eligible=coords[:,0] < 1586000 if f==1 else coords[:,0] > 1614000
    train=(years<year-1)&eligible
    val=(years==year-1)&eligible
    refit=(years<year)&eligible
    test=(years==year)&(folds==f)
    assert min(map(np.sum,[train,val,refit,test]))>0
    assert not np.intersect1d(sites[refit],sites[test]).size
    return tuple(np.flatnonzero(mask) for mask in (train,val,refit,test))
def save(name,year,f,prediction,steps,validation_mae):
    train,val,refit,test=split(year,f)
    assert len(test)==len(prediction) and np.isfinite(prediction).all()
    out=Path(f'runs/{name}_{year}_{f}.npz')
    temp=out.with_suffix('.part.npz')
    np.savez(temp,index=test,prediction=prediction,counts=[len(train),len(val),len(refit),len(test)],
             steps=steps,validation_mae=validation_mae)
    temp.replace(out)
