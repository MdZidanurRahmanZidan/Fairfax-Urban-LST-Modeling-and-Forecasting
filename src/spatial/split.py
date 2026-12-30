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
blocks = (coords//8000).astype(int)
def group(b):
    return (b[:,0]+2*b[:,1])%5
folds = group(blocks)
exclude = np.zeros((5,len(rows)),bool)
for dx in (-1,0,1):
    for dy in (-1,0,1):
        neighbor = blocks+[dx,dy]
        distance = abs(coords-(neighbor+.5)*8000)
        close = (distance<=5500).all(axis=1)
        for f in range(5):
            exclude[f] |= close & (group(neighbor)==f)

def split(year,f):
    # For year-only prediction every site can enter a previous summer's training.
    eligible = np.ones(len(rows),bool) if f==-1 else ~exclude[f]
    inner = (f+1)%5
    train = (years<year-1)&eligible
    val = (years==year-1)&eligible
    test = years==year
    if f!=-1:
        train &= ~exclude[inner]
        val &= folds==inner
        test &= folds==f
    refit = (years<year)&eligible
    assert not (refit&test).any() and not (val&train).any()
    if f!=-1:
        assert not (refit&exclude[f]).any()
        assert not (train&exclude[inner]).any()
    return tuple(np.flatnonzero(mask) for mask in (train,val,refit,test))

def save(name,year,f,prediction,steps,validation_mae):
    train,val,refit,test=split(year,f)
    assert len(test)==len(prediction) and np.isfinite(prediction).all()
    out=Path(f'runs/{name}_{year}_{f}.npz')
    temp=out.with_suffix('.part.npz')
    np.savez(temp,index=test,prediction=prediction,counts=[len(train),len(val),len(refit),len(test)],
             steps=steps,validation_mae=validation_mae)
    temp.replace(out)
