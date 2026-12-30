"""Run with a directory containing the two original Fairfax ZIP exports."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from rasterio.io import MemoryFile

root = Path(sys.argv[1])
csv_file, = root.rglob('Fairfax_UrbanHeat_Research-20261211T160056Z-1-001.zip')
tif_file, = root.rglob('Fairfax_CNN_2013_2025-20261211T160520Z-1-001.zip')
bands = ['NDVI','NDBI','EVI','LANDCOVER','IMPERVIOUS_PCT','ELEVATION_M','SLOPE_DEG']
years = range(2013,2026)
with ZipFile(csv_file) as archive:
    tables = []
    for year in years:
        name, = [n for n in archive.namelist() if n.endswith(f'_{year}.csv')]
        table = pd.read_csv(archive.open(name)).drop_duplicates().sort_values(['grid_x','grid_y'])
        assert table.year.eq(year).all() and table.impervious_source_year.eq(year).all()
        assert not table.duplicated(['grid_x','grid_y']).any()
        tables.append(table)
data = pd.concat(tables, ignore_index=True)
xy = ['easting_m','northing_m']
sites = data[xy].drop_duplicates().reset_index(drop=True)
sites['site'] = sites.index
data = data.merge(sites,how='left',on=xy,validate='m:1')
patches = np.empty((13,len(sites),7,15,15),dtype=np.float32)
indices = np.arange(-7,8)
with ZipFile(tif_file) as archive:
    for k,year in enumerate(years):
        name, = [n for n in archive.namelist() if n.endswith(f'_{year}.tif')]
        with MemoryFile(archive.read(name)) as mem, mem.open() as ds:
            assert list(ds.descriptions)==bands and ds.crs.to_epsg()==5070
            assert ds.res==(30,30) and ds.transform.b==ds.transform.d==0
            x,y = (~ds.transform)*(sites.easting_m.to_numpy(), sites.northing_m.to_numpy())
            assert np.allclose(x%1,.5) and np.allclose(y%1,.5)
            r,c = np.floor(y).astype(int),np.floor(x).astype(int)
            assert min(r.min(), c.min(),ds.height-1-r.max(),ds.width-1-c.max())  >= 0
            vals = np.pad(ds.read(masked=True).filled(np.nan),((0,0),(7,7),(7,7)),constant_values=np.nan)
            r,c = r+7,c+7
            patches[k] = vals[:, r[:,None,None]+indices[None,:,None],
                              c[:,None,None]+indices[None,None,:]].transpose(1,0,2,3)
            rows = data[data.year==year]
            assert np.allclose(patches[k,rows.site,:,7,7],rows[bands],rtol=0,atol=1e-4)
            print(year,len(rows),flush=True)

for width in (5,9,15):
    start = 7-width//2
    chip = patches[:,:,:,start:start+width,start:start+width]
    valid = np.isfinite(chip).all((2,3,4))
    data[str(width)] = valid[data.year-2013,data.site]
    if width == 15:
        np.save("grid15.npy", patches)
        np.save("history.npy",valid)
summary=data.groupby('year')[['5','9','15']].sum()
print(summary)
print(summary.sum(),summary.loc[2018:].sum())
assert (data['5']>=data['9']).all() and (data['9']>=data['15']).all()
assert data['9'].sum()==58236
data.to_csv('coverage.csv',index=False)
