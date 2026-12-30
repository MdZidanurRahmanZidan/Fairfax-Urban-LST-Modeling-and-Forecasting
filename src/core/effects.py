from repeat import *
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree
X=features15()
types=['q']*1350+['c']*225+['q','q']
variables=['NDVI','NDBI','EVI','Impervious','Elevation','Slope','Land_cover','Easting','Northing']
for f in range(5):
 ref,t=split(2025,f)[2:]
 old=np.load(f'runs/XGBoost-15_2025_{f}.npz')
 dm=make(X,ref,types)
 m=fit(dm,590,old['steps'])
 z=X[t]
 base=m.inplace_predict(z)
 diff=np.max(abs(base+air[t]-old['prediction']))
 print('fold and max prediction delta',f,diff,flush=True)
 assert diff<.0001
 vals=m.predict(xgb.DMatrix(z,feature_types=types,enable_categorical=True,nthread=1),pred_contribs=True)
 assert np.max(abs(vals.sum(1)-base))<.001
 out=rows.loc[t,['site','longitude','latitude','LANDCOVER','LST_C','AIR_2M_C']].copy()
 out['fold']=f
 out['baseline']=base+air[t]
 out['intercept']=vals[:,-1]
 for i,var in enumerate(variables):
    out[var+'_shap']=vals[:,i*225:(i+1)*225].sum(1) if i<7 else vals[:,1575+i-7]
 out['center_abs_sum']=abs(vals[:,112:1575:225]).sum(1)
 out['other_abs_sum']=abs(vals[:,:1575]).sum(1)-out.center_abs_sum
 out.to_csv(f'more/effects_{f}.csv',index=False)
 # Change developed cells only, within training class limits. Keep unaffected cells fixed.
 center=np.isin(z[:,1462],[21,22,23,24])
 z=z[center]; base=base[center]
 out=out.loc[center,['site','longitude','latitude','LANDCOVER','fold','baseline']].copy()
 cubes=z[:,:1575].reshape(-1,7,225)
 files=[]
 for label,dn,di in [('green05',.05,0),('green10',.10,0),('pave05',0,5),('pave10',0,10),('combined',.10,-10),('analog',.10,-10)]:
    zz=z.copy()
    w=zz[:,:1575].reshape(-1,7,225)
    for c in [21,22,23,24]:
        sel=w[:,6]==c
        subset=ref[X[ref,1462]==c]
        raw=X[subset][:,[112,337,562,787]]
        lo,hi=np.quantile(raw,[.01,.99],axis=0)
        orig=np.stack([w[:,i][sel] for i in range(4)],1)
        tmp=orig.copy()
        tmp[:,0]+=np.clip(hi[0]-orig[:,0],0,dn)
        tmp[:,3]+=np.clip(hi[3]-orig[:,3],0,di) if di>=0 else -np.clip(orig[:,3]-lo[3],0,-di)
        if label=='analog':
            # Match requested greening profiles to real four-variable vectors for same class.
            scales=np.array([.05,5])
            dist,j=cKDTree(raw[:,[0,3]]/scales).query(tmp[:,[0,3]]/scales)
            candidate=raw[j]
            ok=(dist<=.5)&(candidate[:,0]>orig[:,0])&(candidate[:,3]<orig[:,3])&(candidate[:,0]-orig[:,0]<=.125)&(orig[:,3]-candidate[:,3]<=12.5)
            tmp=np.where(ok[:,None],candidate,orig)
        for i in range(4):w[:,i][sel]=tmp[:,i]
    part=out.copy()
    part['scenario']=label
    part['delta_c']=m.inplace_predict(zz)-base
    part['cells_changed']=(cubes!=w).any(1).sum(1)
    part['delta_ndvi_patch_mean']=(w[:,0]-cubes[:,0]).mean(1)
    part['delta_imp_patch_mean']=(w[:,3]-cubes[:,3]).mean(1)
    files.append(part)
 pd.concat(files).to_csv(f'more/scenarios_{f}.csv',index=False)
 del dm
