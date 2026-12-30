from repeat import *
import pandas as pd
from scipy.spatial import cKDTree
X=features15()
for f in range(5):
 ref,t=split(2025,f)[2:]
 t=t[rows.LANDCOVER.values[t]//10==2]
 old=np.load(f'runs/XGBoost-15_2025_{f}.npz')
 dm=make(X,ref,['q']*1350+['c']*225+['q','q'])
 m=fit(dm,590,old['steps'])
 z=X[t]
 base=m.inplace_predict(z)
 assert np.allclose(base+air[t],old['prediction'][np.isin(old['index'],t)])
 out=rows.iloc[t][['site','LANDCOVER','easting_m','northing_m']].copy()
 out['fold']=f
 original=z[:,:1575].reshape(-1,7,225)
 # Make both changes only where both matches exist, within identical class and fold.
 control=z.copy(); green=z.copy()
 for c in [21,22,23,24]:
    w=original
    sel=w[:,6]==c
    subset=ref[X[ref,1462]==c]
    raw=X[subset][:,[112,337,562,787]]
    lo,hi=np.quantile(raw,[.01,.99],axis=0)
    orig=np.stack([w[:,i][sel] for i in range(4)],1)
    target=orig[:,[0,3]].copy()
    target[:,0]+=np.clip(hi[0]-target[:,0],0,.10)
    target[:,1]-=np.clip(target[:,1]-lo[3],0,10)
    scales=np.array([.05,5])
    tree=cKDTree(raw[:,[0,3]]/scales)
    d1,j=tree.query(target/scales)
    d0,k=tree.query(orig[:,[0,3]]/scales)
    candidate=raw[j]
    ok=(d1<=.5)&(d0<=.5)&(candidate[:,0]>orig[:,0])&(candidate[:,3]<orig[:,3])&(candidate[:,0]-orig[:,0]<=.125)&(orig[:,3]-candidate[:,3]<=12.5)
    for dst,source in [(control,raw[k]),(green,candidate)]:
        tmp=np.where(ok[:,None],source,orig)
        for i in range(4):dst[:,:1575].reshape(-1,7,225)[:,i][sel]=tmp[:,i]
 for label,arr in [('control',control),('green',green)]:
    out[label]=m.inplace_predict(arr)-base
    for i,var in enumerate(['NDVI','NDBI','EVI','impervious']):
        out[label+'_'+var]=(arr[:,225*i:225*(i+1)]-z[:,225*i:225*(i+1)]).mean(1)
 out['contrast']=out.green-out.control
 print(f,out[['control','green','contrast']].mean().values,flush=True)
 out.to_csv(f'more/control_{f}.csv',index=False)
 del dm
c=pd.concat([pd.read_csv(f'more/control_{f}.csv') for f in range(5)])
assert c.site.is_unique and len(c)==2907
c.to_csv('paper/matched_control.csv',index=False)
print(c.mean())
