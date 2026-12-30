import time,sys
import numpy as np
from multiprocessing import get_context
from split import *
from xgboost import QuantileDMatrix,train
from pathlib import Path
Path('more').mkdir(exist_ok=True)
def features15():
    x=np.empty((len(years),1577),np.float32)
    for ids in np.array_split(np.arange(len(years)),32):
        x[ids,:-2]=grid[years[ids]-2013,sites[ids]][:,[0,1,2,4,5,6,3]].reshape(len(ids),-1)
        x[ids,-2:]=coords[ids]
    return x
def make(x,ix,types):
    return QuantileDMatrix(x[ix],label=offset[ix],max_bin=64,feature_types=types,enable_categorical=True,nthread=1)
def fit(dm,seed,n):
    return train(dict(max_depth=5,eta=.05,subsample=.85,colsample_bytree=.85,tree_method='hist',seed=seed,max_bin=64,nthread=1,objective='reg:squarederror'),dm,num_boost_round=int(n))
def run(task):
    y,f,kind=task
    start=time.time()
    name=Path(f'more/{kind}_{y}_{f}.npz')
    if name.exists():return
    ref,t=split(y,f)[2:]
    old=np.load(f'runs/XGBoost-15_{y}_{f}.npz')
    n=int(old['steps'])
    x=X if kind=='full' else X[:,:-2] if kind=='neighbors' else X[:,[112+i*225 for i in range(7)]+([1575,1576] if kind=='coords' else [])]
    k=225 if kind in ['full','neighbors'] else 1
    types=['q']*(6*k)+['c']*k+(['q','q'] if kind in ['full','coords'] else [])
    dm=make(x,ref,types)
    results={}
    for seed in ([42,100,2025,123] if kind=='full' else [590]):
        model=fit(dm,seed,n)
        results[str(seed)]=model.inplace_predict(x[t])+air[t]
        assert np.isfinite(results[str(seed)]).all()
    np.savez(name,index=t,**results)
    print(y,f,kind,n,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    X=features15()
    tasks=[(y,f,k) for y in range(2025,2017,-1) for f in range(5,-2,-1) if f<5 for k in sys.argv[2:]]
    with get_context('fork').Pool(int(sys.argv[1])) as pool:pool.map(run,tasks,chunksize=1)
