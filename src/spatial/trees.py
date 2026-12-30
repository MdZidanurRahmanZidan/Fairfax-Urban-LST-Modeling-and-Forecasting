import sys,time,fcntl
from multiprocessing import get_context
from xgboost import XGBRegressor
from split import (np,grid,sites,years,coords,split,save,air,offset,Path)
width=int(sys.argv[2])
assert width in (5,9,15)
label=f'XGBoost-{width}'
start_pixel=7-width//2
end_pixel=start_pixel+width
pixels=width**2
features=np.empty((len(years),7*pixels+2),np.float32)
for batch in np.array_split(np.arange(len(years)),20):
    chip=grid[years[batch]-2013,sites[batch],:,start_pixel:end_pixel,start_pixel:end_pixel]
    features[batch,:6*pixels]=chip[:,[0,1,2,4,5,6]].reshape(len(batch),-1)
    features[batch,6*pixels:-2]=chip[:,3].reshape(len(batch),-1)
    features[batch,-2:]=coords[batch]
assert np.isfinite(features).all()
types=['q']*(6*pixels)+['c']*pixels+['q']*2
def run(task):
    year,f=task
    # Workers can safely resume previously completed folds.
    with Path(f'runs/{label}_{year}_{f}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        estimate(year,f)

def estimate(year,f):
    if Path(f'runs/{label}_{year}_{f}.npz').exists():
        return
    start=time.time()
    train,val,refit,test=split(year,f)
    def fit(indices,n):
        model=XGBRegressor(n_estimators=n,max_depth=5,learning_rate=.05,subsample=.85,
                           colsample_bytree=.85,tree_method='hist',random_state=590,
                           max_bin=64,n_jobs=1,enable_categorical=True,feature_types=types)
        return model.fit(features[indices],offset[indices])
    estimator=fit(train,300)
    scores=[(np.abs(estimator.predict(features[val],iteration_range=(0,n))-offset[val]).mean(),n)
            for n in (100,200,300)]
    error,steps=min(scores)
    # Separate fixed model for calibration. No validation-based selection or subsequent refitting for this output.
    np.savez(f"runs/cal_{year}_{f}.npz",val=val,test=test,cal_error=estimator.predict(features[val],iteration_range=(0,200))-offset[val],est=estimator.predict(features[test],iteration_range=(0,200))+air[test])
    del estimator
    prediction=fit(refit,steps).predict(features[test])+air[test]
    save(label,year,f,prediction,steps,error)
    print(year,f,steps,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(run,[(y,f) for y in range(2025,2017,-1) for f in range(5)],chunksize=1)
