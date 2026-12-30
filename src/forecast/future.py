import neural as nn
from split import *
import torch,xgboost as xgb
from multiprocessing import get_context
from networks import NAMES
data=pd.read_csv('coverage.csv')
ys=data.pivot(index='site',columns='year',values='LST_C').reindex(np.arange(grid.shape[1])).to_numpy()
def run(job):
 name,w,h=job
 label=name if name in ('GRU','LSTM') else f'{name}-{w}'
 out=Path(f'future/{label}_{h}.npz')
 if out.exists():return
 ix=np.flatnonzero(years+h<=2025)
 y=np.full(len(rows),np.nan,dtype='float32')
 y[ix]=ys[sites[ix],years[ix]+h-2013]
 tr=np.flatnonzero(np.isfinite(y));te=np.flatnonzero(years==2025)
 assert (years[tr]+h).max()==2025 and len(te)==4288
 if name=='XGBoost':
  def features(ids):
   z=7-w//2
   chip=grid[years[ids]-2013,sites[ids],:,z:z+w,z:z+w]
   return np.column_stack((chip[:,[0,1,2,4,5,6,3]].reshape(len(ids),-1),coords[ids])).astype('float32')
  dm=xgb.QuantileDMatrix(features(tr),label=y[tr],max_bin=64,feature_types=['q']*(6*w*w)+['c']*(w*w)+['q']*2,enable_categorical=True,nthread=1)
  model=xgb.train(dict(max_depth=5,eta=.05,subsample=.85,colsample_bytree=.85,tree_method='hist',seed=590,max_bin=64,nthread=1,objective='reg:squarederror'),dm,num_boost_round=100)
  pred=model.inplace_predict(features(te))
 else:
  nn.target=torch.tensor((y-34)/4)
  pred=nn.fit(name,w,tr,te,8,False)
 assert np.isfinite(pred).all()
 np.savez(out,site=sites[te],pred=pred,n=len(tr))
 print(label,h,len(tr),pred.mean(),flush=True)
if __name__=='__main__':
 jobs=[(m,w,h) for h in range(1,6) for m,w in [("XGBoost",15),("SpatialAttention-LSTM",9),("ResNet-Transformer",9)]]
 with get_context('fork').Pool(4) as pool:pool.map(run,jobs,chunksize=1)
