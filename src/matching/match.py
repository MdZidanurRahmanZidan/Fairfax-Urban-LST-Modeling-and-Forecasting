import neural as nn
from split import *
from repeat import features15
import pandas as pd
import torch
from scipy.spatial import cKDTree
X=features15()
def make_net(name,a,steps):
    torch.manual_seed(590)
    net=nn.Model(name)
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.003)
    ids=torch.from_numpy(a)
    def send(i,custom=None):
        v=nn.panels[9][nn.lookup[i]]
        if custom is not None:v[:,-1]=custom
        return net(v[:,:,:9],v[:,:,9],nn.mask[i],nn.locations[i])
    for j in range(steps):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(768):
            opt.zero_grad(set_to_none=True)
            loss=(send(i)-nn.target[i]).square().mean()
            loss.backward();opt.step()
    net.eval()
    @torch.no_grad()
    def predict(indices,custom=None):
        return torch.cat([send(torch.from_numpy(indices[l:l+768]),None if custom is None else custom[l:l+768]) for l in range(0,len(indices),768)]).numpy()*4+6
    return predict
def to_panel(w):
    z=w.reshape(-1,7,15,15)[:,:,3:12,3:12].transpose(0,2,3,1)
    q=np.concatenate([(z[:,:,:,:6]-nn.shift)/nn.scale,z[:,:,:,6,None]==nn.classes],axis=-1)
    return torch.from_numpy(np.concatenate([q.reshape(-1,3,3,3,3,21).mean(axis=(2,4)).reshape(-1,9,21),q[:,4,4,None,:]],axis=1))
from repeat import make,fit
from multiprocessing import get_context
audit=pd.read_csv('results/training_audit.csv').query("year==2025 and test=='spatiotemporal'").set_index(['model','fold'])
orig=pd.read_csv('paper/seed_predictions.csv.gz').query("year==2025 and test=='spatiotemporal'").set_index(['model','site'])
scens={'G5':(.05,0,.05,0),'G10':(.1,0,.1,0),'G15':(.15,0,.15,0),'D5':(0,.05,0,5),'D10':(0,.1,0,10),'D15':(0,.15,0,15),'IG':(.1,-.1,.1,-10),'ID':(-.1,.1,-.1,10)}
def one(f):
 ref,t=split(2025,f)[2:]
 t=t[rows.LANDCOVER.values[t]//10==2]
 z=X[t];models={};parts=[];flags=[]
 for name in ['XGBoost-15','SpatialAttention-LSTM-9','ResNet-Transformer-9']:
  steps=int(audit.loc[(name,f),'selected_epochs_or_trees'])
  if name.startswith('X'):
   model=fit(make(X,ref,['q']*1350+['c']*225+['q','q']),590,steps)
   fun=lambda zz:model.inplace_predict(zz)
  else:
   net=make_net(name[:-2],ref,steps)
   fun=lambda zz,n=net:n(t,to_panel(zz[:,:1575]))
  base=fun(z)
  err=np.max(abs(base+air[t]-orig.loc[name].loc[sites[t],'seed590'].values))
  print(f,name,err,flush=True)
  assert err<.0001
  models[name]=(fun,base)

 rawcols=[112,337,562,787]
 cubes=z[:,:1575].reshape(-1,7,225)
 variants=[z.copy() for j in range(3)]
 for c in [21,22,23,24]:
  pick=cubes[:,6]==c
  donors=X[ref[X[ref,1462]==c]][:,rawcols].astype(float)
  orig4=cubes.transpose(0,2,1)[pick][:,:4].astype(float)
  scale=np.array([.05,5])
  tree=cKDTree(donors[:,[0,3]]/scale)
  ok=np.ones(len(orig4),bool);choices=[]
  for level in (1,2,3):
   target=orig4[:,[0,3]]/scale+np.array([level,-level])
   dist,idx=tree.query(target)
   cand=donors[idx]
   ok&=(dist<=.5)&(cand[:,2]>orig4[:,2])&(cand[:,0]>orig4[:,0])&(cand[:,3]<orig4[:,3])
   choices.append(cand)
  for var,cand in zip(variants,choices):
   new=var[:,:1575].reshape(-1,7,225)
   for i in range(4):new[:,i][pick]=np.where(ok,cand[:,i],orig4[:,i])
 for j,zz in enumerate(variants):
  dif=zz[:,:1575].reshape(-1,7,225)-cubes
  for name,(fn,base) in models.items():
   part=rows.iloc[t][['site','LANDCOVER']].copy()
   part['level']=j+1;part['model']=name;part['baseline']=base+air[t];part['estimate']=fn(zz)+air[t];part['delta']=part.estimate-part.baseline;part['fold']=f
   ix=np.arange(225) if name=='XGBoost-15' else np.arange(225).reshape(15,15)[3:12,3:12].flatten()
   part['matched_pixels']=(dif[:,0,ix]>0).sum(1)
   part['developed_pixels']=np.isin(cubes[:,6,ix],[21,22,23,24]).sum(1)
   for k,col in enumerate(['ndvi','ndbi','evi','impervious']):part[col]=dif[:,k,ix].sum(1)
   parts.append(part)
 pd.concat(parts).to_csv(f'more/match{f}.csv',index=False)
if __name__=='__main__':
 with get_context('fork').Pool(5) as pool:pool.map(one,range(5))
