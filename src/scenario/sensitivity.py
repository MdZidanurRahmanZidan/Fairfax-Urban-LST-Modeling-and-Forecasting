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
 for tag,delta in scens.items():
  zz=z.copy();w=zz[:,:1575].reshape(-1,7,225)
  sel=(w[:,6]>=21)&(w[:,6]<=24)
  for i,val in enumerate(delta):
   if val:w[:,i][sel]=np.clip(w[:,i][sel]+val,0 if i==3 else -1,100 if i==3 else 1)
  for c in [21,22,23,24]:
   pick=w[:,6,112]==c;train=X[ref[X[ref,1462]==c]][:,[112,337,562,787]]
   sub=w[pick,:4,112][:,np.array(delta)!=0];train=train[:,np.array(delta)!=0]
   flags.extend(zip([tag]*sum(pick),sites[t][pick],((sub<train.min(0))|(sub>train.max(0))).any(1)))
  for name,(fn,base) in models.items():
   part=rows.iloc[t][['site','LANDCOVER']].copy()
   part['scenario']=tag;part['model']=name;part['baseline']=base+air[t];part['estimate']=fn(zz)+air[t];part['delta']=part.estimate-part.baseline;parts.append(part)
 pd.concat(parts).to_csv(f'more/test{f}.csv',index=False)
 pd.DataFrame(flags,columns=['scenario','site','outside']).to_csv(f'more/flags{f}.csv',index=False)
if __name__=='__main__':
 with get_context('fork').Pool(4) as pool:pool.map(one,range(5))
