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
exec(open('scenario_nn_body.txt').read())
