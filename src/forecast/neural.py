import sys,time
from multiprocessing import get_context
import torch
from networks import Model,NAMES
from split import (np,Path,grid,sites,years,coords,split,save,air,offset)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(590)
valid = np.load('history.npy')
classes = [11,21,22,23,24,31,41,42,43,52,71,81,82,90,95]
# Fixed physical scales, independent of test years and folds.
shift = np.array([.45,-.17,.35,25,90,5],np.float32)
scale = np.array([.25,.18,.25,35,60,6],np.float32)
locations = torch.tensor((coords-[1600000,1910000])/20000,dtype=torch.float32)
target = torch.tensor((offset-6)/4)
def pool_grid(width):
    """Partition a patch into nine equal-area tiles, sharing boundary pixels by area."""
    start = 7-width//2
    edges = np.linspace(0,width,4)
    left = np.arange(width)[None,:]
    overlap = np.minimum(left+1,edges[1:,None])-np.maximum(left,edges[:-1,None])
    axis_weights = np.maximum(overlap,0)/(width/3)
    weights = np.kron(axis_weights,axis_weights).astype(np.float32)
    assert np.allclose(weights.sum(1),1) and np.allclose(weights.mean(0),1/(width**2))
    panel = np.empty((*grid.shape[:2],10,21),np.float32)
    for k,layer in enumerate(grid):
        for idx in np.array_split(np.arange(len(layer)),8):
            chip = layer[idx,:,start:start+width,start:start+width]
            numeric = (chip[:,[0,1,2,4,5,6]].transpose(0,2,3,1)-shift)/scale
            values = np.concatenate([numeric,chip[:,3,:,:,None]==classes],axis=-1)
            panel[k,idx,:9] = weights @ values.reshape(len(idx),width**2,21)
            panel[k,idx,9] = values[:,width//2,width//2]
    panel[~valid]=0
    assert np.isfinite(panel).all()
    assert np.allclose(panel[valid][:,:9,6:].sum(-1),1)
    return torch.from_numpy(panel.reshape(-1,10,21))

panels={width:pool_grid(width) for width in (5,9,15)}
def sequence(length):
    indices=years[:,None]-2013-np.arange(length-1,-1,-1)
    mask=(indices>=0)&valid[indices.clip(min=0),sites[:,None]]
    lookup=indices.clip(min=0)*len(valid[0])+sites[:,None]
    assert mask[:,-1].all()
    return torch.from_numpy(lookup),torch.from_numpy(mask)

lookup,mask=sequence(3)

def fit(name,width,train,evaluate,epochs,select):
    panel=panels[width]
    torch.manual_seed(590)
    net=Model(name)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.003)
    idx=torch.from_numpy(train)
    query=torch.from_numpy(evaluate)
    def batch(ids):
        data=panel[lookup[ids]]
        return net(data[:,:,:9],data[:,:,9],mask[ids],locations[ids])
    scores=[]
    for epoch in range(1,epochs+1):
        net.train()
        for item in idx[torch.randperm(len(idx))].split(768):
            optimizer.zero_grad(set_to_none=True)
            loss=(batch(item)-target[item]).square().mean()
            loss.backward()
            optimizer.step()
        if epoch==epochs or (select and epoch in [4,8]):
            net.eval()
            with torch.no_grad():
                pred=torch.cat([batch(i) for i in query.split(768)]).numpy()*4+6
            if select:
                scores.append((float(np.abs(pred-offset[evaluate]).mean()),epoch))
    if select:
        return min(scores)
    return pred+28 # inverse transform yields 4 * output + 34

def run(task):
    year,f,name,width=task
    label=name if name in ('LSTM','GRU') else f'{name}-{width}'
    if Path(f'runs/{label}_{year}_{f}.npz').exists():
        return
    start=time.time()
    train,val,refit,test=split(year,f)
    err,steps=fit(name,width,train,val,12,True)
    pred=fit(name,width,refit,test,steps,False)
    save(label,year,f,pred,steps,err)
    print(year,f,label,steps,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    names = sys.argv[2:] or NAMES
    assert set(names).issubset(NAMES)
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(run,[(year,f,name,width) for year in range(2025,2017,-1)
                      for f in range(-1,5) for name in names
                      for width in ([9] if name in ('LSTM','GRU') else [5,9,15])],chunksize=1)
