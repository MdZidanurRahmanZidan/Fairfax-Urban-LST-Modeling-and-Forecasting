import sys,time
from multiprocessing import get_context
import neural as nn
from split import *
import torch
Path('more').mkdir(exist_ok=True)
orig=nn.locations
panel=nn.panels[9]
def run(task):
    y,f,model,kind=task
    p=Path(f'more/{model}_{kind}_{y}_{f}.npz')
    if p.exists():return
    clock=time.time()
    ref,t=split(y,f)[2:]
    label=model+'-9'
    original=np.load(f'runs/{label}_{y}_{f}.npz')
    n=int(original['steps'])
    nn.locations=orig if kind in ['full','coords'] else orig*0
    nn.panels[9]=panel if kind in ['full','neighbors'] else panel[:,9:10].expand(-1,10,-1)
    res={}
    for seed in ([42,100,2025,123] if kind=='full' else [590]):
        nn.torch.manual_seed=lambda _: seed_fn(seed)
        res[str(seed)]=nn.fit(model,9,ref,t,n,False)
        assert np.isfinite(res[str(seed)]).all()
    np.savez(p,index=t,**res)
    print(y,f,model,kind,n,round(time.time()-clock,2),flush=True)
if __name__=='__main__':
    seed_fn=torch.manual_seed
    tasks=[(y,f,m,k) for y in range(2025,2017,-1) for f in range(-1,5) for m in ['SpatialAttention-LSTM','ResNet-Transformer'] for k in ['full','neighbors','coords','point']]
    with get_context('fork').Pool(int(sys.argv[1])) as pool:pool.map(run,tasks,chunksize=1)
