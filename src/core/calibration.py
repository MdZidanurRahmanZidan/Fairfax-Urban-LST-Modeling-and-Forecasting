from repeat import *
from multiprocessing import get_context
import pandas as pd
def cal(task):
    y,f=task
    file=Path(f'more/cal_{y}_{f}.npz')
    if file.exists():return
    a,b,ref,t=split(y,f)
    old=np.load(f'runs/XGBoost-15_{y}_{f}.npz')
    model=fit(make(X,a,['q']*1350+['c']*225+['q','q']),590,old['steps'])
    e=model.inplace_predict(X[b])-offset[b]
    difference=float(abs(np.mean(abs(e))-old['validation_mae']))
    assert difference<.0001,difference
    np.savez(file,errors=e,indices=b)
    print(y,f,len(e),difference,flush=True)
if __name__=='__main__':
    X=features15()
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(cal,[(y,f) for y in range(2025,2017,-1) for f in [0,1,2,3,4,-1]],chunksize=1)
