"""Forecasting is exploratory. Its target is the spatial sample mean of summer medians."""
import numpy as np,pandas as pd,sys
from zipfile import ZipFile
from pathlib import Path
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from warnings import catch_warnings,simplefilter
root=Path(sys.argv[1])
z=ZipFile(next(root.rglob('Fairfax_UrbanHeat_Research*.zip')))
data=pd.concat([pd.read_csv(z.open(f)).drop_duplicates() for f in sorted(z.namelist()) if f.endswith('.csv')],ignore_index=True)
assert sorted(data.year.unique())==list(range(2000,2026))
assert not data.duplicated(['year','grid_x','grid_y']).any()
by=data.groupby('year')
series=by.agg(n=('LST_C','size'),mean_c=('LST_C','mean'),median_air=('AIR_2M_C','median'),median_count=('LST_OBS_COUNT','median'),sensor=('sensor_group','first'))
series['three_plus_c']=data[data.LST_OBS_COUNT>=3].groupby('year').LST_C.mean()
series['three_plus_n']=data[data.LST_OBS_COUNT>=3].groupby('year').LST_C.size()
series.to_csv('paper/annual_sample.csv')
def pred(x):
    out={'Last summer':np.repeat(x[-1],5),'Five-year mean':np.repeat(x[-5:].mean(),5),'Linear trend':np.polyval(np.polyfit(np.arange(len(x)),x,1),np.arange(len(x),len(x)+5))}
    fit=Holt(x,damped_trend=True,initialization_method='estimated').fit(optimized=True)
    out['Damped Holt']=fit.forecast(5)
    a=ARIMA(x,order=(1,0,0),trend='c').fit()
    assert a.mle_retvals['converged']
    out['ARIMA(1,0,0)']=a.forecast(5)
    seq=np.lib.stride_tricks.sliding_window_view(x,4)
    for label,m in [('Ridge',Ridge(alpha=10)),('Random forest',RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=590,n_jobs=1))]:
        m.fit(seq[:,:-1],seq[:,-1])
        hist=list(x)
        for _ in range(5):hist.append(m.predict([hist[-3:]])[0])
        out[label]=np.array(hist[-5:])
    return out
trials=[];future=[]
for subset,start,orig in [('all',2000,2011),('recent',2013,2020)]:
    for end in [*range(orig,2021),2025]:
        s=series.loc[start:end,'mean_c'].to_numpy()
        for m,y in pred(s).items():
            for j,p in enumerate(y,1):
                if end==2025:future.append([subset,m,end+j,p])
                else:trials.append([subset,m,end,end+j,j,p,series.loc[end+j,'mean_c']])
b=pd.DataFrame(trials,columns=['series','model','origin','target','lead','pred','obs'])
b['error']=b.pred-b.obs
b['absolute']=b.error.abs()
b['sq']=b.error**2
b.to_csv('paper/forecast_trials.csv',index=False)
u=pd.DataFrame(future,columns=['series','model','year','mean_c'])
u.to_csv('paper/outlook.csv',index=False)
for col in [['series','model'],['series','model','lead']]:
    q=b.groupby(col).agg(n=('error','size'),mae=('absolute','mean'),bias=('error','mean'),mse=('sq','mean')).reset_index()
    q['rmse']=np.sqrt(q.pop('mse'))
    q.sort_values(['series','mae']).to_csv('paper/forecast_'+col[-1]+'.csv',index=False)
    if len(col)==2:print(q.sort_values(['series','mae']).round(3).to_string(index=False))
print(u.query("series=='all'").pivot(index='model',columns='year',values='mean_c').round(2))
