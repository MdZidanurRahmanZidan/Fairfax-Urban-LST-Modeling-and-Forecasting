"""Quick audit of archived aggregate scores without new training."""
from pathlib import Path
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1] / 'reference'
def read(name):
    return pd.read_csv(root / (name+'.csv'))
x = read('core__paper__experiments_annual')
s = x[x.variant.str.isnumeric()]
assert set(s.variant) == {'590','42','100','123','2025'} and len(s)==240
keys = ['test','model']
fields = ['r2','mae_c','rmse_c','bias_c','hot_mae_c']
a = s.groupby(keys+['variant'])[fields].mean().groupby(level=[0,1]).mean()
b = read('core__paper__seed_stability').set_index(keys).loc[a.index]
np.testing.assert_allclose(a, b[[k+'_mean' for k in fields]])
print('Table 3 — means over eight summers and five seeds')
print(a.round(4))
v = read('spatial__coverage_annual')
assert v.n.sum()==36213
assert (v[['coverage','hot_coverage']].mean()*100).round(1).tolist()==[93.3,77.4]
t = read('sens__checks').query('filter=="original"').groupby('model')[['mae','hot10','hot5']].mean()
print('Table 6 — five-seed errors in °C')
print(t.round(3))
assert round(t.loc['XGBoost-15','hot10']-t.loc['SpatialAttention-LSTM-9','hot10'],2)==.25
m = read('matching__figure_means').set_index('Unnamed: 0')
assert m.loc['IG'].max()<0 and m.loc['ID'].min()>0
assert read('matching__matched_summary')['size'].eq(2907).all()
f = read('forecast__annual')
z = read('forecast__summary').set_index('model')
np.testing.assert_allclose(f.groupby('model')[z.columns].mean().loc[z.index],z)
assert round(z.loc['XGBoost-15','all_mean_AE'],2)==1.44
assert round(z.loc['SpatialAttention-LSTM-9','site_MAE'],2)==2.15
print('Figure 8 — projected summer means in °C')
print(read('forecast__future_means').round(2))
print('Reference checks passed.')
