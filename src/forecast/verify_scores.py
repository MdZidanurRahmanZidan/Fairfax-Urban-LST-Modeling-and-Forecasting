import numpy as np,pandas as pd
df=pd.read_csv('site_predictions.csv.gz')
s=pd.read_csv('summary.csv',index_col=0)
a=pd.read_csv('annual.csv')
assert len(s)==23 and len(a)==115 and len(df)==4767*5 and not df.duplicated(['site','year']).any()
assert not df[s.index].isna().any().any()
for yr,g in df.groupby('year'):
 z=g.dropna(subset=['observed'])
 e=z[s.index].subtract(z.observed,axis=0)
 ref=a[a.year==yr].set_index('model').loc[s.index]
 assert np.allclose(e.abs().mean(),ref.site_MAE)
 assert np.allclose(e.mean().abs(),ref.paired_mean_AE)
 assert np.allclose((g[s.index].mean()-ref.observed_all).abs(),ref.all_mean_AE)
assert np.allclose(s,a.groupby('model')[s.columns].mean().loc[s.index])
print('Verified all site and mean errors.')
