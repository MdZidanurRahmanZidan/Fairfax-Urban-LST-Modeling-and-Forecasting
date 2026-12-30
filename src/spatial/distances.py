from split import *
from scipy.spatial.distance import pdist
d=pd.read_csv('base.csv.gz')
bands=np.arange(0,20500,500)
out=[]
for y in range(2018,2026):
 a=rows[years==y]
 dist=pdist(a[['easting_m','northing_m']])
 b=np.floor(dist/500).astype('int32')
 count=np.bincount(b,minlength=40)[:40]
 for m,g in d[d.year==y].groupby('model'):
    e=a.merge(g,on=['year','site'],validate='1:1')
    assert len(e)==len(a) and np.allclose(e.LST_C_x,e.LST_C_y)
    err=(e.seed590-e.LST_C_x).to_numpy()
    dif=pdist(err[:,None],'sqeuclidean')*.5
    gamma=np.bincount(b,weights=dif,minlength=40)[:40]/count
    for l,n,z in zip(bands,count,gamma):out.append((m,y,l,l+500,n,z,err.var(ddof=1),z/err.var(ddof=1)))
f=pd.DataFrame(out,columns=['model','year','from_m','to_m','pairs','semivariance','sill','ratio'])
f.to_csv('variograms.csv',index=False)
r=f.groupby(['from_m','model']).ratio.mean().unstack()
print(r.round(3))
print('first three bins with mean >=95% of sample variance, start of first bin')
print(r.rolling(3).min().ge(.95).shift(-2,fill_value=False).apply(lambda x:x.idxmax() if x.any() else np.nan))
