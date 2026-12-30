"""Verify Table 1 counts from the output of check.py."""
import pandas as pd
all_obs = pd.read_csv('coverage.csv')
d = all_obs[all_obs['15']]
def count(x):
    return len(x), x.site.nunique()
assert count(d) == (57085,6591)
assert count(d[d.year >= 2018]) == (36213,6056)
last = d[d.year == 2025]
assert len(last) == 4288 and last.LANDCOVER.between(21,24).sum() == 2907
origin = set(d.loc[d.year == 2020,'site'])
pairs = [len(origin & set(all_obs.loc[all_obs.year == y,'site'])) for y in range(2021,2026)]
assert pairs == [4253,4665,4342,3917,3671]
assert (len(origin),min(pairs),max(pairs)) == (4767,3671,4665)
print('Sample counts verified. Annual matched forecast sites:', pairs)
