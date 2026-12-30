"""Rebuild the single-seed input required by the independent geographic experiments."""
import sys
import pandas as pd
x = pd.read_csv(sys.argv[1])
x = x.loc[x.test == 'spatiotemporal', ['year','site','model','LST_C','seed590']]
assert len(x) == 3*36213 and not x.duplicated(['year','site','model']).any()
x.to_csv(sys.argv[2], index=False)
