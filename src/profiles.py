"""python profiles.py nhanes_folder output/profiles.csv output/shape_sd.csv     (exploration half; group-level averages only)"""
import sys
import numpy as np
import pandas as pd
import sd_common as u

d, X = u.build(sys.argv[1])
k = ((d.pir < 1.3) | (d.pir >= 3.5)).to_numpy(); d, X = d[k].reset_index(drop=True), X[k]
rows, r = [], np.random.default_rng(3)
for name, g in (("lower income", d.pir < 1.3), ("higher income", d.pir >= 3.5)):
    P = pd.DataFrame(X[g.to_numpy()]).groupby(d.SEQN[g].to_numpy()).mean().to_numpy()      # one average day per person
    B = np.array([P[r.integers(0, len(P), len(P))].mean(0) for _ in range(500)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    rows += [dict(group=name, hour=(i + .5) / 6, steps=P[:, i].mean(), lo=lo[i], hi=hi[i]) for i in range(144)]
    q = d[g]; print(name, q.SEQN.nunique(), "people", len(q), "days; mean steps", round(q.steps.mean()), "age", round(q.groupby("SEQN").age.first().mean(), 1), "men %", round(100 * q.groupby("SEQN").male.first().mean()))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
S = u.shapes(X); pd.DataFrame(dict(shape=u.SHAPES, mean=S.mean(0), sd=S.std(0))).to_csv(sys.argv[3], index=False); print(pd.read_csv(sys.argv[3]).round(2).to_string(index=False))
