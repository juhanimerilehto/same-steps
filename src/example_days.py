"""python example_days.py nhanes_folder output/example_days.csv     (made-up days only; no real person's day is saved)

One day from each generator: the one with the median number of active spells among days of 9,900 to 10,100 steps."""
import sys
import numpy as np
import pandas as pd
import sd_common as u

d, X = u.build(sys.argv[1])
k = ((d.pir < 1.3) | (d.pir >= 3.5)).to_numpy(); d, X = d[k].reset_index(drop=True), X[k]
g = (d.pir < 1.3).to_numpy().astype(int); rows, spec = [], []
near = np.flatnonzero(d.steps.between(9900, 10100))


def spread(name, F):
    return dict(source=name, **{f"p{q}": np.percentile(F, q) for q in (50, 75, 90, 95, 99)}, zero_share=100 * (F < 1).mean(), over_500=100 * (F > 500).mean())


for m in ("functional PCA", "flow matching"):
    lo, hi = u.METHODS[m](d, X, g, seed=0, samples=True)
    F = np.where(g[:, None] == 1, lo, hi)
    a = u.shapes(F[near])[:, 4]; i = near[np.argsort(a, kind="stable")[len(a) // 2]]
    rows += [dict(source=m, hour=(j + .5) / 6, steps=F[i, j]) for j in range(144)]
    spec.append(spread(m, F))
spec.append(spread("real", X))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
pd.DataFrame(spec).to_csv(sys.argv[2].replace("example_days", "step_distribution"), index=False); print(pd.DataFrame(spec).round(1).to_string(index=False))
