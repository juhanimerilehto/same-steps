"""python explore.py nhanes_folder exploration_table.csv fidelity.csv     (exploration half only)

Lower minus higher income. Intervals: people resampled, every model refitted."""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import sd_common as u

BOOTS = 25
d, X = u.build(sys.argv[1])
k = ((d.pir < 1.3) | (d.pir >= 3.5)).to_numpy()
d, X = d[k].reset_index(drop=True), X[k]
g = (d.pir < 1.3).to_numpy().astype(int)
ids = d.SEQN.unique()
print(len(ids), "people:", d.SEQN[g == 1].nunique(), "lower income,", d.SEQN[g == 0].nunique(), "higher income;", len(d), "days", flush=True)
rows_of = {i: v for i, v in d.groupby("SEQN").indices.items()}
r, rows = np.random.default_rng(7), []
base = {m: f(d, X, g, seed=0) for m, f in u.METHODS.items()}
draws = {m: [] for m in u.METHODS}
for b in range(BOOTS):
    j = np.concatenate([rows_of[i] for i in r.choice(ids, len(ids))])
    for m, f in u.METHODS.items():
        draws[m].append(f(d.iloc[j].reset_index(drop=True), X[j], g[j], seed=b + 1))
    if b % 5 == 4: print(b + 1, "of", BOOTS, "resamples", flush=True)
for m in u.METHODS:
    se = np.std(draws[m], axis=0, ddof=1)
    rows += [dict(method=m, shape=s, diff=e, lo=e - 1.96 * q, hi=e + 1.96 * q) for s, e, q in zip(u.SHAPES, base[m], se)]
t = pd.DataFrame(rows); t.to_csv(sys.argv[2], index=False); print(t.round(2).to_string(index=False), flush=True)

# Can a classifier tell made-up days from real ones? 0.5 = no. Generators learn from one half of people, the other half judges.
half = np.isin(d.SEQN, r.choice(ids, len(ids) // 2, replace=False)); F = []
A, B = d[half].reset_index(drop=True), d[~half].reset_index(drop=True)
for m in ("functional PCA", "flow matching"):
    lo, hi = u.METHODS[m](A, X[half], g[half], seed=0, samples=True)
    fake, real = np.where(g[half][:, None] == 1, lo, hi), X[~half]
    n = min(len(fake), len(real)); Q = np.sqrt(np.vstack([fake[:n], real[:n]])); y = np.r_[np.zeros(n), np.ones(n)]
    Q = np.hstack([Q, u.shapes(Q ** 2)]); f = np.r_[pd.factorize(A.SEQN[:n])[0] % 2, pd.factorize(B.SEQN[:n])[0] % 2]
    p = np.empty(2 * n)
    for z in (0, 1): p[f == z] = HistGradientBoostingClassifier(random_state=0).fit(Q[f != z], y[f != z]).predict_proba(Q[f == z])[:, 1]
    F.append(dict(method=m, auc=roc_auc_score(y, p)) | {f"made-up {s}": v for s, v in zip(u.SHAPES, u.shapes(fake).mean(0))}
             | {f"real {s}": v for s, v in zip(u.SHAPES, u.shapes(real).mean(0))})
F = pd.DataFrame(F); F.to_csv(sys.argv[3], index=False); print(F.round(2).T.to_string())
