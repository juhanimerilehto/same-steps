"""The registered analysis of income and the day. The locked half of the people opens only with a link to the registration.

    python src/confirm.py data --rehearsal --out results_new                               (exploration sample, as a test)
    python src/confirm.py data --registration https://doi.org/10.5281/zenodo.XXXXXXX --out results_confirm   (locked sample)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import sd_common as u

PEOPLE, REFITS = 2000, 50                       # resamples of people for the regression and for the two generators
M, H = u.SHAPES[0], u.SHAPES[2]


def arguments(what):
    """The locked sample opens only with the link of the registration; --rehearsal uses the exploration sample."""
    ap = argparse.ArgumentParser(); ap.add_argument("data", type=Path, help=what); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rehearsal", action="store_true"); ap.add_argument("--registration"); ap.add_argument("--without-gpu", action="store_true")
    a = ap.parse_args()
    if a.rehearsal == bool(a.registration):
        raise SystemExit("Give either --rehearsal or --registration LINK.")
    if a.registration and not re.fullmatch(r"https://doi\.org/10\.5281/zenodo\.\d+|https://github\.com/juhanimerilehto/same-steps/releases/tag/v[\w.-]+", a.registration):
        raise SystemExit("The locked sample stays closed: give the link of the published plan, such as https://doi.org/10.5281/zenodo.1234567")
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def save(a, rows, verdicts):
    t, name = pd.DataFrame(rows), "rehearsal" if a.rehearsal else "confirm"
    t.to_csv(a.out / f"{name}.csv", index=False)
    (a.out / f"{name}.json").write_text(json.dumps(dict(sample="exploration" if a.rehearsal else "locked", registration=a.registration, verdicts=verdicts), indent=1))
    print(t.round(3).to_string(index=False)); print(json.dumps(verdicts, indent=1))


def regression(C, Y, g, w=None):
    A = np.column_stack([np.ones(len(C)), g, C, C ** 2]); s = np.ones(len(C)) if w is None else np.sqrt(w)
    return np.linalg.lstsq(A * s[:, None], Y * s[:, None], rcond=None)[0][1]


def by_people(d, X, g, w=None, boots=PEOPLE, seed=7):
    """Lower minus higher income for the five summaries, with intervals from drawing people with replacement."""
    C, Y = u.design(d), u.shapes(X); idx = list(d.groupby("SEQN").indices.values()); r = np.random.default_rng(seed); e = regression(C, Y, g, w); B = []
    for _ in range(boots):
        j = np.concatenate([idx[k] for k in r.integers(0, len(idx), len(idx))]); B.append(regression(C[j], Y[j], g[j], None if w is None else w[j]))
    s = np.std(B, axis=0, ddof=1); return e, e - 1.96 * s, e + 1.96 * s


def realism(d, X, g):
    """Can a classifier tell made-up days from real days of other people? 0.5 means no."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    ids, r = d.SEQN.unique(), np.random.default_rng(8); half = np.isin(d.SEQN, r.choice(ids, len(ids) // 2, replace=False)); A, B, out = d[half].reset_index(drop=True), d[~half].reset_index(drop=True), {}
    for m in ("functional PCA", "flow matching"):
        lo, hi = u.METHODS[m](A, X[half], g[half], seed=0, samples=True); fake, real = np.where(g[half][:, None] == 1, lo, hi), X[~half]; n = min(len(fake), len(real))
        Q = np.sqrt(np.vstack([fake[:n], real[:n]])); Q = np.hstack([Q, u.shapes(Q ** 2)]); y = np.r_[np.zeros(n), np.ones(n)]; f = np.r_[pd.factorize(A.SEQN[:n])[0] % 2, pd.factorize(B.SEQN[:n])[0] % 2]; p = np.empty(2 * n)
        for z in (0, 1): p[f == z] = HistGradientBoostingClassifier(random_state=0).fit(Q[f != z], y[f != z]).predict_proba(Q[f == z])[:, 1]
        out[m] = roc_auc_score(y, p)
    return out


if __name__ == "__main__":
    a = arguments("folder with the NHANES files"); d, X = u.build(a.data, a.rehearsal); k = ((d.pir < 1.3) | (d.pir >= 3.5)).to_numpy(); d, X = d[k].reset_index(drop=True), X[k]
    g = (d.pir < 1.3).to_numpy().astype(int); rows, n = [], d.SEQN.nunique(); R = by_people(d, X, g)
    tag = {M: "H1 ", H: "H2 "}
    def add(m, r, people, days):
        for i, s in enumerate(u.SHAPES): rows.append(dict(quantity=(tag.get(s, "") if m == "regression" else "") + s, method=m, estimate=r[0][i], lo=r[1][i], hi=r[2][i], people=people, days=days))
    add("regression", R, n, len(d))
    dem = pd.concat([pd.read_sas(a.data / f"DEMO_{c}.xpt") for c in "GH"]).assign(SEQN=lambda t: t.SEQN.astype(int)).set_index("SEQN").WTMEC2YR; w = d.SEQN.map(dem).to_numpy(float)
    add("regression, survey weights", by_people(d, X, g, w / w.mean(), 500), n, len(d))
    for name, q in (("weekdays only", d.weekend == 0), ("weekends only", d.weekend == 1), ("ages 25 to 64", (d.age >= 25) & (d.age < 65))):
        q = q.to_numpy(); z = d[q].reset_index(drop=True); add(f"regression, {name}", by_people(z, X[q], g[q], None, 500), z.SEQN.nunique(), len(z))
    i, j = u.SHAPES.index(M), u.SHAPES.index(H); v = {"H1": "supported: fewer early steps with lower income" if R[2][i] < 0 else "not supported", "H2": "supported: the day's steps fall later" if R[1][j] > 0 else "not supported"}
    if not a.without_gpu:
        idx = d.groupby("SEQN").indices; ids, r = d.SEQN.unique(), np.random.default_rng(7); D = {m: [] for m in ("functional PCA", "flow matching")}; E = {m: u.METHODS[m](d, X, g, seed=0) for m in D}
        for b in range(REFITS):
            q = np.concatenate([idx[s] for s in r.choice(ids, len(ids))])
            for m in D: D[m].append(u.METHODS[m](d.iloc[q].reset_index(drop=True), X[q], g[q], seed=b + 1))
            if b % 10 == 9: print(b + 1, "of", REFITS, flush=True)
        for m in D: s = np.std(D[m], axis=0, ddof=1); add(m, (E[m], E[m] - 1.96 * s, E[m] + 1.96 * s), n, len(d))
        auc = realism(d, X, g); rows += [dict(quantity="classifier AUC, made-up against real days", method=m, estimate=x) for m, x in auc.items()]; F = E["flow matching"]
        v["H3"] = "supported: flow matching agrees with regression and makes more realistic days than functional PCA" if all(R[1][q] <= F[q] <= R[2][q] for q in (i, j)) and auc["flow matching"] < auc["functional PCA"] - 0.1 else "not supported"
    save(a, rows, v)
