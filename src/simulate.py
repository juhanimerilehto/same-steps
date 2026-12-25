"""Known-answer simulation: real days, made-up groups, made-up differences. Real income is not used.

    python simulate.py nhanes_folder simulation_results.csv --reps 20
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import sd_common as u


def earlier(X, r):
    return np.roll(X, -3, axis=1)                 # the whole day half an hour earlier


def burstier(X, r):
    H = X.reshape(len(X), 24, 6)                  # same steps in every hour, half of them in one ten-minute spell
    one = np.eye(6)[r.integers(0, 6, H.shape[:2])]
    return (0.5 * H + 0.5 * H.sum(2, keepdims=True) * one).reshape(X.shape)


WORLDS = {"no difference": lambda X, r: X, "half an hour earlier": earlier, "burstier": burstier}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("out"); ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    d, X = u.build(a.folder)
    ids, first = np.unique(d.SEQN, return_index=True)
    print(len(ids), "people,", len(d), "days", flush=True)
    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
    done, start = {(r["rep"], r["world"]) for r in rows}, time.time()
    for rep in range(a.reps):
        for w, f in WORLDS.items():
            if (rep, w) in done:
                continue
            r = np.random.default_rng([4714, rep])
            age, male = d.age.to_numpy()[first], d.male.to_numpy()[first]
            low = r.random(len(ids)) < 1 / (1 + np.exp(0.5 * (age - 45) / 15 + 0.4 * male))
            g = low[np.searchsorted(ids, d.SEQN)].astype(int)
            Xt = f(X, r)
            truth = (u.shapes(Xt) - u.shapes(X)).mean(0)
            Y = np.where(g[:, None] == 1, Xt, X)
            for m, est in u.METHODS.items():
                rows += [dict(rep=rep, world=w, method=m, shape=s, truth=t, est=e)
                         for s, t, e in zip(u.SHAPES, truth, est(d, Y, g, seed=rep))]
            pd.DataFrame(rows).to_csv(a.out, index=False)
        print(rep + 1, round(time.time() - start), "s", flush=True)
