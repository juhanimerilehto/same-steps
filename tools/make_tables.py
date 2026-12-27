"""Writes every table and quoted number of the report from results/*.csv, so that text and data cannot drift apart.

    python tools/make_tables.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "results", ROOT / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
END = "\n\\bottomrule%\n"
num = lambda v, d=1: f"{v:.{d}f}".replace("-", "$-$") if round(v, d) != 0 else f"{0:.{d}f}"
big = lambda v: f"{int(v):,}".replace(",", "\\,")


def save_numbers(v):
    (T / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in v.items()))
    print("\n".join(f"{k}: {x}" for k, x in v.items()))


e, sd, s, f, p = (pd.read_csv(R / f"{x}.csv") for x in ("exploration_table", "shape_sd", "simulation_results", "fidelity", "step_distribution"))
M = [("direct regression", "Regression", "Reg"), ("functional PCA", "Functional PCA", "Pca"), ("flow matching", "Flow matching", "Flow")]
S = [("before 9 (% of steps)", "Before 9:00 (\\% of steps)", "Morn", 1), ("after 18 (% of steps)", "After 18:00 (\\% of steps)", "Eve", 1), ("middle of the day's steps (hour)", "Middle of the day's steps (h)", "Mid", 2),
     ("best half hour (% of steps)", "Best half hour (\\% of steps)", "Best", 1), ("active ten-minute spells (count)", "Active ten-minute spells", "Act", 1)]
L, v = [], {}
for k, lab, kk, d in S:
    row = [lab, num(sd[sd["shape"] == k]["mean"].iloc[0], d)]
    for m, _, mm in M:
        w = e[(e["shape"] == k) & (e.method == m)].iloc[0]; row.append(f"{num(w['diff'], d)} [{num(w.lo, d)}, {num(w.hi, d)}]")
        v[kk + mm], v[kk + mm + "Ci"] = num(w["diff"], d), f"{num(w.lo, d)} to {num(w.hi, d)}"
    L.append(" & ".join(row) + r" \\")
(T / "effects.tex").write_text("\n".join(L) + END)
s["err"] = s.est - s.truth
t = s.groupby(["world", "shape", "method"]).agg(reps=("rep", "nunique"), truth=("truth", "mean"), bias=("err", "mean"), rmse=("err", lambda x: np.sqrt((x ** 2).mean())))
L = []
for w, name in (("no difference", "No difference"), ("half an hour earlier", "Half an hour earlier"), ("burstier", "Burstier")):
    for i, (k, lab, kk, d) in enumerate(S):
        q = [t.loc[(w, k, m)] for m, *_ in M]
        L.append(" & ".join([name if i == 0 else "", lab, num(q[0].truth, 2)] + [num(x[c], 2) for x in q for c in ("bias", "rmse")]) + r" \\")
    L.append(r"\addlinespace")
(T / "simulation.tex").write_text("\n".join(L[:-1]) + END)
b = lambda k, m: t.loc[("burstier", k, m)]
v |= {"SimReps": int(t.reps.min()), "BurstTruth": num(b(S[4][0], M[0][0]).truth, 1), "BurstPca": num(b(S[4][0], "functional PCA").truth + b(S[4][0], "functional PCA").bias, 1),
      "BurstFlow": num(b(S[4][0], "flow matching").truth + b(S[4][0], "flow matching").bias, 1), "HalfTruth": num(b(S[3][0], M[0][0]).truth, 1), "HalfPca": num(b(S[3][0], "functional PCA").truth + b(S[3][0], "functional PCA").bias, 1),
      "HalfFlow": num(b(S[3][0], "flow matching").truth + b(S[3][0], "flow matching").bias, 1)}
for m, mm in (("functional PCA", "Pca"), ("flow matching", "Flow")):
    v["Auc" + mm] = f"{f[f.method == m].auc.iloc[0]:.2f}"
w = e[(e["shape"] == S[0][0]) & (e.method == M[0][0])].iloc[0]
v |= {"MornRegAbs": num(-w["diff"]), "MornRegAbsCi": f"{num(-w.hi)} to {num(-w.lo)}"}
L = []
for k, lab in (("real", "Real days"), ("flow matching", "Flow matching"), ("functional PCA", "Functional PCA")):
    w = p[p.source == k].iloc[0]; auc = "--" if k == "real" else f"{f[f.method == k].auc.iloc[0]:.2f}"
    L.append(" & ".join([lab, f"{w.zero_share:.0f}", f"{w.p75:.0f}", f"{w.p95:.0f}", f"{w.p99:.0f}", auc]) + r" \\")
    v["Zero" + {"real": "Real", "flow matching": "Flow", "functional PCA": "Pca"}[k]] = f"{w.zero_share:.0f}"
(T / "realism.tex").write_text("\n".join(L) + END)
save_numbers(v)


# the rehearsal of the registered analysis (src/confirm.py --rehearsal), run on the exploration sample
q = pd.read_csv(R / "confirm_rehearsal.csv")


def plan(name, quantity, d=1, f=1, share=0.3, **where):
    """Estimate, interval, and the half-width expected in the locked sample, which is (1 - share) / share times as large."""
    w = q[q.quantity == quantity]
    for k, x in where.items(): w = w[w[k] == x]
    w = w.iloc[0]; half = f * (w.hi - w.lo) / 2 * np.sqrt(share / (1 - share))
    p[name], p[name + "Ci"], p[name + "Half"], p[name + "Power"] = num(f * w.estimate, d), f"{num(f * w.lo, d)} to {num(f * w.hi, d)}", num(half, d), num(half * 2.8 / 1.96, d)


p = {}
plan("PlanMorn", "H1 before 9 (% of steps)", 1, share=0.5, method="regression"); plan("PlanMid", "H2 middle of the day's steps (hour)", 2, share=0.5, method="regression")
plan("PlanWt", "before 9 (% of steps)", 1, share=0.5, method="regression, survey weights"); plan("PlanWd", "before 9 (% of steps)", 1, share=0.5, method="regression, weekdays only"); plan("PlanWe", "before 9 (% of steps)", 1, share=0.5, method="regression, weekends only"); plan("PlanWork", "before 9 (% of steps)", 1, share=0.5, method="regression, ages 25 to 64")
with open(T / "numbers.tex", "a") as h: h.write("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in p.items()))
