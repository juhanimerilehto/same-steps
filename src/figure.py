"""python figure.py output same_steps.png     (reads profiles, exploration_table, shape_sd, simulation_results and example_days .csv)"""
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, GREY, OR = "#0B63B5", "#6B6B6B", "#B8500B"
METHODS = [("direct regression", "Regression", GREY, "o"), ("functional PCA", "Functional PCA (standard)", OR, "s"), ("flow matching", "Flow matching (new)", BLUE, "D")]
SHORT = {"before 9 (% of steps)": "Steps before 9:00", "after 18 (% of steps)": "Steps after 18:00", "middle of the day's steps (hour)": "Middle of the\nday's steps", "best half hour (% of steps)": "Best half hour",
         "active ten-minute spells (count)": "Active ten-\nminute spells"}
HOURS = [0, 3, 6, 9, 12, 15, 18, 21, 24]


def draw(folder):
    p, e, sd, s, x = (pd.read_csv(f"{folder}/{f}.csv") for f in ("profiles", "exploration_table", "shape_sd", "simulation_results", "example_days"))
    fig = plt.figure(figsize=(7.08, 5.6), layout="constrained")
    T, B = fig.subfigures(2, 1, height_ratios=[1, 1.08])
    a, d = T.subplots(1, 2, width_ratios=[1.35, 1])
    for n, c, ls in (("higher income", GREY, "--"), ("lower income", BLUE, "-")):
        q = p[p.group == n]
        a.fill_between(q.hour, q.lo, q.hi, color=c, alpha=.2, lw=0); a.plot(q.hour, q.steps, color=c, ls=ls, lw=1.4, label=n.capitalize())
    a.set(xlim=(0, 24), ylim=(0, 165), xticks=HOURS, xlabel="Hour of the day", ylabel="Steps per ten minutes"); a.legend(loc="upper left", handlelength=2)
    e = e.merge(sd, on="shape")
    for i, k in enumerate(SHORT):
        for j, (m, name, c, mk) in enumerate(METHODS):
            w = e[(e["shape"] == k) & (e.method == m)].iloc[0]; v = np.array([w["diff"], w.lo, w.hi]) / w.sd
            d.errorbar(v[0], i + (j - 1) * .2, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, color=c, ms=4, lw=1.1, label=name if i == 0 else None)
    d.axvline(0, color="black", lw=.8, zorder=0); d.set(yticks=range(5), yticklabels=list(SHORT.values()), ylim=(4.5, -.5), xlim=(-.55, .4), xlabel="Lower minus higher income\n(standard deviations between days)")
    d.grid(axis="x", color="#E3E3E3", lw=.6); d.set_axisbelow(True)
    L, R = B.subfigures(1, 2, width_ratios=[1, 1.35])
    c_ = L.subplots()
    P = [("half an hour earlier", "before 9 (% of steps)", "Before\n9:00"), ("half an hour earlier", "after 18 (% of steps)", "After\n18:00"), ("half an hour earlier", "middle of the day's steps (hour)", "Middle"),
         ("burstier", "best half hour (% of steps)", "Best\nhalf hour"), ("burstier", "active ten-minute spells (count)", "Active\nspells")]
    for i, (w, k, _) in enumerate(P):
        for j, (m, _, c, mk) in enumerate(METHODS):
            q = s[(s.world == w) & (s["shape"] == k) & (s.method == m)]; v = 100 * q.est / q.truth.mean()
            c_.errorbar(i + (j - 1) * .22, v.mean(), yerr=1.96 * v.std(ddof=1), fmt=mk, color=c, ms=4, lw=1.1)
    c_.axhline(100, color="black", lw=.8, zorder=0); c_.axhline(0, color="#B0B0B0", lw=.8, zorder=0); c_.axvline(2.5, color="#B0B0B0", lw=.8)
    c_.set(xticks=range(5), xticklabels=[t for *_, t in P], xlim=(-.5, 4.5), ylim=(-90, 215), yticks=[-50, 0, 50, 100, 150], ylabel="Planted difference recovered (%)")
    c_.text(1, 208, "Half an hour earlier", ha="center", va="top", fontsize=8); c_.text(3.5, 208, "Burstier", ha="center", va="top", fontsize=8)
    f = R.subplots(2, 1, sharex=True, sharey=True)
    for ax, (m, c, t) in zip(f, (("functional PCA", OR, "Made-up day, functional PCA"), ("flow matching", BLUE, "Made-up day, flow matching"))):
        q = x[x.source == m]; ax.bar(q.hour, q.steps, width=1 / 6, color=c, lw=0); ax.set_title(t, loc="left")
        ax.set(xlim=(0, 24), xticks=HOURS, ylabel="Steps per\nten minutes")
    f[1].set_xlabel("Hour of the day")
    fig.legend(*d.get_legend_handles_labels(), loc="outside lower center", ncols=3, handletextpad=.3)
    return fig, (a, d, c_, f[0])


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = draw(sys.argv[1])
    for ax, t, x in zip(axes, "abcd", (-.17, -.5, -.27, -.19)): ax.text(x, 1.04, t, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(sys.argv[2], dpi=400, bbox_inches="tight")
