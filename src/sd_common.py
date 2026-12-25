"""Shared code for 'Same steps, different days'.

Unit: a valid day (at least 1,368 minutes of wear, 420 of them awake) of an adult who averages 8,000 to 12,000 steps over at
least 3 valid days. A day is 144 ten-minute step counts. Question: with the same steps, age, sex and weekday/weekend, does a
lower-income day look different? Income: family income below 1.30 or at least 3.50 times the poverty line.
"""
import hashlib
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SHAPES = ["before 9 (% of steps)", "after 18 (% of steps)", "middle of the day's steps (hour)", "best half hour (% of steps)",
          "active ten-minute spells (count)"]


def is_exploration(seqn):
    h = int(hashlib.sha256(f"same-steps|{int(seqn)}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < 0.50


def build(folder, exploration=True):
    k, mins = ["SEQN", "PAXDAYM", "PAXDAYWM"], [f"min_{i:04d}" for i in range(1, 1441)]
    s, p = pd.read_parquet(f"{folder}/scrfsteps.parquet"), pd.read_parquet(f"{folder}/PAXPREDM.parquet")
    for t in (s, p):
        t[k] = t[k].astype(int)
    assert s[k].equals(p[k])
    P = p[mins].to_numpy()
    S = np.nan_to_num(s[mins].to_numpy(dtype=np.float32))
    d = s[k].copy()
    d["wake"], d["wear"] = (P == 1).sum(1), ((P == 1) | (P == 2)).sum(1)
    d["steps"] = S.sum(1)
    dem = pd.concat([pd.read_sas(f"{folder}/DEMO_{c}.xpt") for c in "GH"], ignore_index=True)
    d = d.merge(dem[["SEQN", "RIAGENDR", "RIDAGEYR", "INDFMPIR", "WTMEC2YR"]].astype({"SEQN": int}), on="SEQN", how="left")
    pir = d.INDFMPIR.where(d.INDFMPIR.abs() > 1e-70, 0).where(d.INDFMPIR.notna())
    ok = (d.wear >= 1368) & (d.wake >= 420) & (d.RIDAGEYR >= 18) & pir.notna() & (d.steps > 1000)
    n, m = d.SEQN.where(ok).map(d[ok].groupby("SEQN").size()), d.SEQN.where(ok).map(d[ok].groupby("SEQN").steps.mean())
    ok &= (n >= 3) & (m >= 8000) & (m <= 12000)
    ok &= np.array([is_exploration(i) for i in d.SEQN]) == exploration
    i = np.flatnonzero(ok)
    d = d.loc[i].assign(pir=pir.loc[i], male=(d.RIAGENDR.loc[i] == 1).astype(int), age=d.RIDAGEYR.loc[i],
                        weekend=d.PAXDAYWM.loc[i].isin([1, 7]).astype(int)).reset_index(drop=True)
    return d[["SEQN", "steps", "age", "male", "weekend", "pir"]], S[i].reshape(len(i), 144, 10).sum(2)


def shapes(X):
    t, h = np.clip(X.sum(1), 1, None), (np.arange(144) + 0.5) / 6
    best = np.max([X[:, i:i + 3].sum(1) for i in range(142)], axis=0)
    return np.column_stack([100 * X[:, :54].sum(1) / t, 100 * X[:, 108:].sum(1) / t, (X * h).sum(1) / t, 100 * best / t,
                            (X >= 100).sum(1)])


def design(d):
    a = (d.age.to_numpy(float) - 45) / 15
    return np.column_stack([(d.steps.to_numpy(float) - 10000) / 3000, a, a ** 2, d.male, d.weekend])


def direct(d, X, g):
    """Simplest answer: a regression for each shape, with no model of the day itself."""
    C = design(d)
    A = np.column_stack([np.ones(len(C)), g, C, C ** 2])
    return np.linalg.lstsq(A, shapes(X), rcond=None)[0][1]


def rescale(Z, total):
    Y = np.clip(Z, 0, None) ** 2
    Y[Y < 1] = 0
    return Y * (total / np.clip(Y.sum(1), 1, None))[:, None]


def fpca(d, X, g, seed=0, samples=False):
    """Functional PCA of smoothed square-root curves; scores depend on group and record; leftover scores drawn within group."""
    from scipy.ndimage import gaussian_filter1d
    r, C = np.random.default_rng(seed), design(d)
    Z = gaussian_filter1d(np.sqrt(X), 1.5, axis=1, mode="wrap")
    mu = Z.mean(0)
    U, s, V = np.linalg.svd(Z - mu, full_matrices=False)
    k = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), 0.95)) + 1
    T, A = (U * s)[:, :k], lambda q: np.column_stack([np.ones(len(C)), q, C, C ** 2, C * np.asarray(q)[:, None]])
    B = np.linalg.lstsq(A(g), T, rcond=None)[0]
    E = T - A(g) @ B
    def make(v):
        q = np.full(len(C), float(v))
        return rescale(mu + (A(q) @ B + E[r.choice(np.flatnonzero(g == v), len(C))]) @ V[:k], d.steps.to_numpy(float))
    lo, hi = make(1), make(0)
    return (lo, hi) if samples else (shapes(lo) - shapes(hi)).mean(0)


def _net():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(s, c, dil):
            super().__init__()
            s.n, s.a, s.b, s.f = nn.GroupNorm(8, c), nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil), nn.Conv1d(c, c, 1), nn.Linear(c, 2 * c)
            nn.init.zeros_(s.b.weight); nn.init.zeros_(s.b.bias)

        def forward(s, x, e):
            m, v = s.f(e)[:, :, None].chunk(2, 1)
            return x + s.b(torch.nn.functional.silu(s.a(torch.nn.functional.silu(s.n(x) * (1 + v) + m))))

    class Net(nn.Module):
        def __init__(s, nc, c=96):
            super().__init__()
            s.e = nn.Sequential(nn.Linear(nc + 17, c), nn.SiLU(), nn.Linear(c, c), nn.SiLU())
            s.i, s.pos = nn.Conv1d(1, c, 5, padding=2), nn.Parameter(torch.randn(1, c, 144) * 0.02)
            s.b = nn.ModuleList(Block(c, q) for q in (1, 2, 4, 8, 16, 1, 2, 4, 8, 16))
            s.o = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 5, padding=2))

        def forward(s, x, t, c):
            w = 2 ** torch.arange(8, device=x.device) * torch.pi
            e = s.e(torch.cat([c, t, torch.sin(t * w), torch.cos(t * w)], 1))
            h = s.i(x[:, None]) + s.pos
            for b in s.b:
                h = b(h, e)
            return s.o(h)[:, 0]
    return Net


def flow(d, X, g, seed=0, steps=2500, samples=False):
    """Conditional flow matching: a network that turns noise into days, given steps, age, sex, weekend and group."""
    import torch
    torch.manual_seed(seed)
    dev = "cuda"
    C = np.column_stack([design(d), 2.0 * g - 1]).astype(np.float32)
    Z = np.sqrt(X).astype(np.float32)
    mu, sd = Z.mean(), Z.std()
    x1, c = torch.tensor((Z - mu) / sd, device=dev), torch.tensor(C, device=dev)
    net = _net()(C.shape[1]).to(dev)
    ema = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps)
    for i in range(steps):
        j = torch.randint(len(x1), (256,), device=dev)
        x0, t = torch.randn(256, 144, device=dev), torch.rand(256, 1, device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            v = net((1 - t) * x0 + t * x1[j], t, c[j])
        loss = ((v.float() - (x1[j] - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, list(net.parameters()), 0.005 if i > 200 else 0.1)
    with torch.no_grad():
        for p, q in zip(net.parameters(), ema):
            p.copy_(q)
        noise, res = torch.randn(len(x1), 144, device=dev), []
        for v in (1.0, -1.0):                     # the same noise for both groups
            x, cc = noise.clone(), c.clone()
            cc[:, -1] = v
            for k in range(50):
                t = torch.full((len(x), 1), (k + 0.5) / 50, device=dev)
                with torch.autocast("cuda", torch.bfloat16):
                    u = net(x, t, cc)
                x += u.float() / 50
            res.append(rescale((x * sd + mu).cpu().numpy().astype(float), d.steps.to_numpy(float)))
    return tuple(res) if samples else (shapes(res[0]) - shapes(res[1])).mean(0)


METHODS = {"direct regression": lambda d, X, g, seed: direct(d, X, g), "functional PCA": fpca, "flow matching": flow}
