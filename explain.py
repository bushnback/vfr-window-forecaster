# What matters most? SHAP for the whole system (trained on 2024-25), on the dark months of 2026 it had not seen.
import os, sys

os.environ.update(OMP_NUM_THREADS="12", LOKY_MAX_CPU_COUNT="24")
sys.path.append("tools")
import warnings

warnings.filterwarnings("ignore")
import json, time, pickle, shap
from tune import *
from ensemble import NAMES

if __name__ == "__main__":
    t = time.time()
    X, _ = load()
    X = [r for r in X if r["code"] in FIN]
    HF, DF = features(X)
    DF = np.concatenate([DF, ensembles(X)], 1)
    b = np.array([r["date"].toordinal() // 24 for r in X])
    HN, DN = names()
    DN = DN + NAMES[1:]
    assert (len(HN), len(DN)) == (HF.shape[-1], DF.shape[1]), (len(HN), HF.shape, len(DN), DF.shape)
    s = System(5).fit(HF, DF, hourly(X), target(X), b % 5)
    del X
    Z, _ = load(date(2026, 1, 12), date(2027, 1, 1))
    Z = [r for r in Z if r["code"] in FIN and r["date"].month in WINTER]
    h, d = features(Z)
    d = np.concatenate([d, ensembles(Z)], 1)
    y = target(Z)
    K = d[:, 0]
    p = s.predict(h, d)[0]
    print(len(Z), "forecasts", round(time.time() - t), "s", flush=True)
    w = s.top[-1].coef_[0] / s.top[0].scale_
    print(
        "weight of each part:",
        dict(zip(("best 2 hours", "mean hour", "day boosting", "day forest", "linear"), (w[:5] + 0).round(2))),
    )
    G = sorted({family(n) for n in HN + DN} - {"hour", "How far ahead"})
    hi = {g: [i for i, n in enumerate(HN) if family(n) == g] for g in G}
    di = {g: [i for i, n in enumerate(DN) if family(n) == g] for g in G}
    g_ = np.random.default_rng(3)
    # 1. Shapley values by group: put the groups of a random other forecast (same distance) back one at a time, in random order.
    n = 240
    I = g_.choice(len(Z), n, False)
    J = np.array([g_.choice(np.where(K == K[i])[0], 6) for i in I])
    phi = np.zeros((n, len(G)))
    for r in range(6):
        P = np.array([g_.permutation(len(G)) for _ in range(n)])
        ch, cd = h[J[:, r]].copy(), d[J[:, r]].copy()
        cd[:, :2] = d[I][:, :2]
        A, B = [ch.copy()], [cd.copy()]
        for q in range(len(G)):
            for a in range(n):
                g = G[P[a, q]]
                ch[a][:, hi[g]] = h[I[a]][:, hi[g]]
                cd[a, di[g]] = d[I[a], di[g]]
            A.append(ch.copy())
            B.append(cd.copy())
        v = logit(s.predict(np.concatenate(A), np.concatenate(B))[0]).reshape(len(G) + 1, n)
        for q in range(len(G)):
            phi[np.arange(n), P[:, q]] += (v[q + 1] - v[q]) / 6
    print(round(time.time() - t), "s", flush=True)
    S = np.abs(phi).mean(0)
    share = 100 * S / S.sum()
    near = K[I] <= 3
    # 2. How much worse do the forecasts get if a group is shuffled?
    loss = {}
    for g in G:
        e = []
        for r in range(4):
            q = np.arange(len(Z))
            for k in range(1, 11):
                m = np.where(K == k)[0]
                q[m] = g_.permutation(m)
            a, c = h.copy(), d.copy()
            a[:, :, hi[g]] = h[q][:, :, hi[g]]
            c[:, di[g]] = d[q][:, di[g]]
            z = s.predict(a, c)[0]
            e.append(
                [
                    np.mean((z[u] - y[u]) ** 2) - np.mean((p[u] - y[u]) ** 2)
                    for u in (K <= 3, (K >= 4) & (K <= 7), K >= 8)
                ]
            )
        loss[g] = np.mean(e, 0)
    print("group                     share of SHAP | 1-3 d | 4-10 d | error added when shuffled: 1-3, 4-7, 8-10 d")
    for i in np.argsort(-S):
        print(
            f"{G[i]:25} {share[i]:5.1f}% | {100*np.abs(phi[near,i]).mean()/np.abs(phi[near]).mean(0).sum():4.0f}% | {100*np.abs(phi[~near,i]).mean()/np.abs(phi[~near]).mean(0).sum():4.0f}% |",
            *[f"{x:+.4f}" for x in loss[G[i]]],
        )
    # 3. Single columns, by TreeSHAP in the boosted trees
    q = g_.choice(len(Z), 1500, False)
    v = shap.TreeExplainer(s.m["boost"]).shap_values(d[q])
    v = v[..., 1] if v.ndim == 3 else v
    a = np.abs(v).mean(0)
    print("\nTop inputs in the boosted trees (TreeSHAP); + means a higher value makes a window more likely")
    for i in np.argsort(-a)[:18]:
        o = ~np.isnan(d[q][:, i])
        print(f"  {DN[i]:34} {100*a[i]/a.sum():4.1f}%  {'+' if np.corrcoef(d[q][o,i],v[o,i])[0,1]>0 else '-'}")
    json.dump(
        dict(
            share={g: round(float(x), 1) for g, x in zip(G, share)},
            loss={g: [round(float(x), 4) for x in l] for g, l in loss.items()},
        ),
        open("results/shap.json", "w"),
        indent=1,
    )
    print(round(time.time() - t), "s")
