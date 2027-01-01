# No dates? Similar days? Older years? Judged on 2024-25 only, each day by models that never saw its 24-day block.
import os

os.environ.update(OMP_NUM_THREADS="4", LOKY_MAX_CPU_COUNT="24")
import warnings

warnings.filterwarnings("ignore")
import time, sys, pickle, concurrent.futures as cf
from tune import *
import pattern

HN, DN = names()
DATES = ("Time of year",)
BASES = dict(
    ecmwf=([], [i for i, n in enumerate(DN) if family(n) == "GFS, ICON and GEM"]),
    all=([], []),
    nodate=([i for i, n in enumerate(HN) if family(n) in DATES], [i for i, n in enumerate(DN) if family(n) in DATES]),
)


def blank(HF, DF, base):
    """Columns are emptied, not removed, so nothing else shifts."""
    h, d = BASES[base]
    HF, DF = HF.copy(), DF.copy()
    HF[:, :, h] = 0
    DF[:, d] = 0
    return HF, DF


def part(a):
    f, base = a
    Z = np.load("data/fin.npz")
    HF, DF = blank(Z["HF"], Z["DF"], base)
    b = Z["b"]
    te = b % 4 == f
    tr = ~te
    s = System(4, jobs=4).fit(HF[tr], DF[tr], Z["yh"][tr], Z["y"][tr], (b[tr] // 4 + b[tr]) % 4)
    return f, base, s.S, s._raw(s.m, HF[te], DF[te])[1]


def top(S, DF, y, S2, DF2):
    return (
        make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
        .fit(System._stack(S, DF), y)
        .predict_proba(System._stack(S2, DF2))[:, 1]
    )


if __name__ == "__main__":
    t = time.time()
    X, _ = load()
    X = [r for r in X if r["code"] in FIN]
    HF, DF = features(X)
    d = np.array([r["date"].toordinal() for r in X])
    y = target(X)
    b = d // 24
    np.savez("data/fin.npz", HF=HF, DF=DF, y=y, yh=hourly(X), b=b)
    M, yo, _ = pickle.load(open("data/old.pkl", "rb"))
    pat = pattern.Patterns().fit(M, yo).predict(pattern.of_rows(X))
    dark = np.isin([r["date"].month for r in X], WINTER)
    K = DF[:, 0].astype(int)
    print(len(y), "rows;", len(yo), "past days", round(time.time() - t), "s", flush=True)
    del X
    with cf.ProcessPoolExecutor(6) as e:
        R = {(f, n): (a, c) for f, n, a, c in e.map(part, [(f, n) for n in BASES for f in range(4)])}
    COMBOS = {
        "ECMWF only": ("ecmwf", []),
        "now running": ("all", []),
        "  without dates": ("nodate", []),
        "  + old years, trees": ("all", [0]),
        "  + old years, similar days": ("all", [1]),
        "  + both": ("all", [0, 1]),
        "  + both, without dates": ("nodate", [0, 1]),
    }
    out = {}
    for n, (base, c) in COMBOS.items():
        p = np.zeros(len(y))
        for f in range(4):
            te = b % 4 == f
            tr = ~te
            A, B = R[f, base]
            p[te] = top(
                np.concatenate([A, pat[tr][:, c]], 1), DF[tr], y[tr], np.concatenate([B, pat[te][:, c]], 1), DF[te]
            )
        out[n] = p
    pickle.dump((out, y, K, dark, d), open("data/variants.pkl", "wb"))
    print(round(time.time() - t), "s")
    for lab, m in (("DARK MONTHS", dark), ("ALL YEAR", dark | True)):
        print(f"-- {lab}: Brier 1..10 days, mean; better than what runs now in % of resampled weeks")
        for n, p in out.items():
            v = [brier(y[m & (K == k)], p[m & (K == k)]) for k in range(1, 11)]
            w = boot(y[m], p[m], out["now running"][m], d[m] // 7)
            print(f"{n:30}", " ".join(f"{x:.3f}" for x in v), f"| {np.mean(v):.4f} | {100*w[0]:.0f}% {w[1]}")
    for j, n in enumerate(("old-year trees alone", "similar days alone")):
        q = 1 / (1 + np.exp(-pat[:, j]))
        print(n, "dark months", " ".join(f"{brier(y[dark&(K==k)],q[dark&(K==k)]):.3f}" for k in range(1, 11)))
