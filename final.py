# The one look at 2026. Trained on 2024-25 only; nothing here was chosen with 2026 in view.
import os

os.environ.update(OMP_NUM_THREADS="6", LOKY_MAX_CPU_COUNT="24")
import json, pickle, sys, time, warnings

warnings.filterwarnings("ignore")
from datetime import date
from tune import *
from bench import *

CHOSEN = json.load(open("chosen.json")) if os.path.exists("chosen.json") else dict(near=True, opt={})

ENSEMBLES = "ensembles" in sys.argv  # the version with ensembles: a later addition, kept apart from the first benchmark
OUT = "_ensembles" if ENSEMBLES else ""


def season_app(A, K, DF, y, A2, K2, DF2):
    """A stronger opponent: the current app's call plus the time of year."""

    def f(A, K, DF):
        c = np.array([RANK[a[0]] for a in A])
        k = K / 10
        s = logit(np.nan_to_num(DF[:, 6], nan=0.8))
        return np.stack([s, c == 0, c == 2, (c == 0) * k, (c == 2) * k, s * k], 1).astype(float)

    return LogisticRegression(C=10, max_iter=2000).fit(f(A, K, DF), y).predict_proba(f(A2, K2, DF2))[:, 1]


if __name__ == "__main__":
    t = time.time()
    X, A = load()
    HF, DF = features(X)
    DF = DF[:, :-NEW] if CHOSEN.get("one") else DF
    DF = np.concatenate([DF, ensembles(X)], 1) if ENSEMBLES else DF
    y = target(X)
    yh = hourly(X)
    K = DF[:, 0].astype(int)
    fin = np.array([r["code"] in FIN for r in X])
    b = np.array([r["date"].toordinal() // 24 for r in X])
    use = fin | CHOSEN["near"]
    s = System(5, **CHOSEN["opt"]).fit(HF[use], DF[use], yh[use], y[use], b[use] % 5, fin[use])
    X2, A2 = load(date(2026, 1, 12), date(2027, 1, 1))
    q = [i for i, r in enumerate(X2) if r["code"] in FIN]
    X2 = [X2[i] for i in q]
    A2 = [A2[i] for i in q]
    H2, D2 = features(X2)
    D2 = D2[:, :-NEW] if CHOSEN.get("one") else D2
    D2 = np.concatenate([D2, ensembles(X2)], 1) if ENSEMBLES else D2
    y2 = target(X2)
    K2 = D2[:, 0].astype(int)
    p, _ = s.predict(H2, D2)
    i = np.where(fin)[0]
    Af = [A[j] for j in i]
    pa = app_prob(Af, K[i], y[i], A2, K2)
    ps = season_app(Af, K[i], DF[i], y[i], A2, K2, D2)
    pc = np.nan_to_num(D2[:, 6], nan=0.8)
    d = np.array([r["date"] for r in X2])
    dark = np.isin([x.month for x in d], WINTER)
    week = np.array([x.toordinal() // 7 for x in d])
    calls = np.array([RANK[a[0]] for a in A2])
    old = np.array([a[2] == "likely" for a in A2])
    code = np.array([r["code"] for r in X2])
    pickle.dump(
        dict(y=y2, K=K2, p=p, pa=pa, ps=ps, pc=pc, d=d, code=code, calls=calls, old=old, dark=dark, week=week),
        open(f"data/final{OUT}.pkl", "wb"),
    )
    print(
        "trained on",
        int(use.sum()),
        "rows to",
        max(r["date"] for r in X),
        "; tested",
        d.min(),
        "-",
        d.max(),
        round(time.time() - t),
        "s",
    )
    R = {}
    for n, m in (
        ("DARK MONTHS 2026 (Jan-Mar, Oct-Dec), three Finnish airports", dark),
        ("HELSINKI, dark months", dark & (code == "EFHK")),
        ("ALL OF 2026", dark | True),
    ):
        R[n] = table(y2, K2, p, pa, pc, calls, old, week, m, n)
    print("\nStronger opponent in dark months (app + time of year): Brier, and how sure we are the new one beats it")
    for k in range(1, 11):
        m = dark & (K2 == k)
        w = boot(y2[m], p[m], ps[m], week[m])
        print(
            f"  {k:2} d: {brier(y2[m],ps[m]):.3f} vs new {brier(y2[m],p[m]):.3f}  beats it in {100*w[0]:.0f}% of resamples {w[1]}"
        )
    print("\nDark months, penalty points per 100 days (missed window : wasted booking)")
    C = []
    for M, W in ((1, 1), (1, 3), (3, 1)):
        cut = W / (W + M)
        print(f"  miss costs {M}, waste costs {W}")
        for lo, hi in ((1, 3), (4, 6), (7, 10)):
            m = dark & (K2 >= lo) & (K2 <= hi)
            c = lambda go: round(100 * float(np.mean(M * (~go & (y2[m] == 1)) + W * (go & (y2[m] == 0)))), 1)
            r = dict(
                M=M,
                W=W,
                lo=lo,
                hi=hi,
                always=c(np.ones(m.sum(), bool)),
                never=c(np.zeros(m.sum(), bool)),
                season=c(pc[m] >= cut),
                likely=c(calls[m] == 2),
                likely_close=c(calls[m] >= 1),
                app_best=c(pa[m] >= cut),
                app_season=c(ps[m] >= cut),
                new=c(p[m] >= cut),
            )
            C.append(r)
            print("    ", {k: v for k, v in r.items() if k not in "MW"})
    print("\nDoes the percentage mean what it says? (dark months)")
    for lo, hi in ((1, 3), (4, 6), (7, 10)):
        m = dark & (K2 >= lo) & (K2 <= hi)
        e = np.linspace(0, 1, 6)
        print(
            f"  {lo}-{hi} d:",
            " | ".join(
                f"said {100*p[m&(p>=a)&(p<=z)].mean():.0f}% got {100*y2[m&(p>=a)&(p<=z)].mean():.0f}% (n={int((m&(p>=a)&(p<=z)).sum())})"
                for a, z in zip(e[:-1], e[1:])
                if (m & (p >= a) & (p <= z)).sum() > 15
            ),
        )
    json.dump(dict(tables=R, costs=C), open(f"results/results{OUT}.json", "w"), indent=1)
