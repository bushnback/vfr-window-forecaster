"""Six dark seasons of ensemble forecasts (October 2020 on) instead of two: does learning from more forecast history help?
The history model sees only the weather in the forecast and how far ahead it is: no dates, no airport names."""

import os

os.environ.update(OMP_NUM_THREADS="6", LOKY_MAX_CPU_COUNT="24")
import warnings

warnings.filterwarnings("ignore")
import time, sys, pickle, concurrent.futures as cf
from tune import *
from common import *
from variants import blank

HOURS = (6, 9, 12, 15)  # UTC: the flying day, 08-17 local


def at(x, lead, h):
    """Values at a lead hour, between the two nearest steps if that hour was not saved (from 6 days on ECMWF gives every 6 hours)."""
    i = np.searchsorted(lead, h)
    return (
        x[..., i, :]
        if lead[i] == h
        else x[..., i - 1, :] + (x[..., i, :] - x[..., i - 1, :]) * (h - lead[i - 1]) / (lead[i] - lead[i - 1])
    )


def dew(T, RH):
    g = np.log(np.clip(RH, 1, 100) / 100) + 17.625 * T / (243.04 + T)
    return 243.04 * g / (17.625 - g)


NAMES = (
    ["K"]
    + [
        f"E {n}"
        for n in (
            "spread",
            "spread sd",
            "spread best2",
            "spread best2 sd",
            "share base 1500",
            "share base 1000",
            "share base 2500",
            "warm lid",
            "warm lid sd",
            "T",
            "Td",
            "u",
            "v",
            "p",
            "p sd",
            "Td change",
            "p change",
            "T change",
        )
    ]
    + [
        f"G {n}"
        for n in (
            "spread",
            "spread best2",
            "share base 1500",
            "cloud",
            "cloud clearest2",
            "share cloud<50",
            "share cloud<80",
            "ceiling ok",
            "ceiling ok best",
            "ceiling",
            "T change",
            "Td change",
        )
    ]
)


def file(a):
    d, which = a
    K = np.arange(1, 11)
    out = {}
    try:
        z = np.load(HERE / f"data/{which}/{d}.npz")
        x, L = z["x"], z["lead"].astype(int)
    except Exception:
        return d, which, None
    b2 = lambda v: np.maximum(np.minimum(v[:, :-1], v[:, 1:]).max(1), -99)
    for k in K:
        V = np.stack([at(x, L, k * 24 + h) for h in HOURS], 2)
        W = np.stack([at(x, L, max(0, k * 24 - 24 + h)) for h in HOURS], 2)  # field, airport, hour, member
        if which == "ens":
            Td, T, T9, p, u, v = V[0], V[1], V[2], V[3] / 100, V[4], V[5]
            s = np.maximum(0, T - Td)
            m = b2(s)
            q = T9 - T
            out[k] = np.stack(
                [
                    s.mean((1, 2)),
                    s.mean(1).std(1),
                    m.mean(1),
                    m.std(1),
                    (m >= 3.75).mean(1),
                    (m >= 2.5).mean(1),
                    (m >= 6.25).mean(1),
                    q.mean((1, 2)),
                    q.mean(1).std(1),
                    T.mean((1, 2)),
                    Td.mean((1, 2)),
                    u.mean((1, 2)),
                    v.mean((1, 2)),
                    p.mean((1, 2)),
                    p.mean(1).std(1),
                    (Td - W[0]).mean((1, 2)),
                    (p - W[3] / 100).mean((1, 2)),
                    (T - W[1]).mean((1, 2)),
                ],
                1,
            )
        else:
            RH, T, C, Z = V
            Td = dew(T, RH)
            s = np.maximum(0, T - Td)
            m = b2(s)
            el = np.array([AIRPORTS[c]["elev"] for c in FIN])[:, None, None]
            ok = ((Z - el) >= 457) * 1.0
            c2 = -b2(-C)
            out[k] = np.stack(
                [
                    s.mean((1, 2)),
                    m.mean(1),
                    (m >= 3.75).mean(1),
                    C.mean((1, 2)),
                    c2.mean(1),
                    (c2 < 50).mean(1),
                    (c2 < 80).mean(1),
                    ok.mean((1, 2)),
                    b2(ok).mean(1),
                    np.minimum(Z - el, 6000).mean((1, 2)),
                    (T - W[1]).mean((1, 2)),
                    (Td - dew(W[1], W[0])).mean((1, 2)),
                ],
                1,
            )
    return d, which, out


def table():
    """{(airport, day, K): features}"""
    J = [(Path(p).stem, w) for w in ("ens", "gefs") for p in glob.glob(str(HERE / f"data/{w}/*.npz"))]
    R = {}
    with cf.ProcessPoolExecutor(12) as e:
        for d, w, o in e.map(file, J, chunksize=8):
            if o:
                R[d, w] = o
    T = {}
    n = len([x for x in NAMES if x[0] == "E"])
    g = len(NAMES) - 1 - n
    for d in {a for a, _ in R}:
        D = date.fromisoformat(d)
        e, f = R.get((d, "ens")), R.get((d, "gefs"))
        for k in range(1, 11):
            for i, c in enumerate(FIN):
                T[c, D + timedelta(days=k), k] = np.concatenate(
                    [[k], e[k][i] if e else np.full(n, np.nan), f[k][i] if f else np.full(g, np.nan)]
                )
    return T


def happened(c):
    return c, {d: int(longest(h) >= 2) for d, h in truth(c)[0].items() if not any(x != x for x in h)}


class History:
    def fit(self, M, y):
        self.med = np.nanmedian(M, 0)
        Z = np.where(np.isnan(M), self.med, M)
        g = dict(l2_regularization=20, early_stopping=False, random_state=0)
        self.et = ET(300, min_samples_leaf=15, max_features=0.35, n_jobs=6, random_state=0).fit(Z, y)
        self.gb = HGB(
            learning_rate=0.04, max_iter=180, max_leaf_nodes=8, min_samples_leaf=100, max_features=0.3, **g
        ).fit(M, y)
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=600)).fit(System._lin(Z), y)
        return self

    def predict(self, M):
        Z = np.where(np.isnan(M), self.med, M)
        return (
            logit(self.et.predict_proba(Z)[:, 1])
            + logit(self.gb.predict_proba(M)[:, 1])
            + logit(self.lr.predict_proba(System._lin(Z))[:, 1])
        ) / 3


def hist(a):
    """Predictions for some rows by a history model that saw none of the left-out blocks."""
    out, ask, old = a
    Z = np.load("data/long.npz")
    tr = ~np.isin(Z["b"], out) & (Z["new"] | old)
    return History().fit(Z["M"][tr], Z["y"][tr]).predict(Z["R"][ask])


def system(a):
    f, more = a
    Z = np.load("data/dark.npz")
    b = Z["b"]
    te = b % 4 == f
    tr = ~te
    DF = np.concatenate([Z["DF"], Z["R"][:, 1:]], 1) if more else Z["DF"]
    s = System(4, jobs=4).fit(Z["HF"][tr], DF[tr], Z["yh"][tr], Z["y"][tr], (b[tr] // 4 + b[tr]) % 4)
    return f, more, s.S, s._raw(s.m, Z["HF"][te], DF[te])[1]


def prepare():
    T = table()
    with cf.ProcessPoolExecutor(3) as e:
        Y = dict(e.map(happened, FIN))
    pickle.dump((T, Y), open("data/long.pkl", "wb"))
    return T, Y


if __name__ == "__main__":
    t = time.time()
    T, Y = (
        prepare()
        if "data" in sys.argv or not os.path.exists("data/long.pkl")
        else pickle.load(open("data/long.pkl", "rb"))
    )
    key = sorted((k for k in T if k[1] in Y[k[0]] and k[1] < date(2026, 1, 1) and k[1].month in WINTER), key=str)
    M = np.array([T[k] for k in key])
    y = np.array([Y[k[0]][k[1]] for k in key])
    d = np.array([k[1].toordinal() for k in key])
    new = np.array([k[1] >= date(2024, 3, 1) for k in key])
    print(
        len(y),
        "forecasts with an ensemble, of which before March 2024:",
        (~new).sum(),
        "| days",
        len({k[1] for k in key}),
        "| missing values, ECMWF/NOAA:",
        np.isnan(M[:, 1]).mean().round(3),
        np.isnan(M[:, 20]).mean().round(3),
        round(time.time() - t),
        "s",
        flush=True,
    )
    X, _ = load()
    X = [r for r in X if r["code"] in FIN and r["date"].month in WINTER]
    HF, DF = features(X)
    nanrow = np.full(len(NAMES), np.nan)
    Rw = np.array([T.get((r["code"], r["date"], r["K"]), nanrow) for r in X])
    Rw[:, 0] = DF[:, 0]
    b = np.array([r["date"].toordinal() // 24 for r in X])
    yy = target(X)
    K = DF[:, 0].astype(int)
    np.savez("data/long.npz", M=M, y=y, b=d // 24, new=new, R=Rw)
    np.savez("data/dark.npz", HF=HF, DF=DF, y=yy, yh=hourly(X), b=b, R=Rw)
    print(
        len(yy),
        "dark rows of 2024-25; with ensemble",
        (~np.isnan(Rw[:, 1])).mean().round(3),
        round(time.time() - t),
        "s",
        flush=True,
    )
    del X
    U = np.unique(b)
    jobs = []
    for old in (True, False):
        for f in range(4):
            out = U[U % 4 == f]
            jobs.append((out, np.where(b % 4 == f)[0], old))
            rest = U[U % 4 != f]
            for q in range(4):
                inn = rest[(rest // 4 + rest) % 4 == q]
                jobs.append((np.concatenate([out, inn]), np.where(np.isin(b, inn))[0], old))
    with cf.ProcessPoolExecutor(5) as e:
        H = list(e.map(hist, jobs))
        S = {(f, m): (a, c) for f, m, a, c in e.map(system, [(f, m) for m in (False, True) for f in range(4)])}
    print("trained", round(time.time() - t), "s", flush=True)

    def top(A, DA, ya, B, DB):
        return (
            make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
            .fit(System._stack(A, DA), ya)
            .predict_proba(System._stack(B, DB))[:, 1]
        )

    P = {}
    for n, more, h in (
        ("now running", False, None),
        ("+ ensembles, same two years", True, None),
        ("+ history model, two years", False, False),
        ("+ history model, since 2020", False, True),
        ("+ both, since 2020", True, True),
    ):
        p = np.zeros(len(yy))
        for f in range(4):
            te = b % 4 == f
            tr = ~te
            A, B = S[f, more]
            if h is not None:
                o = 5 * f + (0 if h else 20)
                ha = np.zeros(len(yy))
                for q in range(1, 5):
                    ha[jobs[o + q][1]] = H[o + q]
                A = np.concatenate([A, ha[tr][:, None]], 1)
                B = np.concatenate([B, H[o][:, None]], 1)
            p[te] = top(A, DF[tr], yy[tr], B, DF[te])
        P[n] = p
    for n, o in (("history model alone, since 2020", 0), ("history model alone, two years", 20)):
        p = np.zeros(len(yy))
        for f in range(4):
            p[b % 4 == f] = 1 / (1 + np.exp(-H[o + 5 * f]))
        P[n] = p
    week = np.array([x * 24 // 7 for x in b])
    week = b
    print(
        "DARK MONTHS 2024-25, error (Brier) at 1..10 days | mean | better than now running, % of resampled 24-day blocks"
    )
    for n, p in P.items():
        v = [brier(yy[K == k], p[K == k]) for k in range(1, 11)]
        w = boot(yy, p, P["now running"], week)
        print(f"{n:33}", " ".join(f"{x:.3f}" for x in v), f"| {np.mean(v):.4f} | {100*w[0]:.0f}% {w[1]}")
    pickle.dump((P, yy, K, b), open("data/longcv.pkl", "wb"))
    print(round(time.time() - t), "s")
