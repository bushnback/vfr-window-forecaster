# Choices are made here, on 2024-25 only: each day is predicted by models that never saw its 24-day block (any airport).
import os

os.environ.update(OMP_NUM_THREADS="4", LOKY_MAX_CPU_COUNT="24")
import pickle, time, sys, warnings, concurrent.futures as cf

warnings.filterwarnings("ignore")
from datetime import date
from common import FIN
from model import *
from bench import *
from ensemble import ensembles, ENS
from sklearn.metrics import roc_auc_score as auc


def load(lo=date(2024, 3, 1), hi=date(2026, 1, 1), path="data/rows.pkl"):
    X, A = pickle.load(open(path, "rb"))
    k = [i for i, r in enumerate(X) if lo <= r["date"] < hi and not np.isnan(r["y"]).any()]
    return [X[i] for i in k], [A[i] for i in k]


def prep():
    X, A = load()
    HF, DF = features(X)
    DF = np.concatenate([DF, ensembles(X)], 1)
    d = np.array([r["date"].toordinal() for r in X])
    return dict(
        HF=HF,
        DF=DF,
        y=target(X),
        yh=hourly(X),
        K=DF[:, 0].astype(int),
        fin=np.array([r["code"] in FIN for r in X]),
        dark=np.isin([r["date"].month for r in X], WINTER),
        b=d // 24,
        week=d // 7,
        A=A,
    )


def fold(a):
    f, near, opt = a
    opt = dict(opt)
    one = opt.pop("one", False)
    Z = np.load("data/prep.npz")
    HF, DF, y, yh, fin, b = (Z[k] for k in ("HF", "DF", "y", "yh", "fin", "b"))
    DF = DF if opt.pop("ens", False) else DF[:, :-ENS]
    DF = DF[:, :-NEW] if one else DF
    te = (b % 4 == f) & fin
    tr = (b % 4 != f) & (fin | near)
    s = System(4, jobs=4, **opt).fit(HF[tr], DF[tr], yh[tr], y[tr], (b[tr] // 4 + b[tr]) % 4, fin[tr])
    p, _, S = s.predict(HF[te], DF[te], True)
    return np.where(te)[0], p, S


E = dict(one=True)
VARIANTS = {
    "A Finland, ECMWF alone": (False, E),
    "A, dark months x3": (False, dict(E, dark=3.0)),
    "A, bigger leaves": (False, dict(E, leaf=30)),
    "A, forest+linear": (False, dict(E, use=("forest", "linear"))),
    "A, no linear": (False, dict(E, use=("hour", "boost", "forest"))),
    "B Finland, four models": (False, {}),
    "B + ensembles": (False, dict(ens=True)),
    "C + near airports, ECMWF": (True, E),
    "D + near, four models": (True, {}),
}


def line(n, p, Z, m):
    y, K = Z["y"], Z["K"]
    v = [brier(y[m & (K == k)], p[m & (K == k)]) for k in range(1, 11)]
    print(
        f"{n:28}",
        " ".join(f"{x:.3f}" for x in v),
        f"| mean {np.mean(v):.4f} | AUC 1/3/5/7/10",
        " ".join(f"{auc(y[m&(K==k)],p[m&(K==k)]):.2f}" for k in (1, 3, 5, 7, 10)),
        flush=True,
    )


if __name__ == "__main__":
    t = time.time()
    Z = prep()
    A = Z.pop("A")
    np.savez("data/prep.npz", **Z)
    y, K, fin, b = (Z[k] for k in ("y", "K", "fin", "b"))
    dm = fin & Z["dark"]
    print(
        len(y),
        "rows,",
        fin.sum(),
        "Finnish big three; window on",
        y[fin].mean().round(2),
        "dark months",
        y[dm].mean().round(2),
        round(time.time() - t),
        "s",
        flush=True,
    )
    names = sys.argv[1:] or list(VARIANTS)
    pa = np.full(len(y), np.nan)
    for f in range(4):
        te = (b % 4 == f) & fin
        tr = (b % 4 != f) & fin
        pa[te] = app_prob([A[i] for i in np.where(tr)[0]], K[tr], y[tr], [A[i] for i in np.where(te)[0]], K[te])
    R = {}
    with cf.ProcessPoolExecutor(6) as e:
        J = {n: [e.submit(fold, (f, *VARIANTS[n])) for f in range(4)] for n in names}
        for n, j in J.items():
            P = np.full(len(y), np.nan)
            S = None
            for q in j:
                i, p, s = q.result()
                P[i] = p
                S = np.full((len(y), s.shape[1]), np.nan) if S is None else S
                S[i] = s
            R[n] = (P, S)
    print(round(time.time() - t), "s")
    pickle.dump((R, pa), open("data/tune.pkl", "wb"))
    for lab, m in (("DARK MONTHS (Oct-Mar)", dm), ("ALL YEAR", fin)):
        print("--", lab, ": Brier by days ahead 1..10, lower is better")
        line("season only", np.nan_to_num(Z["DF"][:, 6], nan=0.8), Z, m)
        line("current app, calibrated", pa, Z, m)
        for n, (p, S) in R.items():
            line("new: " + n, p, Z, m)
            if n[:2] in ("A ", "B ", "D ") and m is dm:
                for j in range(S.shape[1]):
                    line(
                        "   its part: " + ("best 2 hours", "mean hour", "day boosting", "day forest", "linear")[j],
                        S[:, j],
                        Z,
                        m,
                    )
