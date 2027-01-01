# One choice made on 2024-25, checked on the dark months of 2026: does adding the ensembles help there too?
from long import *
import json


def fit(a):
    (more,) = a
    Z = np.load("data/dark.npz")
    Q = np.load("data/dark26.npz")
    D = lambda z: np.concatenate([z["DF"], z["R"][:, 1:]], 1) if more else z["DF"]
    b = Z["b"]
    return more, System(5, jobs=10).fit(Z["HF"], D(Z), Z["yh"], Z["y"], b % 5).predict(Q["HF"], D(Q))[0]


if __name__ == "__main__":
    T, Y = pickle.load(open("data/long.pkl", "rb"))
    X, A = load(date(2026, 1, 12), date(2027, 1, 1))
    k = [i for i, r in enumerate(X) if r["code"] in FIN and r["date"].month in WINTER]
    X = [X[i] for i in k]
    calls = np.array([RANK[A[i][0]] for i in k])
    HF, DF = features(X)
    nan = np.full(len(NAMES), np.nan)
    R = np.array([T.get((r["code"], r["date"], r["K"]), nan) for r in X])
    y = target(X)
    K = DF[:, 0].astype(int)
    w = np.array([r["date"].toordinal() // 7 for r in X])
    dec = np.array([r["date"].month == 12 for r in X])
    np.savez("data/dark26.npz", HF=HF, DF=DF, R=R)
    print(len(y), "rows, with ensemble", (~np.isnan(R[:, 1])).mean().round(3))
    with cf.ProcessPoolExecutor(2) as e:
        P = dict(e.map(fit, [(False,), (True,)]))
    out = []
    for lab, m in (("1-3", K <= 3), ("4-7", (K >= 4) & (K <= 7)), ("8-10", K >= 8), ("all", K > 0)):
        q = boot(y[m], P[True][m], P[False][m], w[m])
        print(
            lab,
            "days: error without",
            round(brier(y[m], P[False][m]), 4),
            "with ensembles",
            round(brier(y[m], P[True][m]), 4),
            f"better in {100*q[0]:.0f}% of resampled weeks",
            q[1],
            "| wrong per 100: rules",
            round(100 * np.mean((calls[m] >= 1) != (y[m] == 1)), 1),
            "without",
            round(100 * np.mean((P[False][m] >= 0.5) != (y[m] == 1)), 1),
            "with",
            round(100 * np.mean((P[True][m] >= 0.5) != (y[m] == 1)), 1),
        )
        out.append(dict(days=lab, without=brier(y[m], P[False][m]), with_=brier(y[m], P[True][m]), better=q[0]))
    print(
        "by day, with:",
        " ".join(f"{brier(y[K==k],P[True][K==k]):.3f}" for k in range(1, 11)),
        "| without:",
        " ".join(f"{brier(y[K==k],P[False][K==k]):.3f}" for k in range(1, 11)),
    )
    print("season:", round(brier(y, np.nan_to_num(DF[:, 6], nan=0.8)), 3))
    json.dump(out, open("results/confirm.json", "w"), indent=1)
