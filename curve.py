# Would more forecast history help? Train on a quarter, half and all of the available weeks and see how the error moves.
import warnings

warnings.filterwarnings("ignore")
from variants import *


def job(a):
    f, share, seed = a
    Z = np.load("data/fin.npz")
    HF, DF, y, b = Z["HF"], Z["DF"], Z["y"], Z["b"]
    te = b % 4 == f
    u = np.unique(b[~te])
    keep = u if share == 1 else np.random.default_rng(seed * 10 + f).choice(u, max(4, round(len(u) * share)), False)
    tr = np.isin(b, keep)
    r = np.searchsorted(np.sort(keep), b[tr]) % 4
    s = System(4, jobs=4, trees=200).fit(HF[tr], DF[tr], Z["yh"][tr], y[tr], r)
    return share, seed, np.where(te)[0], s.predict(HF[te], DF[te])[0]


if __name__ == "__main__":
    _, y, K, dark, d = pickle.load(open("data/variants.pkl", "rb"))
    J = [(f, s, q) for s, q in ((0.25, 1), (0.25, 2), (0.5, 1), (0.5, 2), (1, 1)) for f in range(4)]
    P = {}
    with cf.ProcessPoolExecutor(6) as e:
        for s, q, i, p in e.map(job, J):
            P.setdefault((s, q), np.zeros(len(y)))[i] = p
    for s in (0.25, 0.5, 1):
        v = [
            [
                brier(y[dark & (K >= a) & (K <= b)], P[k][dark & (K >= a) & (K <= b)])
                for a, b in ((1, 3), (4, 7), (8, 10))
            ]
            for k in P
            if k[0] == s
        ]
        print(
            f"{100*s:3.0f}% of the training weeks: dark months, error at 1-3, 4-7, 8-10 days:", np.mean(v, 0).round(4)
        )
