"""Weather patterns from the years before the forecast archive (2017 - February 2024): what the weather was, and was there a window?
No dates and no airport names go in, only the weather. Two models: trees, and the most similar past days."""

import pickle, concurrent.futures as cf
from common import *
from model import logit, nm
from sklearn.ensemble import ExtraTreesClassifier as ET, HistGradientBoostingClassifier as HGB
from sklearn.neighbors import NearestNeighbors

P = ("low", "mid", "T", "Td", "spread", "ws", "u", "v", "rain", "p")


def columns(D):
    """From {field: (days, 46 hours)}; the flying day starts at hour 30."""
    at = lambda a, o=0: (a[:, 30 + o : 39 + o] + a[:, 31 + o : 40 + o]) / 2
    two = lambda a: np.minimum(a[:, :-1], a[:, 1:]).max(1)
    Q = []
    for k in P:
        a = at(D[k])
        Q += [a.mean(1), a.min(1), a.max(1)]
    Q += [two(-at(D["low"])), two(at(D["spread"]))] + [
        at(D[k]).mean(1) - at(D[k], -24).mean(1) for k in ("Td", "p", "T", "low")
    ]
    return np.stack(Q, 1)


def of_rows(rows):
    return columns({k: np.array([r["D"][k] for r in rows]) for k in P})


def past(code):
    x = {}
    for p in sorted(glob.glob(str(HERE / "data/old/*.json"))):
        for k, v in json.load(open(p))[code].items():
            x.setdefault(k, []).extend(v)
    o = np.argsort(x["time"])
    t0 = x["time"][o[0]]
    g = {k: np.array([np.nan if y is None else y for y in v], float)[o] for k, v in x.items()}
    assert np.all(np.diff(g["time"]) == 3600)
    dr = np.radians(g["wind_direction_10m"])
    ws = g["wind_speed_10m"]
    T, Td = g["temperature_2m"], g["dew_point_2m"]
    D = dict(
        low=g["cloud_cover_low"],
        mid=g["cloud_cover_mid"],
        T=T,
        Td=Td,
        spread=np.maximum(0, T - Td),
        ws=ws,
        u=-ws * np.sin(dr),
        v=-ws * np.cos(dr),
        rain=g["precipitation"],
        p=g["pressure_msl"],
    )
    obs, _ = truth(code)
    out = []
    for d, h in obs.items():
        i = (day_start(d, AIRPORTS[code]["tz"]) - t0) // 3600
        if d < date(2024, 2, 29) and i >= 30 and i + 16 <= len(T) and not any(y != y for y in h):
            out.append((d, code, {k: D[k][i - 30 : i + 16] for k in P}, longest(h) >= 2))
    return out


def dataset():
    with cf.ProcessPoolExecutor(3) as e:
        R = [x for r in e.map(past, FIN) for x in r]
    M = columns({k: np.array([r[2][k] for r in R]) for k in P})
    ok = ~np.isnan(M).any(1)
    return M[ok], np.array([r[3] for r in R], int)[ok], [r[:2] for r, g in zip(R, ok) if g]


class Patterns:
    def fit(self, M, y):
        self.et = ET(600, min_samples_leaf=6, max_features=0.35, n_jobs=-1, random_state=0).fit(M, y)
        self.gb = HGB(
            learning_rate=0.04,
            max_iter=200,
            max_leaf_nodes=8,
            min_samples_leaf=60,
            l2_regularization=20,
            max_features=0.3,
            early_stopping=False,
            random_state=0,
        ).fit(M, y)
        self.m, self.s = M.mean(0), M.std(0) + 1e-9
        self.w = np.sqrt(self.et.feature_importances_)
        self.nn = NearestNeighbors(n_neighbors=60, n_jobs=-1).fit((M - self.m) / self.s * self.w)
        self.y = y
        self.M = M
        return self

    def predict(self, M):
        """(trees, similar days), both as log-odds"""
        Z = np.where(np.isnan(M), self.m, M)
        d, i = self.nn.kneighbors((Z - self.m) / self.s * self.w)
        w = 1 / (d + np.median(d) * 0.5)
        k = ((self.y[i] * w).sum(1) / w.sum(1) * 60 + 1) / 62
        return np.stack(
            [(logit(self.et.predict_proba(Z)[:, 1]) + logit(self.gb.predict_proba(Z)[:, 1])) / 2, logit(k)], 1
        )


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score

    M, y, who = dataset()
    pickle.dump((M, y, who), open(HERE / "data/old.pkl", "wb"))
    print(
        len(y),
        "past days",
        min(w[0] for w in who),
        "-",
        max(w[0] for w in who),
        {c: sum(w[1] == c for w in who) for c in FIN},
        "window on",
        y.mean().round(3),
    )
    yr = np.array([w[0].year for w in who])
    dark = np.isin([w[0].month for w in who], (10, 11, 12, 1, 2, 3))
    te = yr >= 2022
    p = Patterns().fit(M[~te], y[~te]).predict(M[te])
    for j, n in enumerate(("trees", "similar days")):
        q = 1 / (1 + np.exp(-p[dark[te], j]))
        print(
            f"with the weather known, learned to 2021, tested on dark months 2022-Feb 2024: {n}: Brier {np.mean((q-y[te][dark[te]])**2):.3f} AUC {roc_auc_score(y[te][dark[te]],q):.3f}"
        )
