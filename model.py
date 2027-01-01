"""The new system: P(at least two VFR hours in a row, 08-17) per day and lead, plus P(VFR) for each hour."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, ExtraTreesClassifier as ET
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import longest

F = ("low", "mid", "T", "Td", "spread", "ws", "u", "v", "rain", "p", "blh", "vis")
logit = lambda p: np.log(np.clip(p, 0.003, 0.997) / (1 - np.clip(p, 0.003, 0.997)))


def nm(f, x, **k):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(x, **k)


def features(rows):
    """Stacked once: hour features (n,9,m) and day features (n,q)."""
    n = len(rows)
    D = {k: np.array([r["D"][k] for r in rows]) for k in F}  # 46 hours, the day starts at 30
    L = {
        k: np.array([[l[k] if l else np.full(22, np.nan) for l in r["L"]] for r in rows]) for k in F
    }  # (n,3 older runs,22), day starts at 6
    base = np.array([list(r["base"].values()) for r in rows], float)
    hrs = np.array([r["hrs"] for r in rows])
    sun = np.array([r["sun"] for r in rows])
    hour = np.tile(np.arange(9), (n, 1)).astype(float)
    at = lambda a, o=0: (a[..., 30 + o : 39 + o] + a[..., 31 + o : 40 + o]) / 2
    la = lambda a: (a[..., 6:15] + a[..., 7:16]) / 2
    H = [hour, sun, hrs]
    for k in F:
        H.append(at(D[k]))
    for k in ("low", "spread", "vis", "blh"):
        w = np.stack([D[k][:, 30 + o : 39 + o] for o in range(-3, 5)])
        H += [nm(np.nanmin, w, axis=0), nm(np.nanmax, w, axis=0), nm(np.nanmean, w, axis=0)]
    for k in ("Td", "p", "T", "low"):
        H.append(at(D[k]) - at(D[k], -24))
    H.append(at(D["p"]) - at(D["p"], -6))
    for k in ("low", "spread", "vis", "blh", "p", "u", "v", "Td"):
        x = la(L[k])
        H += [x[:, 0], nm(np.nanmean, x, axis=1)]
        if k in ("low", "spread", "vis"):
            H += [x[:, 1], nm(np.nanstd, np.concatenate([at(D[k])[:, None], x], 1), axis=1)]
    HF = np.stack(H, -1)
    HF = np.concatenate([HF, np.repeat(base[:, None], 9, 1)], -1)
    two = lambda a: np.minimum(a[:, :-1], a[:, 1:])  # the worse of two hours in a row
    Q = [base]
    for k in F:
        a = at(D[k])
        Q.append(np.stack([a.mean(1), a.min(1), a.max(1)], 1))
    for k, s in (("low", -1), ("spread", 1), ("vis", 1), ("blh", 1)):
        Q.append(two(s * at(D[k])).max(1)[:, None])
        x = la(L[k])
        for q in range(3):
            Q.append(np.stack([x[:, q].mean(1), two(s * x[:, q]).max(1)], 1))
        Q.append(nm(np.nanstd, np.concatenate([at(D[k]).mean(1)[:, None], x.mean(2)], 1), axis=1)[:, None])
    for k in ("Td", "p", "T", "low"):
        Q.append((at(D[k]).mean(1) - at(D[k], -24).mean(1))[:, None])
    for k in ("p", "Td", "u", "v"):
        Q.append(la(L[k])[:, 0].mean(1)[:, None] - at(D[k]).mean(1)[:, None])
    M = np.array([r["multi"] for r in rows], float).reshape(n, 3, 5)
    e = np.stack([at(D["spread"]).mean(1), at(D["p"]).mean(1)], 1)  # other models, and how far they are from ECMWF
    Q += [
        M.reshape(n, 15),
        nm(np.nanmean, M, axis=1),
        nm(np.nanstd, M, axis=1),
        (nm(np.nanmean, M, axis=1)[:, [2, 4]] - e),
    ]
    return HF, np.concatenate(Q, 1)


NEW = 27  # the last columns of the day features come from the other models


def names():
    """What each column of features() is, in order: (hour columns, day columns)."""
    base = [
        "days ahead",
        "hours ahead",
        "season sin",
        "season cos",
        "latitude",
        "longitude",
        "usual for season",
        "METAR 24h",
        "METAR 6h",
        "METAR ceiling",
    ]
    H = (
        ["hour", "sun height", "usual for hour", *F]
        + [f"{k} {w}" for k in ("low", "spread", "vis", "blh") for w in ("min near", "max near", "mean near")]
        + [f"{k} vs day before" for k in ("Td", "p", "T", "low")]
        + ["p vs 6h before"]
    )
    for k in ("low", "spread", "vis", "blh", "p", "u", "v", "Td"):
        H += [f"{k} last run", f"{k} older runs"] + (
            [f"{k} run before last", f"{k} run disagreement"] if k in ("low", "spread", "vis") else []
        )
    D = base + [f"{k} {w}" for k in F for w in ("mean", "min", "max")]
    for k in ("low", "spread", "vis", "blh"):
        D += (
            [f"{k} best two hours"]
            + [f"{k} {w} run -{q}" for q in (1, 2, 3) for w in ("mean", "best")]
            + [f"{k} run disagreement"]
        )
    D += [f"{k} vs day before" for k in ("Td", "p", "T", "low")] + [f"{k} run change" for k in ("p", "Td", "u", "v")]
    w = ("cloud", "clearest two hours", "spread", "smallest spread", "pressure")
    D += (
        [f"{m} {x}" for m in ("GFS", "ICON", "GEM") for x in w]
        + [f"models' mean {x}" for x in w]
        + [f"models disagree on {x}" for x in w]
        + ["models minus ECMWF spread", "models minus ECMWF pressure"]
    )
    return H + base, D


def family(n):
    """The plain group a column belongs to."""
    k = n.split()[0]
    if k in ("E", "G"):
        return "ECMWF and NOAA ensembles"
    if n in ("days ahead", "hours ahead"):
        return "How far ahead"
    if k in ("season", "usual", "sun"):
        return "Time of year"
    if k in ("latitude", "longitude"):
        return "Which airport"
    if k == "METAR":
        return "Latest METARs"
    if k in ("GFS", "ICON", "GEM", "models'", "models"):
        return "GFS, ICON and GEM"
    return dict(
        low="Low cloud",
        mid="Middle cloud",
        T="Temperature",
        Td="Dew point and dryness",
        spread="Dew point and dryness",
        ws="Wind",
        u="Wind",
        v="Wind",
        rain="Rain",
        p="Pressure",
        blh="Mixing height",
        vis="Visibility",
        hour="hour",
    )[k]


def target(rows):
    return np.array([longest(r["y"]) >= 2 for r in rows], int)


def hourly(rows):
    return np.array([r["y"] for r in rows], float)


def blocks(rows, n, size=24):
    b = np.array([r["date"].toordinal() // size for r in rows])
    return (b * 7) % n if n != 7 else b % n


DARK = (10, 11, 12, 1, 2, 3)


class System:
    """Three kinds of model on the same facts, joined by a small one that learns how far to trust each."""

    def __init__(
        self, folds=5, seed=0, jobs=-1, use=("hour", "boost", "forest", "linear"), dark=1.0, trees=400, leaf=12, C=0.05
    ):
        self.folds, self.seed, self.jobs, self.use, self.dark, self.trees, self.leaf, self.C = (
            folds,
            seed,
            jobs,
            use,
            dark,
            trees,
            leaf,
            C,
        )

    def _base(self, HF, DF, yh, y, w):
        med = np.nan_to_num(nm(np.nanmedian, DF, axis=0))
        z = np.where(np.isnan(DF), med, DF)
        m = dict(med=med)
        g = dict(l2_regularization=20, random_state=self.seed, early_stopping=False)
        if "hour" in self.use:
            ok = ~np.isnan(yh)
            m["hour"] = HGB(
                learning_rate=0.05, max_iter=220, max_leaf_nodes=15, min_samples_leaf=200, max_features=0.4, **g
            ).fit(HF[ok], yh[ok], np.repeat(w[:, None], 9, 1)[ok])
        if "boost" in self.use:
            m["boost"] = HGB(
                learning_rate=0.04, max_iter=180, max_leaf_nodes=8, min_samples_leaf=80, max_features=0.3, **g
            ).fit(DF, y, w)
        if "forest" in self.use:
            m["forest"] = ET(
                self.trees, min_samples_leaf=self.leaf, max_features=0.35, n_jobs=self.jobs, random_state=self.seed
            ).fit(z, y, w)
        if "linear" in self.use:
            m["linear"] = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=600)).fit(
                self._lin(z), y, logisticregression__sample_weight=w
            )
        return m

    @staticmethod
    def _lin(z):
        k = (z[:, :1] - 5) / 4
        return np.concatenate([z, z * k], 1)

    def _raw(self, m, HF, DF):
        z = np.where(np.isnan(DF), m["med"], DF)
        S = []
        ph = np.full(HF.shape[:2], np.nan)
        if "hour" in m:
            ph = m["hour"].predict_proba(HF.reshape(-1, HF.shape[-1]))[:, 1].reshape(HF.shape[:2])
            S += [logit(np.minimum(ph[:, :-1], ph[:, 1:]).max(1)), logit(ph.mean(1))]
        if "boost" in m:
            S.append(logit(m["boost"].predict_proba(DF)[:, 1]))
        if "forest" in m:
            S.append(logit(m["forest"].predict_proba(z)[:, 1]))
        if "linear" in m:
            S.append(logit(m["linear"].predict_proba(self._lin(z))[:, 1]))
        return ph, np.stack(S, 1)

    @staticmethod
    def _stack(S, DF):
        k = (DF[:, :1] - 5) / 4
        return np.concatenate([S, S.mean(1, keepdims=True) * k, k], 1)

    def fit(self, HF, DF, yh, y, b, main=None):
        """Join them on predictions for weeks they have not seen. main: the rows that count (the Finnish three)."""
        w = np.where(DF[:, 3] > -0.1, self.dark, 1.0)  # cosine of the season: October to March
        main = np.ones(len(y), bool) if main is None else main
        S = None
        for f in range(self.folds):
            tr = b != f
            te = (b == f) & main
            if te.any():
                x = self._raw(self._base(HF[tr], DF[tr], yh[tr], y[tr], w[tr]), HF[te], DF[te])[1]
                S = np.full((len(y), x.shape[1]), np.nan) if S is None else S
                S[te] = x
        self.top = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=500)).fit(
            self._stack(S, DF)[main], y[main]
        )
        self.m = self._base(HF, DF, yh, y, w)
        self.S = S
        return self

    def predict(self, HF, DF, parts=False):
        ph, S = self._raw(self.m, HF, DF)
        p = self.top.predict_proba(self._stack(S, DF))[:, 1]
        return (p, ph, 1 / (1 + np.exp(-S))) if parts else (p, ph)
