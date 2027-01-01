"""Scores on days neither system was tuned on. All cut-offs and calibrations come from the training days only."""

import numpy as np
from sklearn.linear_model import LogisticRegression

WINTER = (10, 11, 12, 1, 2, 3)
RANK = dict(unlikely=0, close=1, likely=2)


def app_prob(A, K, y, A2, K2):
    """The app's calls turned into the fairest probabilities: what each call was worth in training, by lead and stated confidence."""

    def f(A, K):
        c = np.array([RANK[a[0]] for a in A])
        s = np.array([a[1] if a[1] is not None else 0.5 for a in A])
        k = K / 9
        return np.stack(
            [c == 0, c == 1, c == 2, (c == 0) * s, (c == 2) * s, (c == 0) * k, (c == 1) * k, (c == 2) * k], 1
        ).astype(float)

    return LogisticRegression(C=10, max_iter=2000).fit(f(A, K), y).predict_proba(f(A2, K2))[:, 1]


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def at_same_false(y, p, ref):
    """Windows found when allowed as many false calls as the reference makes."""
    fa = int((ref & (y == 0)).sum())
    o = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[o] == 0)
    n = np.searchsorted(cum, fa, side="right")
    return int(y[o][:n].sum())


def at_same_found(y, p, ref):
    """False calls needed to find as many windows as the reference."""
    hit = int((ref & (y == 1)).sum())
    o = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[o] == 1)
    n = np.searchsorted(cum, hit, side="left") + 1 if hit else 0
    return int((y[o][:n] == 0).sum())


def boot(y, p, q, week, n=800, seed=1):
    """Share of resamples (whole weeks) in which p beats q on Brier, and the range of the gain."""
    g = np.random.default_rng(seed)
    d = (q - y) ** 2 - (p - y) ** 2
    u, inv = np.unique(week, return_inverse=True)
    s = np.bincount(inv, d)
    c = np.bincount(inv)
    i = g.integers(0, len(u), (n, len(u)))
    z = s[i].sum(1) / c[i].sum(1)
    return float((z > 0).mean()), [round(float(x), 4) for x in np.percentile(z, [2.5, 97.5])]


def table(y, K, p_new, p_app, p_clim, calls, old, week, mask, label):
    print(f"\n== {label}")
    print(
        " K    n  window | Brier: season  app    new | beats app | found at the app's number of false calls: app -> new | false calls to find as many: app -> new | missed now / rule before today"
    )
    out = []
    for k in range(1, 11):
        m = mask & (K == k)
        if not m.any():
            continue
        Y = y[m]
        L = calls[m] == 2
        w = boot(Y, p_new[m], p_app[m], week[m])
        r = dict(
            K=k,
            n=int(m.sum()),
            windows=int(Y.sum()),
            b_clim=brier(Y, p_clim[m]),
            b_app=brier(Y, p_app[m]),
            b_new=brier(Y, p_new[m]),
            win=w[0],
            ci=w[1],
            app_found=int((L & (Y == 1)).sum()),
            app_false=int((L & (Y == 0)).sum()),
            new_found=at_same_false(Y, p_new[m], L),
            new_false=at_same_found(Y, p_new[m], L),
            app_missed=int(((calls[m] == 0) & (Y == 1)).sum()),
            old_found=int((old[m] & (Y == 1)).sum()),
            old_false=int((old[m] & (Y == 0)).sum()),
        )
        out.append(r)
        print(
            f"{k:2} {r['n']:5} {r['windows']:5}  | {r['b_clim']:.3f}  {r['b_app']:.3f}  {r['b_new']:.3f} | {100*w[0]:4.0f}% {w[1]} | {r['app_found']:4} -> {r['new_found']:4} (of {r['windows']}, {r['app_false']} false) | {r['app_false']:3} -> {r['new_false']:3} | {r['windows']-r['app_found']} / {r['windows']-r['old_found']}"
        )
    return out
