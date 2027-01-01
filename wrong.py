# Wrong decisions per 100 dark-month days of 2026, when a missed window and a wasted booking count the same.
import json, pickle, sys, numpy as np

OUT = "_ensembles" if "ensembles" in sys.argv else ""

Z = pickle.load(open(f"data/final{OUT}.pkl", "rb"))
out = []
for k in range(1, 11):
    m = Z["dark"] & (Z["K"] == k)
    y = Z["y"][m] == 1
    f = lambda go: round(100 * float(np.mean(go != y)), 1)
    g = Z["p"][m] >= 0.5
    L = Z["calls"][m] == 2
    C = Z["calls"][m] >= 1
    out.append(
        dict(
            k=k,
            always=f(np.ones(len(y), bool)),
            likely=f(L),
            close=f(C),
            new=f(g),
            hit_new=round(100 * g[y].mean()),
            hit_app=round(100 * C[y].mean()),
            hit_likely=round(100 * L[y].mean()),
            right_new=round(100 * y[g].mean()),
            right_app=round(100 * y[C].mean()),
            right_likely=round(100 * y[L].mean()),
            sure=int((Z["p"][m] >= 0.8).sum()),
            sure_right=round(100 * y[Z["p"][m] >= 0.8].mean()),
            rate=round(100 * y.mean()),
        )
    )
    print(out[-1])
d = Z["d"]
n = np.array([(x.year, x.month) == (2026, 12) for x in d])
m = Z["dark"] & ~n
for a, b in ((1, 3), (4, 7), (8, 10)):
    for lab, w in (("without December 2026, the month the app was tuned on", m), ("December only", n)):
        q = w & (Z["K"] >= a) & (Z["K"] <= b)
        print(
            f"{a}-{b} d, {lab}: Brier app {np.mean((Z['pa'][q]-Z['y'][q])**2):.3f} new {np.mean((Z['p'][q]-Z['y'][q])**2):.3f}; wrong per 100: app likely/close {100*np.mean((Z['calls'][q]>=1)!=(Z['y'][q]==1)):.0f} new {100*np.mean((Z['p'][q]>=.5)!=(Z['y'][q]==1)):.0f}"
        )
json.dump(out, open(f"results/wrong{OUT}.json", "w"))
