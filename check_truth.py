import sys, json, pickle, concurrent.futures as cf
from common import *


def one(c):
    t, w = truth(c)
    return c, t, w.metars


if __name__ == "__main__":
    live = live_days()
    with cf.ProcessPoolExecutor(10) as e:
        R = list(e.map(one, [c for c in AIRPORTS if len(glob.glob(str(HERE / f"data/metar/{c}_*.csv"))) >= 1]))
    pickle.dump({c: (t, m) for c, t, m in R}, open("data/truth.pkl", "wb"))
    for c, t, m in R:
        same = n = 0
        bad = []
        for d in live.get(c, []):
            if d["offset"] >= 0:
                continue
            s = d["parts"][0]["start"]
            h = t[date.fromisoformat(d["date"])]
            for a, b, g in d["vfr"]["periods"]:
                for i in range((a - s) // 3600, (b - s) // 3600):
                    n += 1
                    ok = h[i] == float(g)
                    same += ok
                    if not ok:
                        bad.append((d["date"], 8 + i, g, h[i]))
        full = [x for x in t.values() if not any(math.isnan(y) for y in x)]
        print(
            c,
            len(m),
            "reports;",
            len(full),
            "of",
            len(t),
            "days complete; 2h+ window on",
            round(100 * np.mean([longest(x) >= 2 for x in full])),
            "%; agrees with live app",
            same,
            "/",
            n,
            bad[:4],
        )
