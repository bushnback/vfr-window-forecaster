# Do the ensembles line up with the right day, and could the forecast have known them?
import random
from tune import *
from ensemble import *

if __name__ == "__main__":
    X, _ = load(hi=date(2027, 1, 1))
    X = [r for r in X if r["code"] in FIN]
    random.seed(1)
    # 1. The ensembles' mean temperature must match ECMWF's single forecast for the same hours, best with no shift in days.
    for name, months in (("winter", WINTER), ("summer", (4, 5, 6, 7, 8, 9))):
        S = random.sample([r for r in X if r["K"] == 2 and r["date"].month in months], 150)
        T = np.array([np.mean(r["D"]["T"][30:40]) for r in S])
        for w, c in (
            ("ECMWF", NAMES.index("E T") - 1),
            ("NOAA (change from the day before)", NAMES.index("G T change") - 1),
        ):
            out = {}
            for move in (-1, 0, 1):
                E = ensembles([dict(r, date=r["date"] + timedelta(days=move)) for r in S])[:, c]
                ref = T if w == "ECMWF" else T - np.array([np.mean(r["D"]["T"][6:16]) for r in S])
                ok = ~np.isnan(E + ref)
                out[move] = round(float(np.abs(E[ok] - ref[ok]).mean()), 2)
            print(
                name,
                w,
                "difference in degrees when moved by -1, 0, 1 days:",
                out,
                "OK" if min(out, key=out.get) == 0 and out[0] == out[0] else "WRONG",
            )
    S = random.sample(X, 300)
    # 2. Each forecast may only open ensemble files from its own evening or earlier (midnight runs, out by about 09 UTC).
    keep, seen = np.load, []
    np.load = lambda p, *a, **k: (seen.append(str(p)), keep(p, *a, **k))[1]
    late = 0
    for r in random.sample(S, 15):
        seen.clear()
        ensembles([r])
        late += any(Path(p).stem > str(r["date"] - timedelta(days=int(r["K"]))) for p in seen)
    np.load = keep
    print("15 forecasts:", late, "opened an ensemble newer than their own evening")
    E = ensembles(X)
    print("rows without a complete ensemble:", f"{100*np.isnan(E).any(1).mean():.1f}%", "of", len(X))
