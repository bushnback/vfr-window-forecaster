# Could the new system peek? Scramble everything that came after each forecast was made: its inputs must not change at all.
import random
from build import *

T = pickle.load(open("data/truth.pkl", "rb"))
random.seed(4)
bad = n = 0


def flat(r):
    return np.concatenate(
        [np.ravel(np.array(list(r["base"].values()), float))]
        + [np.ravel(r["D"][k]) for k in sorted(r["D"])]
        + [np.ravel(l[k]) for l in r["L"] if l for k in sorted(l)]
        + [np.ravel(r["hrs"]), np.ravel(r["sun"])]
    )


for c in FIN:
    obs, ms = T[c]
    for d in random.sample([x for x in obs if x >= date(2024, 4, 1)], 7):
        K = random.choice(list(LEADS))
        a, _ = one(c, [d], [K], {c: (obs, ms)})
        if not a:
            continue
        made = int(datetime(*(d - timedelta(days=K)).timetuple()[:3], 20, tzinfo=timezone.utc).timestamp())
        ms2 = [m if m["obsTime"] < made else dict(m, visib=0.1, clouds=[dict(cover="OVC", base=100)]) for m in ms]
        obs2 = {x: ([0.0] * 9 if x >= d - timedelta(days=K) else h) for x, h in obs.items()}
        b, _ = one(c, [d], [K], {c: (obs2, ms2)})
        n += 1
        same = np.array_equal(flat(a[0]), flat(b[0]), equal_nan=True) and a[0]["L"][0] is not None
        bad += not same
        if not same:
            print("DIFFERS", c, d, K)
print(n, "forecasts checked,", bad, "changed when the future was scrambled")
# The other models: a value used for K days ahead must come from a run at least K days older than the hour it describes.
print("other models: days ahead -> age used", {K: next((x for x in (1, 2, 3, 5, 7) if x >= K), None) for K in LEADS})
