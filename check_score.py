# The scoring, tried on invented forecasts for the past week and counted again by other means.
import pickle, tempfile, random
from score import *
import score

collect()
T = pickle.load(open("data/truth.pkl", "rb"))
random.seed(1)
for c in FIN:
    h = happened(c)
    k = [d for d in h if date.fromisoformat(d) in T[c][0] and not any(x != x for x in T[c][0][date.fromisoformat(d)])]
    print(
        c,
        "days judged",
        len(h),
        "| same as the Iowa archive",
        sum(h[d] == (longest(T[c][0][date.fromisoformat(d)]) >= 2) for d in k),
        "/",
        len(k),
    )
live = live_days()
a = read(CALLS, {})
same = [
    (a[f"{c} {d['date']} {s['days']}"], s["call"])
    for c in FIN
    for d in live[c]
    if d["offset"] < 0
    for s in d["stages"].values()
    if s and s.get("days") and f"{c} {d['date']} {s['days']}" in a
]
print("live app's calls the same as in this morning's copy:", sum(x == y for x, y in same), "/", len(same))
with tempfile.TemporaryDirectory() as t:
    score.MADE = Path(t) / "p.jsonl"
    score.HERE = Path(t)
    n = w = lw = lc = 0
    with open(score.MADE, "w") as f:
        for b in range(3, 13):
            run = date(2027, 1, 1) - timedelta(days=b)
            A = {}
            for c in FIN:
                h = happened(c)
                A[c] = []
                for K in LEADS:
                    d = (run + timedelta(days=K)).isoformat()
                    p = random.random()
                    A[c].append(
                        dict(date=d, days_ahead=K, p=p, season=0.5, app=random.choice(["likely", "close", "unlikely"]))
                    )
                    if d in h and 4 <= K <= 7:
                        n += 1
                        w += (p >= 0.5) != h[d]
                        l = a.get(f"{c} {d} {K}")
                        lc += bool(l)
                        lw += bool(l) and (l != "unlikely") != h[d]
            f.write(json.dumps(dict(run=str(run), airports=A)) + "\n")
    score.score()
    r = json.load(open(Path(t) / "score.json"))["rows"][2]
    print(
        "4-7 days: counted apart",
        (n, w, lc, lw),
        "score says",
        (r["n"], r["new"], r["live_n"], r["live"]),
        "OK" if (n, w, lc, lw) == (r["n"], r["new"], r["live_n"], r["live"]) else "WRONG",
    )
