"""Keep score: the new system against what the live app really said, and against the app's rules on the same run."""

import json, time
import requests
from common import *

LIVE = "https://vfr.infusion-dev.party/api/days"
KEPT = HERE / "data/recent_metars.json"
CALLS = HERE / "data/live_calls.json"
MADE = HERE / "predictions.jsonl"


def read(p, empty):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else empty


def save(p, x):
    t = p.with_suffix(".new")
    t.write_text(json.dumps(x), encoding="utf-8")
    t.replace(p)


def collect():
    """The last week's METARs, and the live app's calls for finished days. Both sources forget, so they are kept here."""
    k = read(KEPT, {})
    for c in FIN:
        r = requests.get(
            "https://aviationweather.gov/api/data/metar", params=dict(ids=c, format="json", hours=168), timeout=60
        )
        r.raise_for_status()
        k.setdefault(c, {}).update({str(m["obsTime"]): m["rawOb"] for m in r.json()})
        save(KEPT, k)
        print("METARs", c, len(k[c]))
    a = read(CALLS, {})
    for c in FIN:
        r = requests.get(LIVE, params=dict(airport=c, rules="EASA"), headers={"User-Agent": "vfr-lab"}, timeout=60)
        r.raise_for_status()
        for d in r.json()["days"]:
            if d["offset"] < 0:
                for s in (d["stages"] or {}).values():
                    if s and s.get("days"):
                        a[f"{c} {d['date']} {s['days']}"] = s["call"]
        save(CALLS, a)
    print("live app's calls kept:", len(a))


def reports(code):
    out = []
    for t, raw in read(KEPT, {}).get(code, {}).items():
        out.append(parse(raw.split(" ", 1)[1] if raw.split(" ", 1)[0] in ("METAR", "SPECI") else raw, int(t)))
    return sorted(out, key=lambda m: m["obsTime"])


def happened(code):
    """{date: was there a window} for finished days with reports in every hour."""
    ms = reports(code)
    out = {}
    if not ms:
        return out
    w = Obs(ms)
    tz = AIRPORTS[code]["tz"]
    d = datetime.fromtimestamp(ms[0]["obsTime"], ZoneInfo(tz)).date()
    while True:
        s = day_start(d, tz)
        if s + 9 * 3600 > min(time.time(), ms[-1]["obsTime"]):
            return out
        h = [None] * 9
        for a, b, g in w.vfr_hours(s, s + 9 * 3600, CONFIG["rules"][AIRPORTS[code]["rules"]], tz, 9e12)["periods"]:
            for i in range((a - s) // 3600, (b - s) // 3600):
                h[i] = int(g)
        if None not in h:
            out[d.isoformat()] = longest(h) >= 2
        d += timedelta(days=1)


def cases():
    y = {c: happened(c) for c in FIN}
    a = read(CALLS, {})
    out = []
    for line in MADE.read_text(encoding="utf-8").splitlines() if MADE.exists() else []:
        r = json.loads(line)
        for c, days in r["airports"].items():
            for x in days:
                if x["date"] in y[c]:
                    out.append(
                        dict(x, code=c, window=y[c][x["date"]], live=a.get(f"{c} {x['date']} {x['days_ahead']}"))
                    )
    return out


def score():
    """Wrong decisions per distance. New: go at 50% or more. App: go when likely or close. The live app is compared on the days it has a call for."""
    C = cases()
    out = []
    wrong = lambda q, f: sum(f(x) != x["window"] for x in q)
    new = lambda x: x["p"] >= 0.5
    rules_ = lambda x: x["app"] != "unlikely"
    real = lambda x: x["live"] != "unlikely"
    for lo, hi in ((1, 1), (2, 3), (4, 7), (8, 10)):
        q = [x for x in C if lo <= x["days_ahead"] <= hi]
        l = [x for x in q if x["live"]]
        out.append(
            dict(
                lo=lo,
                hi=hi,
                n=len(q),
                windows=sum(x["window"] for x in q),
                new=wrong(q, new),
                rules=wrong(q, rules_),
                always=wrong(q, lambda x: True),
                error=round(sum((x["p"] - x["window"]) ** 2 for x in q) / len(q), 3) if q else None,
                live_n=len(l),
                live=wrong(l, real),
                new_on_live=wrong(l, new),
            )
        )
        print("score", out[-1])
    save(
        HERE / "score.json",
        dict(
            days=len({x["date"] for x in C}),
            first=min((x["date"] for x in C), default=None),
            last=max((x["date"] for x in C), default=None),
            rows=out,
        ),
    )


if __name__ == "__main__":
    collect()
    score()
