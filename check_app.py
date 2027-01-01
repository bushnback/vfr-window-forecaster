# Is the replay of the current app faithful? Compare its day calls with the ones the live app shows for the same days.
import json, collections as C
import requests, time
from build import *

Z = {}


def midnight(d):
    p = HERE / f"data/midnight/{d}.json"
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        for i in range(9):
            q = requests.get(
                "https://single-runs-api.open-meteo.com/v1/forecast",
                params=dict(
                    latitude=",".join(str(AIRPORTS[c]["lat"]) for c in FIN),
                    longitude=",".join(str(AIRPORTS[c]["lon"]) for c in FIN),
                    elevation=",".join(str(AIRPORTS[c]["elev"]) for c in FIN),
                    models="ecmwf_ifs",
                    run=f"{d}T00:00",
                    forecast_days=11,
                    hourly=",".join(VARS),
                    wind_speed_unit="ms",
                    timeformat="unixtime",
                ),
                timeout=60,
            ).json()
            if isinstance(q, list):
                p.write_text(json.dumps({c: x["hourly"] for c, x in zip(FIN, q)}))
                break
            time.sleep(6)
    return json.loads(p.read_text())


def zrun(d, c):
    if d not in Z:
        Z[d] = midnight(d)
    x = Z[d][c]
    return dict(
        t0=x["time"][0],
        time=x["time"],
        **{v: np.array([np.nan if y is None else y for y in x[v]], float) for v in VARS},
    )


live = live_days()
T = pickle.load(open("data/truth.pkl", "rb"))
n = C.defaultdict(C.Counter)
for c in FIN:
    w = Obs(T[c][1])
    lim = CONFIG["rules"]["EASA"]
    for d in live[c]:
        if d["offset"] >= 0:
            continue
        day = date.fromisoformat(d["date"])
        s = day_start(day, AIRPORTS[c]["tz"])
        for k, st in d["stages"].items():
            if not st or st["forecasts"][0]["source"] != "History":
                continue
            r = zrun(datetime.fromtimestamp(st["forecasts"][0]["issued"], timezone.utc).date(), c)
            a = app(r, r["t0"] + 8 * H, s, lim, w) if r else None
            if a:
                n[k][(st["call"], a[0])] += 1
for k, v in sorted(n.items()):
    t = sum(v.values())
    print(
        k,
        "days: same call",
        sum(x for (p, q), x in v.items() if p == q),
        "/",
        t,
        "| opposite",
        v["likely", "unlikely"] + v["unlikely", "likely"],
        "| live likely/close/unlikely",
        *(
            [sum(x for (p, q), x in v.items() if p == z) for z in RANKS]
            if (RANKS := ("likely", "close", "unlikely"))
            else ""
        ),
        "replay",
        *[sum(x for (p, q), x in v.items() if q == z) for z in RANKS],
    )
