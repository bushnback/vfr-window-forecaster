"""Forecast the next ten days with the new system, next to what the current app's rules say from the same run.
   python live.py            (daily.py does this every evening)"""

import os

os.environ.update(OMP_NUM_THREADS="6", LOKY_MAX_CPU_COUNT="24")
import json, pickle, sys, time, warnings

warnings.filterwarnings("ignore")
import requests
import build
from build import *
from model import *
from score import reports
from ensemble import ensembles, fetch

OPEN = "https://single-runs-api.open-meteo.com/v1/forecast"


def train():
    X, A = pickle.load(open(HERE / "data/rows.pkl", "rb"))
    C = json.load(open(HERE / "chosen.json"))
    k = [r for r in X if not np.isnan(r["y"]).any() and (C["near"] or r["code"] in FIN)]
    HF, DF = features(k)
    DF = DF[:, :-NEW] if C.get("one") else DF
    b = np.array([r["date"].toordinal() // 24 for r in k])
    b, fin = b % 5, np.array([r["code"] in FIN for r in k])
    yh, y = hourly(k), target(k)
    plain = System(5, **C["opt"]).fit(HF, DF, yh, y, b, fin)
    full = System(5, **C["opt"]).fit(HF, np.concatenate([DF, ensembles(k)], 1), yh, y, b, fin)
    pickle.dump((full, plain, C, str(max(r["date"] for r in k))), open(HERE / "data/model.pkl", "wb"))


def newest():
    """Fetch the latest noon run and the three before it. Returns the date of the latest that exists."""
    now = datetime.now(timezone.utc)
    got = []
    for back in range(0, 6):
        d = now.date() - timedelta(days=back)
        p = HERE / f"data/runs/{d}.json"
        if not p.exists():
            a = [AIRPORTS[c] for c in FIN]
            r = requests.get(
                OPEN,
                params=dict(
                    latitude=",".join(str(x["lat"]) for x in a),
                    longitude=",".join(str(x["lon"]) for x in a),
                    elevation=",".join(str(x["elev"]) for x in a),
                    models="ecmwf_ifs",
                    run=f"{d}T12:00",
                    forecast_days=11,
                    hourly=",".join(VARS),
                    wind_speed_unit="ms",
                    timeformat="unixtime",
                ),
                timeout=60,
            ).json()
            if not isinstance(r, list):
                continue
            p.write_text(json.dumps({c: x["hourly"] for c, x in zip(FIN, r)}))
        got.append(d)
        if len(got) == 4:
            break
    return got[0]


def other_models(code):
    """The newest GFS, ICON and GEM forecasts, in the same form as the archive's."""
    a = AIRPORTS[code]
    out = {}
    F4 = ["cloud_cover", "temperature_2m", "dew_point_2m", "pressure_msl"]
    for m in build.MODELS:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params=dict(
                latitude=a["lat"],
                longitude=a["lon"],
                elevation=a["elev"],
                models=m,
                hourly=",".join(F4),
                past_days=2,
                forecast_days=9,
                timeformat="unixtime",
                timezone="GMT",
            ),
            timeout=60,
        ).json()["hourly"]
        for v in F4:
            for n in (1, 2, 3, 5, 7):
                out[m, v, n] = {t: y for t, y in zip(r["time"], r[v]) if y is not None}
    return out


def forecast(again=False):
    """Forecast from the newest run and log it, once per run. Days that have already started are left out."""
    full, plain, C, until = pickle.load(open(HERE / "data/model.pkl", "rb"))
    d0 = newest()
    T = pickle.load(open(HERE / "data/truth.pkl", "rb"))
    out = {}
    now = time.time()
    log = HERE / "predictions.jsonl"
    logged = log.exists() and any(json.loads(x)["run"] == str(d0) for x in log.read_text(encoding="utf-8").splitlines())
    if logged and not again:
        print(f"run {d0} is already forecast; a newer noon run is not out yet")
        return
    try:
        fetch()
    except Exception as e:
        print("ensembles not fetched:", repr(e)[:200])
    used = []
    print(f"ECMWF run {d0} 12 UTC; trained on days up to {until}\n")
    for c in FIN:
        obs, ms = T[c]
        last = ms[-1]["obsTime"]
        ms = ms + [m for m in reports(c) if m["obsTime"] > last]
        rows, calls = [], []
        for K in LEADS:
            if day_start(d0 + timedelta(days=K), AIRPORTS[c]["tz"]) <= now:
                continue
            x, a = one(c, [d0 + timedelta(days=K)], [K], {c: (obs, ms)})
            rows += x
            calls += a
        if not C.get("one"):
            O = other_models(c)
            for r in rows:
                r["multi"] = build.extra(O, day_start(r["date"], AIRPORTS[c]["tz"]), r["K"])
        HF, DF = features(rows)
        DF = DF[:, :-NEW] if C.get("one") else DF
        E = ensembles(rows)
        ok = not np.isnan(E).any()  # if an ensemble is late or has gaps, the version without them makes the forecast
        used.append(ok)
        p, ph = full.predict(HF, np.concatenate([DF, E], 1)) if ok else plain.predict(HF, DF)
        out[c] = []
        print(c, CONFIG["airports"].get(c, {}).get("name", ""))
        for r, a, q, h in zip(rows, calls, p, ph):
            best = max(range(8), key=lambda i: min(h[i], h[i + 1])) if not np.isnan(h).all() else None
            season = r["base"]["seas"]
            out[c].append(
                dict(
                    date=str(r["date"]),
                    days_ahead=r["K"],
                    p=round(float(q), 3),
                    season=round(float(season), 3),
                    app=a[0],
                    best=None if best is None else f"{8+best:02}-{10+best:02}",
                )
            )
            print(
                f"  {r['date']:%a %d %b}  {100*q:3.0f}%  {'#'*round(20*q):20}  usual for the season {100*season:3.0f}%   current app's rules: {a[0]:8}"
                + (f"  best hours {8+best:02}-{10+best:02}" if best is not None and q >= 0.5 else "")
            )
        print()
    print("made with the ensembles" if all(used) else "the ensembles were not ready: made without them")
    json.dump(
        dict(
            run=str(d0),
            ensembles=all(used),
            made=datetime.now(timezone.utc).isoformat(timespec="minutes"),
            airports=out,
        ),
        open(HERE / "live.json", "w"),
        indent=1,
    )
    if logged:
        return
    with open(log, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                dict(
                    run=str(d0),
                    ensembles=all(used),
                    made=datetime.now(timezone.utc).isoformat(timespec="minutes"),
                    airports=out,
                )
            )
            + "\n"
        )  # kept, so the forecasts can be scored later


if __name__ == "__main__":
    import score

    score.collect()
    if "--train" in sys.argv or not (HERE / "data/model.pkl").exists():
        train()
    forecast(again=True)
