"""One row per airport, day and lead: what both systems could know from the same ECMWF run, and what happened."""

import pickle, sys, concurrent.futures as cf
from common import *

H = 3600
VARS = [
    "cloud_cover_low",
    "cloud_cover_mid",
    "temperature_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "pressure_msl",
    "boundary_layer_height",
    "visibility",
]
RUNS = {}


def run(d, code):
    """{field: array by hour from 12 UTC of the run's date}"""
    if (d, code) not in RUNS:
        p = HERE / f"data/{'runs' if code in FIN else 'near'}/{d}.json"
        r = None
        if p.exists():
            for c, x in json.loads(p.read_text()).items():
                if c in AIRPORTS:
                    RUNS[d, c] = dict(
                        t0=x["time"][0],
                        time=x["time"],
                        **{v: np.array([np.nan if y is None else y for y in x[v]], float) for v in VARS},
                    )
        RUNS.setdefault((d, code), None)
    return RUNS[d, code]


MODELS = ("gfs_seamless", "icon_seamless", "gem_seamless")


def others(code):
    """Other weather models as they were N days earlier: {(model, field, N): {time: value}}. Never newer than the evening of the forecast."""
    out = {}
    for m in MODELS:
        for p in glob.glob(str(HERE / f"data/multi/{m}_*.json")):
            x = json.load(open(p))[code]
            for k, v in x.items():
                if k != "time":
                    a, n = k.rsplit("_previous_day", 1)
                    out.setdefault((m, a, int(n)), {}).update((t, y) for t, y in zip(x["time"], v) if y is not None)
    return out


def extra(O, s, K):
    """Cloud, dryness and pressure for the day from each model: [cloud mean, clearest two hours, spread mean, pressure] x 3. Empty from 8 days on."""
    n = next((n for n in (1, 2, 3, 5, 7) if n >= K), None)
    out = []
    for m in MODELS:
        g = lambda a: np.array([O.get((m, a, n), {}).get(s + h * H, np.nan) for h in range(10)], float)
        c = g("cloud_cover")
        q = g("temperature_2m") - g("dew_point_2m")
        z = g("pressure_msl")
        out += [c.mean(), np.maximum(c[1:], c[:-1]).min(), q.mean(), np.maximum(0, q).min(), z.mean()]
    return out


def derived(r, i, j):
    """The fields for hours i..j of a run, padded with nan beyond its end."""

    def g(v):
        out = np.full(j - i, np.nan)
        a = max(i, 0)
        b = min(j, len(r[v]))
        if b > a:
            out[a - i : b - i] = r[v][a:b]
        return out

    T, Td = g("temperature_2m"), g("dew_point_2m")
    dr = np.radians(g("wind_direction_10m"))
    ws = g("wind_speed_10m")
    return dict(
        low=g("cloud_cover_low"),
        mid=g("cloud_cover_mid"),
        T=T,
        Td=Td,
        spread=np.maximum(0, T - Td),
        ws=ws,
        u=-ws * np.sin(dr),
        v=-ws * np.cos(dr),
        rain=g("precipitation"),
        p=g("pressure_msl"),
        blh=np.minimum(g("boundary_layer_height"), 3000),
        vis=np.minimum(g("visibility"), 30000),
    )


def app(r, taken, start, lim, w):
    """The current app's day call from this run, by its own code; and the call by its rule until today."""
    n = len(r["time"])
    rain = r["precipitation"]
    c = [r[v] for v in ("cloud_cover_low", "temperature_2m", "dew_point_2m", "wind_speed_10m")]
    lo = max(0, (start - r["t0"]) // H - 30)
    hi = min(n, (start - r["t0"]) // H + 18)
    rows = [
        [
            r["time"][i],
            *(float(x[i]) for x in c),
            float(rain[i + 1]) if i + 1 < n and rain[i + 1] == rain[i + 1] else None,
        ]
        for i in range(lo, hi)
        if not any(x[i] != x[i] for x in c)
    ]
    f = dict(source="Norway", taken=taken, issue_time=taken, data=rules.as_sent(rows, taken + report.HOURLY_FOR))
    P = [(start + k * 3 * H, start + (k + 1) * 3 * H) for k in range(3)]
    res, each = w._split(f, P, lim, P)
    if not res:
        return None
    s = w._stage(res, 0, [(p, x, f) for p, x in zip(P, each)], lim, start)
    calls = [x["call"] == "likely" for x in res]
    return s["call"], s["certainty"], "likely" if sum(calls) > len(calls) / 2 else "unlikely"


def one(code, days=None, leads=LEADS, truths=None):
    a = AIRPORTS[code]
    lim = CONFIG["rules"][a["rules"]]
    if truths is None:
        truths = pickle.load(open(HERE / "data/truth.pkl", "rb"))
    obs, ms = truths[code]
    w = Obs(ms)
    ot = np.array([m["obsTime"] for m in ms])

    def good(m):
        v, c = rules.visibility_m(m["visib"]), rules.ceiling_ft(m["clouds"])
        return float(v is not None and c is not None and not rules.failures(v, c, None, None, lim))

    ov = np.array([good(m) for m in ms])
    oc = np.array([min(rules.ceiling_ft(m["clouds"]) or 0, 5000) for m in ms], float)
    clim = {}
    for d, h in [
        x for c in ([code] if code in FIN else FIN) for x in truths[c][0].items()
    ]:  # the extra airports borrow the Finnish season
        if d.year < 2024 and not any(x != x for x in h):
            clim.setdefault(d.timetuple().tm_yday, []).append((h, longest(h) >= 2))
    smooth = {}

    def season(doy):
        if doy not in smooth:
            x = [y for k in range(-20, 21) for y in clim.get((doy + k - 1) % 365 + 1, [])]
            smooth[doy] = (
                (np.mean([y[0] for y in x], 0), np.mean([y[1] for y in x])) if x else (np.full(9, np.nan), np.nan)
            )
        return smooth[doy]

    X, A = [], []
    O = others(code) if code in FIN and days is None else {}
    for d in days or sorted(
        x for x in obs if x >= date(2024, 3, 3) and (code in FIN or x.year < 2026 and x.month in (10, 11, 12, 1, 2, 3))
    ):
        s = day_start(d, a["tz"])
        hrs, seas = season(min(d.timetuple().tm_yday, 365))
        y = obs.get(d, [math.nan] * 9)
        for K in leads:
            rd = d - timedelta(days=K)
            r = run(rd, code)
            if not r:
                continue
            i = (s - r["t0"]) // H
            D = derived(r, i - 30, i + 16)
            if np.isnan(D["low"][30:40]).any():
                continue
            taken = r["t0"] + 8 * H
            L = []  # a noon run, read at 20 UTC
            for q in (1, 2, 3):
                z = run(rd - timedelta(days=q), code)
                L.append(derived(z, (s - z["t0"]) // H - 6, (s - z["t0"]) // H + 16) if z else None)
            k = np.searchsorted(ot, taken)
            lastday = slice(np.searchsorted(ot, taken - 24 * H), k)
            last6 = slice(np.searchsorted(ot, taken - 6 * H), k)
            base = dict(
                K=K,
                lead=(s - taken) / H,
                doy_s=math.sin(2 * math.pi * d.timetuple().tm_yday / 365.25),
                doy_c=math.cos(2 * math.pi * d.timetuple().tm_yday / 365.25),
                lat=a["lat"],
                lon=a["lon"],
                seas=seas,
                obs24=ov[lastday].mean() if k > lastday.start else np.nan,
                obs6=ov[last6].mean() if k > last6.start else np.nan,
                ceil6=oc[last6].mean() if k > last6.start else np.nan,
            )
            X.append(
                dict(
                    code=code,
                    date=d,
                    K=K,
                    base=base,
                    D=D,
                    L=L,
                    hrs=hrs,
                    multi=extra(O, s, K),
                    sun=[sun(a["lat"], a["lon"], s + (h + 0.5) * H) for h in range(9)],
                    y=y,
                )
            )
            A.append(app(r, taken, s, lim, w))
    return X, A


if __name__ == "__main__":
    import time

    t = time.time()
    with cf.ProcessPoolExecutor(10) as e:
        R = list(e.map(one, pickle.load(open("data/truth.pkl", "rb"))))
    X = [x for r in R for x in r[0]]
    A = [x for r in R for x in r[1]]
    pickle.dump((X, A), open("data/rows.pkl", "wb"))
    print(
        len(X),
        "rows",
        round(time.time() - t),
        "s",
        X[0]["date"],
        X[-1]["date"],
        "app missing",
        sum(a is None for a in A),
    )
