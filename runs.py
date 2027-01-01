# ECMWF 12 UTC runs, one per day, for the Finnish airports; and for similar airports in the dark months before 2026. Stays under the free limits; resumes where it stopped.
import requests, concurrent.futures as cf, time, os, json, threading, sys
from datetime import date, timedelta

os.makedirs("data/runs", exist_ok=True)
FIN = dict(EFHK=(60.3172, 24.9633, 55), EFTU=(60.5141, 22.2628, 49), EFTP=(61.4141, 23.6044, 119))
NEAR = dict(
    EFJY=(62.3995, 25.6783, 140),
    EFKU=(63.0071, 27.7978, 98),
    EFVA=(63.0507, 21.7622, 6),
    EFPO=(61.4617, 21.8000, 13),
    EETN=(59.4133, 24.8328, 40),
    ESSA=(59.6519, 17.9186, 42),
    EVRA=(56.9236, 23.9711, 10),
)
os.makedirs("data/near", exist_ok=True)
V = [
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
stop = threading.Event()
gate = threading.Lock()
last = [0.0]


def f(job):
    d, A, where = job
    p = f"data/{where}/{d}.json"
    if os.path.exists(p):
        return d, "kept"
    for i in range(8):
        with gate:
            w = last[0] + 0.36 - time.time()
            if w > 0:
                time.sleep(w)
            last[0] = time.time()
        try:
            r = requests.get(
                "https://single-runs-api.open-meteo.com/v1/forecast",
                params=dict(
                    latitude=",".join(str(a[0]) for a in A.values()),
                    longitude=",".join(str(a[1]) for a in A.values()),
                    elevation=",".join(str(a[2]) for a in A.values()),
                    models="ecmwf_ifs",
                    run=f"{d}T12:00",
                    forecast_days=11,
                    hourly=",".join(V),
                    wind_speed_unit="ms",
                    timeformat="unixtime",
                ),
                timeout=60,
            ).json()
        except Exception as e:
            time.sleep(2)
            continue
        if isinstance(r, list):
            json.dump({c: x["hourly"] for c, x in zip(A, r)}, open(p, "w"))
            return d, "ok"
        why = str(r.get("reason"))
        if "not available" in why:
            return d, "none"
        if i == 0 or "imit" in why:
            print(d, why[:120], flush=True)
        time.sleep(20 if "imit" in why else 2 + i)
    return d, "gave up"


days = [date(2026, 12, 31) - timedelta(days=i) for i in range((date(2026, 12, 31) - date(2024, 3, 1)).days + 1)]
jobs = [(d, FIN, "runs") for d in days]
# the dark months to train on (October to March), and the nine days of forecasts before them
jobs += [
    (d, NEAR, "near")
    for d in days
    if d < date(2026, 1, 1)
    and ((d + timedelta(days=9)).month in (10, 11, 12, 1, 2, 3) and d.month in (9, 10, 11, 12, 1, 2, 3))
]
print(len(jobs), "jobs", flush=True)
n = {}
t = time.time()
with cf.ThreadPoolExecutor(4) as e:
    for d, s in e.map(f, jobs):
        n[s] = n.get(s, 0) + 1
        if sum(n.values()) % 50 == 0:
            print(d, n, round(time.time() - t), "s", flush=True)
print("DONE", n, flush=True)
