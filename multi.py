# GFS, ICON and GEM as they were 1, 2, 3, 5 and 7 days earlier, for the Finnish airports. One request at a time.
import requests, time, os, json
from datetime import date, timedelta

os.makedirs("data/multi", exist_ok=True)
A = dict(EFHK=(60.3172, 24.9633, 55), EFTU=(60.5141, 22.2628, 49), EFTP=(61.4141, 23.6044, 119))
V = ["cloud_cover", "temperature_2m", "dew_point_2m", "pressure_msl"]
s = date(2026, 12, 18)
spans = []
while s >= date(2024, 2, 20):
    spans.append(s)
    s -= timedelta(days=14)
t = time.time()
n = 0
for s in spans:
    for m in ("gfs_seamless", "icon_seamless", "gem_seamless"):
        p = f"data/multi/{m}_{s}.json"
        if os.path.exists(p):
            continue
        for i in range(10):
            try:
                r = requests.get(
                    "https://previous-runs-api.open-meteo.com/v1/forecast",
                    params=dict(
                        latitude=",".join(str(a[0]) for a in A.values()),
                        longitude=",".join(str(a[1]) for a in A.values()),
                        elevation=",".join(str(a[2]) for a in A.values()),
                        models=m,
                        start_date=s,
                        end_date=s + timedelta(days=13),
                        hourly=",".join(f"{v}_previous_day{k}" for v in V for k in (1, 2, 3, 5, 7)),
                        timeformat="unixtime",
                        timezone="GMT",
                    ),
                    timeout=60,
                ).json()
            except Exception as e:
                time.sleep(3)
                continue
            if isinstance(r, list):
                json.dump({c: x["hourly"] for c, x in zip(A, r)}, open(p, "w"))
                n += 1
                break
            print(s, m, str(r.get("reason"))[:110], flush=True)
            time.sleep(20 if "imit" in str(r) else 3)
        time.sleep(0.3)
    print(s, n, round(time.time() - t), flush=True)
print("DONE", n, flush=True)
