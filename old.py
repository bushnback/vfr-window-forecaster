# ECMWF's own picture of the weather as it was, 2017 to February 2024: the years before the forecast archive starts.
import requests, time, os, json

A = dict(EFHK=(60.3172, 24.9633, 55), EFTU=(60.5141, 22.2628, 49), EFTP=(61.4141, 23.6044, 119))
V = [
    "cloud_cover_low",
    "cloud_cover_mid",
    "temperature_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "pressure_msl",
]
os.makedirs("data/old", exist_ok=True)
for y in range(2017, 2025):
    for h, (a, b) in enumerate((("01-01", "06-30"), ("07-01", "12-31"))):
        p = f"data/old/{y}_{h}.json"
        if os.path.exists(p) or (y == 2024 and h):
            continue
        if y == 2024:
            b = "02-29"
        for i in range(8):
            r = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params=dict(
                    latitude=",".join(str(x[0]) for x in A.values()),
                    longitude=",".join(str(x[1]) for x in A.values()),
                    elevation=",".join(str(x[2]) for x in A.values()),
                    models="ecmwf_ifs",
                    start_date=f"{y}-{a}",
                    end_date=f"{y}-{b}",
                    hourly=",".join(V),
                    wind_speed_unit="ms",
                    timeformat="unixtime",
                    timezone="GMT",
                ),
                timeout=90,
            ).json()
            if isinstance(r, list):
                json.dump({c: x["hourly"] for c, x in zip(A, r)}, open(p, "w"))
                print(p, len(r[0]["hourly"]["time"]), flush=True)
                break
            print(p, r.get("reason"), flush=True)
            time.sleep(25)
        time.sleep(1)
print("DONE", flush=True)
