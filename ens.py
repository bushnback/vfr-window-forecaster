# ECMWF's 51-member ensemble, midnight runs since October 2020, for the three airports (dynamical.org, CC BY 4.0). Every run since March 2024, and the dark months before that. Run with envz. Resumes.
import icechunk, zarr, numpy as np, time, os, sys, concurrent.futures as cf, datetime as dt, threading

A = dict(EFHK=(60.3172, 24.9633), EFTU=(60.5141, 22.2628), EFTP=(61.4141, 23.6044))
F = [
    "dew_point_temperature_2m",
    "temperature_2m",
    "temperature_925hpa",
    "pressure_reduced_to_mean_sea_level",
    "wind_u_10m",
    "wind_v_10m",
    "total_cloud_cover_atmosphere",
]
g = zarr.open_group(
    icechunk.Repository.open(
        icechunk.s3_storage(
            bucket="dynamical-ecmwf-ifs-ens",
            prefix="ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk",
            region="us-west-2",
            anonymous=True,
        )
    )
    .readonly_session("main")
    .store,
    mode="r",
)
la, lo, T = g["latitude"][:], g["longitude"][:], g["init_time"][:]
L = (g["lead_time"][:] / 3600).astype(int)
use = L <= 258
n = int(use.sum())
I = {c: (int(np.abs(la - a).argmin()), int(np.abs(lo - b).argmin())) for c, (a, b) in A.items()}
i0, i1 = min(i for i, _ in I.values()), max(i for i, _ in I.values()) + 1
j0, j1 = min(j for _, j in I.values()), max(j for _, j in I.values()) + 1
day = lambda k: dt.datetime.fromtimestamp(int(T[k]), dt.timezone.utc).date()
os.makedirs("data/ens", exist_ok=True)


def read(k, f):
    for t in range(4):
        try:
            x = g[f][k, :n, :, i0:i1, j0:j1]
            return np.stack([x[:, :, i - i0, j - j0] for i, j in I.values()]).astype("f4")
        except Exception as e:
            err = e
            time.sleep(2 + 3 * t)
    raise err


if __name__ == "__main__":
    if "scan" in sys.argv:
        ks = [
            int(np.searchsorted(T, dt.datetime(y, m, 15, tzinfo=dt.timezone.utc).timestamp()))
            for y in range(2020, 2027)
            for m in range(1, 13)
            if (y, m) >= (2020, 11)
        ]
        with cf.ThreadPoolExecutor(24) as e:
            R = list(e.map(lambda k: (day(k), np.isnan(g[F[6]][k, :n, 0, i0, j0]).mean()), ks))
        print("total cloud missing:", [str(d)[:7] for d, x in R if x > 0.5])
        sys.exit()
    # every run the daily system can learn from, and before that only October to March
    todo = [
        k
        for k in range(len(T))
        if (
            day(k) >= dt.date(2024, 2, 25)
            or (day(k).month, day(k).day) >= (9, 20)
            or (day(k).month, day(k).day) <= (3, 30)
        )
        and not os.path.exists(f"data/ens/{day(k)}.npz")
    ]
    if "latest" in sys.argv:
        todo = [k for k in todo if k >= len(T) - 4]
    lock = threading.Lock()
    t0 = time.time()
    done = [0]

    def one(k):
        try:
            x = np.stack([read(k, f) for f in F])
            if np.isnan(x[1]).mean() > 0.02:
                return print("NOT COMPLETE", day(k), flush=True)  # still being published: try again next time
            np.savez_compressed(f"data/ens/{day(k)}.npz", x=x.astype("f4"), lead=L[:n])  # field, airport, lead, member
        except Exception as e:
            print("FAILED", day(k), repr(e)[:120], flush=True)
        with lock:
            done[0] += 1
            if done[0] % 50 == 0:
                print(done[0], "of", len(todo), round(time.time() - t0), "s", flush=True)

    with cf.ThreadPoolExecutor(20) as e:
        list(e.map(one, todo))
    print("DONE", len(todo), round(time.time() - t0), "s", flush=True)
