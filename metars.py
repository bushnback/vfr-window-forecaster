# METAR archive (Iowa State), one file per airport and year. One request at a time, with pauses: it refuses eager visitors.
import requests, concurrent.futures as cf, time, sys, os

os.makedirs("data/metar", exist_ok=True)


def f(a):
    s, y = a
    p = f"data/metar/{s}_{y}.csv"
    if os.path.exists(p) and y < 2027:
        return p, "kept"
    u = f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={s}&data=metar&year1={y}&month1=1&day1=1&year2={y+1}&month2=1&day2=2&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4"
    for i in range(6):
        try:
            r = requests.get(u, timeout=120)
            if r.status_code == 200 and len(r.text) > 20000:
                open(p, "w", encoding="utf-8").write(r.text)
                time.sleep(8)
                return p, r.text.count("\n")
            e = (r.status_code, r.text[:80])
        except Exception as x:
            e = repr(x)[:80]
        time.sleep(45)
    return p, "FAILED", e


with cf.ThreadPoolExecutor(1) as e:
    J = [(s, y) for y in range(2026, 2017, -1) for s in ("EFHK", "EFTU", "EFTP")]
    for r in e.map(f, J):
        print(*r, flush=True)
