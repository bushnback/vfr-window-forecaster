"""Shared: airports, METAR truth and the forecast runs. The VFR limits and hour rule come from the current app's own code."""

import csv, glob, json, math, os, re, sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE / "app"  # the rule-based app's own code, copied from github.com/bushnback/vfr-forecast-follower
sys.path.insert(0, str(APP))
sys.dont_write_bytecode = True
from vfr import report, rules

CONFIG = json.loads((APP / "config.json").read_text(encoding="utf-8"))
H_ = "Europe/Helsinki"
AIRPORTS = {
    c: dict(lat=la, lon=lo, elev=e, tz=z, rules="EASA")
    for c, la, lo, e, z in (
        ("EFHK", 60.3172, 24.9633, 55, H_),
        ("EFTU", 60.5141, 22.2628, 49, H_),
        ("EFTP", 61.4141, 23.6044, 119, H_),
        ("EFJY", 62.3995, 25.6783, 140, H_),
        ("EFKU", 63.0071, 27.7978, 98, H_),
        ("EFVA", 63.0507, 21.7622, 6, H_),
        ("EFPO", 61.4617, 21.8000, 13, H_),
        ("EETN", 59.4133, 24.8328, 40, "Europe/Tallinn"),
        ("ESSA", 59.6519, 17.9186, 42, "Europe/Stockholm"),
        ("EVRA", 56.9236, 23.9711, 10, "Europe/Riga"),
    )
}
FIN = ("EFHK", "EFTU", "EFTP")  # the ones that count; the others only help with training
LEADS = range(1, 11)
END = re.compile(r"\s(TEMPO|BECMG|NOSIG|RMK|INTER|FM\d{4,6}|PROB\d\d)\b.*")


def parse(raw, t):
    """A METAR as the app gets it. Visibility in statute miles, as aviationweather.gov sends it."""
    s = " " + END.sub("", raw) + " "
    wind = re.search(r" (?:\d{3}|VRB|///)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS) ", s)
    k = 1.943844 if wind and wind[3] == "MPS" else 1
    m = dict(
        obsTime=t,
        rawOb=raw,
        visib=None,
        clouds=[],
        vertVis=None,
        wspd=round(int(wind[1]) * k) if wind else None,
        wgst=round(int(wind[2]) * k) if wind and wind[2] else None,
    )
    if " CAVOK " in s:
        m["visib"] = "6+"
        return m
    after = s[wind.end() - 1 :] if wind else s
    v = re.search(r" (\d{4})(?:NDV)? ", after)
    sm = re.search(r" (P?\d+)SM ", s)
    if v:
        m["visib"] = "6+" if int(v[1]) >= 9999 else round(int(v[1]) / rules.METRES_PER_SM, 2)
    elif sm:
        m["visib"] = "6+" if sm[1].startswith("P") or int(sm[1]) > 6 else int(sm[1])
    for c, h in re.findall(r" (FEW|SCT|BKN|OVC)(\d{3}|///)(?=\S* )", re.sub(r" ", "  ", s)):
        m["clouds"].append(dict(cover=c, base=None if h == "///" else int(h) * 100))
    vv = re.search(r" VV(\d{3}|///) ", s)
    if vv:
        m["clouds"].append(dict(cover="OVX", base=0 if vv[1] == "///" else int(vv[1]) * 100))
    return m


def metars(code):
    out = {}
    for p in sorted(glob.glob(str(HERE / f"data/metar/{code}_*.csv"))):
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("metar"):
                    t = int(datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp())
                    out[t] = parse(r["metar"], t)
    return [out[t] for t in sorted(out)]


def live_days():
    """The rule-based app's own calls for the past weeks, from its public page. Kept after the first read."""
    p = HERE / "data/live_days.json"
    if not p.exists():
        import requests

        p.write_text(
            json.dumps(
                {
                    c: requests.get(
                        "https://vfr.infusion-dev.party/api/days",
                        params=dict(airport=c, rules="EASA"),
                        headers={"User-Agent": "vfr-lab"},
                        timeout=60,
                    ).json()["days"]
                    for c in FIN
                }
            )
        )
    return json.loads(p.read_text())


class Obs(report.Weather):
    """The app's own rule for VFR hours, fed from the archive."""

    def __init__(self, ms):
        self.metars = ms
        self.metar_times = [m["obsTime"] for m in ms]
        self.metars_until = float("inf")
        self.forecasts = []
        self.taken = []
        self.settings = CONFIG["guess"]


def day_start(d, tz):
    return report.local_time(d.isoformat(), "08:00", tz)


def truth(code):
    """{date: nine hours 08-17 local: 1 VFR, 0 not, nan no report}"""
    a = AIRPORTS[code]
    lim = CONFIG["rules"][a["rules"]]
    w = Obs(metars(code))
    out = {}
    first = datetime.fromtimestamp(w.metar_times[0], timezone.utc).date()
    d = first
    while d <= date(2026, 12, 31):
        s = day_start(d, a["tz"])
        v = w.vfr_hours(s, s + 9 * 3600, lim, a["tz"], 9e12)
        h = [math.nan] * 9
        for x, y, g in v["periods"]:
            for i in range((x - s) // 3600, (y - s) // 3600):
                h[i] = float(g)
        out[d] = h
        d += timedelta(days=1)
    return out, w


def longest(h):
    best = n = 0
    for x in h:
        n = n + 1 if x == 1 else 0
        best = max(best, n)
    return best


def sun(lat, lon, t):
    """Sine of the sun's height."""
    x = datetime.fromtimestamp(t, timezone.utc)
    n = x.timetuple().tm_yday
    dec = -math.radians(23.44) * math.cos(2 * math.pi * (n + 10) / 365.25)
    ha = math.radians((x.hour + x.minute / 60 - 12) * 15 + lon)
    return math.sin(math.radians(lat)) * math.sin(dec) + math.cos(math.radians(lat)) * math.cos(dec) * math.cos(ha)
