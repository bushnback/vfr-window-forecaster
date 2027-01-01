"""Past weather: about 4 weeks of forecasts, TAFs and METARs.

The app loads it in the background for each airport that is added. `load_history.py` does it for every airport.
Past forecasts come from Open-Meteo's archive (ECMWF, the model behind the long-range forecast), one
per day, and are saved with the source 'History'. TAFs and METARs come from aviationweather.gov, which
keeps about 30 days. Only what is missing is added.
To remove the loaded forecasts: DELETE FROM forecasts WHERE source = 'History'
"""
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import collect, report
from .sources import APP, AVIATION, TRUSTED

RUNS = "https://single-runs-api.open-meteo.com/v1/forecast"
DAYS = 28
READY_AFTER = 8 * 3600   # a midnight (UTC) run is published roughly 8 hours later
REPORT_HOURS = 120       # hours x airports in one METAR request: stays under the 400-report limit
PAUSE = 1.5
TRIES = 4                # for an airport whose past weather could not be loaded completely
RETRY_AFTER = 3600
PUBLISHED = 10 * 60      # a TAF can be read about this long after its issue time


def get(url, params):
    time.sleep(PAUSE)
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params, safe=',:')}",
                                     headers={"User-Agent": APP})
    with urllib.request.urlopen(request, timeout=60, context=TRUSTED) as reply:
        return json.loads(reply.read() or b"[]")


def past_run(airports, run):
    """One archived forecast for every airport, in the app's own compact form."""
    fields = ["cloud_cover_low", "temperature_2m", "dew_point_2m", "wind_speed_10m", "precipitation"]
    data = get(RUNS, {
        "latitude": ",".join(str(a["lat"]) for a in airports.values()),
        "longitude": ",".join(str(a["lon"]) for a in airports.values()),
        "elevation": ",".join(str(a["elev_m"]) for a in airports.values()),
        "hourly": ",".join(fields), "models": "ecmwf_ifs", "wind_speed_unit": "ms", "timeformat": "unixtime",
        "run": run.strftime("%Y-%m-%dT%H:%M"), "forecast_days": 11})
    out = {}
    for code, place in zip(airports, data if isinstance(data, list) else [data]):
        hourly = place["hourly"]
        low, temp, dew, wind, rain = (hourly[f] for f in fields)
        out[code] = [[t, low[i], temp[i], dew[i], wind[i], rain[i + 1] if i + 1 < len(rain) else None]  # rain is for the hour before
                     for i, t in enumerate(hourly["time"]) if None not in (low[i], temp[i], dew[i], wind[i])]
    return out


def load_tafs(store, config, now, live, problems):
    """The last TAF issued before each day starts, saved as if collected when it came out."""
    zones = {}
    for code, airport in config["airports"].items():
        zones.setdefault(airport["tz"], []).append(code)
    first_start = min(start for start, _ in config["day_parts"].values())
    for zone, members in zones.items():
        for back in range(DAYS, -1, -1):
            day = (datetime.fromtimestamp(now, ZoneInfo(zone)) - timedelta(days=back)).date()
            before = report.local_time(day.isoformat(), first_start, zone) - PUBLISHED - 60
            wanted = [code for code in members if before < live[code]]
            if not wanted:
                continue
            try:
                when = datetime.fromtimestamp(before, timezone.utc).strftime("%Y%m%d_%H%M")
                for taf in get(AVIATION + "taf", {"ids": ",".join(wanted), "format": "json", "date": when}):
                    issued = datetime.fromisoformat(taf["issueTime"].replace("Z", "+00:00")).timestamp()
                    if issued <= before:
                        store.add_forecast(taf["icaoId"], "TAF", taf["rawTAF"], issued + PUBLISHED, taf)
            except Exception as error:
                problems.append(f"TAFs for {day}: {error}")


def load(store, config, now):
    """Fill in what is missing for the airports in config. Returns what went wrong."""
    airports, problems = config["airports"], []
    metar_hours = max(1, REPORT_HOURS // len(airports))
    # Per airport: when the app started following it, and the past forecasts it already has.
    live = {code: now for code in airports} | {r["airport"]: r["t"] for r in store.rows(
        "SELECT airport, MIN(taken) AS t FROM forecasts WHERE source='Norway' GROUP BY airport")}
    have = {(r["airport"], r["issued"]) for r in store.rows("SELECT airport, issued FROM forecasts WHERE source='History'")}

    codes, until = ",".join(airports), now
    while until > now - (DAYS + 1) * report.DAY:
        when = datetime.fromtimestamp(until, timezone.utc).strftime("%Y%m%d_%H%M")
        try:
            found = get(AVIATION + "metar", {"ids": codes, "format": "json", "hours": metar_hours, "date": when})
            store.add_metars(found)
            if len(found) >= 400:
                problems.append(f"METARs up to {when} may be incomplete ({len(found)} reports)")
        except Exception as error:
            problems.append(f"METARs up to {when}: {error}")
        until -= metar_hours * 3600

    today = datetime.fromtimestamp(now, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for back in range(DAYS + max(config["forecast_columns"]) + 1, -1, -1):
        run = today - timedelta(days=back)
        issued, taken = run.strftime("%Y-%m-%dT%H:%M:%SZ"), run.timestamp() + READY_AFTER
        missing = {code: a for code, a in airports.items() if (code, issued) not in have and taken < live[code]}
        if not missing:
            continue
        try:
            for code, rows in past_run(missing, run).items():
                if rows:
                    store.add_forecast(code, "History", issued, taken, rows)
        except Exception as error:
            problems.append(f"Forecast of {run:%d %b}: {error}")

    load_tafs(store, config, now, live, problems)
    return problems


def waiting(store, config, permanent, now):
    """The added airports whose past weather should be loaded now."""
    seen = store.get_meta("history", {})
    return [code for code in config["airports"] if code not in permanent
            and seen.get(code, {}).get("tries", 0) < TRIES and seen.get(code, {}).get("next", 0) <= now]


def load_waiting(store, config, permanent, now):
    """Load the past weather of newly added airports. If a source fails, they are tried again later. Returns their codes."""
    codes = waiting(store, config, permanent, now)
    if codes:
        problems = load(store, {**config, "airports": {code: config["airports"][code] for code in codes}}, now)
        with collect.lock:
            seen = store.get_meta("history", {})
            for code in codes:
                tries = seen.get(code, {}).get("tries", 0) + 1 if problems else TRIES
                seen[code] = {"tries": tries, "next": int(now + RETRY_AFTER)}
            store.set_meta("history", seen)
        if problems:
            print(f"Past weather for {', '.join(codes)} is not complete:\n" + "\n".join(problems))
    return codes
