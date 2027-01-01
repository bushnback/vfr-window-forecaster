"""The two weather sources: MET Norway (long range) and aviationweather.gov (TAF, METAR and airport details).

Open-Meteo is asked for the time zone of an added airport. Past weather is in history.py.
"""
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

APP = "vfr-forecast-follower/1.0"
NORWAY = "https://api.met.no/weatherapi/locationforecast/2.0/complete"
AVIATION = "https://aviationweather.gov/api/data/"
AVIATION_CACHE_SECONDS = 20 * 60
TIME_ZONES = "https://api.open-meteo.com/v1/forecast"


def trusted():
    """Normal certificate checking, ignoring expired certificates that an old Windows store may hold."""
    system = ssl.create_default_context()
    valid = [der for info, der in zip(system.get_ca_certs(), system.get_ca_certs(binary_form=True))
             if ssl.cert_time_to_seconds(info["notAfter"]) > time.time()]
    if not valid:
        return system  # Linux may load its certificates only when needed
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # checks the certificate and the host name
    context.load_verify_locations(cadata=b"".join(valid))
    return context


TRUSTED = trusted()


class Sources:
    def __init__(self, store, contact=""):
        self.store = store
        self.user_agent = f"{APP} {contact}".strip()

    def _get(self, url, min_cache=0, context=None):
        """Download JSON, never asking again before the source says the data has expired."""
        saved = self.store.rows("SELECT * FROM downloads WHERE url=?", url)
        saved = saved[0] if saved else None
        if saved and saved["expires"] > time.time():
            return json.loads(saved["body"])
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        if saved and saved["last_modified"]:
            request.add_header("If-Modified-Since", saved["last_modified"])
        try:
            with urllib.request.urlopen(request, timeout=30, context=context) as reply:
                body, headers = reply.read().decode("utf-8"), reply.headers
        except urllib.error.HTTPError as error:
            if error.code != 304:
                raise
            body, headers = saved["body"], error.headers
        body = body or "[]"  # aviationweather.gov sends an empty reply when it has no reports
        data = json.loads(body)
        expires = time.time() + min_cache
        if headers.get("Expires"):
            try:
                expires = max(expires, parsedate_to_datetime(headers["Expires"]).timestamp())
            except (TypeError, ValueError):
                pass
        modified = headers.get("Last-Modified") or (saved and saved["last_modified"])
        self.store.run("INSERT OR REPLACE INTO downloads VALUES (?,?,?,?)", url, expires, modified, body)
        return data

    def norway(self, airport):
        query = urllib.parse.urlencode({"altitude": airport["elev_m"], "lat": round(airport["lat"], 4),
                                        "lon": round(airport["lon"], 4)})
        data = self._get(f"{NORWAY}?{query}", min_cache=600)["properties"]
        return data["meta"]["updated_at"], data["timeseries"]

    def airport(self, code):
        """Name, country, position, elevation and whether it has a control tower. None if unknown."""
        found = self._get(f"{AVIATION}airport?ids={code}&format=json", AVIATION_CACHE_SECONDS)
        return next((a for a in found if a["icaoId"] == code), None)

    def time_zone(self, airport):
        query = urllib.parse.urlencode({"latitude": airport["lat"], "longitude": airport["lon"], "timezone": "auto", "forecast_days": 1})
        return self._get(f"{TIME_ZONES}?{query}", 24 * 3600, TRUSTED)["timezone"]

    def tafs(self, stations, cache=AVIATION_CACHE_SECONDS):
        query = urllib.parse.urlencode({"ids": ",".join(sorted(stations)), "format": "json"}, safe=",")
        return {t["icaoId"]: t for t in self._get(f"{AVIATION}taf?{query}", cache)}

    def metars(self, stations, hours, until=None, cache=AVIATION_CACHE_SECONDS):
        query = {"ids": ",".join(sorted(stations)), "format": "json", "hours": hours}
        if until:
            query["date"] = datetime.fromtimestamp(until, timezone.utc).strftime("%Y%m%d_%H%M")
        return self._get(f"{AVIATION}metar?{urllib.parse.urlencode(query, safe=',')}", cache)
