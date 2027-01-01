"""Turns saved forecasts and METARs into what the page shows: days, bookings and the analysis."""
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import rules

HOUR = 3600
DAY = 24 * HOUR
METAR_OUT_AFTER = 9 * 60  # a METAR can nearly always be fetched this long after its observation
SETTLE_AFTER = 20 * 60   # let the last METAR arrive
HOURLY_FOR = 58 * HOUR   # the live forecast is hourly for about this long, then 6-hourly
REPORT_HOLDS = 2 * HOUR  # a METAR counts until the next one, but not longer than this
KEEP_WAITING = DAY       # wait this long for missing METARs before judging with what exists


def local_time(day, clock, zone):
    """Local airport time to Unix seconds."""
    return int(datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=ZoneInfo(zone)).timestamp())


def issue_time(forecast):
    """When the source published it, which can be a few hours before the app saw it."""
    text = forecast["data"].get("issueTime") if forecast["source"] == "TAF" else forecast["issued"]
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
    except (AttributeError, ValueError):
        return forecast["taken"]


def trend(calls):
    if len(calls) < 2:
        return "first forecast"
    if calls[-1] != calls[-2]:
        better = ("unlikely", "close", "likely").index
        return "improving" if better(calls[-1]) > better(calls[-2]) else "worsening"
    same = next((i for i, c in enumerate(reversed(calls)) if c != calls[-1]), len(calls))
    return f"steady for {same} forecasts"


def day_parts(airport, day, config):
    """Morning, midday and afternoon at the airport. The same all year: VFR can be flown in the dark too."""
    return [{"name": name, "start": local_time(day.isoformat(), first, airport["tz"]), "end": local_time(day.isoformat(), last, airport["tz"])}
            for name, (first, last) in config["day_parts"].items()]


class Weather:
    """Everything saved for one airport, ready to judge any period."""

    def __init__(self, store, code, config, since=0):
        self.settings = config["guess"]
        self.forecasts = store.forecasts(code, since)
        for f in self.forecasts:
            f["issue_time"] = issue_time(f)
            if f["source"] == "History":  # the archive has every hour filled in: keep what the live feed would send
                f["data"] = rules.as_sent(f["data"], f["taken"] + HOURLY_FOR)
        self.taken = [f["taken"] for f in self.forecasts]
        self.metars = store.metars(code, since)
        self.metar_times = [m["obsTime"] for m in self.metars]
        fetched = store.get_meta("metars_until")  # METARs are only fetched now and then: later ones are not in yet
        self.metars_until = max([fetched, *self.metar_times[-1:]]) if fetched else float("inf")

    def _judge(self, forecast, start, end, limits, opening=True):
        lead = (start - forecast["taken"]) / HOUR
        if forecast["source"] == "TAF":
            result = rules.read_taf(forecast["data"], start, end, limits, self.settings.get("close_call_within_pct", rules.CLOSE_CALL_PCT)) if lead <= 24 else None
        else:
            result = rules.guess(forecast["data"], start, end, limits, self.settings, opening)
            if result:
                result["certainty"] = rules.certainty(result.pop("strength"), lead)
        return result and {"taken": forecast["taken"], "issued": forecast["issue_time"], "lead_hours": lead, "source": forecast["source"], **result}

    def _split(self, forecast, periods, limits, day):
        """Judge each period on the values sent for it. Returns (results for the day, results per period).

        If any period has no value of its own, the day is judged as a whole on all its values,
        and that result, marked whole_day, stands in for the periods without one.
        """
        own = [self._judge(forecast, start, end, limits, start <= day[0][0]) for start, end in periods]
        if all(own):
            return own, own
        whole = self._judge(forecast, day[0][0], day[-1][1], limits) if forecast["source"] != "TAF" else None
        if not whole:
            return [], []
        whole["whole_day"] = True
        return [whole], [o or whole for o in own]

    def _hours(self, forecast, result, start, end, limits, opening):
        """Judge each hour of a period. One without a value of its own takes the result for the whole period."""
        out = []
        for t in range(start, end, HOUR):
            stop = min(t + HOUR, end)
            own = None if result.get("whole_day") else self._judge(forecast, t, stop, limits, opening and t == start)
            said = own or result
            near, scattered = said["near"], said.get("scattered")  # a TAF says itself whether cloud is scattered
            out.append({"start": t, "end": stop, "call": "close" if near is not None or scattered else said["call"],
                        "certainty": said["certainty"], "near": near, "scattered": scattered, "own": bool(own)})
        return out

    def history(self, start, end, limits, day):
        """Every forecast made for the period. Once a TAF covers it, Norway is no longer used."""
        out, has_taf = [], False
        first = bisect_left(self.taken, start - 11 * DAY)
        for f in self.forecasts[first:bisect_left(self.taken, start)]:
            result = self._split(f, [(start, end)], limits, day)[0]
            if not result:
                continue
            result = {**result[0], **rules.outlook(self._hours(f, result[0], start, end, limits, start <= day[0][0]), limits["ceiling_ft"])}
            if f["source"] == "TAF" and not has_taf:
                has_taf = True
                out = [h for h in out if h["taken"] < f["taken"]]
            if f["source"] == "TAF" or not has_taf:
                out.append(result)
        return out

    def stages(self, periods, zone, limits, columns, day=None):
        """What was forecast for a day at each stage, such as 10, 7, 5, 3, 2 and 1 days before.

        A forecast belongs to the nearest stage at or above its age in calendar days, so with
        those stages the 5-day one takes 5 or 4 days. Each stage keeps its earliest day, and
        the last forecast collected on that day. The final stage uses TAF once it covers the day.
        """
        if not periods:
            return {}
        zone = ZoneInfo(zone)
        target = datetime.fromtimestamp(periods[0][0], zone).date()
        found, tafs = {}, {}
        first = bisect_left(self.taken, periods[0][0] - (max(columns) + 2) * DAY)
        for f in self.forecasts[first:bisect_left(self.taken, periods[-1][0])]:
            if f["source"] == "TAF":
                for i, (start, end) in enumerate(periods):
                    if f["taken"] < start and (result := self._judge(f, start, end, limits)):
                        tafs[i] = (periods[i], result, f)
            else:
                days = (target - datetime.fromtimestamp(f["taken"], zone).date()).days
                stage = min((c for c in columns if c >= days), default=None)
                if stage:
                    found.setdefault(stage, []).append((days, f["taken"], f))

        out = {}
        for stage, options in found.items():
            best = []
            for days, _, f in sorted(options, key=lambda o: o[:2], reverse=True):
                ahead = [p for p in periods if f["taken"] < p[0]]
                results, each = self._split(f, ahead, limits, day or periods) if ahead else ([], [])
                if len(results) > len(best):
                    best, best_days, parts = results, days, [(p, r, f) for p, r in zip(ahead, each)]
                if len(best) == len(periods):
                    break
            if best:
                out[stage] = self._stage(best, best_days, parts, limits, (day or periods)[0][0])
        last = min(columns)
        if tafs and (len(tafs) == len(periods) or last not in out or out[last]["days"] == 0):
            parts = [tafs[i] for i in sorted(tafs)]
            results = [r for _, r, _ in parts]
            days = (target - datetime.fromtimestamp(results[0]["taken"], zone).date()).days
            out[last] = self._stage(results, days, parts, limits, (day or periods)[0][0])
        return out

    def _stage(self, results, days, parts, limits, opening):
        """parts: (period, result, forecast) for each part. Only those with values of their own are sent along.

        The day is summed up from the same hours as its parts, so it never says less than they do.
        """
        hours = [self._hours(f, r, start, end, limits, start <= opening) for (start, end), r, f in parts]
        whole = rules.outlook([h for part in hours for h in part], limits["ceiling_ft"])
        return {**whole, "reasons": rules.merge_reasons(results) if whole["call"] == "unlikely" else {},
                "forecasts": results, "days": days,
                "parts": [{**r, "start": p[0], **rules.outlook(h, limits["ceiling_ft"])} for (p, r, _), h in zip(parts, hours) if not r.get("whole_day")],
                "source": results[0]["source"], "issued": max(r["issued"] for r in results)}

    def observed(self, start, end, limits, opening=True):
        """The METARs so far in a period, whether or not it has finished. None if there are none yet."""
        found = self.metars[(bisect_left if opening else bisect_right)(self.metar_times, start):bisect_right(self.metar_times, end)]
        result = rules.verdict(found, limits)
        return result if result["total"] else None

    def vfr_hours(self, start, end, limits, zone, now):
        """When it was VFR and when not, by the clock hour: an hour counts as VFR if more than half of it was.

        So short dips and short breaks disappear, and equal hours in a row become one period: [start, end, was it VFR]. Only finished
        hours count. Part-hours at either end are left out, unless there is no whole hour.
        """
        offset = int(datetime.fromtimestamp(start, ZoneInfo(zone)).utcoffset().total_seconds()) % HOUR
        def next_hour(t):
            return t - (t + offset) % HOUR + HOUR
        if next_hour(start - 1) < next_hour(end) - HOUR:
            start, end = next_hour(start - 1), next_hour(end) - HOUR
        found = self.metars[max(0, bisect_left(self.metar_times, start) - 1):bisect_right(self.metar_times, end)]
        reports = [(r["time"], not r["broken"]) for r in rules.verdict(found, limits)["reports"]]
        ends = [min(t + REPORT_HOLDS, after) for (t, _), after in zip(reports, [r[0] for r in reports[1:]] + [end])]
        now = min(now, self.metars_until)
        periods, hours, good_hours, t = [], 0, 0, start
        while t < end and (stop := min(next_hour(t), end)) <= now:
            spans = [(max(0, min(stop, e) - max(t, s)), good) for (s, good), e in zip(reports, ends)]
            known, vfr = sum(x for x, _ in spans), sum(x for x, good in spans if good)
            if known:
                hours += 1
                good = vfr * 2 > known
                good_hours += good
                if periods and periods[-1][1:] == [t, good]:
                    periods[-1][1] = stop
                else:
                    periods.append([t, stop, good])
            t = stop
        return {"periods": periods, "hours": hours, "good": good_hours}

    def verdict(self, start, end, limits, now):
        """What the METARs say, or None while the period is unfinished or reports are missing or not fetched yet."""
        if min(now, self.metars_until) < end + SETTLE_AFTER and now - end < KEEP_WAITING:
            return None
        found = self.metars[bisect_left(self.metar_times, start):bisect_right(self.metar_times, end)]
        result = rules.verdict(found, limits)
        if result["total"] < max(1, (end - start) // HOUR) and now - end < KEEP_WAITING:
            return None
        return result


def flying_day(airport, start, config):
    """The parts of the day that a booking is on."""
    day = datetime.fromtimestamp(start, ZoneInfo(airport["tz"])).date()
    return [(p["start"], p["end"]) for p in day_parts(airport, day, config)]


def judged(weather, start, end, limits, now, day):
    history = weather.history(start, end, limits, day)
    return {"latest": history[-1] if history else None, "trend": trend([h["call"] for h in history]) if history else None,
            "history": history,
            "verdict": weather.verdict(start, end, limits, now)}


def airport_view(store, config, code, limits, now):
    """Recent and coming days for one airport, each split into parts."""
    airport = config["airports"][code]
    today = datetime.fromtimestamp(now, ZoneInfo(airport["tz"])).date()
    weather = Weather(store, code, config, now - (config["days_back"] + 12) * DAY)
    days = []
    for offset in range(-config["days_back"], config["days_ahead"] + 1):
        day = today + timedelta(days=offset)
        parts = day_parts(airport, day, config)
        periods = [(p["start"], p["end"]) for p in parts]
        start, end = periods[0][0], periods[-1][1]
        for part in parts:
            part.update(judged(weather, part["start"], part["end"], limits, now, periods))
            part["actual"] = weather.observed(part["start"], part["end"], limits, part["start"] == periods[0][0])
            part["vfr"] = weather.vfr_hours(part["start"], part["end"], limits, airport["tz"], now)
        stages = weather.stages(periods, airport["tz"], limits, config["forecast_columns"])
        if offset < 0 and not stages:
            continue  # before the airport was followed
        days.append({"date": day.isoformat(), "offset": offset, "parts": parts, "stages": stages,
                     "vfr": weather.vfr_hours(start, end, limits, airport["tz"], now) if offset <= 0 else None,
                     "verdict": weather.verdict(start, end, limits, now),
                     "actual": weather.observed(start, end, limits)})
    return days


def current_weather(store, code, limits, now):
    """The latest METAR, judged against the limits."""
    found = store.metars(code, now - DAY)
    return rules.verdict(found[-1:], limits) if found else None


def metar_due(store, code, now):
    """When the next METAR should be out, from the airport's own rhythm. None if it has sent none lately.

    A late one stays due for 20 minutes. After that, the one after it is waited for.
    """
    times = [m["obsTime"] for m in store.metars(code, now - DAY) if m.get("metarType") != "SPECI"]
    if not times:
        return None
    gaps = Counter(b - a for a, b in zip(times, times[1:]))
    gap = max(10 * 60, gaps.most_common(1)[0][0]) if gaps else HOUR
    due = times[-1] + gap + METAR_OUT_AFTER
    while due < now - 20 * 60:
        due += gap
    return int(due)


def current_taf(store, code, now):
    """The latest TAF as it was sent, or None once it has run out."""
    found = store.rows("SELECT data FROM forecasts WHERE airport=? AND source='TAF' AND taken<=? ORDER BY taken DESC, id DESC LIMIT 1", code, int(now))
    taf = json.loads(found[0]["data"]) if found else None
    if not taf or taf["validTimeTo"] <= now:
        return None
    return {"raw": taf["rawTAF"], "issued": issue_time({"source": "TAF", "data": taf, "taken": None}), "from": taf["validTimeFrom"], "to": taf["validTimeTo"]}


def bookings_view(store, config, bookings, now):
    """How each followed slot looks now, or turned out. The slots come from the visitor's browser."""
    out, cache = [], {}
    since = min((b["start"] for b in bookings), default=now) - (config["days_ahead"] + 3) * DAY
    for b in sorted(bookings, key=lambda b: b["start"]):
        if b["airport"] in config["airports"]:
            weather = cache.setdefault(b["airport"], None) or Weather(store, b["airport"], config, since)
            cache[b["airport"]] = weather
            b.update(judged(weather, b["start"], b["end"], b["rules"], now,
                            flying_day(config["airports"][b["airport"]], b["start"], config)))
            b["vfr"] = weather.vfr_hours(b["start"], b["end"], b["rules"], config["airports"][b["airport"]]["tz"], now)
            before = [h for h in b["history"] if h["taken"] <= b["created"]]
            b["when_booked"] = before[-1] if before else None
        out.append(b)
    return out


def analysis(store, config, now, airport="", rules_name="", bookings=None):
    """For each stage (days before), how often there was a VFR window after each kind of call.

    A window is two hours in a row, as in the forecasts. Close calls promise nothing, so they are neither right nor wrong.

    bookings: only judge these followed slots, not every day.
    """
    cases = []  # (airport, periods to judge, limits)
    if bookings is not None:
        cases = [(b["airport"], [(b["start"], b["end"])], b["rules"]) for b in bookings
                 if airport in ("", b["airport"]) and b["airport"] in config["airports"]]
    else:
        for code, place in config["airports"].items():
            starts = store.rows("SELECT (SELECT MIN(taken) FROM forecasts WHERE airport=?) AS forecast,"
                                " (SELECT MIN(obs_time) FROM metars WHERE airport=?) AS metar", code, code)[0]
            if airport not in ("", code) or None in starts.values():
                continue
            first = max(starts.values())  # from here on there are both forecasts and results
            day, last = (datetime.fromtimestamp(t, ZoneInfo(place["tz"])).date() for t in (first, now))
            while day <= last:
                periods = [(p["start"], p["end"]) for p in day_parts(place, day, config)]
                if periods[0][0] >= first:
                    cases.append((code, periods, config["rules"][rules_name or place["rules"]]))
                day += timedelta(days=1)
    counts, table, cache = dict.fromkeys(("vfr", "partly", "not_vfr", "no_data"), 0), {}, {}
    right, with_window = {}, 0
    sureness = {name: {"total": 0, "right": 0} for name in ("Under 65%", "65–75%", "80% or more")}
    for code, periods, limits in cases:
        if periods[-1][1] > now:
            continue
        if code not in cache:
            cache[code] = Weather(store, code, config)
        result = cache[code].verdict(periods[0][0], periods[-1][1], limits, now)
        if not result:
            continue
        counts[result["result"]] += 1
        if result["result"] == "no_data":
            continue
        zone = config["airports"][code]["tz"]
        actual = cache[code].vfr_hours(periods[0][0], periods[-1][1], limits, zone, now)["periods"]
        window = bool(actual) and rules.longest([(a, b) for a, b, good in actual if good]) >= rules.window_needed([(a, b) for a, b, _ in actual])
        with_window += window
        for stage, said in cache[code].stages(periods, zone, limits, config["forecast_columns"],
                                               flying_day(config["airports"][code], periods[0][0], config)).items():
            cell = table.setdefault(stage, {}).setdefault(said["call"], {"total": 0, "windows": 0})
            cell["total"] += 1
            cell["windows"] += window
            if said["call"] == "close":
                continue
            row = right.setdefault(stage, {"total": 0, "right": 0})
            row["total"] += 1
            correct = (said["call"] == "likely") == window
            row["right"] += correct
            sure = said["certainty"]
            group = sureness["80% or more" if sure > 0.775 else "65–75%" if sure > 0.625 else "Under 65%"]
            group["total"] += 1
            group["right"] += correct
    return {"counts": counts, "judged": sum(counts.values()) - counts["no_data"], "with_window": with_window,
            "sureness": [{"said": k, **v} for k, v in sureness.items() if v["total"]],
            "stages": [{"stage": k, "calls": table[k], **right.get(k, {"total": 0, "right": 0})} for k in config["forecast_columns"] if k in table]}
