"""All VFR judgement lives here: the early guess, the TAF reading and the METAR verdict.

No network or database access, so every rule can be tested on its own.
Times are Unix seconds (UTC). Ceilings are feet above the airfield.
"""
import math
from bisect import bisect_left, bisect_right
from datetime import datetime

METRES_PER_SM = 1609.344
KT_PER_MS = 1.943844
VIS_TOLERANCE_M = 20  # reports are rounded: 5000 m arrives as 3.11 statute miles
NO_CEILING = math.inf
WINDOW = 2 * 3600     # this much VFR in a row is worth flying
CLOSE_CALL_PCT = 20  # a ceiling this close to the minimum could go either way, unless config.json says otherwise


# ---------------------------------------------------------------- early guess

def compact(series):
    """Keep only what the guess needs from Norway's forecast.

    One row per forecast time: [time, low cloud %, temperature, dew point, wind m/s,
    rain mm per hour or None].
    """
    rows = []
    for point in series:
        data = point["data"]
        now = data["instant"]["details"]
        if "next_1_hours" in data:
            rain = data["next_1_hours"]["details"].get("precipitation_amount", 0)
        elif "next_6_hours" in data:
            rain = round(data["next_6_hours"]["details"].get("precipitation_amount", 0) / 6, 3)
        else:
            rain = None  # the final forecast time has no rain period
        rows.append([int(datetime.fromisoformat(point["time"].replace("Z", "+00:00")).timestamp()),
                     now["cloud_area_fraction_low"], now["air_temperature"], now["dew_point_temperature"],
                     now["wind_speed"], rain])
    return rows


def as_sent(rows, hourly_until):
    """Cut an hourly archive back to the steps of the live feed: hourly at first, then every 6 hours."""
    out = []
    for i, row in enumerate(rows):
        if row[0] < hourly_until:
            out.append(row)
        elif row[0] % (6 * 3600) == 0:
            rain = [r[5] for r in rows[i:i + 6] if r[5] is not None]
            out.append([*row[:5], round(sum(rain) / len(rain), 3) if rain else None])
    return out


def _received(rows, start, end, opening):
    """The values the forecast has inside the period, with nothing filled in between. Empty if none.

    A value on the boundary between two parts belongs to the one that ends there, so no value is used
    twice. One at the very start only counts for the opening part of the day. Rain is an amount over the time up to the next value, so it counts if any of
    that time is in the period.
    """
    first, last = (bisect_left if opening else bisect_right)(rows, start, key=lambda r: r[0]), bisect_right(rows, end, key=lambda r: r[0])
    out = [{"time": t, "low_cloud": low, "temp": temp, "dew": dew, "spread": max(0, temp - dew),
            "wind_kt": wind * KT_PER_MS, "rain": rain if t < end else None} for t, low, temp, dew, wind, rain in rows[first:last]]
    if out and first and out[0]["time"] > start and rows[first - 1][5] is not None:
        out[0]["rain"] = max(out[0]["rain"] or 0, rows[first - 1][5])
    return out


def _clip(value):
    return max(0.0, min(1.0, value))


def _round5(share):
    return round(share * 20) / 20


def certainty(strength, lead_hours):
    """How sure a long-range call is: 0.5 is a coin toss. An estimate, not a measured success rate.

    strength (0 to 1) is how clear-cut the signals are. Certainty shrinks towards 0.5 with days ahead.
    """
    days = max(1, lead_hours / 24)
    fade = max(0.3, 1 - 0.078 * (days - 1))
    return _round5(0.5 + (0.05 + 0.4 * strength) * fade)


def near_limit(height, limit, within_pct):
    """Is this cloud height so close to the minimum that it could go either way?"""
    return limit * (100 - within_pct) <= height * 100 < limit * (100 + within_pct)


def longest(spans):
    """The longest time without a break in (start, end) spans that are in order."""
    best = length = 0
    last = None
    for start, end in spans:
        length = end - start + (length if start == last else 0)
        best, last = max(best, length), end
    return best


def window_needed(spans):
    """How much VFR in a row makes a period worth flying: two hours, or all of a shorter one."""
    return min(WINDOW, sum(end - start for start, end in spans))


def outlook(hours, limit_ft):
    """Sum up a period from its hours, so that good hours are not outvoted by bad ones.

    hours: dicts with start, end, call, certainty, near (a cloud height close to the minimum, or None),
    scattered (the amount and height of some low cloud below the minimum, or None) and own (False if the forecast has no value for that hour, so that it borrows one).

    likely: VFR for at least two hours in a row. close: the same, if the hours that could go either way turn out well.
    unlikely: neither. The certainty is the average over the hours behind the call. A close call has none.
    """
    runs = []
    for h in hours:
        if runs and runs[-1][1:] == [h["start"], h["call"]]:
            runs[-1][1] = h["end"]
        else:
            runs.append([h["start"], h["end"], h["call"]])
    needed = window_needed([(h["start"], h["end"]) for h in hours])
    call = next((name for name, calls in (("likely", ("likely",)), ("close", ("likely", "close")))
                 if longest([(a, b) for a, b, c in runs if c in calls]) >= needed), "unlikely")
    sure = [h["certainty"] for h in hours if h["call"] == call]
    near = [h["near"] for h in hours if h["near"] is not None]
    scattered = [h["scattered"] for h in hours if h["scattered"]]
    return {"call": call, "certainty": None if call == "close" else _round5(sum(sure) / len(sure)) if sure else 0.5,
            "near": [min(near), max(near), limit_ft] if near else None,
            "scattered": [max(s[0] for s in scattered), min(s[1] for s in scattered), limit_ft] if scattered else None, "runs": runs, "hourly": all(h["own"] for h in hours)}


def low_high(values, digits=0):
    """[lowest, highest], or None if nothing was reported."""
    found = [round(v, digits) if digits else round(v) for v in values if v is not None]
    return [min(found), max(found)] if found else None


def merge_reasons(results):
    """Why a day is unlikely: the worst value of each broken limit over its unlikely parts."""
    out = {}
    for kind, (value, limit) in (r for x in results if x["call"] == "unlikely" for r in x["reasons"].items()):
        worse = min if kind in ("cloud_base", "mist", "ceiling", "visibility") else max
        out[kind] = [worse(value, out[kind][0]) if kind in out else value, limit]
    return out


def guess(rows, start, end, rules, settings, opening=True):
    """Predict likely or unlikely VFR from the long-range forecast, using the worst value sent for each signal.

    Unlikely if any of these is true, otherwise likely:
    - there is more low cloud than the optional limit on its amount (100% in config.json: off)
    - there is a fair amount of low cloud, and its estimated base is below the ceiling limit
    - there is a fair amount of low cloud, with steady rain
    - the air is almost saturated with little wind (mist or fog)
    - the wind is above a personal limit

    Almost saturated air with little low cloud and more wind stays likely, but barely: fog or low cloud can still form.
    """
    hours = _received(rows, start, end, opening)
    if not hours:
        return None
    s = settings
    low_cloud = max(h["low_cloud"] for h in hours)
    spread = min(h["spread"] for h in hours)
    base = spread * s["cloud_base_ft_per_degree"]
    rain = max((h["rain"] for h in hours if h["rain"] is not None), default=0)
    wind = max(h["wind_kt"] for h in hours)
    cloudy = low_cloud >= s["low_cloud_matters_from_pct"]
    bad = {
        "low_cloud": low_cloud > s["low_cloud_unlikely_above_pct"],
        "cloud_base": cloudy and base < rules["ceiling_ft"],
        "rain": cloudy and rain >= s["rain_unlikely_from_mm_h"],
        "mist": any(h["spread"] < s["mist_unlikely_below_degrees"] and h["wind_kt"] < s["mist_light_wind_kt"]
                    for h in hours),
        "wind": bool(rules.get("max_wind_kt")) and wind > rules["max_wind_kt"],
    }
    damp = not cloudy and spread < s["mist_unlikely_below_degrees"]  # no cloud for the base estimate to be about
    limit, full, some = rules["ceiling_ft"], s["low_cloud_unlikely_above_pct"], s["low_cloud_matters_from_pct"]
    if any(bad.values()):  # as strong as the worst signal
        strength = max(_clip(x) for k, x in {
            "low_cloud": (low_cloud - full) / max(1, 100 - full), "cloud_base": (limit - base) / limit,
            "rain": rain / s["rain_unlikely_from_mm_h"] - 1, "mist": 1 - spread / s["mist_unlikely_below_degrees"],
            "wind": wind / (rules.get("max_wind_kt") or math.inf) - 1}.items() if bad[k])
    elif damp:             # likely, but close to a coin toss
        strength = 0
    elif cloudy:           # likely, but with cloud about: never very strong
        strength = 0.5 * min(_clip((full - low_cloud) / (full - some)), _clip((base - limit) / 1000))
    else:                  # likely, stronger the less low cloud there is
        strength = 0.5 + 0.5 * _clip(1 - low_cloud / some)
    values = {"low_cloud": round(low_cloud), "cloud_base": math.floor(base / 100) * 100,
              "rain": round(rain, 1), "mist": round(spread, 1), "wind": round(wind)}
    limits = {"low_cloud": full, "cloud_base": limit, "rain": s["rain_unlikely_from_mm_h"],
              "mist": s["mist_unlikely_below_degrees"], "wind": rules.get("max_wind_kt")}
    height = values["cloud_base"]  # only the height of the cloud is in doubt: nothing else breaks a limit
    near = cloudy and not any(v for k, v in bad.items() if k != "cloud_base") and near_limit(height, limit, s.get("close_call_within_pct", CLOSE_CALL_PCT))
    # Less cloud than that, but where it is, it is probably below the minimum.
    scattered = s.get("close_call_from_low_cloud_pct", some) <= low_cloud < some and base < limit and not any(bad.values())
    return {"call": "unlikely" if any(bad.values()) else "likely", "near": height if near else None,
            "scattered": [round(low_cloud), height] if scattered else None,
            "reasons": {k: [values[k], limits[k]] for k in values if bad[k]}, "times": [h["time"] for h in hours],
            "low_cloud": low_high([h["low_cloud"] for h in hours]), "wind": low_high([h["wind_kt"] for h in hours]),
            "base": [math.floor(x(h["spread"] for h in hours) * s["cloud_base_ft_per_degree"] / 100) * 100 for x in (min, max)],
            "temp": low_high([h["temp"] for h in hours], 1), "dew": low_high([h["dew"] for h in hours], 1),
            "strength": strength, "damp": damp,
            "signals": {k: {"value": v, "state": "bad" if bad[k] else "good"} for k, v in values.items()}}


# ------------------------------------------------------------- METAR and TAF

def visibility_m(value):
    """aviationweather.gov gives statute miles, with '6+' or '10+' for good visibility."""
    if value in (None, ""):
        return None
    text = str(value)
    if text.endswith("+"):
        return math.inf
    return float(text) * METRES_PER_SM


def ceiling_ft(clouds, vertical_visibility=None):
    """Lowest broken or overcast layer. None means a layer was reported without a height."""
    lowest = NO_CEILING
    if vertical_visibility not in (None, ""):
        v = float(vertical_visibility)
        lowest = v * 100 if v < 50 else v  # accept hundreds of feet or feet
    for layer in clouds or []:
        if layer.get("cover") in ("BKN", "OVC"):
            if layer.get("base") is None:
                return None
            lowest = min(lowest, layer["base"])
        elif layer.get("cover") in ("OVX", "VV") and lowest == NO_CEILING:
            lowest = layer.get("base") or 0  # sky obscured
    return lowest


def failures(vis, ceiling, wind, gust, rules):
    """Which limits are broken. An empty list means VFR."""
    out = []
    if vis < rules["visibility_m"] - VIS_TOLERANCE_M:
        out.append("visibility")
    if ceiling < rules["ceiling_ft"]:
        out.append("ceiling")
    if rules.get("max_wind_kt") and (wind or 0) > rules["max_wind_kt"]:
        out.append("wind")
    if rules.get("max_gust_kt") and (gust or 0) > rules["max_gust_kt"]:
        out.append("gusts")
    return out


def worst_values(reports):
    """Lowest visibility and ceiling, strongest wind and gust. None: nothing limiting, or not reported."""
    def pick(choose, index):
        found = [r[index] for r in reports if r[index] is not None and r[index] != math.inf]
        return round(choose(found)) if found else None
    return {"visibility_m": pick(min, 0), "ceiling_ft": pick(min, 1), "wind_kt": pick(max, 2), "gust_kt": pick(max, 3)}


def read_taf(taf, start, end, rules, close_call_pct=CLOSE_CALL_PCT):
    """Judge a decoded TAF by its main forecast. None if it does not cover the whole period."""
    if taf["validTimeFrom"] > start or taf["validTimeTo"] < end:
        return None
    main, temporary = [], []
    for g in taf["fcsts"]:
        item = {"from": g["timeFrom"], "to": g["timeTo"], "g": g}
        if g.get("fcstChange") in ("TEMPO", "PROB") or g.get("probability"):
            temporary.append(item)
        else:
            if g.get("fcstChange") == "BECMG" and main and g.get("timeBec"):
                main[-1]["to"] = max(main[-1]["to"], g["timeBec"])  # old weather may last until then
            main.append(item)

    def during_slot(item):
        return item["from"] < end and item["to"] > start

    def values(g):
        return {"vis": visibility_m(g.get("visib")), "clouds": g.get("clouds"),
                "vv": g.get("vertVis"), "wind": g.get("wspd"), "gust": g.get("wgst")}

    def broken(v):
        ceiling = ceiling_ft(v["clouds"], v["vv"])
        if v["vis"] is None or ceiling is None:
            return ["incomplete"]
        return failures(v["vis"], ceiling, v["wind"], v["gust"], rules)

    prevailing = [i for i in main if during_slot(i)]
    if not prevailing:
        return None
    main_broken = sorted({b for i in prevailing for b in broken(values(i["g"]))})

    periods = []
    for item in filter(during_slot, temporary):
        change, found = values(item["g"]), set()
        for p in prevailing:
            if item["from"] < p["to"] and item["to"] > p["from"]:
                merged = values(p["g"])
                if change["clouds"]:
                    merged["vv"] = None
                merged.update({k: v for k, v in change.items() if v not in (None, "", [])})
                found.update(broken(merged))
        if found:
            name = item["g"].get("fcstChange") or "PROB"
            chance = item["g"].get("probability")
            periods.append({"type": f"PROB{chance} {name}".replace(" PROB", "") if chance else name,
                            "from": item["from"], "to": item["to"], "broken": sorted(found)})

    if main_broken == ["incomplete"]:
        return None  # no usable cloud or visibility: keep the long-range forecast
    call = "unlikely" if main_broken else "likely"  # TEMPO and PROB periods are only noted
    worst = worst_values([(v["vis"], ceiling_ft(v["clouds"], v["vv"]), v["wind"], v["gust"])
                          for v in (values(i["g"]) for i in prevailing)])
    vis, ceiling = (worst[k] if worst[k] is not None else math.inf for k in ("visibility_m", "ceiling_ft"))
    if main_broken:        # surer the further below the limits
        sure = 0.75 + 0.2 * _clip(2 * max(1 - vis / rules["visibility_m"], 1 - ceiling / rules["ceiling_ft"]))
    else:                  # surer the further above them, less so with temporary dips
        sure = 0.8 + 0.15 * _clip(min(vis / rules["visibility_m"], ceiling / rules["ceiling_ft"]) - 1)
        if periods:
            sure -= 0.1 if all(p["type"].startswith("PROB") for p in periods) else 0.2
    against = {"ceiling": ("ceiling_ft", "ceiling_ft"), "visibility": ("visibility_m", "visibility_m"),
               "wind": ("wind_kt", "max_wind_kt"), "gusts": ("gust_kt", "max_gust_kt")}
    reasons = {k: [worst[v], rules[limit]] for k, (v, limit) in against.items() if k in main_broken}
    near = not set(main_broken) - {"ceiling"} and near_limit(ceiling, rules["ceiling_ft"], close_call_pct)
    return {"call": call, "near": ceiling if near else None, "reasons": reasons, "certainty": _round5(sure), "broken": main_broken, "temporary": periods, "raw": taf["rawTAF"], **worst}


def verdict(metars, rules):
    """The final word: every METAR in the slot must meet the limits to count as VFR."""
    checked, seen = [], []
    for m in metars:
        vis, ceiling = visibility_m(m.get("visib")), ceiling_ft(m.get("clouds"), m.get("vertVis"))
        if vis is None or ceiling is None:
            continue
        seen.append((vis, ceiling, m.get("wspd"), m.get("wgst")))
        checked.append({"time": m["obsTime"], "raw": m["rawOb"],
                        "broken": failures(vis, ceiling, m.get("wspd"), m.get("wgst"), rules)})
    good = sum(not c["broken"] for c in checked)
    if not checked:
        result = "no_data"
    elif good == len(checked):
        result = "vfr"
    elif good:
        result = "partly"
    else:
        result = "not_vfr"
    return {"result": result, "good": good, "total": len(checked), "reports": checked,
            "temp": low_high([m.get("temp") for m in metars]), "dew": low_high([m.get("dewp") for m in metars]),
            **worst_values(seen)}
