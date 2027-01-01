"""Adding and removing airports. Those in config.json are permanent; added ones are kept in weather.db."""
import random
import re
import secrets
import string
import time
from zoneinfo import ZoneInfo

from . import collect

QUESTION_LASTS = 15 * 60
WRONG_ALLOWED = 5        # wrong answers in that time before adding is paused
TRIES_ALLOWED = 15       # the same for all attempts, as each one asks the weather source
QUESTIONS_KEPT = 2000
questions, wrong, tries = {}, {}, {}  # the last two by visitor


def with_added(store, config):
    """The config, with the added airports next to its own."""
    own = config["airports"]
    added = {code: a for code, a in store.get_meta("added_airports", {}).items() if code not in own}
    return {**config, "airports": {**own, **added}}


def make_question():
    """A question pilots answer without thinking, with new numbers every time. Every answer is a number."""
    runway = random.randint(1, 36)
    other = (runway + 17) % 36 + 1
    base, wind = random.randint(6, 45), random.randint(8, 25)
    return random.choice([
        (f"You are on downwind, heading {other * 10:03d}°. What is the number of the runway you are about to land on?", runway),
        (f"What is the number at the other end of runway {runway:02d}?", other),
        (f"A METAR says BKN{base:03d}. How many feet above the airport is that cloud?", base * 100),
        (f"You land on runway {runway:02d} with the wind from {((runway + 8) % 36 + 1) * 10:03d}° at {wind} kt. How many knots of crosswind is that?", wind),
        ("Your radio has failed. What do you set on the transponder?", 7600),
        ("You have an emergency. What do you set on the transponder?", 7700)])


def ask():
    now = time.time()
    for key in [k for k, (_, until) in list(questions.items()) if until < now]:
        questions.pop(key, None)
    while len(questions) >= QUESTIONS_KEPT:
        questions.pop(next(iter(questions)), None)
    text, answer = make_question()
    key = secrets.token_urlsafe(12)
    questions[key] = (answer, now + QUESTION_LASTS)
    return {"id": key, "text": text}


def limit(seen, visitor, allowed, message):
    """Stop one visitor who has been here too often lately, without affecting the others."""
    now = time.time()
    for who in list(seen):
        if not [t for t in seen.get(who, []) if t > now - QUESTION_LASTS]:
            seen.pop(who, None)
    recent = seen[visitor] = [t for t in seen.get(visitor, []) if t > now - QUESTION_LASTS]
    if len(recent) >= allowed:
        raise ValueError(message)
    return recent


def check_answer(key, answer, visitor=""):
    """Each question can be answered once."""
    mistakes = limit(wrong, visitor, WRONG_ALLOWED, "Too many wrong answers. Try again in 15 minutes.")
    right, until = questions.pop(str(key), (None, 0))
    if until < time.time():
        raise ValueError("That question has expired. Here is a new one.")
    digits = re.sub(r"[^0-9]", "", str(answer))
    if not digits or len(digits) > 9 or int(digits) != right:
        mistakes.append(time.time())
        raise ValueError("That isn't the right answer. Here is a new question.")


def check_code(config, code):
    if not re.fullmatch("[A-Z]{4}", code):
        raise ValueError("Type the airport's four-letter ICAO code, such as ENGM or KJFK.")
    if code in config["airports"]:
        raise ValueError(f"{code} is already in the app.")


def look_up(sources, config, code):
    """The airport's details, if it is in one of the regions and has a control tower."""
    found = sources.airport(code)
    if not found:
        raise ValueError(f"The weather source doesn't know {code}. Check the code.")
    rules = next((name for name, countries in config["regions"].items() if found["country"] in countries.split()), None)
    if not rules:
        raise ValueError(f"{code} is outside Europe, the USA and Australia.")
    if found["tower"] != "T":
        raise ValueError(f"{code} has no control tower listed, so we don't count it as controlled airspace.")
    town = string.capwords(re.sub(r"\(.*|\b(AIRPORT|INTERNATIONAL|INTL)\b", "", found["name"].upper().split("/")[0].replace("_", " ")))
    return {"name": f"{town} {code}".strip(), "lat": found["lat"], "lon": found["lon"], "elev_m": round(found["elev"]), "rules": rules}


def add(store, sources, config, data, visitor=""):
    code = str(data.get("code") or "").strip().upper()
    try:
        check_code(config, code)
        if len(store.get_meta("added_airports", {})) >= config["max_added_airports"]:
            raise ValueError("The app is full: no more airports can be added for now.")
        check_answer(data.get("question"), data.get("answer"), visitor)  # before anything is asked of the weather source
        limit(tries, visitor, TRIES_ALLOWED, "Too many attempts. Try again in 15 minutes.").append(time.time())
        airport = look_up(sources, config, code)
        airport["tz"] = sources.time_zone(airport)
        ZoneInfo(airport["tz"])
        with collect.lock:
            check_code(config, code)  # someone else may just have added it
            if not collect.first_weather(store, sources, code, airport):
                raise ValueError(f"{code} has sent no METARs in the last few days, so it can't be followed.")
            store.set_meta("added_airports", {**store.get_meta("added_airports", {}), code: airport})
            config["airports"] = {**config["airports"], code: airport}
    except OSError:
        raise ValueError("The weather source can't be reached right now. Try again in a few minutes.") from None
    return code


def remove(store, config, code):
    """Stop following an added airport. Its saved weather stays, in case it is added again."""
    with collect.lock:
        added = store.get_meta("added_airports", {})
        if code not in added:
            raise ValueError("Only airports you added can be removed.")
        store.set_meta("added_airports", {k: a for k, a in added.items() if k != code})
        store.set_meta("history", {k: h for k, h in store.get_meta("history", {}).items() if k != code})  # loads the gap if it returns
        config["airports"] = {k: a for k, a in config["airports"].items() if k != code}
