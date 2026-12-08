"""Requests read by code, with no model: layer 1 of the chat.

`read(text, meta, current)` settles what it can of a request -- a field, a
pressure level, a place, a palette, a projection, a colour range or option,
a time -- from the file's own names and labels and gmpas's gazetteer, and
says which words it could not place. With none left over, its script is the
answer and no model is asked; otherwise a model is.

It answers only when every content word is accounted for, and hands on
whenever two readings fit: a wrong answer with no model in the loop is worse
than a hand-off.
"""

from __future__ import annotations

import difflib
import re
from datetime import datetime, timedelta

from gmpas import places

#: Words that carry no meaning of their own in a request for a view.
STOP = set("""a an the of at in on over for to and with me my please can could you i we
want like see show plot draw display map give put let's lets now then instead ok okay
just also same but what about how is it its field view zoom go look into onto change
switch make set use using colour color colors colours palette projection proj
near this that thanks thank hey hi data back meant actually rather""".split())

#: Short forms, said as the words a label uses (whole words only).
ABBREV = {
    "mslp": "mean sea level pressure", "slp": "sea level pressure",
    "t2": "2 metre temperature", "t2m": "2 metre temperature",
    "pbl": "boundary layer", "sst": "sea surface temperature",
    "olr": "outgoing longwave radiation", "pw": "precipitable water",
    "cape": "convective available potential energy",
}
#: Words that mean the same in a field's label.
SAME = {"depth": "height", "meridional": "v", "zonal": "u", "northward": "v",
        "eastward": "u", "temp": "temperature", "precip": "precipitation",
        "rain": "precipitation", "rainfall": "precipitation", "humid": "humidity"}
#: Label words naming a part of a whole: "total precipitation" in MPAS is two
#: fields, so a part is taken only when the request names it.
PART = {"convective", "grid", "scale", "nonconvective", "accumulated"}

PROJ_WORDS = {
    "mercator": "Mercator", "robinson": "Robinson", "orthographic": "Orthographic",
    "mollweide": "Mollweide", "equal earth": "EqualEarth",
    "north polar": "NorthPolarStereo", "south polar": "SouthPolarStereo",
}
#: Palettes said in words, as the page's own names.
CMAP_WORDS = {"red to blue": "RdBu_r", "red blue": "RdBu_r", "blue to red": "RdBu_r",
              "blue red": "RdBu_r"}
#: A palette is named by its short name ("thermal") only beside one of these,
#: so "rain" or "sea ice" stay fields.
PALETTE_SAID = re.compile(r"\b(palette|colou?rs?|colou?r ?map|cmap|scale)\b", re.I)

PRESSURE = re.compile(r"(?<![\w.:])(\d{2,6})\s*(hpa|mb|mbar|pa)?(?![\w.:])"
                      r"(?!\s*(?:m|metres?|meters?|km|k|utc|z|h|hours?|%|e|w|n|s)\b)",
                      re.I)
RANGE = re.compile(r"\b(?:range|from|between|scale)\s+(-?\d+(?:\.\d+)?)\s*"
                   r"(?:to|-|–|and)\s*(-?\d+(?:\.\d+)?)", re.I)
PAST = re.compile(r"\bundo\b|\bback to the (first|previous|last|old)\b|\bas before\b",
                  re.I)
MONTHS = {m.lower(): i + 1 for i, m in enumerate(
    "January February March April May June July August September October "
    "November December".split())}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "a": 1, "an": 1}
RELATIVE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|a|an)\s+(hours?|steps?|years?|months?|days?)\s+"
    r"(later|earlier|before|after|on)\b"
    r"|\b(next|previous)\s+(hour|step|month|year|day)\b"
    r"|\bback\s+(one|a)\s+step\b")
ENDS = {"first": "0", "last": "-1", "latest": "-1", "final": "-1"}
TIME_WORDS = ("step", "time step", "time", "hour", "half hour", "month", "image",
              "day", "year", "record", "file")


class HandOn(Exception):
    """The request is not one code can answer alone; the reason is said."""


def _norm(s: str) -> str:
    s = s.lower().replace("_", " ")
    s = re.sub(r"\[.*?\]", "", s)                      # units in a label
    s = re.sub(r"\bmeters?\b|\bmetres\b", "metre", s)
    s = re.sub(r"\b(\d+)\s*m\b", r"\1 metre", s)
    s = re.sub(r"\bdew point\b", "dewpoint", s)
    s = re.sub(r"\blong wave\b", "longwave", s)
    s = re.sub(r"[^a-z0-9. ]+", " ", s).replace(". ", " ")
    return re.sub(r"\s+", " ", s).strip(" .")


def _words(s: str) -> list[str]:
    out = []
    for w in s.split():
        out += ABBREV.get(w, w).split()
    return [SAME.get(w, w) for w in out]


def _has(word: str, label: list[str]) -> bool:
    return any(w == word or (len(word) > 3 and
               difflib.SequenceMatcher(None, word, w).ratio() >= 0.8) for w in label)


def best_field(span: str, meta: dict, only=None) -> str | None:
    """The one field whose name is `span`, or whose label holds every word of
    it; None when no field does or more than one does."""
    want = _words(span)
    exact, holding = [], []
    for v in meta.get("variables", []):
        if only and not only(v):
            continue
        name, label = _norm(v["name"]), _words(_norm(v.get("label", "")))
        if span == name or want == label:
            exact.append(v["name"])
        elif label and all(_has(w, label) for w in want):
            if not (PART & set(label)) or PART & set(want):
                holding.append(v["name"])
    if len(exact) == 1:
        return exact[0]
    if not exact and len(holding) == 1:
        return holding[0]
    return None


def _current(current: str, key: str) -> str | None:
    m = re.search(rf"^{key}\s*=\s*(\S.*?)\s*$", current or "", re.M)
    return m[1] if m else None


def _times(labels) -> list[datetime] | None:
    try:
        return [datetime.strptime(lab[:16], "%Y-%m-%d %H:%M") for lab in labels]
    except ValueError:
        return None


class _Request:
    """One request's words, and which of them have been placed."""

    def __init__(self, text: str, meta: dict, current: str):
        self.raw, self.meta, self.current = text, meta, current
        self.lower = text.lower()
        self.words = _norm(text.replace(":", "")).split()
        self.used: set[int] = set()
        self.variables = {v["name"]: v for v in meta.get("variables", [])}
        self.lines: dict[str, str] = {}
        self.calls: list[str] = []

    def take(self, phrase: str) -> bool:
        """Mark `phrase` placed, where it stands in the request unplaced."""
        n = phrase.split()
        for i in range(len(self.words) - len(n) + 1):
            span = set(range(i, i + len(n)))
            if self.words[i:i + len(n)] == n and not self.used & span:
                self.used |= span
                return True
        return False

    def free(self) -> list[int]:
        return [i for i, w in enumerate(self.words) if i not in self.used and w not in STOP]


def read(text: str, meta: dict, current: str = "") -> dict:
    """{"script": the script when every content word was placed, else None;
    "settled": {"lines", "calls"} it did place; "leftover": the words it
    could not place; "why": why it stopped short, when it did}."""
    req = _Request(text, meta, current)
    out = {"script": None, "settled": {"lines": req.lines, "calls": req.calls},
           "leftover": [], "why": ""}
    try:
        if PAST.search(text):
            raise HandOn("a past view: needs the history")
        span = _range(req)
        _place(req)
        _look(req)
        year = _time(req)
        level = _level(req, span, year)
        field, base, level = _field(req, level)
        field = _at_level(req, field, base, level)
        if span and (base or _current(current, "var")):
            v = req.variables.get(base or _current(current, "var") or "", {})
            req.take(_norm(v.get("units", "")) or "\0")   # "range 295 to 305 K"
        if field:
            rest = dict(req.lines)
            req.lines.clear()
            req.lines.update({"var": field, **rest})
    except HandOn as exc:
        out["why"] = str(exc)
        return out
    out["leftover"] = [req.words[i] for i in req.free()]
    if not out["leftover"] and (req.lines or req.calls):
        out["script"] = "\n".join([f"{k} = {v}".rstrip() for k, v in req.lines.items()]
                                  + req.calls) + "\n"
    return out


def _range(req: _Request):
    m = RANGE.search(req.raw)
    if m:
        req.lines["vmin"], req.lines["vmax"] = m[1], m[2]
        req.take(m[0].split()[0].lower()), req.take(_norm(m[1])), req.take(_norm(m[2]))
        req.take("to") or req.take("and")
    return m


def _place(req: _Request):
    found = places.find(req.raw)
    if not found:
        return
    if len(found) > 1 or len(found[0][1]) > 1:
        raise HandOn("two places, or one name for two")
    name = found[0][0]
    req.calls.append(f'view(region="{name}")')
    req.take(_norm(name)), req.take("region")


def _look(req: _Request):
    """Projection, palette and colour options."""
    meta = req.meta
    for said, proj in PROJ_WORDS.items():
        if req.take(said) and proj in meta.get("projections", []):
            req.lines["proj"] = proj
            req.take("stereographic"), req.take("view"), req.take("globe")
    for said, cmap in CMAP_WORDS.items():
        if req.take(said) and cmap in meta.get("cmaps", []):
            req.lines["cmap"] = cmap
    palette = PALETTE_SAID.search(req.raw)
    cmaps = meta.get("cmaps", [])
    for cmap in cmaps:
        short = cmap.split(".")[-1].lower()
        unique = sum(c.split(".")[-1].lower() == short for c in cmaps) == 1
        if req.take(_norm(cmap)) or (palette and unique and req.take(short)):
            req.lines["cmap"] = cmap
    if req.take("reverse") or req.take("reversed") or req.take("flip"):
        req.lines["reverse"] = "true"
    if req.take("log scale") or req.take("log"):
        req.lines["norm"] = "log"
        req.take("scale")


def _time(req: _Request) -> int | None:
    """A time: a label named by its parts, an end of the run, or a step from
    the one on screen. Returns the year named, which is not a level."""
    when = _times(req.meta.get("labels", [])) if req.meta.get("labels") else None
    want = _time_parts(req.lower)
    if want:
        if not when:
            raise HandOn("time without readable labels")
        hits = [i for i, d in enumerate(when)
                if all(getattr(d, k) == v for k, v in want.items())]
        if len(hits) != 1:
            raise HandOn(f"time {want}: {len(hits)} steps")
        req.lines["time"] = str(hits[0])
        for w in ("utc", "z", "noon", "midnight", *MONTHS):
            req.take(w)
        for w in re.findall(r"\d+(?:st|nd|rd|th)?", _norm(req.lower.replace(":", ""))):
            req.take(w)
    for end, step in ENDS.items():
        if req.take(end):
            req.lines["time"] = step
            for u in TIME_WORDS:
                req.take(u)
            req.take("in")
            for u in TIME_WORDS:
                req.take(u)
    rel = RELATIVE.search(req.lower)
    if rel:
        req.lines["time"] = str(_step_from(rel, when, _current(req.current, "time")))
        for w in rel[0].split():
            req.take(_norm(w))
    return want.get("year")


def _time_parts(t: str) -> dict:
    want = {}
    if (c := re.search(r"\b(\d{1,2}):(\d{2})\b", t)):
        want["hour"], want["minute"] = int(c[1]), int(c[2])
    elif (c := re.search(r"\b(\d{1,2})\s*(?:utc|z)\b", t)):
        want["hour"], want["minute"] = int(c[1]), 0
    elif "noon" in t:
        want["hour"], want["minute"] = 12, 0
    elif "midnight" in t:
        want["hour"], want["minute"] = 0, 0
    if (c := re.search(r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b|\b(\d{1,2})\s+(?=" +
                       "|".join(MONTHS) + r")", t)):
        want["day"] = int(c[1] or c[2])
    for name, num in MONTHS.items():
        if re.search(rf"\b{name}\b", t):
            want["month"] = num
    if (c := re.search(r"\b(1[89]\d\d|20\d\d)\b", t)):
        want["year"] = int(c[1])
    return want


def _step_from(rel, when, now) -> int:
    if now is None or not when:
        raise HandOn("relative time without a current step")
    i = int(now) % len(when)
    if rel[6]:
        n, unit, sign = 1, "step", -1
    elif rel[4]:
        n, unit, sign = 1, rel[5], (1 if rel[4] == "next" else -1)
    else:
        n = int(rel[1]) if rel[1].isdigit() else NUMBERS[rel[1]]
        unit = rel[2].rstrip("s")
        sign = 1 if rel[3] in ("later", "after", "on") else -1
    if unit == "step":
        j = i + sign * n
    else:
        if unit in ("hour", "day"):
            target = when[i] + sign * timedelta(**{unit + "s": n})
        elif unit == "year":
            target = when[i].replace(year=when[i].year + sign * n)
        else:
            k = when[i].month - 1 + sign * n
            target = when[i].replace(year=when[i].year + k // 12, month=k % 12 + 1)
        j = when.index(target) if target in when else None
    if j is None or not 0 <= j < len(when):
        raise HandOn("relative time outside the run")
    return j


def _level(req: _Request, span, year) -> float | None:
    """A pressure in hPa: with a unit, or a bare number that is one of the
    file's levels or part of a field's name."""
    leveled = [v for v in req.variables.values() if v.get("level_values")]
    for p in PRESSURE.finditer(req.raw):
        if (span and p[1] in (span[1], span[2])) or (year and p[1] == str(year)):
            continue
        hpa = float(p[1]) / (100 if (p[2] or "").lower() == "pa" else 1)
        in_file = any(hpa in [x / 100 if (v.get("level_units") or "").lower() == "pa"
                              else x for x in v["level_values"]] for v in leveled)
        named = any(re.search(rf"\b{int(hpa)}\s*hpa\b",
                              v["name"].lower() + " " + v.get("label", "").lower())
                    for v in req.variables.values())
        if not p[2] and not (in_file or named):
            continue
        req.take(_norm(p[1])), req.take((p[2] or "").lower())
        return hpa
    return None


def _wind_pairs(req: _Request, level) -> list[tuple[str, str]]:
    def comp(v, which):
        lab = _norm(v.get("label", ""))
        return "wind" in lab and re.search(which, lab)
    on_levels = level is not None
    return [(u, w) for u, a in req.variables.items()
            if comp(a, r"\b(u (wind )?component|zonal|eastward)\b")
            and bool(a.get("level_values")) == on_levels
            for w, b in req.variables.items()
            if comp(b, r"\b(v (wind )?component|meridional|northward)\b")
            and bool(b.get("level_values")) == on_levels]


def _field(req: _Request, level):
    """(the field's expression, the field it reads, the level still to pick)."""
    if req.take("wind speed") or (req.take("how fast") and req.take("wind")):
        pairs = _wind_pairs(req, level)
        if req.take("10 metre") or req.take("surface"):
            pairs = [p for p in pairs if "10" in p[0]]
        if len(pairs) != 1:
            raise HandOn(f"wind components: {pairs}")
        return f"hypot({pairs[0][0]}, {pairs[0][1]})", pairs[0][0], level
    free = req.free()
    only = (lambda v: bool(v.get("level_values"))) if level is not None else None
    per_level = None
    if level is not None:                      # a field written per level: t_850hPa
        number = str(int(level))

        def per_level(v):
            return re.findall(r"\d+", v["name"]) == [number]
    for size in range(min(6, len(free)), 0, -1):
        for k in range(len(free) - size + 1):
            idx = free[k:k + size]
            if idx != list(range(idx[0], idx[0] + size)):
                continue                           # not a run of adjacent words
            span = " ".join(req.words[i] for i in idx)
            name, rest = best_field(span, req.meta, only), level
            if name is None and per_level:
                name, rest = best_field(span, req.meta, per_level), None
            if name:
                req.used.update(idx)
                return name, name, rest
    return None, None, level


def _at_level(req: _Request, field, base, level):
    if level is None:
        return field
    base = base or _current(req.current, "var")
    v = req.variables.get(base or "")
    if not v or not v.get("level_values"):
        raise HandOn("a level for a field without levels")
    wanted = level * 100 if (v.get("level_units") or "").lower() == "pa" else level
    if wanted not in v["level_values"]:
        raise HandOn("the level is not one of the file's")
    pick = f".sel({v['dim']}={wanted:g})"
    req.lines["level"] = ""
    if field and field.startswith("hypot("):
        u, w = field[6:-1].split(", ")
        return f"hypot({u}{pick}, {w}{pick})"
    return (field or base) + pick
