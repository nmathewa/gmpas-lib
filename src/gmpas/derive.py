"""The *derive* box: a small, fixed expression grammar over real field names.

Shared by `viewer.Viewer` (MPAS) and the lat/lon viewer served on the same page,
so an expression means the same thing in both.

Deliberately not eval()/exec(): the expression is untrusted input, reachable
over the network once --host 0.0.0.0 is in play for an HPC tunnel. Each form
below is matched whole and mapped to one specific numpy op; operands never
nest.

    a + b, a - b, a * b, a / b    either side may be a number: q * 1000, t2m - 273.15
    hypot(a, b)                   vector magnitude
    diff(a)                       this step minus the previous one
    a                             a field, matched case-insensitively (Q finds q)

A field may also be one reduced over time, written as xarray writes it:

    sst.sel(month=12).mean('time')          every December, averaged
    sst.sel(time='2012').max('time')        the largest value in 2012
    sst - sst.sel(season='DJF').mean('time')    an anomaly
    hypot(u10, v10).sel(hour=6).mean('time')    the mean of a derived field

Steps are picked by `.sel(time='2012-12')` (a date, as far as it is given),
`.sel(time=slice('2012-12', '2013-02'))` (both ends included),
`.isel(time=slice(0, 12))` (by number, the end left out) and by calendar field
-- `.sel(month=12)`, `.sel(year=2012)`, `.sel(season='DJF')`, `.sel(hour=6)`
(the hour of the step's own time label, as the file gives it) -- which are this
grammar's own shorthand, not xarray. A season is its calendar months, as in
xarray: DJF of 2012 is January, February and December 2012. The reduction is
`mean`, `max` or `min` over `'time'`: each step counts once, and a cell that
is missing in a step is left out of that cell's result (xarray's `skipna`).
A derived field -- `hypot(a, b)`, `(a - b)`, a MetPy calculation -- is
computed at each picked step and then reduced, as xarray would: the mean
wind speed, not the speed of the mean wind.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable

import numpy as np

_NAME = r"\w+"
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
# a number is tried first so `1e-5` is one operand, not `1e` minus `5`; a name
# that merely starts with a digit (`2m_temp`) falls back to the second branch
# a field reduced over time: a name -- or a call or bracket around a derived
# expression -- then .sel()/.isel() picks, then the reduction; one bracket may
# sit inside another (slice(...), mpcalc.f(a, b))
REDUCTIONS = ("mean", "max", "min")
_BRACKET = r"\((?:[^()]|\([^()]*\))*\)"
_TERM = (rf"(?:(?:{_NAME}\.)*{_NAME}{_BRACKET}|{_BRACKET}|{_NAME})"
         rf"(?:\.(?:sel|isel|{'|'.join(REDUCTIONS)}){_BRACKET})+")
_FIELD = rf"(?:{_TERM}|{_NAME})"
_OPERAND = rf"(?:{_NUM}|{_TERM}|{_NAME})"

_BARE = re.compile(rf"^\s*({_FIELD})\s*$")
_DIFF = re.compile(rf"^\s*diff\(\s*({_NAME})\s*\)\s*$")
_HYPOT = re.compile(rf"^\s*hypot\(\s*({_FIELD})\s*,\s*({_FIELD})\s*\)\s*$")
_BINARY = re.compile(rf"^\s*({_OPERAND})\s*([+\-*/])\s*({_OPERAND})\s*$")
_METPY = re.compile(rf"^\s*(?:mpcalc\.|metpy\.calc\.)?(\w+)"
                    rf"\(\s*({_NAME}(?:\s*,\s*{_NAME})*)\s*\)\s*$")

#: The MetPy calculations an expression may call, with what each argument
#: is. MetPy computes them, with units; gmpas only reads the fields. An
#: argument that is a pressure may be the level axis itself (`plev`).
METPY = {
    "wind_speed": ("u", "v"),
    "wind_direction": ("u", "v"),
    "dewpoint_from_relative_humidity": ("temperature", "relative_humidity"),
    "relative_humidity_from_dewpoint": ("temperature", "dewpoint"),
    "potential_temperature": ("pressure", "temperature"),
    "equivalent_potential_temperature": ("pressure", "temperature", "dewpoint"),
    "moist_static_energy": ("height", "temperature", "specific_humidity"),
    "specific_humidity_from_dewpoint": ("pressure", "dewpoint"),
    "saturation_vapor_pressure": ("temperature",),
    "geopotential_to_height": ("geopotential",),
    "heat_index": ("temperature", "relative_humidity"),
}
#: The longest expression taken, in characters.
MAX_EXPR = 500
_OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}

FORMS = ("a + b, a - b, a * b, a / b (either side may be a number), "
         "hypot(a, b), diff(a), or a MetPy calculation: mpcalc.wind_speed(u, v)")


def resolve(name: str, names: Iterable[str]) -> str | None:
    """`name` as the file spells it: exact, else its one case-insensitive match.

    ERA5 names its fields `q`, `t`, `u`; people type `Q`. Two fields that
    differ only in case (`q` and `Q` in one file) make a loose match
    ambiguous, and then only the exact spelling is accepted.
    """
    names = list(names)
    if name in names:
        return name
    hits = [n for n in names if n.lower() == name.lower()]
    return hits[0] if len(hits) == 1 else None


def parse(expr: str, names: Iterable[str]) -> tuple:
    """The expression as a plan: ``(form, *operands)``, with each field
    operand spelled as the file spells it and each number a float.

    Raises KeyError, naming what was not understood.
    """
    try:
        return _parse(expr, names)
    except (MemoryError, RecursionError):
        # Python's parser gives up on deep nesting with these: the
        # expression is what is wrong, so it is said as one
        raise KeyError(f"{expr[:40]!r}...: nested too deeply to read") from None


#: past this many fields, an unknown name lists the closest and this many more
LIST_FIELDS = 20


def unknown(token: str, names: Iterable[str]) -> str:
    """A name that is not a field, said with the names that are: the closest
    ones first, then the file's fields -- all of them for a small file, the
    first LIST_FIELDS and a count for a big one."""
    import difflib

    names = sorted(set(names), key=str.lower)
    lower = {n.lower(): n for n in names}
    close = [lower[m] for m in difflib.get_close_matches(token.lower(), list(lower),
                                                        n=3, cutoff=0.6)]
    out = f"{token!r} is not a variable in this file"
    out += f"; did you mean {' or '.join(close)}?" if close else "."
    if not names:
        return out
    if len(names) <= LIST_FIELDS:
        return out + f" Its fields: {', '.join(names)}"
    shown = ", ".join(names[:LIST_FIELDS])
    return out + f" Its {len(names)} fields include: {shown}, ..."


def _parse(expr: str, names: Iterable[str]) -> tuple:
    # the patterns backtrack on a long run of digits, and the expression
    # comes from a request: past this it is refused before it is matched
    if len(expr) > MAX_EXPR:
        raise KeyError(f"an expression is at most {MAX_EXPR} characters")
    names = list(names)

    def field(token: str):
        if "(" in token:
            return reduced(token, names)
        real = resolve(token, names)
        if real is None:
            raise KeyError(unknown(token, names))
        return real

    def operand(token: str):
        if "(" in token:
            return reduced(token, names)
        real = resolve(token, names)
        if real is not None:
            return real
        try:
            return float(token)
        except ValueError:
            raise KeyError(unknown(token, names)) from None

    if m := _BARE.match(expr):
        return ("field", field(m.group(1)))
    if m := _DIFF.match(expr):
        return ("diff", field(m.group(1)))
    if m := _HYPOT.match(expr):
        return ("hypot", field(m.group(1)), field(m.group(2)))
    if (m := _METPY.match(expr)) and m.group(1) not in ("hypot", "diff"):
        return metpy_plan(m.group(1), [a.strip() for a in m.group(2).split(",")], names)
    if m := _BINARY.match(expr):
        a, op, b = operand(m.group(1)), m.group(2), operand(m.group(3))
        if isinstance(a, float) and isinstance(b, float):
            raise KeyError(f"{expr!r} names no variable")
        return ("binary", op, a, b)
    raise KeyError(f"{expr!r} is not a known variable, and not a recognised "
                   f"derived expression ({FORMS})")


def metpy_plan(func: str, args: list[str], names: list[str]) -> tuple:
    """("metpy", function, arguments): each argument a field of the file, or
    ("axis", name) for a pressure given as the level axis. Raises KeyError."""
    roles = METPY.get(func)
    if roles is None:
        raise KeyError(f"{func}() is not a calculation here; the MetPy ones are "
                       f"{', '.join(sorted(METPY))}")
    if len(args) != len(roles):
        raise KeyError(f"mpcalc.{func}() takes {len(roles)}: {', '.join(roles)}")
    out = []
    for arg, role in zip(args, roles, strict=True):
        real = resolve(arg, names)
        if real is not None:
            out.append(real)
        elif role == "pressure":
            out.append(("axis", arg))          # the level axis: checked when read
        else:
            raise KeyError(unknown(arg, names))
    return ("metpy", func, tuple(out))


def evaluate(plan: tuple, time: int, read: Callable[[str, int], np.ndarray],
             reduce: Callable[[tuple], np.ndarray] | None = None,
             about: Callable | None = None) -> np.ndarray:
    """Run a plan from `parse`. `read(name, step)` returns one real field;
    `reduce(term)` returns a field reduced over time (see `reduced`), which
    does not depend on the step. `about(name)` gives a field's units, and
    `about(("axis", name))` the level axis's value and units at the level
    read; a MetPy calculation needs them."""
    def get(what):
        if isinstance(what, str):
            return read(what, time)
        if isinstance(what, tuple):
            if reduce is None:
                raise KeyError(f"{what[4]}: this file does not offer fields "
                               f"reduced over time")
            return reduce(what)
        return what

    form = plan[0]
    if form == "field":
        return get(plan[1])
    if form == "diff":
        cur = read(plan[1], time)
        if time == 0:
            return np.full_like(cur, np.nan)   # no previous step to diff against
        return cur - read(plan[1], time - 1)
    if form == "hypot":
        return np.hypot(get(plan[1]), get(plan[2]))
    if form == "metpy":
        return calculate(plan[1], plan[2], get, about)[0]
    _, op, a, b = plan
    return _OPS[op](get(a), get(b))


#: What each kind of argument must measure, as pint writes dimensions.
_DIMENSION = {"u": "[length] / [time]", "v": "[length] / [time]",
              "temperature": "[temperature]", "dewpoint": "[temperature]",
              "pressure": "[mass] / [length] / [time] ** 2", "height": "[length]",
              "geopotential": "[length] ** 2 / [time] ** 2",
              "relative_humidity": "", "specific_humidity": ""}


#: What a MetPy calculation without MetPy installed is told.
METPY_MISSING = 'MetPy calculations need MetPy: pip install "gmpas[calc]"'


def _metpy():
    """(metpy.calc, metpy.units.units), or KeyError naming the extra."""
    try:
        import metpy.calc as mpcalc
        from metpy.units import units
    except ModuleNotFoundError:
        raise KeyError(METPY_MISSING) from None
    return mpcalc, units


def check_units(plan: tuple, units_of: Callable) -> None:
    """That each argument of a MetPy calculation measures what it is for --
    a temperature in K or degC, a relative humidity as a fraction or percent
    -- before anything is read. `units_of(arg)` gives an argument's units
    ("" when unknown). Raises KeyError naming the argument and its units."""
    if plan[0] != "metpy":
        return
    _, units = _metpy()

    func, args = plan[1], plan[2]
    for arg, role in zip(args, METPY[func], strict=True):
        name = arg[1] if isinstance(arg, tuple) else arg
        unit = units_of(arg)
        if not unit:
            raise KeyError(f"mpcalc.{func}(): {name} has no units, in the file or in "
                           f"the models' tables")
        try:
            dims = units.Quantity(1.0, unit).dimensionality
        except Exception:
            raise KeyError(f"mpcalc.{func}(): {name}'s units, {unit!r}, are not units "
                           f"MetPy reads") from None
        want = units.Quantity(1.0, "1").dimensionality if not _DIMENSION[role] else \
            units.get_dimensionality(_DIMENSION[role])
        if dims != want:
            what = "a fraction or a percentage" if not _DIMENSION[role] else \
                f"a {role.replace('_', ' ')}"
            raise KeyError(f"mpcalc.{func}(): the {role.replace('_', ' ')} is {name}, "
                           f"in {unit}, which is not {what}")


def calculate(func: str, args: tuple, get: Callable, about: Callable | None):
    """MetPy's `func` of the arguments, with units: (values, units of the
    result). A field with no units known -- not in the file, not in the
    models' tables (gmpas.variables) -- is refused, naming it."""
    if about is None:
        raise KeyError(f"mpcalc.{func}() needs the fields' units, which this view "
                       f"cannot give")
    mpcalc, units = _metpy()
    given = []
    for arg in args:
        if isinstance(arg, tuple):
            value, unit = about(arg)
            given.append(units.Quantity(value, unit))
            continue
        unit = about(arg)
        if not unit:
            raise KeyError(f"{arg} has no units, in the file or in the models' tables, "
                           f"so mpcalc.{func}() cannot use it")
        try:
            given.append(units.Quantity(np.asarray(get(arg), dtype=np.float64), unit))
        except Exception:
            raise KeyError(f"{arg}'s units, {unit!r}, are not units MetPy reads") from None
    try:
        out = getattr(mpcalc, func)(*given)
    except Exception as exc:
        raise KeyError(f"mpcalc.{func}(): {exc}") from None
    return np.asarray(out.magnitude, dtype=np.float64), f"{out.units:~}"


def terms(plan: tuple) -> list[tuple]:
    """The fields reduced over time that a plan uses."""
    if plan[0] == "metpy":
        return []                        # its arguments are fields and the level axis
    return [part for part in plan[1:] if isinstance(part, tuple)]


def fields(plan: tuple) -> list[str]:
    """The file's fields a plan without reductions reads, each once."""
    parts = plan[2] if plan[0] == "metpy" else plan[1:]
    out = []
    for part in parts:
        if isinstance(part, str) and part not in _OPS and part not in out:
            out.append(part)
    return out


def derived(term: tuple) -> bool:
    """Whether a term reduces a derived expression, not a field of the file:
    its field is then the expression's plan."""
    return isinstance(term[1], tuple)


def _spelt(plan: tuple) -> str:
    """A plan without reductions in one spelling, ready for a pick after it."""
    def num(v):
        return f"{v:g}" if isinstance(v, float) else v
    if plan[0] == "hypot":
        return f"hypot({plan[1]}, {plan[2]})"
    if plan[0] == "metpy":
        args = ", ".join(a[1] if isinstance(a, tuple) else a for a in plan[2])
        return f"mpcalc.{plan[1]}({args})"
    _, op, a, b = plan
    return f"({num(a)} {op} {num(b)})"


# ------------------------------------------------------ a field over time

_SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
_DATE = re.compile(r"^(\d{1,5})-(\d{1,2})-(\d{1,2})"
                   r"(?:[ T](\d{1,2})(?::(\d{1,2})(?::(\d{1,2}))?)?)?$")
_KEY = re.compile(r"^(\d{1,5})(?:-(\d{1,2})(?:-(\d{1,2})"
                  r"(?:[ T](\d{1,2})(?::(\d{1,2})(?::(\d{1,2}))?)?)?)?)?$")


def _value(node):
    """A pick's value as written: a number, text, a list of them, a slice."""
    if isinstance(node, ast.Constant) and (node.value is None
                                           or type(node.value) in (int, str)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
        return -node.operand.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return tuple(_value(e) for e in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "slice" and not node.keywords and 1 <= len(node.args) <= 3:
        parts = [_value(a) for a in node.args]
        if len(parts) == 1:
            parts = [None, parts[0]]
        return ("slice", *parts)
    raise KeyError("a pick takes a number, a date in quotes, a list or a slice")


def _spell(value) -> str:
    if isinstance(value, tuple) and value[:1] == ("slice",):
        return f"slice({', '.join(repr(v) for v in value[1:])})"
    if isinstance(value, tuple):
        return f"[{', '.join(repr(v) for v in value)}]"
    return repr(value)


def reduced(text: str, names: Iterable[str]) -> tuple:
    """`sst.sel(month=12).mean('time')` as ("reduced", field, how, picks, text):
    the field as the file spells it, the picks in the order written, and the
    text in one spelling, so equal terms are equal. Raises KeyError."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        raise KeyError(f"{text!r} is not understood") from None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in REDUCTIONS):
        raise KeyError(f"{text!r}: several time steps are picked and not reduced; "
                       f"end with .mean('time'), .max('time') or .min('time')")
    how = node.func.attr
    over = [_value(a) for a in node.args] + [_value(k.value) for k in node.keywords
                                             if k.arg == "dim"]
    if over != ["time"] or any(k.arg != "dim" for k in node.keywords):
        raise KeyError(f".{how}() reduces over time and says so: .{how}('time')")
    picks, chain = [], node.func.value
    while isinstance(chain, ast.Call) and isinstance(chain.func, ast.Attribute) \
            and ast.unparse(chain.func.value) not in ("mpcalc", "metpy.calc"):
        kind = chain.func.attr
        if kind in REDUCTIONS:
            raise KeyError(f"{text!r}: a field is reduced over time once")
        if kind not in ("sel", "isel") or chain.args:
            raise KeyError(f".{kind}() is not understood before .{how}('time')")
        here = []
        for kw in chain.keywords:
            value = _value(kw.value)
            _check(kind, kw.arg, value)
            if kw.arg == "season":
                value = value.upper()
            here.append((kind, kw.arg, value))
        picks = here + picks
        chain = chain.func.value
    if isinstance(chain, ast.Name):
        name = resolve(chain.id, names)
        if name is None:
            raise KeyError(unknown(chain.id, names))
        base = name
    else:
        name = _inner(ast.unparse(chain), names, text)
        base = name[1] if name[0] == "field" else _spelt(name)
        name = name[1] if name[0] == "field" else name
    seen = [(kind, key) for kind, key, _ in picks]
    if len(seen) != len(set(seen)):
        raise KeyError(f"{text!r}: one pick is written twice")
    spelt = base + "".join(f".{kind}({key}={_spell(value)})" for kind, key, value in picks)
    return ("reduced", name, how, tuple(picks), f"{spelt}.{how}('time')")


def _inner(expr: str, names: list, text: str) -> tuple:
    """The derived expression a term reduces, as a plan: computed at each
    picked step, then reduced. One that already reduces, or that needs the
    step before (diff), is refused."""
    try:
        plan = _parse(expr, names)
    except KeyError as exc:
        if "picked and not reduced" not in exc.args[0]:
            raise
        raise KeyError(f"{text!r}: a field reduced over time picks its steps after "
                       f"the expression: hypot(u, v).sel(hour=6).mean('time')") from None
    if terms(plan):
        raise KeyError(f"{text!r}: a field is reduced over time once")
    if plan[0] == "diff":
        raise KeyError(f"{text!r}: diff() is not reduced over time; reduce the "
                       f"field, then take differences")
    return plan


def _check(kind: str, key: str, value) -> None:
    """Refuse a pick that cannot mean anything, by name."""
    def whole(v):
        return type(v) is int

    def piece(v, ok):
        return v is None or ok(v)

    sliced = isinstance(value, tuple) and value[:1] == ("slice",)
    if (kind, key) == ("isel", "time"):
        if whole(value) or (sliced and all(piece(v, whole) for v in value[1:])):
            return
        raise KeyError(".isel(time=) takes a step number or slice(first, end)")
    if (kind, key) == ("sel", "time"):
        def date(v):
            return isinstance(v, str) and bool(_KEY.match(v.strip()))
        if date(value) or (sliced and len(value) == 3
                           and all(piece(v, date) for v in value[1:])):
            return
        raise KeyError(".sel(time=) takes a date such as '2012-12', or "
                       "slice('2012-12', '2013-02')")
    many = value if isinstance(value, tuple) and not sliced else (value,)
    if (kind, key) == ("sel", "month") and many and all(
            whole(v) and 1 <= v <= 12 for v in many):
        return
    if (kind, key) == ("sel", "year") and many and all(whole(v) for v in many):
        return
    if (kind, key) == ("sel", "hour") and many and all(
            whole(v) and 0 <= v <= 23 for v in many):
        return
    if (kind, key) == ("sel", "season") and isinstance(value, str) \
            and value.upper() in _SEASONS:
        return
    if (kind, key) in (("sel", "month"), ("sel", "year"), ("sel", "season"),
                       ("sel", "hour")):
        raise KeyError(f".sel({key}=) takes "
                       + {"month": "1 to 12, or a list of them",
                          "year": "a year, or a list of them",
                          "season": "DJF, MAM, JJA or SON",
                          "hour": "0 to 23, or a list of them"}[key])
    raise KeyError(f".{kind}({key}=) is not a way to pick time steps; time, month, "
                   f"year, season and hour are")


def _dated(labels: list[str]) -> list[tuple]:
    """Each label as (year, month, day, hour, minute, second), or KeyError when
    the steps carry no dates of their own."""
    out = []
    for label in labels:
        hit = _DATE.match(label)
        if not hit:
            raise KeyError(f"this file's time steps carry no dates (one is "
                           f"labelled {label!r}); pick them by number: "
                           f".isel(time=slice(0, 12))")
        out.append(tuple(int(v) if v is not None else 0 for v in hit.groups()))
    return out


def _key(text: str) -> tuple:
    return tuple(int(v) for v in _KEY.match(text.strip()).groups() if v is not None)


def steps_for(picks, labels: list[str]) -> list[int]:
    """The steps a term's picks select, in step order. A date matches as far
    as it is given -- '2012-1' is January 2012 -- as xarray matches one.
    Raises KeyError when the steps have no dates to match, when nothing is
    picked, or when two picked steps carry one label."""
    steps = list(range(len(labels)))
    dates = None
    for kind, key, value in picks:
        sliced = isinstance(value, tuple) and value[:1] == ("slice",)
        if kind == "isel":
            if sliced:
                steps = steps[slice(*value[1:])]
            elif -len(steps) <= value < len(steps):
                steps = [steps[value]]
            else:
                raise KeyError(f"step {value} is outside this file's {len(steps)} step(s)")
            continue
        dates = dates if dates is not None else _dated(labels)
        if key == "time" and sliced:
            first, last = (None if v is None else _key(v) for v in value[1:])
            steps = [s for s in steps
                     if (first is None or dates[s][:len(first)] >= first)
                     and (last is None or dates[s][:len(last)] <= last)]
        elif key == "time":
            want = _key(value)
            steps = [s for s in steps if dates[s][:len(want)] == want]
        else:
            many = value if isinstance(value, tuple) else (value,)
            if key == "season":
                many, key = _SEASONS[value.upper()], "month"
            at = {"year": 0, "month": 1, "hour": 3}[key]
            steps = [s for s in steps if dates[s][at] in many]
    if not steps:
        raise KeyError("no time step matches " + "".join(
            f".{kind}({key}={_spell(value)})" for kind, key, value in picks))
    names = [labels[s] for s in steps]
    if len(set(names)) != len(names):
        twice = next(n for n in names if names.count(n) > 1)
        raise KeyError(f"two of the picked steps are both labelled {twice!r}; "
                       f"counting one time twice would be wrong")
    return steps


def accumulate(how: str, fields) -> np.ndarray:
    """`fields`, one float64 array per step, reduced cell by cell in step
    order: the mean of the steps that have a value, or their largest or
    smallest. A cell with no value in any step is NaN."""
    total = count = best = None
    for field in fields:
        field = np.asarray(field, dtype=np.float64)
        if how == "mean":
            have = np.isfinite(field)
            if total is None:
                total, count = np.zeros(field.shape), np.zeros(field.shape, np.int64)
            total[have] += field[have]
            count += have
        else:
            pick = np.fmax if how == "max" else np.fmin
            best = field.copy() if best is None else pick(best, field)
    if how == "mean":
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / count, np.nan)
    return best
