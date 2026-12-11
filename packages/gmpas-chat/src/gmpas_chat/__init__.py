"""A view asked for in plain words, written as a script by a model.

The gmpas_chat add-on, behind `pip install "gmpas[chat]"`; the core viewer
reaches it through gmpas._addons and shows no chat panel without it.

    "wind speed at the third level over the Maritime Continent, in Mercator"

becomes

    var    = hypot(u, v)
    level  = 2
    proj   = Mercator
    region = 90, 150, -15, 15

The model is the one named in a small file (see `config_path`): an Ollama
server by default, or any server that speaks the OpenAI chat API (vLLM,
llama.cpp, LM Studio, a hosted one), or Anthropic's API. gmpas ships no model
and talks to no server but that one, over plain HTTP: every provider is one
request built by `_request` and one answer read by `_answer`, so chat needs no
client package and nothing beyond the standard library.

The model is told what the open file holds and which keys a script may set,
and is asked for script lines and nothing else. Its reply is text, and it is
treated as text: `gmpas.script` parses it and checks it against the file, so
the worst a wrong reply can do is name a setting that is refused. One refusal
is sent back for a second try. Nothing the model writes is ever evaluated.

The configuration is `key = value` lines, as a script is:

    url   = http://127.0.0.1:11434
    model = qwen2.5-coder:7b

`provider` is `ollama` (the default), `openai` -- `url` is then the API's base,
such as http://127.0.0.1:8000/v1 -- or `anthropic`, whose `url` may be left
out. `key` (sent as the server expects it), `timeout` (seconds) and `log` are
optional; with no `key`, `$GMPAS_CHAT_KEY` is used. `think = off` asks an
Ollama model not to reason before it answers, and caps the reply's length: a
small model can otherwise reason for thousands of tokens over a two-line script.

Every request is written down, with each reply the model gave and what became
of it, as one JSON line in `log_path()` -- on this machine only. That file is
what a smaller model can later be taught from. `log = off` stops it, and
`log = <file>` moves it.

Agent mode. With `agent = on` (the default, whatever the provider) the model
may take a few steps before it answers, by calling tools the same three ways
over: Ollama's `tools` and `tool_calls`, the OpenAI API's `tools` and `tool`
replies, Anthropic's `tool_use` and `tool_result` blocks. The tools are
`describe_file` (what the file holds), `check_script` (parse and check a
script against the file and the view, nothing drawn), and `apply` (the final
script, with a note for the user if there is one). A plain-text reply ends the
run too, as in the one-shot path. There is no tool that computes a value:
"where is it largest" is a question the page answers once the script is
applied. At most `steps` rounds of tool calls are taken (default 6, each
request bounded by `timeout`); a model that is still calling tools after that
is asked once more the one-shot way. The script it ends with goes through the
same checker and the same single retry as ever, and nothing it says is
evaluated. `agent = off` keeps the one-shot path exactly, which is also the
only path for a model that cannot call tools. Every tool call and its result
is kept in the log.
"""

from __future__ import annotations

#: the gmpas add-on API this package was built for (gmpas._addons.API)
CORE_API = 1

import json
import os
import re
import time
from pathlib import Path

from gmpas import script as _script

#: The longest request taken, in characters.
MAX_TEXT = 500
DEFAULT_TIMEOUT = 120.0
_KEYS = ("provider", "url", "model", "key", "timeout", "log", "think", "agent", "steps",
         "context")
PROVIDERS = ("ollama", "openai", "anthropic")
_ANTHROPIC_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"
#: The longest reply asked of a server that needs a limit (Anthropic's).
MAX_REPLY_TOKENS = 2048
#: The context an Ollama model is given, in tokens, unless chat.conf says
#: `context = N`: at least this, more when a request needs it. Ollama's own
#: default is 4,096 in recent releases, and a prompt longer than the context
#: is cut without an error -- the MPAS demo's field list alone is ~4,700.
MIN_CONTEXT = 8192
MAX_CONTEXT = 131072
#: A prompt this full of its context is said on the terminal: it may be cut.
CONTEXT_WARN = 0.9
#: How many rounds of tool calls an agent run may take.
DEFAULT_STEPS = 6
MAX_STEPS = 20
_ON = ("on", "yes", "true", "1")
_OFF = ("off", "no", "false", "0")


_CALLS = re.compile(r"[A-Za-z_(][\w.() +*/-]*\(")


class ChatError(ValueError):
    """A request that could not be turned into a script; the message says why.

    `kind` says which way it failed: "said" when the model answered in words
    that it cannot, "refused" when its script was refused twice, "server"
    when the model could not be reached, "no_tools" when the server refused
    the tools offered, and "request" for the rest. `status` is the server's
    HTTP status, when it answered with one.
    """

    def __init__(self, message: str, kind: str = "request", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


def log_path(cfg: dict | None = None) -> Path | None:
    """Where requests and replies are written, or None when that is off."""
    named = (cfg or {}).get("log") or os.environ.get("GMPAS_CHAT_LOG") or ""
    if named.lower() in ("off", "no", "false", "0"):
        return None
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / "gmpas" / "chat.jsonl"


def _log(cfg: dict, record: dict) -> None:
    """One request, as one line. A log that cannot be written is not a reason
    to refuse the request."""
    path = log_path(cfg)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # requests and replies are this user's to read, not the group's
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def config_path() -> Path:
    """Where the configuration is read from: `$GMPAS_CHAT_CONFIG`, or
    `chat.conf` in gmpas's configuration directory."""
    named = os.environ.get("GMPAS_CHAT_CONFIG")
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "gmpas" / "chat.conf"


def load_config(path=None) -> dict | None:
    """The configuration, or None when there is no file or it names nothing
    (empty, or only comments). Raises ChatError for a file that names
    something and cannot be used."""
    path = Path(path) if path else config_path()
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ChatError(f"{path}: {exc.strerror}") from None
    out: dict = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line[0] in "#!":
            continue
        name, eq, value = line.partition("=")
        name, value = name.strip().lower(), value.strip().strip("\"'")
        if not eq or name not in _KEYS:
            raise ChatError(f"{path}, line {n}: expected one of "
                            f"{', '.join(_KEYS)} = value")
        out[name] = value
    if not out:
        return None             # empty, or only comments: no model, as with no file
    provider = out.get("provider", "ollama").lower()
    if provider not in PROVIDERS:
        raise ChatError(f"{path}: provider is one of {', '.join(PROVIDERS)}")
    if "provider" in out:
        out["provider"] = provider
    if provider == "anthropic" and not out.get("url"):
        out["url"] = _ANTHROPIC_URL
    for name in ("url", "model"):
        if not out.get(name):
            raise ChatError(f"{path}: {name} is not set")
    try:
        out["timeout"] = float(out.get("timeout") or DEFAULT_TIMEOUT)
    except ValueError:
        raise ChatError(f"{path}: timeout takes a number of seconds") from None
    out["url"] = out["url"].rstrip("/")
    named = out.get("agent", "on").lower()
    if named not in _ON + _OFF:
        raise ChatError(f"{path}: agent is on or off")
    out["agent"] = named in _ON
    if "context" in out:
        try:
            out["context"] = int(out["context"])
        except ValueError:
            out["context"] = 0
        if not 1024 <= out["context"] <= MAX_CONTEXT:
            raise ChatError(f"{path}: context is a number of tokens from 1024 to "
                            f"{MAX_CONTEXT}")
    if "steps" in out:
        try:
            out["steps"] = int(out["steps"])
        except ValueError:
            out["steps"] = 0
        if not 1 <= out["steps"] <= MAX_STEPS:
            raise ChatError(f"{path}: steps is a whole number from 1 to {MAX_STEPS}")
    return out


def settings() -> dict:
    """What the page's model form shows: the configuration without its key.

    `configured` is whether a request can be sent; `error` is a file that is
    there and cannot be used, said as load_config says it."""
    path = config_path()
    out = {"configured": False, "path": str(path), "providers": list(PROVIDERS),
           "provider": "ollama", "url": "", "model": "", "has_key": False}
    try:
        cfg = load_config(path)
    except ChatError as exc:
        return {**out, "error": str(exc)}
    if cfg is None:
        return out
    log = log_path(cfg)
    return {**out, "configured": True, "provider": cfg.get("provider", "ollama"),
            "url": _shown_url(cfg["url"]), "model": cfg["model"],
            "has_key": bool(cfg.get("key")), "agent": cfg["agent"],
            "log": str(log) if log else ""}


#: what the page may set; the rest of the file is kept as it is
_FORM = ("provider", "url", "model", "key")


def save_settings(given: dict) -> dict:
    """Write the page's model form into the configuration file, and return
    `settings()` for it. Raises ChatError, writing nothing, when it is wrong.

    Only provider, url, model and key are written; every other line of the
    file (timeout, log, agent, comments) stays. An empty key keeps the one
    the file has, and `clear_key` removes it. The file is this user's alone:
    it may hold a key."""
    clean: dict = {}
    for name in ("provider", "url", "model", "key"):
        value = given.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > 500 or \
                any(ord(c) < 32 or c in "\"'" for c in value):
            raise ChatError(f"{name}: one line of plain text, please")
        clean[name] = value.strip()
    provider = clean.get("provider") or "ollama"
    if provider not in PROVIDERS:
        raise ChatError(f"provider is one of {', '.join(PROVIDERS)}")
    url = clean.get("url", "")
    if not url and provider == "anthropic":
        url = _ANTHROPIC_URL
    if not re.match(r"^https?://[^\s/]", url):
        raise ChatError("url: the server's address, starting http:// or https://")
    if not clean.get("model"):
        raise ChatError("model: the name of a model that server has")

    path = config_path()
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        lines = []
    except OSError as exc:
        raise ChatError(f"{path}: {exc.strerror}") from None
    old: dict = {}
    kept = []
    for raw in lines:
        name = raw.partition("=")[0].strip().lower()
        if "=" in raw and name in _FORM:
            old[name] = raw.partition("=")[2].strip().strip("\"'")
            continue
        kept.append(raw)
    # a saved key goes only to the server it was saved for: a new address
    # needs its key given again, so the form cannot send it somewhere else
    same = (old.get("url", "").rstrip("/") == url.rstrip("/")
            and (old.get("provider") or "ollama").lower() == provider)
    key = "" if given.get("clear_key") else \
        (clean.get("key") or (old.get("key", "") if same else ""))
    written = [f"provider = {provider}", f"url      = {url}",
               f"model    = {clean['model']}"] + ([f"key      = {key}"] if key else [])
    text = "\n".join(written + kept).rstrip() + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(text)
    try:
        load_config(tmp)                  # a file that would not load is not kept
    except ChatError as exc:
        tmp.unlink(missing_ok=True)
        raise ChatError(str(exc).replace(str(tmp), str(path))) from None
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return settings()


_LANGUAGE = """\
A script is a few lines that read like Python with xarray. It is not run as
Python: only the forms below exist. Counting is from 0; time=-1 is the last step.

Pick from a field as xarray does, by the file's own axis names (each field
below says what its level axis is called and lists its values with units):
{PICKS}Make a field (then draw it with shade):
  spd = hypot(u, v)                also a - b, a * 1000, a / b, diff(a)
{METPY}{TIME}Ask where a field is largest or smallest in view. The page answers with the
value and the place and leaves the picture alone, so write this line only:
  snow.max()                       also .min(); .isel() picks a step or level
  mark(snow.max())                 the same, and the place is marked on the map
  mark(lon=147.4, lat=-2.0)        marks a place and shows the value there
  x.sel(lat=-2.0, lon=147.4)       the value of x at a place (the nearest point);
                                   series(x.sel(lat=-2.0, lon=147.4)) and
                                   profile(...) are read there too
Frame the map:
  view(region="Bay of Bengal")     a place by its name: a country, a US state, a
                                   sea, a desert, a climate region such as
                                   "Nino 3.4" (the places a request names are
                                   listed with it)
  view(region=(west, east, south, north))
  view()                           the whole area again
  view(proj="Mercator")            a projection; shade() only
  view(proj="Orthographic", lon0=120, lat0=10)
  view(proj="lonlat")              back to the plain map
Draw one field -- the call chooses the kind of plot:
  shade(x, cmap="viridis", vmin=0, vmax=30, levels="(0,30,2)")   the fast map
    more options: levels="20" (that many colours), reverse=True,
    norm="log" (also "symlog", "power"), center=0, extend="both"
  contourf(x)   contour(x)   pcolormesh(x)   imshow(x)   hist(x)   hovmoller(x)
  series(x, lon=147.4, lat=-2.0)   profile(x, lon=147.4, lat=-2.0)
Draw several things as one figure, in order, the first underneath:
  contourf(t.isel(time=0, level=3), cmap="RdBu_r", levels=[270, 280, 290])
  contour(z.isel(time=0, level=3), colors="black", levels=10)
  vectors(u.isel(time=0, level=3), v.isel(time=0, level=3), stride=4)
  also barbs(u, v) and streamlines(u, v); every layer picks the same time.
  contour options: levels=10 (a count) or [0, 5, 10] (values; [28] is the
    one line at 28), colors="black", linewidths=1,
    labels=True, label_fontsize=8, label_every=2, cmap="viridis"
  contourf options: levels, cmap, vmin, vmax
  vectors options: stride=4 (every 4th point), color="black", scale, colorize=True
  gridvalues(t) writes the numbers on the map.
  The map itself, each a call with options and no field:
    coastlines(color="black", linewidth=0.8, resolution="10m")
    borders()  states()  rivers(color="blue")  lakes()  land(facecolor="lightgray")
    (borders() is between countries, states() between states and provinces)
    ocean(facecolor="lightblue")  gridlines(labels=True, dlon=10, dlat=10)
    Draw land() and ocean() before the fields they sit under.
  figure(title="...", subtitle="...", projection="Robinson", look="ferret",
         colorbar="right")   projection: PlateCarree, Robinson, Mollweide,
         EqualEarth, Orthographic, NorthPolarStereo, SouthPolarStereo,
         LambertConformal, Mercator; look: matplotlib, grads, ferret
{EXPRESSIONS}  Such a figure takes its
  projection from figure(projection=), not from view(proj=).
"""


_OVER_TIME = """\
A field reduced over time is a field too (draw it, combine it, ask about it):
  sst.sel(month=12).mean("time")           every December, averaged
  sst.sel(season="DJF").mean("time")       a season: DJF, MAM, JJA, SON
  sst.sel(hour=6).mean("time")             one hour of the day, as the time
                                           labels give it (UTC in MPAS output);
                                           a diurnal composite. For a local hour,
                                           pick the labels' hour nearest to it
                                           and say which in a # comment
  sst.sel(year=2012).max("time")           also .min("time"); month and year
                                           take a list: month=[6, 7, 8]
  sst.sel(time="2012").mean("time")        a date, as far as it is given
  sst.sel(time=slice("2012-12", "2013-02")).mean("time")   both ends included
  sst.isel(time=slice(0, 12)).mean("time")                 by number
  sst.mean("time")                         every step
  An anomaly is a field minus its mean: sst - sst.sel(month=12).mean("time").
  One step by its date needs no reduction: sst.sel(time="2012-12").
  A derived field is computed at each step, then reduced:
  hypot(u, v).mean("time") is the mean wind speed, which differs from
  hypot(u.mean("time"), v.mean("time")), the speed of the mean wind.
"""


def _picks(meta: dict) -> str:
    """The pick lines of the language, written with this file's own names."""
    time = meta.get("time_dim") or "time"
    leveled = next((v for v in meta.get("variables", []) if v.get("levels", 1) > 1),
                   None)
    labels = meta.get("labels") or ["2012-03-01 12:00"]
    if leveled is None:
        return (f"  x.isel({time}=0)          a step, by number\n"
                f'  x.sel({time}="{labels[0]}")   a step, by its label\n'
                "  (No field here has levels.)\n")
    dim = leveled.get("dim") or "level"
    name, values = leveled["name"], leveled.get("level_values")
    out = (f"  {name}.isel({time}=0, {dim}=3)     a step and a level, by number from 0\n"
           f'  {name}.sel({time}="{labels[0]}")   a step, by its label\n')
    if values:
        units = leveled.get("level_units") or "the axis's own units"
        out += (f"  {name}.sel({dim}={values[len(values) // 2]:g})   a level, by its value "
                f"in {units}, as listed;\n"
                f"      a value between two listed levels picks the nearest\n")
    else:
        out += f"  ({name}'s levels have no values: pick them by number.)\n"
    return out


def _field_line(v: dict) -> str:
    """One field of the file, as the model is told it: what system_prompt
    and describe_file both list, so the two cannot drift apart."""
    out = f"  {v['name']}: {v.get('label') or v['name']}"
    if v.get("levels", 1) > 1:
        dim = v.get("dim") or "level"
        out += f"; {v['levels']} levels on {dim}, numbered 0 to {v['levels'] - 1}"
        if v.get("level_values"):
            out += " = " + ", ".join(f"{x:g}" for x in v["level_values"]) \
                + f" {v.get('level_units') or '(no units)'}".rstrip()
    if v.get("kinds"):
        out += f"; plots: {', '.join(v['kinds'])}"
    return out


_METPY = """\
  mpcalc.wind_speed(u, v)          a MetPy calculation, with units: also
      wind_direction(u, v), dewpoint_from_relative_humidity(t, rh),
      relative_humidity_from_dewpoint(t, td), potential_temperature(p, t),
      equivalent_potential_temperature(p, t, td), moist_static_energy(z, t, q),
      specific_humidity_from_dewpoint(p, td), saturation_vapor_pressure(t),
      geopotential_to_height(z), heat_index(t, rh). A pressure may be the
      level axis itself: mpcalc.potential_temperature(plev, t).
"""


def _have_metpy() -> bool:
    """Whether MetPy is installed (gmpas[calc]): the model is told about
    MetPy calculations only where they can run."""
    import importlib.util

    return importlib.util.find_spec("metpy") is not None


#: the hour of a dated step label, "2012-02-01 06:00"
_HOUR = re.compile(r"^\d{1,5}-\d{1,2}-\d{1,2}[ T](\d{1,2})")


def system_prompt(meta: dict) -> str:
    """What the model is told: the task, the language, and the open file."""
    line = _field_line

    variables = "\n".join(line(v) for v in meta.get("variables", []))
    labels = meta.get("labels") or []
    steps = meta.get("steps", len(labels))
    times = f"{steps} time step(s) on {meta.get('time_dim') or 'time'}, " \
            f"0 to {max(steps - 1, 0)}"
    if labels:
        times += f"; the first is {labels[0]}, the last {labels[-1]}"
        hours = sorted({int(h[1]) for h in map(_HOUR.match, labels) if h})
        if hours and len(hours) < 24:
            times += f"; the hours of the day here are {', '.join(map(str, hours))}"
    home = meta.get("home")
    where = (f"The data covers longitude {home[0]:g} to {home[1]:g} and latitude "
             f"{home[2]:g} to {home[3]:g}; give regions in that longitude range.\n"
             if home else "")
    expressions = ("  A layer may be arithmetic on a field: "
                   "contour(skintemp - 273.15).\n") if meta.get("layer_expressions") \
        else "  A layer draws a field of the file, not an expression.\n"
    projections = [p for p in meta.get("projections") or [] if p != "auto"]
    over_time = _OVER_TIME if meta.get("time_statistics") else \
        "  (No average over time on this file: say so if one is asked for.)\n"
    language = _LANGUAGE.replace("{EXPRESSIONS}", expressions) \
                        .replace("{TIME}", over_time).replace("{PICKS}", _picks(meta)) \
                        .replace("{METPY}", _METPY if _have_metpy() else "")
    layers = "" if meta.get("layer_schema") else \
        "This file is drawn one field at a time: no layers, no winds.\n"
    return (
        "You turn a request about a map of weather or climate data into a gmpas "
        "script. Reply with the script only: no explanation, no code fence.\n"
        "- Write only the lines that change. Do not repeat the view: what a "
        "script does not name stays as it is.\n"
        "- One field is `shade(x)`, or a `var = x` line: that is the fast map the "
        "user pans and zooms. Use figure(), contours, winds and the map's own "
        "layers only when the request asks for an overlay, a map feature, a "
        "title or a look; they make a still figure.\n"
        "- Contour lines, winds and the map's own layers written alone are drawn "
        "over the field on screen. To put another field underneath, begin with "
        "`var = x` or shade(x); for nothing underneath, begin with `var =`. When "
        "the view already lists draw calls, write all of them again with the "
        "change.\n"
        "- A level by its value is `x.sel(<its level axis>=value)`, with the "
        "value in that axis's own units as listed below: on an axis in Pa, 850 "
        "hPa is 85000. Pick levels and steps with .sel() and .isel(), not with "
        "`level =` or `time =` lines.\n"
        "- To clear a `key = value` setting such as vmin or levels, write it with "
        "nothing after the equals sign: `vmin =`. A layer is not a setting: to "
        "take one out of a figure, write the figure's other calls again without "
        "it.\n"
        "- Not possible yet: an average or a sum over space; a trend; a sum or "
        "a standard deviation over time; saving or animating (the page's export "
        "buttons do those); a cross-section. Say so in one line starting `# `, "
        "and do not draw something else in its place.\n"
        "- A follow-up -- there, that, the same, again, instead, undo, go back -- "
        "means the earlier requests and their replies. A `# ` line the page added "
        "to a reply is its answer: the place it names is what `there` means. "
        "`undo` and `go back` write again what the earlier reply showed. What is "
        "on screen now (the view given with the request) wins over the replies "
        "where they differ: the user may have changed it by hand.\n"
        "- A request that leaves a choice open -- any projection, another "
        "palette -- is met by picking one, not by asking which.\n"
        "- Asked why something was not done, or what you can do, answer in one "
        "line starting `# `. Small talk gets one friendly `# ` line that says "
        "what can be asked about the map.\n"
        "- A field is what its label says and nothing else: never draw one field "
        "in place of another.\n"
        "- Reply with script lines for every part of the request the file can "
        "show, and one line starting `# ` for each part it cannot show -- a "
        "field the file does not hold, something not possible yet, a question "
        "not about the map. A reply with no script line is that one `# ` line.\n\n"
        f"{language}\n"
        "The view now is given as a script: `key = value` lines for one field, "
        "draw calls for a figure of layers. To change a figure of layers, write "
        "all of its calls again with the change.\n\n"
        f"Variables in this file:\n{variables}\n\n"
        f"{times}.\n{where}{layers}"
        # "auto" is left out: the model cannot know what it would pick, and on
        # a global file it is the plain map already on screen
        f"Projections: {', '.join(projections) or 'none'}.\n"
        f"Palettes: {', '.join(meta.get('cmaps') or [])}.\n")


def _key(cfg: dict) -> str:
    return cfg.get("key") or os.environ.get("GMPAS_CHAT_KEY") or ""


def _post(cfg: dict, messages: list[dict]) -> str:
    """One round with the model, no tools: the reply's text."""
    return _send(cfg, messages)["text"]


def _talk(cfg: dict, messages: list[dict]) -> dict:
    """One round with the model, tools on offer: {"text": ..., "calls":
    [{"id", "name", "args"}]}. Arguments that were not JSON come back as the
    text, for `_run_tool` to refuse."""
    return _send(cfg, messages, tools=True)


def _send(cfg: dict, messages: list[dict], tools: bool = False) -> dict:
    """One round with the model over plain HTTP, whichever provider the
    configuration names: {"text", "calls"}. Every provider is a request built
    by `_request` and an answer read by `_answer`; nothing else differs.

    A server that refuses the tools themselves -- a model without tool use --
    is a ChatError of kind "no_tools", so the caller can ask again without."""
    provider = cfg.get("provider", "ollama")
    url, headers, body = _request(cfg, provider, messages, tools)
    try:
        got = _post_json(cfg, url, headers, body)
    except ChatError as exc:
        if tools and exc.status == 400 and "tool" in str(exc).lower():
            raise ChatError(str(exc), "no_tools") from None
        raise
    _check_context(got, body)
    try:
        return _answer(provider, got)
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ChatError("the model server's answer had no message in it",
                        "server") from None


def _context_for(cfg: dict, messages: list[dict], tools: bool) -> int:
    """The context to ask Ollama for: chat.conf's `context`, or enough for
    this request -- its characters over three, a rough count of tokens that
    errs high, plus room for the reply -- rounded up to a power of two."""
    if cfg.get("context"):
        return int(cfg["context"])
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    if tools:
        chars += len(json.dumps(TOOLS))
    need = chars // 3 + MAX_REPLY_TOKENS
    size = MIN_CONTEXT
    while size < need and size < MAX_CONTEXT:
        size *= 2
    return size


def _check_context(got: dict, body: dict) -> None:
    """Say on the terminal when Ollama's prompt filled nearly all of the
    context it was given: what did not fit was dropped, without an error."""
    import sys

    used = got.get("prompt_eval_count") if isinstance(got, dict) else None
    size = ((body.get("options") or {}).get("num_ctx")) if isinstance(body, dict) else None
    if isinstance(used, int) and size and used >= CONTEXT_WARN * size:
        print(f"gmpas: the chat prompt used {used:,} of the model's {size:,}-token "
              f"context, so part of it may have been cut; set a larger "
              f"`context = ` in {config_path()}", file=sys.stderr)


def _request(cfg: dict, provider: str, messages: list[dict],
             tools: bool) -> tuple[str, dict, dict]:
    """The address, headers and body of one round, in `provider`'s shape."""
    key = _key(cfg)
    wire = _as_wire(provider, messages)
    if provider == "anthropic":
        body = {"model": cfg["model"],
                "system": "\n\n".join(m["content"] for m in messages
                                       if m["role"] == "system"),
                "messages": [m for m in wire if m["role"] != "system"],
                "max_tokens": MAX_REPLY_TOKENS, "temperature": 0}
        headers = {"x-api-key": key, "anthropic-version": _ANTHROPIC_VERSION}
        url = cfg["url"] + "/v1/messages"
    elif provider == "openai":
        body = {"model": cfg["model"], "messages": wire, "temperature": 0,
                "stream": False}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/chat/completions"
    else:
        options = {"temperature": 0, "num_ctx": _context_for(cfg, messages, tools)}
        extra = {}
        think = cfg.get("think", "").lower()
        if think in _OFF:
            extra["think"] = False
            options["num_predict"] = MAX_REPLY_TOKENS
        elif think:
            extra["think"] = True if think in _ON else think
        body = {"model": cfg["model"], "messages": wire, "stream": False,
                "options": options, **extra}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/api/chat"
    if tools:
        body["tools"] = _tool_list(provider)
    return url, headers, body


def _answer(provider: str, got: dict) -> dict:
    """{"text", "calls"} from one provider's answer. A missing part raises
    KeyError, IndexError or TypeError, which `_send` reports."""
    if provider == "anthropic":
        blocks = got["content"]
        return {"text": "".join(b.get("text", "") for b in blocks
                                if b.get("type") == "text"),
                "calls": [{"id": b["id"], "name": b["name"], "args": b.get("input", {})}
                          for b in blocks if b.get("type") == "tool_use"]}
    message = got["choices"][0]["message"] if provider == "openai" else got["message"]
    calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
              "args": c["function"].get("arguments") or {}}
             for i, c in enumerate(message.get("tool_calls") or [])]
    return {"text": message.get("content") or "", "calls": calls}


#: Answers worth asking again, after a pause: busy, or failing for a moment.
_AGAIN = (429, 500, 502, 503, 504, 529)
#: How many times, and the pauses between, in seconds.
_PAUSES = (1.0, 3.0)


def _post_json(cfg: dict, url: str, headers: dict, body: dict) -> dict:
    """POST `body` as JSON and read the JSON answer; any failure is a ChatError.
    A busy or briefly failing server is asked again, twice at most."""
    import urllib.error
    import urllib.request

    data = json.dumps(body).encode()
    for pause in (*_PAUSES, None):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json",
                                              **headers})
        try:
            with urllib.request.urlopen(req, timeout=cfg["timeout"]) as got:
                return json.loads(got.read())
        except urllib.error.HTTPError as exc:
            if exc.code in _AGAIN and pause is not None:
                wait = exc.headers.get("Retry-After", "") if exc.headers else ""
                time.sleep(min(float(wait), 10.0) if wait.isdigit() else pause)
                continue
            said = exc.read().decode("utf-8", "replace")[:300]
            try:
                err = json.loads(said).get("error", said)
                said = err.get("message", said) if isinstance(err, dict) else str(err)
            except (ValueError, AttributeError):
                pass
            raise ChatError(f"the model server answered {exc.code}: {_shown_url(said)}",
                            "server", status=exc.code) from None
        except ValueError:
            raise ChatError("the model server's answer was not JSON", "server") from None
        except Exception as exc:                 # no route, refused, timed out
            raise ChatError(f"no answer from the model server at "
                            f"{_shown_url(cfg['url'])}: {_shown_url(str(exc))}",
                            "server") from None
    raise AssertionError("unreachable")


def _shown_url(text: str) -> str:
    """`text` with any user:password@ taken out of the addresses in it."""
    return re.sub(r"(\w+://)[^/@\s]*@", r"\1", text)


# ------------------------------------------------------------------- agent

#: What the model may call, in JSON Schema; every provider is given the same.
TOOLS = [
    {"name": "describe_file",
     "description": "What the open file holds: its fields with their levels and "
                    "level values, its time steps and their labels, the area it "
                    "covers, the projections and palettes on offer.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "check_script",
     "description": "Check a script against the file and the view on screen "
                    "without drawing anything. Returns what the script would "
                    "set, or why it is refused.",
     "parameters": {"type": "object", "required": ["script"], "properties": {
         "script": {"type": "string", "description": "the script lines"}}}},
    {"name": "apply",
     "description": "Give the final script, which ends the run. It is checked "
                    "once more and then applied to the page.",
     "parameters": {"type": "object", "required": ["script"], "properties": {
         "script": {"type": "string", "description": "the script lines"},
         "message": {"type": "string",
                     "description": "a line for the user, if there is one to say"}}}},
]

_AGENT_PROMPT = (
    "\n\nYou may call tools before you answer. describe_file lists what the file "
    "holds; check_script says whether a script is accepted and what it would "
    "set, without drawing it. Check a script you are not sure of, and correct it "
    "if it is refused. Finish by calling apply with the final script (and a "
    "message if something could not be done), or by replying with the script "
    "lines as text. Nothing is drawn until you finish.\n")


def _args(value) -> dict:
    """A tool call's arguments as a dict; some servers send them as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except ValueError:
            raise ValueError("the arguments were not JSON") from None
    if not isinstance(value, dict):
        raise ValueError("the arguments were not an object")
    return value


def _describe_file(meta: dict) -> str:
    """The file `meta` describes, in words: what describe_file answers."""
    out = ["Fields:", *(_field_line(v) for v in meta.get("variables", []))]
    labels = meta.get("labels") or []
    steps = meta.get("steps", len(labels))
    times = f"{steps} time step(s) on {meta.get('time_dim') or 'time'}, " \
            f"numbered 0 to {max(steps - 1, 0)}"
    if labels and len(labels) <= 40:
        times += ": " + ", ".join(labels)
    elif labels:
        times += f"; the first are {', '.join(labels[:3])} and the last " \
                 f"{', '.join(labels[-3:])}"
    out.append(times)
    home = meta.get("home")
    if home:
        out.append(f"Area: longitude {home[0]:g} to {home[1]:g}, "
                   f"latitude {home[2]:g} to {home[3]:g}")
    projections = [p for p in meta.get("projections") or [] if p != "auto"]
    out.append(f"Projections: {', '.join(projections) or 'none'}")
    out.append(f"Palettes: {', '.join(meta.get('cmaps') or [])}")
    return "\n".join(out)


def _summary(state: dict, meta: dict) -> str:
    """What a checked script would set, one thing to a line."""
    fields = {v["name"]: v for v in meta.get("variables", [])}
    labels = meta.get("labels") or []
    out = []
    for key in ("var", "time", "level", "kind", "proj", "region", "cmap", "vmin", "vmax"):
        value = state.get(key)
        if value is None:
            continue
        note = ""
        if key == "time" and 0 <= value < len(labels):
            note = f" ({labels[value]})"
        owner = fields.get(state.get("var")) or {}
        values = owner.get("level_values") or []
        if key == "level" and 0 <= value < len(values):
            units = owner.get("level_units") or ""
            note = f" ({values[value]:g} {units})".replace(" )", ")")
        out.append(f"{key} = {value or 'lonlat' if key == 'proj' else value}{note}")
    ask = state.get("ask")
    if ask:
        big = "largest" if ask["what"] == "max" else "smallest"
        out.append(f"question: where {ask['var']} is {big} "
                   f"(the page answers it; nothing is drawn)")
    layers = (state.get("layers") or {}).get("layers")
    if layers:
        out.append("layers: " + ", ".join(str(x.get("kind")) for x in layers))
    out += [f"note: {note}" for note in state.get("notes", [])]
    return "\n".join(out) or "nothing is changed"


def _check_script(text, meta: dict, shown) -> str:
    """check_script: the script read the way the page reads it."""
    if not isinstance(text, str):
        raise ValueError("script is the script's text")
    written = script_of(text)
    if not written.strip():
        return "refused: there is no script line in that"
    try:
        written, state = _script.read(written, meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError as exc:
        return f"refused: {exc}"
    return "accepted. It would set:\n" + _summary(state, meta)


def _run_tool(call: dict, meta: dict, shown) -> str:
    """What a tool answers. A fault in the call is an answer too -- the model
    reads it and tries again -- never an exception."""
    try:
        args = _args(call["args"])
        if call["name"] == "describe_file":
            return _describe_file(meta)
        if call["name"] == "check_script":
            return _check_script(args.get("script"), meta, shown)
    except ValueError as exc:
        return f"error: {exc}"
    return f"error: there is no tool {call['name']!r}; the tools are " \
           f"{', '.join(t['name'] for t in TOOLS)}"


def _tool_list(provider: str) -> list[dict]:
    if provider == "anthropic":
        return [{"name": t["name"], "description": t["description"],
                 "input_schema": t["parameters"]} for t in TOOLS]
    return [{"type": "function", "function": t} for t in TOOLS]


def _as_wire(provider: str, messages: list[dict]) -> list[dict]:
    """The turns so far -- {"role", "content"}, an assistant's "calls" and a
    tool's "id" and "name" -- in the shape one provider's API takes."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "assistant" and m.get("calls"):
            calls = m["calls"]
            if provider == "anthropic":
                blocks = [{"type": "text", "text": m["content"]}] if m["content"] else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"],
                            "input": c["args"]} for c in calls]
                out.append({"role": "assistant", "content": blocks})
            elif provider == "openai":
                out.append({"role": "assistant", "content": m["content"] or None,
                            "tool_calls": [
                                {"id": c["id"], "type": "function",
                                 "function": {"name": c["name"],
                                              "arguments": json.dumps(c["args"])}}
                                for c in calls]})
            else:
                out.append({"role": "assistant", "content": m["content"],
                            "tool_calls": [{"function": {"name": c["name"],
                                                         "arguments": c["args"]}}
                                           for c in calls]})
        elif m["role"] == "tool":
            if provider == "anthropic":
                block = {"type": "tool_result", "tool_use_id": m["id"],
                         "content": m["content"]}
                last = out[-1]["content"] if out and out[-1]["role"] == "user" else None
                if isinstance(last, list):
                    last.append(block)                   # results go in one turn
                else:
                    out.append({"role": "user", "content": [block]})
            elif provider == "openai":
                out.append({"role": "tool", "tool_call_id": m["id"],
                            "content": m["content"]})
            else:
                out.append({"role": "tool", "tool_name": m["name"],
                            "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _given(args) -> str:
    """The final script from apply's arguments, with its message as a `# ` line.
    Raises ValueError for arguments that are not a script."""
    args = _args(args)
    text, note = args.get("script"), args.get("message")
    if not isinstance(text, str) or not isinstance(note, (str, type(None))):
        raise ValueError("apply takes script and message as text")
    return text.rstrip() + ("\n# " + " ".join(note.split()) if note else "")


def _agent(cfg: dict, messages: list[dict], meta: dict, record: dict, shown,
           talk=_talk) -> str | None:
    """Let the model call tools until it ends the run: its final reply, as
    text, or None when it was still calling tools after `steps` rounds."""
    work = [dict(m) for m in messages]
    work[0]["content"] += _AGENT_PROMPT
    log = record["tools"] = []
    nudged = False
    for turn in range(1, cfg.get("steps", DEFAULT_STEPS) + 1):
        got = talk(cfg, work)
        if not got["calls"] and not got["text"].strip():
            # a reasoning model that thought and said nothing -- gpt-oss does
            # this now and then: ask again, which spends one of the steps
            log.append({"turn": turn, "empty": True})
            continue
        if not got["calls"] and not nudged and _only_describes(got["text"]):
            # "I will set the level to 850 hPa..." and nothing done: small
            # models stop there. One nudge, then the reply is taken as it is
            nudged = True
            log.append({"turn": turn, "nudge": True})
            work += [{"role": "assistant", "content": got["text"]},
                     {"role": "user", "content": _NUDGE_AGENT}]
            continue
        if not got["calls"]:
            return got["text"]
        for call in got["calls"]:
            try:
                call["args"] = _args(call["args"])
            except ValueError:
                pass                          # left as sent; the tool refuses it
        # what is sent back as the model's own turn has its arguments as an object
        work.append({"role": "assistant", "content": got["text"], "calls": [
            {**c, "args": c["args"] if isinstance(c["args"], dict) else {}}
            for c in got["calls"]]})
        for call in got["calls"]:
            if call["name"] == "apply":
                try:
                    reply = _given(call["args"])
                except ValueError as exc:
                    result = f"error: {exc}"
                else:
                    log.append({"turn": turn, "tool": "apply", "args": call["args"]})
                    return reply
            else:
                result = _run_tool(call, meta, shown)
            log.append({"turn": turn, "tool": call["name"], "args": call["args"],
                        "result": result})
            work.append({"role": "tool", "id": call["id"], "name": call["name"],
                         "content": result})
    return None

#: What a model that only described what it would do is told, once.
_NUDGE_AGENT = ("That describes what you will do, but does nothing yet. Write the "
                "script now: call check_script with it, then apply. Or reply with "
                "one line starting `# ` that says why there is no script.")
_NUDGE = ("That describes what you will do, but does nothing yet. Reply with the "
          "script lines now, or with one line starting `# ` that says why there "
          "is no script.")


def _only_describes(reply: str) -> bool:
    """Whether a reply is prose about what the model will do: words, but no
    script line and no `# ` line saying it cannot."""
    text = reply.strip()
    if not text or text.startswith(("#", "!")):
        return False
    return not [line for line in script_of(text).splitlines()
                if line and line[0] not in "#!"]


def script_of(reply: str) -> str:
    """The script in a model's reply: what is inside a code fence if it used
    one, and otherwise the reply without the lines that are plainly prose."""
    lines = reply.strip().splitlines()
    fences = [i for i, line in enumerate(lines) if line.strip().startswith("```")]
    if len(fences) >= 2:
        lines = lines[fences[0] + 1:fences[1]]
    kept, depth = [], 0
    for line in lines:
        text = line.strip()
        if not text:
            continue
        # inside an open bracket a line is the rest of a call, whatever it holds
        if depth > 0 or text[0] in "#!" or "=" in text or _CALLS.match(text):
            kept.append(text)
            depth += text.count("(") + text.count("[") - text.count(")") - text.count("]")
    return "\n".join(kept) + ("\n" if kept else "")


#: How many earlier requests go with a new one.
MAX_HISTORY = 6


def ask(text: str, meta: dict, current: str = "", cfg: dict | None = None,
        post=_post, history=None, record: dict | None = None) -> dict:
    """See `_ask`. The answer also carries "ran": the data the view reads
    once the script is applied, as xarray code (gmpas.transcript), so the
    user sees what was done in the language it follows."""
    got = _ask(text, meta, current, cfg, post, history, record)
    ran = _ran(current, got["state"], meta)
    if ran:
        got["ran"] = ran
        if record is not None:
            record["ran"] = ran
    return got


def _ran(current: str, state: dict, meta: dict) -> str:
    """The whole view after `state` is applied to the one on screen, as
    xarray code; empty when it reads no field."""
    from gmpas import transcript

    try:
        view = _script.resolve(_script.parse(current), meta) if current.strip() else {}
    except _script.ScriptError:
        view = {}
    view = {**view, **{k: v for k, v in state.items() if v is not None or k == "var"}}
    if "ask" not in state:
        view.pop("ask", None)           # a question is asked once, not kept
    if "point" not in state:
        view.pop("point", None)
    return transcript.spell(view, meta)


def _ask(text: str, meta: dict, current: str = "", cfg: dict | None = None,
         post=_post, history=None, record: dict | None = None) -> dict:
    """The script for `text`, checked against the file `meta` describes.

    `current` is the view on screen, as a script, so a request such as
    "the same, but zoomed on Africa" has something to mean; `history` is the
    earlier requests of this conversation and what was answered, as
    [{"request": ..., "reply": ...}], so that "no, the other one" does. Returns
    {"script": the text, "state": what `gmpas.script.resolve` made of it}; a
    request that is a script already is applied as written, with no model
    asked, and the answer says so with "direct": True; so is one code reads
    whole (gmpas_chat.parse), with "parsed": True as well.
    Raises ChatError when there is no usable script after one retry.
    `record`, when given, is filled with what is logged: the rounds, the
    tool calls of an agent run, the outcome.
    """
    text = " ".join(text.split())
    if not text:
        raise ChatError("ask for a view in a sentence")
    if len(text) > MAX_TEXT:
        raise ChatError(f"a request is at most {MAX_TEXT} characters")
    direct = _direct(text, meta, current)
    if direct is not None:
        return direct
    parsed, unread = _parsed(text, meta, current)
    if parsed is not None:
        if record is not None:
            record.update({"request": text, "parsed": True, "script": parsed["script"]})
        return parsed
    if cfg is None:
        cfg = load_config()
    if cfg is None:
        # with no model, the requests gmpas reads itself are still answered
        raise ChatError(f"gmpas could not read this itself ({'; '.join(unread)}), and "
                        f"no model is configured to ask: name one in the model form "
                        f"below", kind="said")
    asked = text if not current.strip() else \
        f"The view now:\n{current.strip()}\n\nRequest: {text}"
    for named in (_named_places(text), _named_levels(text, meta), _named_features(text)):
        if named:
            asked += "\n\n" + named
    messages = [{"role": "system", "content": system_prompt(meta)}]
    said = [h for h in (history if isinstance(history, list) else [])
            if isinstance(h, dict)
            and isinstance(h.get("request"), str) and isinstance(h.get("reply"), str)]
    for turn in said[-MAX_HISTORY:]:
        messages += [{"role": "user", "content": turn["request"][:MAX_TEXT]},
                     {"role": "assistant", "content": turn["reply"][:2000]}]
    messages.append({"role": "user", "content": asked})
    record = record if record is not None else {}
    record.update({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": cfg["model"],
                   "provider": cfg.get("provider", "ollama"),
                   "file": meta.get("file"), "request": text, "view": current.strip(),
                   "system": messages[0]["content"],
                   "history": said[-MAX_HISTORY:], "rounds": []})
    shown = _shown(current, meta)
    try:
        if cfg.get("agent") and post is _post:
            record["agent"] = True
            try:
                reply = _agent(cfg, messages, meta, record, shown)
            except ChatError as exc:
                # a model that takes no tools is asked the one-shot way
                if exc.kind != "no_tools":
                    raise
                record["no_tools"], reply = str(exc), None
            if reply is not None:
                # the run's last word is the first reply; a retry is one-shot
                first = [reply]
                return _rounds(cfg, messages, meta,
                               lambda c, m: first.pop(0) if first else _post(c, m),
                               record, shown)
            if "no_tools" not in record:
                record["exhausted"] = True   # out of steps: ask the one-shot way
        return _rounds(cfg, messages, meta, post, record, shown)
    except ChatError as exc:
        record["error"], record["outcome"] = str(exc), exc.kind
        raise
    finally:
        _log(cfg, record)


def _named_places(text: str) -> str:
    """The places a request names, looked up in gmpas's gazetteer and said as
    facts, so the model need not know where they are."""
    from gmpas import places

    lines = []
    for name, found in places.find(text):
        if len(found) == 1:
            box, label = found[0]
            lines.append(f'  "{name}" is {label}: view(region="{name}") = '
                         + ", ".join(f"{v:g}" for v in box))
        else:
            lines.append(f'  "{name}" could be ' + " or ".join(
                f'{label} (view(region="{label.lower()}"))' for _, label in found)
                + "; if the request does not say which, ask in one `# ` line")
    return ("Places named in the request (gmpas's gazetteer):\n" + "\n".join(lines)) \
        if lines else ""


#: State or province boundaries asked for in words: "state borders" reads
#: as borders() to a model, which draws only the lines between countries.
_STATES_SAID = re.compile(r"\b(state|states|province|provinces|provincial|county|"
                          r"counties|admin(?:istrative)?)\b[\w\s-]{0,12}?\b(border|"
                          r"borders|boundary|boundaries|lines|outlines)\b", re.I)


def _named_features(text: str) -> str:
    """The map features a request names that a model mistakes for another,
    said as the call that draws them."""
    hit = _STATES_SAID.search(text)
    if not hit:
        return ""
    return (f'Map features named in the request:\n  "{hit[0]}" is states(), the '
            f"lines between states and provinces; borders() is only between countries")


#: A pressure in a request: a number and its unit, or a bare number that is
#: one of the file's levels ("wind at 850"). Not a step, a time or a year.
_PRESSURE_SAID = re.compile(
    r"(?<![\w.])(\d{1,6}(?:\.\d+)?)\s*(hpa|mb|mbar|millibars?|hectopascals?|pa)?"
    r"(?![\w.]*\s*(?:h\b|hours?|hrs?|days?|steps?|utc|z\b|km|m\b|%|k\b|deg|°))", re.I)


def _named_levels(text: str, meta: dict) -> str:
    """The pressure levels a request names, said as the line that picks each
    from this file -- "850 hPa is t.sel(pressure_level=850)" -- so the model
    copies a value instead of counting along the level list."""
    owners = {}
    for v in meta.get("variables", []):
        units = (v.get("level_units") or "").strip().lower()
        if v.get("level_values") and units in ("hpa", "mb", "mbar", "millibar", "pa"):
            owners.setdefault((v.get("dim") or "level", units), v)
    if not owners:
        return ""
    lines = []
    for hit in _PRESSURE_SAID.finditer(text):
        before = re.findall(r"[a-z]+", text[:hit.start()].lower())[-1:]
        if before and before[0] in ("step", "steps", "time", "index", "number", "no",
                                    "vmin", "vmax", "year") and not hit[2]:
            continue                     # "step 850", "vmax 850": not a pressure
        value, unit = float(hit[1]), (hit[2] or "").lower()
        hpa = value / 100 if unit == "pa" else value
        for (dim, units), v in owners.items():
            values = v["level_values"]
            axis_hpa = [x / 100 if units == "pa" else x for x in values]
            if not unit and hpa not in axis_hpa:
                continue                 # a bare number that is not a level
            said = f"{hit[1]} {hit[2] or 'hPa'}".strip()
            if hpa in axis_hpa:
                i = axis_hpa.index(hpa)
                lines.append(f'  "{said}" is <field>.sel({dim}={values[i]:g}), '
                             f"level {i} of {dim} ({values[i]:g} {v.get('level_units')})")
            elif min(axis_hpa) <= hpa <= max(axis_hpa):
                i = min(range(len(values)), key=lambda k: (abs(axis_hpa[k] - hpa),
                                                           -axis_hpa[k]))
                lines.append(f'  "{said}" is not a level of {dim}; the nearest is '
                             f"<field>.sel({dim}={values[i]:g}) "
                             f"({values[i]:g} {v.get('level_units')})")
            else:
                lines.append(f'  "{said}" is outside {dim}, which runs '
                             f"{max(axis_hpa):g} to {min(axis_hpa):g} hPa: say so")
            break
    lines = list(dict.fromkeys(lines))
    return ("Levels named in the request (pick them by these values, not by "
            "counting):\n" + "\n".join(lines)) if lines else ""


def _direct(text: str, meta: dict, current: str) -> dict | None:
    """A request that is a script already -- `t.sel(plev=85000)`, `sst`,
    `view(proj="Mercator")` -- applied as written, with no model asked: or
    None, for words. Only a script that changes something counts, so a
    comment alone still goes to the model."""
    shown = _shown(current, meta)
    try:
        written, state = _script.read(text, meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError:
        return None
    if not state:
        return None
    return {"script": _noted(written, state), "state": state, "direct": True}


def _parsed(text: str, meta: dict, current: str) -> tuple[dict | None, list[str]]:
    """A request code reads whole -- "sst over Japan", "temperature at 850
    hPa, red to blue" -- applied with no model asked (gmpas_chat.parse), and
    what it could not place: (None, words) for one it cannot read, or whose
    script the checker refuses."""
    from . import parse

    got = parse.read(text, meta, current)
    if got["why"]:
        return None, [got["why"]]
    if got["script"] is None:
        return None, ["not placed: " + (", ".join(got["leftover"]) or "anything")]
    shown = _shown(current, meta)
    try:
        written, state = _script.read(got["script"], meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError as exc:
        return None, [str(exc)]
    if not state:
        return None, ["it changes nothing"]
    return {"script": _noted(written, state), "state": state, "direct": True,
            "parsed": True}, []


def _shown(current: str, meta: dict):
    """The field the view on screen shows, when its script says so."""
    try:
        return _script.resolve(_script.parse(current), meta).get("var")
    except _script.ScriptError:
        return None


def _fits(state: dict, shown, meta: dict) -> None:
    """What a reply leaves to the view on screen must fit it too: a level set
    with no field named is a level of the field shown."""
    lev = state.get("level")
    fields = {v["name"]: v for v in meta.get("variables", [])}
    if lev is None or "var" in state or shown not in fields:
        return
    count = fields[shown].get("levels", 1)
    if lev >= count:
        raise _script.ScriptError(
            f"level: {lev} is outside {shown}'s {count} level(s), numbered from 0; "
            f"a level by its value is {shown}.sel(level={lev})")


def _noted(written: str, state: dict) -> str:
    """The script with what was taken in place of what was asked -- a nearest
    level -- said in `# ` lines, so the user reads it beside the script."""
    said = [f"# {note}\n" for note in state.get("notes", [])
            if f"# {note}" not in written]
    return written.rstrip("\n") + "\n" + "".join(said) if said else written


def _rounds(cfg, messages, meta, post, record, shown=None) -> dict:
    problem = ""
    nudged = False
    attempt = 0
    while attempt < 2:
        attempt += 1
        reply = post(cfg, messages)
        turn = {"reply": reply}
        record["rounds"].append(turn)
        written = script_of(reply)
        settings = [line for line in written.splitlines() if line[0] not in "#!"]
        if not settings and not nudged and _only_describes(reply):
            # prose about what it will do, and nothing done: one nudge, which
            # does not use up the retry a refused script gets
            nudged = turn["nudged"] = True
            attempt -= 1
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": _NUDGE}]
            continue
        if not settings:
            said = written.strip().lstrip("#! ").strip() or reply.strip()[:200]
            if not said:             # nothing at all: a fault, not an answer
                raise ChatError("the model gave no answer", "server")
            raise ChatError(said, "said")
        try:
            written, state = _script.read(written, meta, shown)
            _fits(state, shown, meta)
        except _script.ScriptError as exc:
            problem = turn["refused"] = str(exc)
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content":
                          f"That script was refused: {problem}. Write it again, "
                          f"corrected, as script lines only."}]
            continue
        written = _noted(written, state)
        record["script"] = written
        return {"script": written, "state": state}
    raise ChatError(f"the model's script was refused twice: {problem}", "refused")
