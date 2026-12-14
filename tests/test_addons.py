"""The core stands alone: gmpas is the MPAS viewer, and the lat/lon viewer
(ncvista), the chat (ncchat) and the tools (gmpas_tools) are add-ons it
reaches only when asked, through gmpas._addons.

Two kinds of check, because one is not enough: no core module imports an
add-on as it loads (a scan of the source), and the core runs real commands in
a fresh process with every add-on missing (a scan alone once passed a
start-up crash). Fresh processes also show what an import costs (#129).
"""

from __future__ import annotations

import ast
import subprocess
import sys
import types
from pathlib import Path

import pytest

from conftest import write_mesh
from gmpas import _addons

ADDONS = ("ncvista", "ncchat", "gmpas_tools")
CORE = Path(__file__).resolve().parents[1] / "src" / "gmpas"
BLOCK = "import sys\n" + "".join(f"sys.modules[{a!r}] = None\n" for a in ADDONS)


def _core_only(code: str):
    return subprocess.run([sys.executable, "-c", BLOCK + code], capture_output=True,
                          text=True)


def _module_level_imports(path: Path) -> list[str]:
    """What a module imports as it loads: its top-level statements, and
    those inside a top-level `if` or `try`, not inside functions."""
    found = []

    def walk(body):
        for node in body:
            if isinstance(node, ast.Import):
                found.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.append(node.module)
            elif isinstance(node, (ast.If, ast.Try)):
                walk(node.body)
                walk(getattr(node, "orelse", []))
                for handler in getattr(node, "handlers", []):
                    walk(handler.body)
    walk(ast.parse(path.read_text()).body)
    return found


def test_no_core_module_imports_an_addon_as_it_loads():
    offenders = {}
    for path in sorted(CORE.rglob("*.py")):
        bad = [m for m in _module_level_imports(path) if m.split(".")[0] in ADDONS]
        if bad:
            offenders[str(path.relative_to(CORE))] = bad
    assert offenders == {}


def test_the_core_runs_info_and_view_with_every_addon_missing(tmp_path):
    """`gmpas view` goes through the dashboard, which once imported the hfun
    page (a tools add-on) on every build."""
    run = tmp_path / "run"
    run.mkdir()
    mesh = write_mesh(run / "history.2012-01-01_00.00.00.nc", [(0.0, 0.0), (10.0, 0.0)])
    out = _core_only(
        "from gmpas import _addons\n"
        "assert not any(_addons.have(a) for a in ('grid', 'chat', 'tools'))\n"
        "import gmpas.viewer, gmpas.script, gmpas.transcript\n"
        "from gmpas.dashboard import build\n"
        f"sources, banner = build({str(run)!r}, nx=40, ny=30, background=True)\n"
        "print([s.slug for s in sources])\n"
        "from gmpas.cli import main\n"
        f"raise SystemExit(main(['info', {str(mesh)!r}]))")
    assert out.returncode == 0, out.stderr[-2000:]
    assert "['run', 'mesh']" in out.stdout
    assert "cells     : 2" in out.stdout


def _grid_file(path):
    import numpy as np
    import xarray as xr

    xr.Dataset({"t2m": (("time", "lat", "lon"), np.ones((1, 3, 4)), {"units": "K"})},
               coords={"time": [0], "lat": [-10.0, 0.0, 10.0],
                       "lon": [0.0, 10.0, 20.0, 30.0]}).to_netcdf(path)
    return path


def test_a_missing_addon_is_named_with_its_install_line(tmp_path):
    """A lat/lon file needs ncvista; remap and the mesh tools need gmpas-tools.
    One fresh process runs each command, so the table costs one start-up."""
    grid = _grid_file(tmp_path / "grid.nc")
    cases = [
        (["remap", str(tmp_path)], "tools"),
        (["prep", "hfun", str(tmp_path / "hfun.py")], "tools"),
        (["prep", "relocate", str(tmp_path / "mesh.nc"), "--tan-lat", "0",
          "--tan-lon", "0"], "tools"),
        (["plot", str(grid), "t2m", "-o", str(tmp_path / "t.png")], "grid"),
        (["info", str(grid)], "grid"),
    ]
    out = _core_only(
        "import contextlib, io\n"
        "from gmpas.cli import main\n"
        f"for args in {[c[0] for c in cases]!r}:\n"
        "    err = io.StringIO()\n"
        "    with contextlib.redirect_stderr(err):\n"
        "        code = main(args)\n"
        "    print(repr((code, err.getvalue())))\n")
    assert out.returncode == 0, out.stderr[-2000:]
    import ast as _ast

    said = [_ast.literal_eval(line) for line in out.stdout.splitlines()]
    for (args, extra), (code, err) in zip(cases, said, strict=True):
        assert code == 1, f"{args[0]} exited {code}"
        assert _addons.install_line(extra) in err, f"{args[:2]}: {err[-500:]}"
        assert "Traceback" not in err, f"{args[:2]} traced"


def test_without_the_chat_addon_there_is_no_chat_and_no_install_line(tmp_path):
    """The chat is private: the page has no panel, /api/chat says so, and no
    install line names a PyPI name anyone could register."""
    from gmpas import viewer

    assert "chat" not in viewer.PAGE.lower().replace("chat panel", "")
    for slot in viewer._SLOTS.values():
        assert viewer.PAGE.count(slot) == 1, f"slot {slot!r} not exactly once"

    mesh = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0)])
    out = _core_only(
        "import json, threading, urllib.request\n"
        "from gmpas.viewer import PAGE, Viewer, _handler, bind\n"
        f"v = Viewer({str(mesh)!r}, nx=40, ny=30)\n"
        "srv = bind(_handler(v, PAGE), 0)\n"
        "threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
        "base = f'http://127.0.0.1:{srv.server_address[1]}'\n"
        "meta = json.load(urllib.request.urlopen(base + '/api/meta'))\n"
        "assert 'chat' not in meta, meta.get('chat')\n"
        "try:\n"
        "    urllib.request.urlopen(base + '/api/chat?text=hi')\n"
        "except urllib.error.HTTPError as e:\n"
        "    print(json.load(e)['error'])\n"
        "srv.shutdown(); v.close()\n")
    assert out.returncode == 0, out.stderr[-2000:]
    assert "private add-on (ncchat)" in out.stdout
    assert "pip install" not in out.stdout


def test_an_addon_built_for_another_api_is_refused_with_how_to_update(monkeypatch):
    """Updating gmpas must not break an add-on deep inside a request."""
    fake = types.ModuleType("ncvista")
    fake.CORE_API = _addons.API + 1
    monkeypatch.setitem(sys.modules, "ncvista", fake)
    with pytest.raises(_addons.MissingAddon) as err:
        _addons.require("grid")
    assert f"API {_addons.API + 1}" in str(err.value)
    assert "pip install --upgrade ncvista" in str(err.value)
    fake.CORE_API = _addons.API
    assert _addons.require("grid") is fake

    chat = types.ModuleType("ncchat")
    chat.CORE_API = _addons.API + 1
    monkeypatch.setitem(sys.modules, "ncchat", chat)
    with pytest.raises(_addons.MissingAddon) as err:
        _addons.require("chat")
    assert "update the add-on" in str(err.value) and "pip install" not in str(err.value)


def test_a_metpy_call_without_metpy_names_the_extra():
    out = _core_only(
        "sys.modules['metpy'] = None\n"
        "from gmpas import script\n"
        "meta = {'variables': [{'name': n, 'levels': 1, 'units': 'm s-1'} for n in 'uv'],\n"
        "        'steps': 1, 'labels': ['x'], 'cmaps': ['viridis'],\n"
        "        'projections': ['auto'], 'colour_options': {'levels': {}}}\n"
        "try:\n"
        "    script.read('mpcalc.wind_speed(u, v)', meta)\n"
        "except script.ScriptError as e:\n"
        "    print(e)\n")
    assert out.returncode == 0, out.stderr[-2000:]
    assert 'MetPy calculations need MetPy: pip install "gmpas[calc]"' in out.stdout


HEAVY = "print(sorted(m for m in ('xarray', 'pandas', 'matplotlib') if m in sys.modules))"


def test_light_imports_stay_light_and_any_module_can_load_first():
    """#129: `gmpas`, the reader workers' `_reader` and `cli` load no xarray
    or pandas; and whichever module imports first, `ds.mpas` is registered
    (an import cycle once killed every command at start-up)."""
    def run(code):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout.strip()

    for module in ("gmpas", "gmpas._reader", "gmpas.cli"):
        assert run(f"import sys, {module}; {HEAVY}") == "[]", f"{module} is heavy"
    for module in ("xarray", "gmpas", "gmpas.mesh", "gmpas.accessor", "gmpas.viewer"):
        got = run(f"import {module}, gmpas, xarray as xr; "
                  "print(type(xr.Dataset().mpas).__name__)")
        assert got == "MpasAccessor", f"importing {module} first: {got}"


def test_every_public_name_resolves_to_its_module():
    import gmpas

    for name in gmpas.__all__:
        value = getattr(gmpas, name)
        if name != "__version__":
            home = sys.modules[f"gmpas.{gmpas._HOME[name]}"]
            assert value is getattr(home, name), name
    assert set(gmpas.__all__) <= set(dir(gmpas))
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        gmpas.nope  # noqa: B018
