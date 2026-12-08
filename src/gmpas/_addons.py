"""The optional parts of gmpas, and how the core reaches them.

The core is the MPAS viewer. Three parts are add-ons, each its own package
and installed through an extra:

    gmpas_grid    pip install "gmpas[grid]"    the lat/lon netCDF and Zarr viewer
    gmpas_chat    pip install "gmpas[chat]"    the chat panel, with API models
    gmpas_tools   pip install "gmpas[tools]"   remap, scrip, target and the prep tools

The core never imports an add-on at module level (tests/test_addons.py holds
it to that): it asks for one here, when a command or a file needs it, and a
missing one is a message naming its install line, not a traceback.
"""

from __future__ import annotations

import importlib
import importlib.util

#: add-on -> (its package, the extra that installs it, what it is for)
ADDONS = {
    "grid": ("gmpas_grid", "grid", "lat/lon netCDF and Zarr files"),
    "chat": ("gmpas_chat", "chat", "the chat panel and its routes"),
    "tools": ("gmpas_tools", "tools", "remap and the mesh preparation tools"),
}


class MissingAddon(ModuleNotFoundError):
    """An add-on that is not installed; the message says how to install it."""


def hint(addon: str) -> str:
    package, extra, what = ADDONS[addon]
    return f'{what} need the {package} add-on: pip install "gmpas[{extra}]"'


def have(addon: str) -> bool:
    """Whether an add-on is installed, without importing it."""
    try:
        return importlib.util.find_spec(ADDONS[addon][0]) is not None
    except (ImportError, ValueError):
        return False


def require(addon: str, module: str = ""):
    """The add-on's package (or `module` inside it), or MissingAddon naming
    its install line."""
    package = ADDONS[addon][0]
    name = f"{package}.{module}" if module else package
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == package or exc.name.startswith(package + ".")):
            raise MissingAddon(hint(addon), name=package) from None
        raise


def missing(exc: BaseException) -> str:
    """The install line for the add-on an ImportError is about, or ""."""
    if isinstance(exc, MissingAddon):
        return str(exc)
    name = getattr(exc, "name", None) or ""
    for addon, (package, _, _) in ADDONS.items():
        if name == package or name.startswith(package + "."):
            return hint(addon)
    return ""
