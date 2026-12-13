"""The optional parts of gmpas, and how the core reaches them.

The core is the MPAS viewer. Three parts are add-ons, each its own package
in its own repository (`install_line` gives the command):

    ncvista       on PyPI as ncvista        the lat/lon netCDF and Zarr viewer
    ncchat        private, not released     the chat panel, with API models
    gmpas_tools   on PyPI as gmpas-tools    remap, scrip and the mesh preparation tools

The core never imports an add-on at module level (tests/test_addons.py holds
it to that): it asks for one here, when a command or a file needs it, and a
missing one is a message naming its install line, not a traceback.
"""

from __future__ import annotations

import importlib
import importlib.util

#: add-on -> (its package, its name on PyPI or None for a private one, what it
#: is for). A private add-on is never named with an install line: its name is
#: free on PyPI, and gmpas must not send anyone to whoever registers it.
ADDONS = {
    "grid": ("ncvista", "ncvista", "lat/lon netCDF and Zarr files"),
    "chat": ("ncchat", None, "the chat panel and its routes"),
    "tools": ("gmpas_tools", "gmpas-tools", "remap and the mesh preparation tools"),
}

#: The version of what an add-on plugs into: these functions, the page's
#: add-on slots and routes (viewer.PAGE_ADDONS, _dressed, the `page` module
#: contract) and the core helpers the add-ons import. An add-on says which
#: it was built for as `CORE_API` in its package; core refuses, with the
#: add-on's install line, one built for another -- so updating gmpas from
#: PyPI says what to update rather than failing deep inside a request.
#: Raised only when that surface changes incompatibly.
API = 1


def install_line(addon: str) -> str:
    """The command that installs an add-on from PyPI, or "" for a private one."""
    released = ADDONS[addon][1]
    return f"pip install {released}" if released else ""


class MissingAddon(ModuleNotFoundError):
    """An add-on that is not installed; the message says how to install it."""


def hint(addon: str) -> str:
    package, _, what = ADDONS[addon]
    if not install_line(addon):
        return f"{what} are a private add-on ({package}), not part of the public gmpas"
    return f"{what} need the {package} add-on: {install_line(addon)}"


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
        top = importlib.import_module(package)
        built_for = getattr(top, "CORE_API", API)
        if built_for != API:
            raise MissingAddon(
                f"{package} was built for gmpas add-on API {built_for}, and this gmpas "
                f"({_core_version()}) offers {API}: update the add-on"
                + (f" with pip install --upgrade {ADDONS[addon][1]}"
                   if ADDONS[addon][1] else ""), name=package)
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if isinstance(exc, MissingAddon):
            raise
        if exc.name and (exc.name == package or exc.name.startswith(package + ".")):
            raise MissingAddon(hint(addon), name=package) from None
        raise


def _core_version() -> str:
    from . import __version__

    return __version__


def missing(exc: BaseException) -> str:
    """The install line for the add-on an ImportError is about, or ""."""
    if isinstance(exc, MissingAddon):
        return str(exc)
    name = getattr(exc, "name", None) or ""
    for addon, (package, _, _) in ADDONS.items():
        if name == package or name.startswith(package + "."):
            return hint(addon)
    return ""
