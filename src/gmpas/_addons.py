"""The optional parts of gmpas, and how the core reaches them.

The core is the MPAS viewer. Three parts are add-ons, each on its own branch
of the repository and installed from git (`install_line` gives the command):

    gmpas_grid    branch grid     the lat/lon netCDF and Zarr viewer
    gmpas_chat    branch chat     the chat panel, with API models
    gmpas_tools   branch tools    remap, scrip and the mesh preparation tools

The core never imports an add-on at module level (tests/test_addons.py holds
it to that): it asks for one here, when a command or a file needs it, and a
missing one is a message naming its install line, not a traceback.
"""

from __future__ import annotations

import importlib
import importlib.util

#: add-on -> (its package, its branch, what it is for)
ADDONS = {
    "grid": ("gmpas_grid", "grid", "lat/lon netCDF and Zarr files"),
    "chat": ("gmpas_chat", "chat", "the chat panel and its routes"),
    "tools": ("gmpas_tools", "tools", "remap and the mesh preparation tools"),
}
REPO = "https://github.com/nmathewa/gmpas-lib"

#: The version of what an add-on plugs into: these functions, the page's
#: add-on slots and routes (viewer.PAGE_ADDONS, _dressed, the `page` module
#: contract) and the core helpers the add-ons import. An add-on says which
#: it was built for as `CORE_API` in its package; core refuses, with the
#: add-on's install line, one built for another -- so updating gmpas from
#: PyPI says what to update rather than failing deep inside a request.
#: Raised only when that surface changes incompatibly.
API = 1


def install_line(addon: str) -> str:
    """The command that installs an add-on, from its branch."""
    _, branch, _ = ADDONS[addon]
    return f'pip install "git+{REPO}@{branch}#subdirectory=packages/gmpas-{branch}"'


class MissingAddon(ModuleNotFoundError):
    """An add-on that is not installed; the message says how to install it."""


def hint(addon: str) -> str:
    package, _, what = ADDONS[addon]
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
                f"({_core_version()}) offers {API}: update the add-on with "
                f"{install_line(addon)}", name=package)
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
