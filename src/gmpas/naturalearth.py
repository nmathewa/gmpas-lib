"""Natural Earth layers -- coastlines, borders, land, rivers -- had without
ever failing a plot.

cartopy downloads a layer the first time it is drawn. On an HPC node with no
internet that download fails, and behind a firewall that drops packets it
hangs for minutes; with a read-only home it cannot even be saved. So a layer
is asked for here first: on disk, it is used; not on disk, it is fetched for
a few seconds at most; not to be had, it is left out of the picture, said
once on stderr, and not tried again for a while. `gmpas fetch-coastlines`
fetches them all on a machine with internet.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

#: layer -> (Natural Earth category, name)
LAYERS = {
    "coastlines": ("physical", "coastline"),
    "borders": ("cultural", "admin_0_boundary_lines_land"),
    "states": ("cultural", "admin_1_states_provinces_lines"),
    "land": ("physical", "land"),
    "ocean": ("physical", "ocean"),
    "lakes": ("physical", "lakes"),
    "rivers": ("physical", "rivers_lake_centerlines"),
}
SCALES = ("10m", "50m", "110m")
#: how long a drawing waits for a download before going on without the layer
FETCH_SECONDS = 10.0
#: how long a failed layer is not asked for again
RETRY_SECONDS = 600.0

_lock = threading.Lock()
_failed: dict[tuple, float] = {}
_warned = False
_prepared = False


def _can_write(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return os.access(folder, os.W_OK)


def prepare() -> None:
    """Point cartopy at a folder it can write, when its own is not one (a
    read-only home): the user's cache folder, else the temporary folder."""
    global _prepared
    if _prepared:
        return
    import cartopy

    _prepared = True
    if _can_write(Path(cartopy.config["data_dir"])):
        return
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    for folder in (cache / "gmpas" / "cartopy",
                   Path(tempfile.gettempdir()) / "gmpas-cartopy"):
        if _can_write(folder):
            cartopy.config["data_dir"] = folder
            return


def on_disk(category: str, name: str, scale: str) -> bool:
    """Whether a layer is already on this machine (nothing is fetched)."""
    import cartopy
    from cartopy.io import Downloader

    fmt = {"config": cartopy.config, "category": category, "name": name,
           "resolution": scale}
    try:
        d = Downloader.from_config(("shapefiles", "natural_earth", scale, category, name))
        # pre_downloaded_path is where such a file would be, whether or not it is
        pre = d.pre_downloaded_path(fmt)
        return bool(pre and Path(pre).exists()) or Path(d.target_path(fmt)).exists()
    except Exception:
        return False


def _fetch(category: str, name: str, scale: str, wait: float | None) -> str:
    """Fetch a layer, waiting at most `wait` seconds: "" when it is there,
    else why not. A fetch still running when the wait ends carries on, and
    the layer is used once it lands."""
    from cartopy.io import shapereader

    said: dict = {}

    def run():
        try:
            shapereader.natural_earth(resolution=scale, category=category, name=name)
            said["ok"] = True
        except Exception as exc:              # offline, refused, unwritable
            said["why"] = str(exc) or type(exc).__name__

    if wait is None:
        run()
    else:
        worker = threading.Thread(target=run, daemon=True, name="gmpas-naturalearth")
        worker.start()
        worker.join(wait)
    if said.get("ok"):
        return ""
    return said.get("why") or f"no answer within {wait:g} s"


def _warn(why: str) -> None:
    global _warned
    if _warned:
        return
    _warned = True
    import cartopy

    print(f"gmpas: coastlines and map features are not available here ({why}); "
          f"drawing without them. Fetch them once with `gmpas fetch-coastlines` on a "
          f"machine with internet (they go to {cartopy.config['data_dir']}), or set "
          f"CARTOPY_DATA_DIR to a folder that has them.", file=sys.stderr)


def available(category: str, name: str, scale: str) -> bool:
    """Whether a layer can be drawn now: on disk, or fetched within
    FETCH_SECONDS. A failure is remembered for RETRY_SECONDS."""
    prepare()
    if on_disk(category, name, scale):
        return True
    key = (category, name, scale)
    with _lock:
        failed_at = _failed.get(key)
        if failed_at is not None and time.monotonic() - failed_at < RETRY_SECONDS:
            return False
    why = _fetch(category, name, scale, FETCH_SECONDS)
    if not why:
        return True
    with _lock:
        _failed[key] = time.monotonic()
    _warn(why)
    return False


def pick(category: str, name: str, scale: str) -> str | None:
    """The scale to draw a layer at: `scale`, else the next coarser one that
    can be had, else None -- leave the layer out."""
    for each in SCALES[SCALES.index(scale):]:
        if on_disk(category, name, each):
            return each
    for each in SCALES[SCALES.index(scale):]:
        if available(category, name, each):
            return each
    return None


def fetch_all(scales=SCALES, out=sys.stdout) -> int:
    """Fetch every layer at every scale, as long as each takes: for a machine
    with internet, before the layers are needed offline. Returns the number
    that could not be fetched."""
    import cartopy

    prepare()
    print(f"into {cartopy.config['data_dir']}", file=out)
    missing = 0
    for scale in scales:
        for layer, (category, name) in LAYERS.items():
            if on_disk(category, name, scale):
                print(f"  {layer} {scale}: there already", file=out)
                continue
            why = _fetch(category, name, scale, None)
            print(f"  {layer} {scale}: {'fetched' if not why else 'failed: ' + why}",
                  file=out)
            missing += bool(why)
    return missing
