"""Command line entry points: inspect, plot, and view MPAS output."""

from __future__ import annotations

import argparse
import faulthandler
import io
import os
import sys
import time
from pathlib import Path

from . import __version__
from .timing import Progress, clock

#: only the default port is allowed to wander when busy
DEFAULT_PORT = 8765

BANNER = r"""
    __    __    __
   /  \__/  \__/  \     g m p a s   {version}
   \__/  \__/  \__/
   /  \__/  \__/  \     MPAS output on its own mesh
   \__/  \__/  \__/
"""


def banner() -> str:
    return BANNER.format(version=__version__)


def human(n: float) -> str:
    """Bytes, at a glance."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


EXAMPLES = """
examples:
  gmpas info  run/history.2012-02-25_12.00.00.nc
  gmpas info  run/ --limit 10

  gmpas plot  run/history.2012-02-25_12.00.00.nc precipw -o pw.png
  gmpas plot  run/ theta -l 20 --cmap turbo -o theta20.png
  gmpas plot  'run/history.*.nc' precipw --all-steps -o 'frames/pw_{step:04d}.png' -j 8

  gmpas scrip run/init.nc -o mesh.scrip.nc  for conservative remapping weights
  gmpas remap  run/history.*.nc -o out/     the whole conversion, one command
  gmpas target -o dst.scrip.nc              reads target_domain from this directory
  gmpas target run/history.nc               and which fields would be remapped

  gmpas view  run/                          serve it, and print a URL to open
  gmpas view  run/ --host 0.0.0.0           on an HPC compute node

  gmpas prep hfun     hfun.py --check     the mesh you are about to build
  gmpas prep generate hfun.py -o mesh/    run JIGSAW and build it

`view` never opens a browser for you -- it prints the URL and, when that is on
another machine, the exact ssh command to reach it. Copy them; nothing here
needs a display. On a cluster the job runs on a compute node but your tunnel
lands on the login node, so bind all interfaces and tunnel to the node by name:

  compute node:  gmpas view /scratch/run/ --host 0.0.0.0
  your machine:  ssh -N -L 8765:<compute-node>:8765 <login-node>
                 then open http://localhost:8765

Any path may be a file, a directory, or a glob. A directory or glob is read as
one time series across files, which is how MPAS writes output.

environment:
  GMPAS_CACHE_DIR   where cached mesh geometry goes (default ~/.cache/gmpas/mesh)
  GMPAS_VALUES_CACHE_MB  field values held per series (default 512)
  GMPAS_VIEW_CACHE_MB    view indices and overlays held per viewer (default 256)
  JIGSAWDIR         the jigsaw executable, or the directory holding it
  MKGRIDFILE        the mkgrid executable, or the directory holding it
                    both required by `gmpas prep generate`
"""


def _shown(paths) -> str:
    return paths[0] if len(paths) == 1 else f"{paths[0]} (+{len(paths) - 1} more)"


def _generic_info(args) -> int:
    """A short summary of a regular lat/lon file (or run): grid, steps, fields."""
    from ncvista import GenericViewer

    gv = GenericViewer(args.path)
    try:
        print(f"# {gv.title}")
        if gv.needs_setup:
            print(f"grid      : not worked out -- {gv.setup_problem}")
            return 0
        lo, hi, la, lb = gv.home
        print(f"grid      : {gv.ny} x {gv.nx} ({gv.lat_name}, {gv.lon_name}), "
              f"{'global' if gv.cyclic else 'regional'}")
        print(f"extent    : lon {lo:.2f} .. {hi:.2f}, lat {la:.2f} .. {lb:.2f}")
        n = len(gv.files)
        span = f" ({gv.labels[0]} .. {gv.labels[-1]})" if gv.labels else ""
        print(f"steps     : {gv.steps} across {n} file{'s' if n != 1 else ''}{span}")
        rows = gv.describe()["variables"]
        on_map = [r for r in rows if r["spatial"]]
        print()
        print(f"## on the grid ({len(on_map)})")
        for r in on_map[:args.limit]:
            da = gv.ds[r["name"]]
            print(f"  {r['name']} {tuple(da.dims)}  {da.attrs.get('units', '')}".rstrip())
        if len(on_map) > args.limit:
            print(f"  ... and {len(on_map) - args.limit} more")
    finally:
        gv.close()
    return 0


def _info(args) -> int:
    from .data import plottable
    from .mesh import MpasMesh
    from .series import Series

    if not args.mesh_only and _kind(args) != "mpas":
        return _generic_info(args)
    series = None
    if args.mesh_only:
        mesh, ds = MpasMesh.load(args.path[0]), None
    else:
        series = Series(args.path, args.mesh or "")
        mesh, ds = series.mesh, series.first

    width = mesh.cell_width_km
    print(f"# {mesh.path.name}")
    print(f"cells     : {mesh.n_cells:,}")
    print(f"edges     : {mesh.n_edges:,}")
    print(f"kind      : {'global' if mesh.is_global else 'regional'} "
          f"({mesh.coverage * 100:.1f}% of its sphere)")
    lo, hi, la, lb = mesh.extent
    print(f"extent    : lon {lo:.2f} .. {hi:.2f}, lat {la:.2f} .. {lb:.2f}")
    print(f"cell size : {width.min():.1f} .. {width.max():.1f} km "
          f"(ratio {width.max() / width.min():.1f}x)")
    print(f"radius    : {mesh.sphere_radius:,.0f} m")
    if series is not None and series.n_files > 1:
        print(f"series    : {len(series)} steps across {series.n_files} files "
              f"({series.labels[0]} .. {series.labels[-1]})")

    if ds is not None:
        print()
        for dim, names in plottable(ds).items():
            if not names:
                continue
            print(f"## on {dim} ({len(names)})")
            for n in names[:args.limit]:
                print(f"  {n} {tuple(ds[n].dims)}  {ds[n].attrs.get('units', '')}".rstrip())
            if len(names) > args.limit:
                print(f"  ... and {len(names) - args.limit} more")
    if series is not None:
        series.close()
    return 0


def _sel(pairs) -> dict[str, int]:
    """Parse --sel dim=index pairs into what `select` wants.

    Names a field's other stacking axes -- `--sel nMonths=2` for ozone by
    month -- so --level is left meaning one axis and nothing is guessed.
    """
    out = {}
    for pair in pairs or []:
        name, eq, idx = pair.partition("=")
        if not eq or not name.strip():
            raise SystemExit(f"--sel wants dim=index, got {pair!r}")
        try:
            out[name.strip()] = int(idx)
        except ValueError:
            raise SystemExit(f"--sel index must be a whole number, got {idx!r}") from None
    return out


#: One open series per worker process, built once by `_worker_init` and reused
#: by every step that worker renders. Without it each step paid for a fresh
#: scan of every file in the run -- O(steps x files) opens -- plus its own
#: KD-tree build.
_WORKER: dict = {}


def _worker_init(paths, mesh_path):
    """Open the run once in this worker, and keep it."""
    import matplotlib
    matplotlib.use("Agg")

    from .series import Series

    _WORKER["series"] = Series(paths, mesh_path)


def _render_one(job):
    """Render a single step. Top level so it survives being sent to a worker."""
    import matplotlib
    matplotlib.use("Agg")

    from .data import field_label
    from .plot import cell_field, edge_field, vertex_field
    from .series import Series
    from .style import Style, save_figure

    paths, mesh_path, var, step, opts = job
    series = _WORKER.get("series")
    alone = series is None                 # -j 1 renders here
    if alone:
        series = Series(paths, mesh_path)
    try:
        da = series.dataarray(var, step)
        values = series.values(var, step=step, level=opts["level"],
                               sel=opts["sel"])
        style = Style.preset(opts["style"])
        label = field_label(da)
        title = opts["title"] or f"{var} — {series.labels[step]}"
        common = dict(label=label, title=title, style=style, cmap=opts["cmap"],
                      extent=opts["extent"] or None,
                      vmin=opts["vmin"], vmax=opts["vmax"])

        if "nCells" in da.dims:
            fig, _ = cell_field(series.mesh, values, method=opts["method"],
                                symmetric=opts["symmetric"], **common)
        elif "nVertices" in da.dims:
            fig, _ = vertex_field(series.mesh, values,
                                  symmetric=opts["symmetric"], **common)
        else:
            fig, _ = edge_field(series.mesh, values,
                                symmetric=opts["symmetric"], **common)
        out = save_figure(fig, opts["pattern"].format(step=step, var=var),
                          style=style)
    finally:
        if alone:
            series.close()
    return str(out)


def _plot_series(args) -> int:
    """Render every step, in parallel.

    Each worker opens the run once, in `_worker_init`, and keeps it. The mesh
    cache is memory-mapped, so the geometry is shared through the page cache,
    but the step scan and the KD-tree are not cached anywhere -- and paying
    those per STEP rather than per worker was most of the wall time of a batch
    render, growing with the length of the run while the rendering itself
    stayed flat. Resolving the mesh here also spares every worker the
    directory probe.
    """
    import os
    from multiprocessing import Pool

    from .series import Series

    series = Series(args.path, args.mesh or "")
    n = len(series)
    # Which file the mesh came from is already known now, so hand workers the
    # answer rather than the question: without this each job re-runs
    # `find_mesh_beside`, which opens every .nc in the directory until it finds
    # one carrying mesh variables. On a run of a few thousand history files,
    # over a parallel filesystem, that is thousands of round trips per frame.
    mesh_path = str(series.mesh.path)
    series.close()

    jobs = args.jobs or os.cpu_count() or 1
    jobs = max(1, min(jobs, n))
    opts = {
        "level": args.level, "sel": _sel(args.sel),
        "style": args.style, "cmap": args.cmap,
        "extent": args.extent, "symmetric": args.symmetric,
        "method": args.method, "title": args.title, "pattern": args.out,
        "vmin": args.vmin, "vmax": args.vmax,
    }
    work = [(args.path, mesh_path, args.var, s, opts) for s in range(n)]

    print(f"rendering {n} steps with {jobs} worker(s)", file=sys.stderr)
    if jobs == 1:
        for job in work:
            print(_render_one(job))
        return 0

    # one BLAS/OpenMP thread per worker, or the processes fight for the cores
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with Pool(jobs, initializer=_worker_init,
              initargs=(args.path, mesh_path)) as pool:
        for out in pool.imap_unordered(_render_one, work):
            print(out)
    return 0


def _generic_plot(args) -> int:
    """`gmpas plot` on a regular lat/lon file: the same figure the viewer's
    export draws (`GenericViewer.figure`), one step."""
    from ncvista import GenericViewer

    unsupported = [flag for flag, on in (
        ("--all-steps", args.all_steps), ("--sel", args.sel),
        ("--extent", args.extent), ("--symmetric", args.symmetric),
        ("--method", args.method != "auto")) if on]
    if unsupported:
        print(f"gmpas: {', '.join(unsupported)} "
              f"{'is' if len(unsupported) == 1 else 'are'} for MPAS output; "
              f"a lat/lon file plots one step (use `gmpas view` to export more)",
              file=sys.stderr)
        return 1
    gv = GenericViewer(args.path, strict=True)
    try:
        if args.var not in gv.ds:
            print(f"{args.var!r} not in {_shown(args.path)}. Variables: "
                  f"{list(gv.ds.data_vars)[:20]}", file=sys.stderr)
            return 1
        png = gv.figure(args.var, args.time, args.level, gv.home,
                        args.cmap or "viridis", args.vmin, args.vmax,
                        style=args.style)
    finally:
        gv.close()
    out = Path(args.out)
    out.write_bytes(png)
    print(out)
    return 0


def _plot(args) -> int:
    if args.vmin is not None and args.vmax is not None and args.vmin >= args.vmax:
        print(f"gmpas: --vmin ({args.vmin:g}) must be below --vmax ({args.vmax:g})",
              file=sys.stderr)
        return 1
    if _kind(args) != "mpas":
        return _generic_plot(args)
    if args.all_steps:
        # "{step" not "{step}" -- a format spec like {step:04d} is the normal
        # case and does not contain the bare placeholder
        if "{step" not in args.out:
            print("gmpas: --all-steps needs {step} in --out, "
                  "e.g. -o 'frames/mslp_{step:04d}.png'", file=sys.stderr)
            return 1
        return _plot_series(args)
    return _plot_single(args)


def _plot_single(args) -> int:
    from .data import field_label, plottable, spatial_dim
    from .plot import cell_field, edge_field, vertex_field
    from .series import Series
    from .style import Style, save_figure

    series = Series(args.path, args.mesh or "")
    mesh = series.mesh
    if args.var not in series.first:
        print(f"{args.var!r} not in {_shown(args.path)}. Available on cells: "
              f"{plottable(series.first)['nCells'][:20]}", file=sys.stderr)
        series.close()
        return 1

    da = series.dataarray(args.var, args.time)
    values = series.values(args.var, step=args.time, level=args.level,
                           sel=_sel(args.sel))
    dim = spatial_dim(da)
    kwargs = dict(label=field_label(da), title=args.title or args.var,
                  style=Style.preset(args.style), cmap=args.cmap,
                  extent=args.extent or None, symmetric=args.symmetric,
                  vmin=args.vmin, vmax=args.vmax)
    series.close()

    if dim == "nCells":
        fig, _ = cell_field(mesh, values, method=args.method, **kwargs)
    elif dim == "nEdges":
        kwargs.pop("symmetric")
        fig, _ = edge_field(mesh, values, symmetric=args.symmetric, **kwargs)
    elif dim == "nVertices":
        fig, _ = vertex_field(mesh, values, **kwargs)
    else:
        print(f"{args.var!r} lives on {dim}, which gmpas does not plot.",
              file=sys.stderr)
        return 1

    print(save_figure(fig, args.out, style=Style.preset(args.style)))
    return 0


def _fetch_coastlines(args) -> int:
    """Fetch every map layer at every scale: on a machine with internet,
    before gmpas is used where there is none (an HPC compute node)."""
    from . import naturalearth

    missing = naturalearth.fetch_all()
    if missing:
        print(f"gmpas: {missing} layer(s) could not be fetched", file=sys.stderr)
    return 1 if missing else 0


def _scrip(args) -> int:
    from gmpas_tools.scrip import coverage_of, write_scrip

    out, wrapped = write_scrip(args.path[0], args.out)
    frac = coverage_of(out)
    print(out)
    print(f"covers {frac * 100:.1f}% of the sphere")
    if wrapped:
        print(f"normalised {wrapped:,} longitudes onto [0, 2pi) — the source "
              f"file mixed conventions")
    print("\nnext, generate conservative weights with one of:")
    print(f"  ESMF_RegridWeightGen -s {out.name} -d dst.scrip.nc "
          f"-w map.nc -m conserve")
    print(f"  ncremap -s {out.name} -g dst.nc -m map.nc -a aave")
    print("then apply them; gmpas does not compute weights itself.")
    return 0


def _target(args) -> int:
    """Report the discovered configuration, and write the destination grid."""
    from gmpas_tools.config import CONFIG_NAMES, discover

    cfg = discover(args.dir, warn=False)
    where = cfg.directory
    print(f"# configuration in {where}")
    for role, name in CONFIG_NAMES.items():
        mark = "found  " if role in cfg.found else "absent "
        print(f"  {mark} {name}")

    domain = cfg.require_domain()          # raises with guidance when absent
    lat, lon = domain.lats(), domain.lons()
    print(f"\ntarget: {domain}")
    print(f"  {domain.size:,} cells")
    print(f"  covers  lon {lon[0] - domain.dlon / 2:.4f} .. "
          f"{lon[-1] + domain.dlon / 2:.4f}, "
          f"lat {lat[0] - domain.dlat / 2:.4f} .. "
          f"{lat[-1] + domain.dlat / 2:.4f}   (as requested)")
    print(f"  centres lon {lon[0]:.4f} .. {lon[-1]:.4f}, "
          f"lat {lat[0]:.4f} .. {lat[-1]:.4f}   "
          f"(inset half a cell, {domain.dlat / 2:.4f} deg)")

    if cfg.include or cfg.exclude:
        print()
        if cfg.include:
            print(f"include: {len(cfg.include)} field(s)")
        if cfg.exclude:
            print(f"exclude: {len(cfg.exclude)} field(s)")

    if args.path:
        from .series import Series
        series = Series(args.path, args.mesh or "")
        try:
            available = list(series.first.variables)
            selected, notes = cfg.select(available, warn=False)
        finally:
            series.close()
        sys.stdout.flush()
        for note in notes:
            print(f"  warning: {note}", file=sys.stderr)
        sys.stderr.flush()
        print(f"\nwould remap {len(selected)} field(s):")
        for name in selected:
            print(f"  {name}")

    if args.out:
        import shutil

        out = domain.to_scrip(args.out)
        print(f"\nwrote {out}")
        print("  pair it with the source grid:")
        print("    gmpas scrip <mesh>.nc -o src.scrip.nc")
        print(f"    ESMF_RegridWeightGen -s src.scrip.nc -d {out.name} "
              f"-w map.nc -m conserve --src_regional --dst_regional "
              f"--ignore_unmapped")
        if shutil.which("ESMF_RegridWeightGen") is None:
            sys.stdout.flush()
            print("\n  ESMF_RegridWeightGen is not on your PATH — install it with:",
                  file=sys.stderr)
            print("    conda install -c conda-forge esmf nco", file=sys.stderr)
            sys.stderr.flush()
    return 0


def _resolve_mesh(args, cfg, series):
    """Explicit flag, then mesh_file, then a self-describing file."""
    from .mesh import has_mesh

    if args.mesh:
        return Path(args.mesh), "--mesh"
    if cfg.mesh is not None:
        if not cfg.mesh.exists():
            raise SystemExit(f"gmpas: mesh_file names {cfg.mesh}, which does "
                             f"not exist")
        return cfg.mesh, "mesh_file"
    if has_mesh(series.first):
        return series.files[0], "the data file itself"
    return series.mesh.path, "found beside the data"


def _remap(args) -> int:
    """Read the config, build weights once, convert every file."""
    from gmpas_tools.config import CONFIG_NAMES, discover
    from gmpas_tools.remap import Weights, detect_cores, ensure_weights, remap_many

    from .series import Series

    print(banner())
    cfg = discover(args.dir)
    domain = cfg.require_domain()
    print(f"[1/3] configuration from {cfg.directory}")
    for role, name in CONFIG_NAMES.items():
        mark = "found " if role in cfg.found else "absent"
        print(f"        {mark}  {name}")
    print(f"  target: {domain}")
    print("  opening the run — building mesh geometry if it is not cached")

    series = Series(args.path, args.mesh or (str(cfg.mesh) if cfg.mesh else ""))
    try:
        mesh_path, how = _resolve_mesh(args, cfg, series)
        available = list(series.first.variables)
        fields, notes = cfg.select(available, warn=False)

        print(f"  input : {len(series.files)} file(s), "
              f"{series.mesh.n_cells:,} cells")
        print(f"  mesh  : {Path(mesh_path).name}  (from {how})")
        print(f"  fields: {len(fields)} selected of {len(available)} available")
        for note in notes:
            print(f"  warning: {note}")
        if not fields:
            raise SystemExit("gmpas: no fields selected — check include_fields")

        work = Path(args.out)

        # One number for how much of the machine this run gets: -j if given,
        # otherwise whatever the scheduler/affinity mask reports. It sizes
        # both the MPI ranks ESMF_RegridWeightGen gets below and the worker
        # pool that converts files in [3/3] -- not two separate knobs.
        detected, source = detect_cores()
        requested = args.jobs if args.jobs > 0 else detected

        print("\n[2/3] weights")
        weights_path, built = ensure_weights(
            mesh_path, domain, work, method=args.method,
            force=args.force_weights, ranks=requested,
        )
        weights = Weights.load(weights_path)
        if weights.n_a != series.mesh.n_cells:
            raise SystemExit(
                f"gmpas: weights are for {weights.n_a:,} cells but the mesh has "
                f"{series.mesh.n_cells:,}. Delete {weights_path.name} to rebuild."
            )
        # The same check for the other end of the map. Weights are cached as
        # map_<method>.nc in the output directory, keyed on neither grid, so
        # reusing an output directory after editing target_domain silently
        # reuses weights built for the old one. Without this the run gets all
        # the way into remapping and fails per file with numpy's `cannot
        # reshape array of size N into shape (nlat, nlon)`, which names
        # neither the weights nor the domain.
        expected = domain.nlat * domain.nlon
        if weights.n_b != expected:
            raise SystemExit(
                f"gmpas: weights map onto {weights.n_b:,} points but this "
                f"target domain is {domain.nlat} x {domain.nlon} = "
                f"{expected:,}. They were built for a different target grid — "
                f"rerun with --force-weights, or delete {weights_path.name}."
            )
    finally:
        series.close()

    todo = [(src, work / f"{src.stem}.remap.nc") for src in series.files]
    if not args.overwrite:
        existing = [(a, b) for a, b in todo if b.exists()]
        todo = [(a, b) for a, b in todo if not b.exists()]
    else:
        existing = []

    workers = max(1, min(requested, len(todo) or 1))

    print(f"\n[3/3] remapping {len(todo)} file(s) -> {work}/")
    if existing:
        print(f"  {len(existing)} already done — pass --overwrite to redo")
    if args.jobs > 0:
        print(f"  {workers} worker(s)  (-j {args.jobs}; "
              f"{detected} detected from {source})")
    else:
        print(f"  {workers} worker(s)  (detected from {source})")
        if workers == 1 and len(todo) > 1:
            import os
            machine = os.cpu_count() or 1
            print(f"        {source} says 1. If this job has more cores, set "
                  f"them with -j")
            print(f"        (this machine reports {machine}; "
                  f"-j {machine} would use them all)")

    t0 = time.perf_counter()
    total_slabs = 0
    written: list[Path] = []
    failures: list[tuple[str, str]] = []
    first_reported = False
    bar = Progress(len(todo)) if todo else None

    jobs = [(src, out, domain, fields) for src, out in todo]
    for info in remap_many(jobs, weights, weights_path, workers=workers):
        if bar:
            bar.advance()
        if info.get("error"):
            failures.append((info["source"], info["error"]))
            continue
        written.append(info["out"])
        total_slabs += info["slabs"]
        if not first_reported:
            first_reported = True
            if bar:
                bar.close()
            for name, why in info["skipped"]:
                print(f"  not remapped — {name}: {why}")
            print(f"  conservation error {info['conservation']:.1e} (0 is exact)")
            if not info.get("time_coord"):
                print("  no Time coordinate attached — the source carries no "
                      "xtime and its filename has no timestamp gmpas can read; "
                      "output cannot be sorted/concatenated by time")
    if bar:
        bar.close()

    for name, why in failures:
        print(f"  failed — {name}: {why}", file=sys.stderr)

    dt = time.perf_counter() - t0
    size = sum(p.stat().st_size for p in written if p.exists())
    print(f"\n{'-' * 60}")
    print("generated:")
    print(f"  {weights_path}  ({human(weights_path.stat().st_size)})"
          f"{'  [new]' if built else '  [reused]'}")
    for extra in ("src.scrip.nc", "dst.scrip.nc"):
        q = work / extra
        if q.exists():
            print(f"  {q}  ({human(q.stat().st_size)})")
    print(f"  {len(written)} remapped file(s) in {work}/  ({human(size)} total)")
    if failures:
        print(f"  {len(failures)} file(s) failed")
    print(f"\n{total_slabs:,} slabs in {clock(dt)}"
          + (f"  ({dt / len(written):.2f}s per file, "
             f"{len(written) / dt:.1f} files/s)" if written and dt else ""))
    return 1 if failures else 0


def _dashboard(args, data_path=None, mesh_path="", hfun_path="") -> int:
    """Serve whatever sources were asked for, on one port.

    Every command that opens a browser goes through here, so a run, the mesh it
    is on and the distance function behind that mesh are one server and one
    tunnel rather than three. An explicit --port is usually a tunnel already
    pointing at it, so listening elsewhere would be worse than failing.
    """
    from .dashboard import build, serve

    sources, banner = build(data_path, mesh_path, hfun_path,
                            nx=args.width, ny=args.height, background=True)
    # `--port` defaults to None rather than DEFAULT_PORT so that asking for a
    # port explicitly is distinguishable from not asking. Comparing the value
    # to DEFAULT_PORT instead meant `--port 8765` -- the natural thing to type
    # once an SSH tunnel is pinned to that port -- counted as "no preference"
    # and was allowed to wander to 8766 when busy, leaving the tunnel pointing
    # at nothing and looking, from the browser, exactly like a dead server.
    serve(sources, port=DEFAULT_PORT if args.port is None else args.port,
          host=args.host, open_browser=args.browser,
          strict_port=args.port is not None, banner=banner,
          token=not getattr(args, "no_token", False))
    return 0


def _kind(args) -> str:
    """MPAS or a regular lat/lon grid, decided from the file
    (`data.detect_kind`) and said once."""
    from .data import detect_kind

    kind, why = detect_kind(args.path, getattr(args, "mesh", "") or "")
    print(f"gmpas: {why}" + ("" if kind != "ask" else
                             " -- choose the dimensions in the browser"),
          file=sys.stderr)
    return kind


def _need_plot() -> None:
    """The viewer draws every frame with matplotlib, cartopy and pillow, which
    come with gmpas. In an environment that lacks them it would start, print
    its URL and then fail on each picture: say so now instead."""
    import importlib.util

    for name in ("PIL", "matplotlib", "cartopy"):
        if importlib.util.find_spec(name) is None:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


def _view(args) -> int:
    _need_plot()
    if getattr(args, "script", None):
        from . import script

        # a script that does not parse is an error here, before anything binds
        script.set_startup(Path(args.script).read_text())
    if _kind(args) != "mpas":                # "ask" opens the setup panel
        return _generic_view(args)
    return _dashboard(args, data_path=args.path, mesh_path=args.mesh or "",
                      hfun_path=args.hfun or "")


def _generic_view(args) -> int:
    """`gmpas view` on plain lat/lon-grid files, no mesh.

    Takes files, globs and directories like `gmpas view`, as one time axis;
    the steps are counted in the background so a long run starts at once.

    Bypasses `_dashboard`/`dashboard.build` entirely -- those assemble the
    MPAS run/mesh/hfun sources `GenericViewer` has no equivalent of. Reuses
    `dashboard.serve` directly instead: it only needs a list of `Source`,
    and a `Source.handler` is any BaseHTTPRequestHandler subclass, which
    `viewer._handler(generic_viewer, PAGE)` already is.
    """
    from ncvista import GenericViewer

    from .dashboard import Source, serve
    from .viewer import PAGE, _handler

    gv = GenericViewer(args.path, background_scan=True)
    n_files = len(gv.files)
    if gv.needs_setup:
        # Serve anyway: the page can ask which dimension is which, and that
        # conversation is far more use than this message was on its own.
        print(f"gmpas: {gv.setup_problem}\n"
              f"  starting anyway -- choose the dimensions in the browser.",
              file=sys.stderr)
        detail = f"{gv.title} · {n_files} file{'s' if n_files != 1 else ''} · " \
                 f"grid not worked out yet"
    else:
        counted = ("steps counted in the background" if gv.scanning
                   else f"{gv.steps} step{'s' if gv.steps != 1 else ''}")
        detail = (f"{gv.title} · {gv.nx}x{gv.ny} grid · {n_files} "
                  f"file{'s' if n_files != 1 else ''} · {counted}")
    source = Source("run", "data", detail, _handler(gv, PAGE))
    serve([source], port=DEFAULT_PORT if args.port is None else args.port,
          host=args.host, open_browser=args.browser,
          strict_port=args.port is not None,          # see the note in _dashboard
          banner=f"gmpas view · lat/lon grid · {gv.title}",
          token=not getattr(args, "no_token", False))
    return 0


def _prep_view(args) -> int:
    _need_plot()
    return _dashboard(args, mesh_path=args.mesh_file,
                      hfun_path=args.hfun or "")


def _prep_hfun(args) -> int:
    from gmpas_tools.hfunview import HfunViewer, report

    # --check is the whole point on a login node or in a script: the numbers
    # without a server, so a bad transition is caught before JIGSAW runs
    if args.check:
        print(report(HfunViewer(args.hfun_file)))
        return 0

    _need_plot()
    return _dashboard(args, mesh_path=args.mesh or "",
                      hfun_path=args.hfun_file)


def _prep_generate(args) -> int:
    from gmpas_tools.generate import generate, next_steps

    print(banner())
    print(f"generating a mesh from {args.hfun_file}")
    result = generate(args.hfun_file, out_dir=args.out, jigsaw=args.jigsaw,
                      qlim=args.qlim, init=args.init, force=args.force,
                      allow_steep=args.allow_steep, mkgrid=args.mkgrid,
                      skip_mkgrid=args.skip_mkgrid)
    print(next_steps(result, args.out))
    return 0


def _prep_scale(args) -> int:
    from gmpas_tools.scale import REGIONAL_WARNING_DEG, max_angular_distance_deg, scale_mesh

    extent = max_angular_distance_deg(args.mesh_file, args.tan_lat, args.tan_lon)
    if extent > REGIONAL_WARNING_DEG:
        print(f"gmpas: {args.mesh_file} reaches {extent:.0f} degrees from "
             f"the tangent point. gmpas prep scale is a regional-mesh tool: "
             f"its stereographic scale is only close to the requested "
             f"factor near the tangent point, and drifts -- past ~120 "
             f"degrees it starts making cells coarser instead of finer -- "
             f"the farther out it goes. See docs/preprocessing.md. To "
             f"reposition a refined region without this distortion, use "
             f"gmpas prep relocate instead.", file=sys.stderr)

    out_path = args.out or f"{Path(args.mesh_file).stem}.scaled.nc"
    out = scale_mesh(args.mesh_file, out_path, args.scale_factor,
                     args.tan_lat, args.tan_lon)
    print(f"{args.mesh_file} -> {out}  (x{args.scale_factor:g} around "
         f"{args.tan_lat:g}N, {args.tan_lon:g}E)")

    if not args.no_plot:
        from gmpas_tools.scale import plot_comparison

        plot_out = args.plot_out or f"{out.with_suffix('')}.compare.png"
        try:
            png = plot_comparison(args.mesh_file, out, plot_out)
            print(f"comparison plot: {png}")
        except ModuleNotFoundError as exc:
            print(f"gmpas: skipped the comparison plot -- {exc}. Rendering "
                 f"needs matplotlib and cartopy:  pip install --upgrade gmpas  "
                 f"(or pass --no-plot)", file=sys.stderr)
    return 0


def _prep_relocate(args) -> int:
    from gmpas_tools.relocate import relocate_mesh

    if (args.from_lat is None) != (args.from_lon is None):
        print("gmpas: --from-lat and --from-lon must be given together, "
             "or not at all (to auto-detect)", file=sys.stderr)
        return 1

    out_path = args.out or f"{Path(args.mesh_file).stem}.relocated.nc"
    out = relocate_mesh(args.mesh_file, out_path, args.tan_lat, args.tan_lon,
                        from_lat_deg=args.from_lat, from_lon_deg=args.from_lon)
    from_desc = (f"{args.from_lat:g}N, {args.from_lon:g}E" if args.from_lat is not None
                else "its finest cell")
    print(f"{args.mesh_file} -> {out}  ({from_desc} -> "
         f"{args.tan_lat:g}N, {args.tan_lon:g}E)")
    return 0


def _prep_create_region(args) -> int:
    from gmpas_tools.region import create_region, region_from_pts, write_graph_info

    if bool(args.polygon) == bool(args.pts):
        print("gmpas: give exactly one of --polygon or --pts", file=sys.stderr)
        return 1

    if args.pts:
        spec = region_from_pts(args.pts)
        boundary_lat, boundary_lon = spec.boundary_lat_deg, spec.boundary_lon_deg
        point_lat, point_lon = spec.point_lat_deg, spec.point_lon_deg
        out_path = args.out or f"{spec.name}.region.nc"
        boundary_desc = f"{spec.name} ({len(boundary_lat)}-point boundary)"
    else:
        try:
            points = [tuple(float(v) for v in token.split(",")) for token in args.polygon]
            if any(len(p) != 2 for p in points):
                raise ValueError
        except ValueError:
            print("gmpas: --polygon points must be 'lat,lon' pairs, e.g. "
                 "--polygon 40.0,-100.0 50.0,-100.0 50.0,-70.0", file=sys.stderr)
            return 1
        boundary_lat, boundary_lon = zip(*points, strict=True)
        point_lat, point_lon = args.point if args.point else (None, None)
        out_path = args.out or f"{Path(args.mesh_file).stem}.region.nc"
        boundary_desc = f"{len(points)}-point boundary"

    out = create_region(args.mesh_file, out_path, boundary_lat, boundary_lon,
                        point_lat_deg=point_lat, point_lon_deg=point_lon)
    print(f"{args.mesh_file} -> {out}  ({boundary_desc})")

    graph = write_graph_info(out, f"{out.with_suffix('')}.graph.info")
    print(f"partition file: {graph}")

    if not args.no_plot:
        from gmpas_tools.region import plot_region

        plot_out = args.plot_out or f"{out.with_suffix('')}.png"
        try:
            png = plot_region(out, plot_out)
            print(f"region plot: {png}")
        except ModuleNotFoundError as exc:
            print(f"gmpas: skipped the region plot -- {exc}. Rendering "
                 f"needs matplotlib and cartopy:  pip install --upgrade gmpas  "
                 f"(or pass --no-plot)", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gmpas",
        description="Plot MPAS output on its own native mesh, without regridding.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"gmpas {__version__}")
    # not required: a bare `gmpas` prints help rather than an argparse error
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    # Setting $GMPAS_CACHE_DIR by hand only works if the assignment precedes
    # `gmpas` on the command line; placed after the command (a common mistake)
    # it is silently taken as an ordinary positional argument instead. --cache-dir
    # can't be misplaced that way, so every subcommand that can build or read a
    # mesh cache accepts it.
    _cache_dir_opt = dict(
        metavar="DIR",
        help="mesh geometry cache directory for this run, overriding "
             "$GMPAS_CACHE_DIR (default: $GMPAS_CACHE_DIR or ~/.cache/gmpas/mesh)")

    def browser_opts(sp):
        """Opting *in* to a browser, and keeping the old opt-out accepted.

        Not opening one is now the default, so `--no-browser` asks for what
        already happens. It stays accepted and hidden rather than removed:
        it is in every existing job script, every note someone wrote down and
        this project's own older docs, and failing those runs with "unrecognized
        argument" to make a point about a flag that is now a no-op would be
        pure cost to the user.
        """
        sp.add_argument("--browser", action="store_true",
                        help="also try to open a browser here (off by "
                             "default: on a login or compute node this "
                             "usually lands in a terminal browser)")
        sp.add_argument("--no-browser", action="store_true",
                        help=argparse.SUPPRESS)
        sp.add_argument("--no-token", action="store_true",
                        help="serve without an access token. By default the "
                             "printed address carries one that every request "
                             "needs, since other users of a shared node can "
                             "reach the same port; drop it only behind access "
                             "control of your own")

    def common(sp):
        # nargs="+" so an unquoted glob works too: the shell expands it into
        # many arguments, and Series.expand already accepts a list
        sp.add_argument("path", nargs="+", metavar="PATH",
                        help="file, directory, or glob (quoted or not)")
        sp.add_argument("-m", "--mesh", help="mesh file, if not alongside the data")
        sp.add_argument("--cache-dir", **_cache_dir_opt)

    i = sub.add_parser("info", help="summarise a mesh and its variables")
    common(i)
    i.add_argument("--mesh-only", action="store_true",
                   help="treat the file as a mesh and skip the variable listing")
    i.add_argument("--limit", type=int, default=40, help="variables to list per group")
    i.set_defaults(func=_info)

    o = sub.add_parser("plot", help="render one field to a PNG")
    common(o)
    o.add_argument("var", help="variable to plot")
    o.add_argument("-o", "--out", default="plot.png", help="output path")
    o.add_argument("-t", "--time", type=int, default=0)
    o.add_argument("-l", "--level", type=int, default=0)
    o.add_argument("--sel", action="append", metavar="DIM=INDEX",
                   help="pin another stacking axis, e.g. --sel nMonths=2; "
                        "repeatable. Also names an axis outright, e.g. "
                        "--sel nIsoLevels=3")
    o.add_argument("--method", default="auto", choices=["auto", "poly", "raster"])
    o.add_argument("--cmap", default="")
    o.add_argument("--extent", default="",
                   help="a place ('papua new guinea'), a box 'west,east,south,north', "
                        "or blank to fit the mesh")
    o.add_argument("--style", default="paper",
                   choices=["paper", "poster", "notebook", "mesh"])
    o.add_argument("--symmetric", action="store_true",
                   help="diverging colormap centred on zero, for anomalies")
    o.add_argument("--vmin", type=float, default=None,
                   help="colour scale minimum (default: 2nd percentile of the step)")
    o.add_argument("--vmax", type=float, default=None,
                   help="colour scale maximum (default: 98th percentile of the step); "
                        "give both to keep --all-steps frames comparable")
    o.add_argument("--title", default="")
    o.add_argument("--all-steps", action="store_true",
                   help="render every step in the series; --out needs {step}")
    o.add_argument("-j", "--jobs", type=int, default=0,
                   help="parallel workers for --all-steps (default: all cores)")
    o.set_defaults(func=_plot)

    f = sub.add_parser("fetch-coastlines",
                       help="fetch the coastlines and map features once, for offline use",
                       description="Fetch the coastlines and map features (Natural "
                                   "Earth) at every scale, on a machine with internet, "
                                   "for use where there is none. They go to cartopy's "
                                   "data folder; set CARTOPY_DATA_DIR to read them from "
                                   "a copied folder instead.")
    f.set_defaults(func=_fetch_coastlines)

    c = sub.add_parser("scrip", help="write the mesh as a SCRIP grid file")
    common(c)
    c.add_argument("-o", "--out", default="mesh.scrip.nc", help="output path")
    c.set_defaults(func=_scrip)

    t = sub.add_parser("target", help="show the discovered config and write "
                                     "the destination grid")
    t.add_argument("path", nargs="*", help="optional data file, to list the "
                                           "fields that would be remapped")
    t.add_argument("-m", "--mesh", help="mesh file, if not alongside the data")
    t.add_argument("-d", "--dir", help="where to look for the config files "
                                       "(default: the working directory)")
    t.add_argument("-o", "--out", help="write the target grid as SCRIP here")
    t.add_argument("--cache-dir", **_cache_dir_opt)
    t.set_defaults(func=_target)

    r = sub.add_parser("remap", help="conservatively remap a run to a lat-lon grid")
    common(r)
    r.add_argument("-o", "--out", default="remapped",
                   help="directory for the weights and the output files")
    r.add_argument("-d", "--dir", help="where to look for the config files "
                                       "(default: the working directory)")
    r.add_argument("--method", default="conserve",
                   choices=["conserve", "conserve2nd"],
                   help="ESMF regrid method (default: first-order conservative)")
    r.add_argument("--force-weights", action="store_true",
                   help="rebuild map.nc even if it already exists")
    r.add_argument("--overwrite", action="store_true",
                   help="rewrite output files that already exist")
    r.add_argument("-j", "--jobs", type=int, default=0,
                   help="parallel workers, and MPI ranks for weight "
                        "generation if srun/mpirun is available (default: "
                        "the cores this job was given, from the scheduler "
                        "or the affinity mask)")
    r.set_defaults(func=_remap)

    v = sub.add_parser("view", help="browse a file interactively in a browser")
    common(v)
    v.add_argument("--hfun", help="also serve the JIGSAW hfun.py behind this "
                                  "mesh, as a third page on the same port")
    v.add_argument("-p", "--port", type=int, default=None,
                   help=f"port (default {DEFAULT_PORT}; the default wanders "
                        f"if busy, an explicit one fails instead)")
    v.add_argument("--host", default="127.0.0.1",
                   help="interface to bind. Use 0.0.0.0 on an HPC compute "
                        "node so a tunnel from the login node can reach it")
    v.add_argument("--width", type=int, default=1200, help="raster width in pixels")
    v.add_argument("--height", type=int, default=700)
    v.add_argument("--script", metavar="FILE",
                   help="open on the view this script describes: lines of "
                        "key = value (var, time, level, cmap, levels, proj, "
                        "region, ...), as the page's script box writes them")
    browser_opts(v)
    v.set_defaults(func=_view)

    # -- preprocessing ---------------------------------------------------
    # Everything above is postprocessing: it opens a run and renders, remaps or
    # exports it. `prep` is the other end of the pipeline -- building a mesh and
    # looking at it before any model output exists -- so it gets its own
    # namespace rather than more top-level verbs. Mesh generation (#15) belongs
    # here next, as `gmpas prep generate`.
    pre = sub.add_parser("prep", help="preprocessing: inspect and build meshes",
                         description="Preprocessing steps, which run before "
                                     "there is any model output to plot.")
    presub = pre.add_subparsers(dest="prep_cmd",
                                metavar="{view,hfun,generate,scale,relocate,"
                                        "create-region}")
    # a bare `gmpas prep` should list its steps, not error
    pre.set_defaults(func=lambda _a, _p=pre: (_p.print_help(), 0)[1])

    pv = presub.add_parser("view", help="browse a mesh file on its own, "
                                        "with no output data")
    pv.add_argument("mesh_file", metavar="MESH", help="MPAS mesh file")
    pv.add_argument("--hfun", help="also serve the JIGSAW hfun.py behind this "
                                   "mesh, so intent and result are one click "
                                   "apart")
    pv.add_argument("-p", "--port", type=int, default=None,
                    help=f"port (default {DEFAULT_PORT}; the default wanders "
                         f"if busy, an explicit one fails instead)")
    pv.add_argument("--host", default="127.0.0.1",
                    help="interface to bind. Use 0.0.0.0 on an HPC compute "
                         "node so a tunnel from the login node can reach it")
    pv.add_argument("--width", type=int, default=1200,
                    help="raster width in pixels")
    pv.add_argument("--height", type=int, default=700)
    browser_opts(pv)
    pv.add_argument("--cache-dir", **_cache_dir_opt)
    pv.set_defaults(func=_prep_view)

    ph = presub.add_parser("hfun", help="browse a JIGSAW distance function "
                                        "before any mesh exists")
    ph.add_argument("hfun_file", metavar="HFUN",
                    help="a JIGSAW hfun.py defining hfun_min and "
                         "get_hfun(lon, lat); a directory is read as its "
                         "hfun.py")
    ph.add_argument("--check", action="store_true",
                    help="print the resolution report and exit, without "
                         "serving anything")
    ph.add_argument("--mesh", help="also serve a mesh built from this hfun, "
                                   "to compare what was asked for against "
                                   "what came out")
    ph.add_argument("-p", "--port", type=int, default=None,
                    help=f"port (default {DEFAULT_PORT}; the default wanders "
                         f"if busy, an explicit one fails instead)")
    ph.add_argument("--host", default="127.0.0.1",
                    help="interface to bind. Use 0.0.0.0 on an HPC compute "
                         "node so a tunnel from the login node can reach it")
    ph.add_argument("--width", type=int, default=1200,
                    help="raster width in pixels")
    ph.add_argument("--height", type=int, default=700)
    browser_opts(ph)
    ph.add_argument("--cache-dir", **_cache_dir_opt)
    ph.set_defaults(func=_prep_hfun)

    pg = presub.add_parser("generate", help="run JIGSAW to build a mesh from "
                                            "an hfun.py")
    pg.add_argument("hfun_file", metavar="HFUN",
                    help="a JIGSAW hfun.py defining hfun_min and "
                         "get_hfun(lon, lat)")
    pg.add_argument("-o", "--out", default="mesh",
                   help="directory for the JIGSAW files (default: mesh/)")
    pg.add_argument("--jigsaw", help="the jigsaw executable, or the directory "
                                     "holding it. Overrides $JIGSAWDIR, which "
                                     "is otherwise required")
    pg.add_argument("--mkgrid", help="the mkgrid executable, or the directory "
                                     "holding it. Overrides $MKGRIDFILE, which "
                                     "is otherwise required")
    pg.add_argument("--skip-mkgrid", action="store_true",
                    help="stop after the Save* files, without building "
                         "grid.nc (then $MKGRIDFILE is not needed)")
    pg.add_argument("--init", help="a JIGSAW mesh file of initial points, for "
                                   "a quasi-uniform mesh with icosahedral "
                                   "structure (INIT_FILE)")
    pg.add_argument("--qlim", type=float, default=0.9375,
                    help="JIGSAW's OPTM_QLIM mesh-quality limit "
                         "(default 0.9375)")
    pg.add_argument("--force", action="store_true",
                    help="regenerate even if MESH.msh already exists")
    pg.add_argument("--allow-steep", action="store_true",
                    help="generate even if the cell size gradient is above "
                         "the guideline")
    pg.add_argument("--cache-dir", **_cache_dir_opt)
    pg.set_defaults(func=_prep_generate)

    ps = presub.add_parser("scale", help="rescale a regional mesh around a "
                                        "tangent point")
    ps.add_argument("mesh_file", metavar="MESH",
                    help="a unit-sphere mesh straight off JIGSAW/mkgrid "
                         "(gmpas prep generate); not a mesh already run "
                         "through init_atmosphere")
    ps.add_argument("-o", "--out",
                    help="output path (default: <mesh stem>.scaled.nc)")
    ps.add_argument("--scale-factor", type=float, required=True,
                    help="values > 1 increase resolution (shrink cells)")
    ps.add_argument("--tan-lat", type=float, required=True,
                    help="latitude of the tangent point, in degrees")
    ps.add_argument("--tan-lon", type=float, required=True,
                    help="longitude of the tangent point, in degrees")
    ps.add_argument("--no-plot", action="store_true",
                    help="skip the before/after cell-width comparison PNG")
    ps.add_argument("--plot-out",
                    help="comparison PNG path (default: <out stem>.compare.png)")
    ps.add_argument("--cache-dir", **_cache_dir_opt)
    ps.set_defaults(func=_prep_scale)

    pr = presub.add_parser("relocate", help="move a mesh's refined region to "
                                            "a new tangent point, without "
                                            "resizing it")
    pr.add_argument("mesh_file", metavar="MESH", help="a global or regional mesh")
    pr.add_argument("-o", "--out",
                    help="output path (default: <mesh stem>.relocated.nc)")
    pr.add_argument("--tan-lat", type=float, required=True,
                    help="latitude to move the refined region to, in degrees")
    pr.add_argument("--tan-lon", type=float, required=True,
                    help="longitude to move the refined region to, in degrees")
    pr.add_argument("--from-lat", type=float,
                    help="latitude the refined region is currently at "
                         "(default: auto-detected from the mesh's finest cell)")
    pr.add_argument("--from-lon", type=float,
                    help="longitude the refined region is currently at "
                         "(default: auto-detected from the mesh's finest cell)")
    pr.add_argument("--cache-dir", **_cache_dir_opt)
    pr.set_defaults(func=_prep_relocate)

    pc = presub.add_parser("create-region", help="crop a global (or larger "
                                                 "regional) mesh to a "
                                                 "boundary-defined subset")
    pc.add_argument("mesh_file", metavar="MESH", help="a global or regional mesh")
    pc.add_argument("-o", "--out",
                    help="output path (default: <mesh stem>.region.nc)")
    pc.add_argument("--polygon", nargs="+", metavar="LAT,LON",
                    help="boundary vertices as 'lat,lon' pairs, in degrees, "
                         "at least 3 (e.g. --polygon 40,-100 50,-100 50,-70). "
                         "Exactly one of --polygon or --pts is required")
    pc.add_argument("--pts", metavar="FILE",
                    help="a .pts region-specification file (the format "
                         "MPAS-Limited-Area's create_region uses -- Name/"
                         "Type/Point, plus a Radius for a circle, Semi-"
                         "major-axis/Semi-minor-axis/Orientation-angle for "
                         "an ellipse, or boundary coordinate lines for a "
                         "custom polygon). 'channel' regions are not "
                         "supported. An alternative to --polygon")
    pc.add_argument("--point", type=float, nargs=2, metavar=("LAT", "LON"),
                    help="a point known to be inside the boundary (default: "
                         "the polygon's spherical centroid -- only reliable "
                         "for a convex boundary)")
    pc.add_argument("--no-plot", action="store_true",
                    help="skip the boundary-zone PNG")
    pc.add_argument("--plot-out",
                    help="region plot path (default: <out stem>.png)")
    pc.add_argument("--cache-dir", **_cache_dir_opt)
    pc.set_defaults(func=_prep_create_region)
    return p


#: what a module built for NumPy 1.x says when it is loaded under NumPy 2.x
_NUMPY_ABI_SIGNS = ("_ARRAY_API not found", "numpy.core.multiarray failed to import",
                    "compiled using NumPy 1.x", "numpy.core._multiarray_umath")


def numpy_abi_problem(exc: BaseException) -> str | None:
    """One readable message for a NumPy 1.x/2.x mix, or None if it is not one.

    The usual cause is two Python stacks on one path: gmpas and a new NumPy
    from `pip install --user` or a conda env, beside matplotlib (or numexpr,
    bottleneck) from the system's own packages, built for NumPy 1.x. The
    traceback that follows is long and names neither copy, so this says
    which interpreter, which gmpas and which module, and how to fix it
    (issue #153). GMPAS_DEBUG=1 shows the full traceback instead.
    """
    import traceback

    chain, seen = [], set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        chain.append(e)
        e = e.__cause__ or e.__context__
    if not any(sign in str(e) for e in chain for sign in _NUMPY_ABI_SIGNS):
        return None

    # the deepest frame outside numpy itself is the module that was built
    # for the other NumPy
    culprit = ""
    for e in chain:
        for frame in reversed(traceback.extract_tb(e.__traceback__)):
            name = frame.filename
            if ("-packages" in name and "/numpy/" not in name
                    and "/gmpas/" not in name):
                culprit = name
                break
        if culprit:
            break
    try:
        import numpy
        numpy_where = f"{numpy.__version__} from {Path(numpy.__file__).parent}"
    except Exception:                                   # noqa: BLE001
        numpy_where = "could not be imported"
    from . import __file__ as gmpas_file

    lines = [
        "gmpas: a module built for NumPy 1.x was loaded under NumPy 2.x, so it "
        "cannot run.",
        f"  python : {sys.executable}",
        f"  gmpas  : {Path(gmpas_file).parent}",
        f"  numpy  : {numpy_where}",
    ]
    if culprit:
        lines.append(f"  module : {culprit}")
    lines += [
        "Two Python stacks are mixed: usually a `pip install --user` copy, or a",
        "conda environment, beside the system's own packages. To fix it, install",
        "gmpas into the environment that should run it, and keep ~/.local out:",
        '  python -m pip install --upgrade gmpas',
        "  export PYTHONNOUSERSITE=1       # in a conda env: conda env config vars set "
        "PYTHONNOUSERSITE=1",
        "  which -a gmpas                  # a ~/.local/bin/gmpas listed first is a stray "
        "copy:",
        "                                  #   remove it with the pip that installed it",
        "Set GMPAS_DEBUG=1 to see the full traceback.",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    # A fatal signal is not an exception and cannot be caught below: SIGBUS
    # from a memory-mapped page the filesystem could not supply kills the
    # process where it stands, and all the user sees is `Bus error`. This
    # installs a C-level handler that prints the Python traceback first, so
    # such a death at least says which line and which array (issue #19).
    # It writes to a real file descriptor, which a captured or wrapped stderr
    # does not have -- and a missing crash dump is not worth failing over.
    try:
        faulthandler.enable()
    except (AttributeError, ValueError, io.UnsupportedOperation):
        pass

    # Python block-buffers stdout when it is not a terminal, so under a job
    # scheduler or through a pipe none of the progress appears until the run
    # ends -- which looks exactly like a command producing no output at all.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):        # not a regular stream
        pass

    parser = build_parser()
    args = parser.parse_args(argv)

    # `gmpas` on its own is a request to see what it can do, not a mistake
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 0

    # --cache-dir is the safe way to point the mesh cache somewhere other than
    # $GMPAS_CACHE_DIR: setting the env var by hand only works if the
    # assignment precedes `gmpas` on the command line (`X=y gmpas ...`); placed
    # after the command it is silently swallowed as an ordinary argument
    # instead (issue seen in practice: `GMPAS_CACHE_DIR=/x` ended up baked into
    # a mesh filename). This flag can't be misplaced that way.
    if getattr(args, "cache_dir", None):
        os.environ["GMPAS_CACHE_DIR"] = args.cache_dir

    from . import _addons, timing
    from .mesh import MeshCacheError
    try:
        from gmpas_tools.generate import GenerateError
        from gmpas_tools.remap import RemapError
    except ModuleNotFoundError:          # no tools add-on: neither can be raised
        GenerateError = RemapError = MeshCacheError

    # --cache-dir may have just rewritten the environment, and GMPAS_TIMING is
    # read when `step` is bound rather than on every call, so re-resolve here
    # to catch anything set between import and now.
    timing.refresh()

    try:
        with timing.step("cli.total", cmd=getattr(args, "cmd", None)):
            return args.func(args)
    except (RemapError, MeshCacheError, GenerateError) as exc:
        print(f"\ngmpas: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # `gmpas info big.nc | head`: the reader has what it wanted. Say
        # nothing, and point stdout at nothing so Python's own flush at exit
        # does not raise the same error again with a traceback
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0
    except (OSError, KeyError, ValueError) as exc:
        # OSError rather than FileNotFoundError alone: a file that is present
        # but unreadable -- truncated mid-transfer, still being written by a
        # running model, no permission on a shared scratch directory -- is
        # exactly as much a user's problem to fix and as little a bug, and it
        # used to come out as a netCDF traceback. A KeyError's own str() wraps
        # its message in quotes; the message is what is said.
        said = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"gmpas: {said}", file=sys.stderr)
        return 1
    except (ImportError, AttributeError) as exc:
        # an add-on that is not installed: say which extra brings it
        missing = _addons.missing(exc)
        if missing:
            print(f"gmpas: {missing}", file=sys.stderr)
            return 1
        # ModuleNotFoundError is an ImportError, so both arrive here
        problem = numpy_abi_problem(exc)
        if problem is not None and not os.environ.get("GMPAS_DEBUG"):
            print(problem, file=sys.stderr)
            return 1
        if isinstance(exc, ModuleNotFoundError):
            print(f"gmpas: {exc}. Drawing needs matplotlib, cartopy and pillow, which "
                  f"come with gmpas — this environment lacks them:  "
                  f"pip install --upgrade gmpas",
                  file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
