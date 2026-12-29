# gmpas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21987067.svg)](https://doi.org/10.5281/zenodo.21987067)
[![tests](https://github.com/nmathewa/gmpas-lib/actions/workflows/tests.yml/badge.svg)](https://github.com/nmathewa/gmpas-lib/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/gmpas)](https://pypi.org/project/gmpas/)
[![docs](https://readthedocs.org/projects/gmpas/badge/?version=latest)](https://gmpas.readthedocs.io)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/gmpas/)
[![license](https://img.shields.io/badge/license-MIT-green)](https://github.com/nmathewa/gmpas-lib/blob/main/LICENSE)

**Documentation: [gmpas.readthedocs.io](https://gmpas.readthedocs.io)**

A graphical MPAS (Model for Prediction Across Scales) viewer supports Native Voronoi mesh grid.

**[Try the viewer in your browser](https://nmathewa.github.io/gmpas-lib/)** 

```bash
pip install gmpas
gmpas view /path/to/run/history.*.nc
```

| install | what it brings |
| --- | --- |
| `pip install gmpas` | gmpas viewer  |
| `pip install gmpas-tools` | remapping and mesh preparation (experimental) |
| in a conda environment, from source | `conda env create -f environment.yml && conda activate gmpas && pip install -e . --no-deps` |

![gmpas view on a 3.75 km global mesh](https://raw.githubusercontent.com/nmathewa/gmpas-lib/main/docs/_static/gmpas-3.75km.gif)

*`gmpas view` on a 3.75 km global MPAS mesh (DYAMOND2, 41.9 million cells).*

```python
# Scripting

import gmpas

ds = gmpas.open_mpas("diag.2019-09-01_00.00.00.nc", mesh="maritime.region.nc")
ds.mpas.plot("mslp")        # cell field, filled Voronoi polygons
ds.mpas.plot_mesh()         # where the mesh actually refines, in km
```

---

## Comparion with similar tools


[`uxarray`](https://github.com/UXARRAY/uxarray), the general-purpose
unstructured-grid analysis library, and
[MPAS-Viewer](https://github.com/jhbravo/mpasviewer), ([Mendez & Temimi 2026, SoftwareX][mpasviewer-paper]).

[mpasviewer-paper]: https://www.sciencedirect.com/science/article/pii/S2352711025004637

Hardware: 24-core Threadripper PRO 5965WX, 125 GB RAM. Measured 2026-12-28.
Versions: gmpas 0.12.0, uxarray 2026.11.1, mosaic 1.3.1, mpasviewer commit
`dbdd17d`, xarray 2026.12.0, cartopy 0.26.0.

**Small mesh** -- 10,242 cells (240 km global)

| Tool | Import | mesh/topology load | frame 1 (cold) | frame 2 (warm) | peak memory |
|---|---|---|---|---|---|
| gmpas (first use of the mesh) | 0.36s | 0.04s | 0.84s | 0.51s | 0.22 GB |
| gmpas (mesh in the disk cache) | 0.33s | 0.02s | 0.84s | 0.52s | 0.22 GB |
| uxarray (`to_raster`) | 1.09s | 0.11s | 0.78s | 0.17s | 0.56 GB |
| uxarray (`polygons`, datashader) | 1.05s | 0.15s | 4.05s | 1.51s | 0.55 GB |
| [mosaic](https://github.com/E3SM-Project/mosaic) (polygons) | 0.56s | 0.05s | 0.18s | 0.15s | 0.21 GB |
| mpasviewer (polygons) | 0.55s | 0.03s | 0.40s | 0.30s | 0.20 GB |

> frame 1 is the first `.plot()` call, frame 2 is the second. gmpas's "mesh/topology load" is the one-time cost of building and caching the mesh geometry; mpasviewer and uxarray rebuild it every time.

**Large mesh** -- 655,362 cells (30 km global)

| Tool | Import | mesh/topology load | frame 1 (cold) | frame 2 (warm) | peak memory |
|---|---|---|---|---|---|
| gmpas (first use of the mesh) | 0.33s | 0.53s | 0.93s | 0.35s | 0.43 GB |
| gmpas (mesh in the disk cache) | 0.33s | 0.02s | 0.96s | 0.38s | 0.40 GB |
| gmpas, forced `method="poly"` (not the default here) | 0.33s | 0.02s | 8.47s | 8.02s | 0.97 GB |
| uxarray (`to_raster`) | 1.08s | 0.53s | 0.98s | 0.19s | 1.00 GB |
| uxarray (`polygons`, datashader) | 1.03s | 0.59s | 6.30s | 1.61s | 1.91 GB |
| [mosaic](https://github.com/E3SM-Project/mosaic) (polygons) | 0.55s | 0.88s | 3.65s | 3.60s | 1.31 GB |
| mpasviewer (polygons) | 0.55s | 0.15s | 5.57s | 5.57s | 1.21 GB |

**Very large mesh** -- 41,943,042 cells (3.75 km global)

| Tool | Import | mesh/topology load | frame 1 (cold) | frame 2 (warm) | peak memory |
|---|---|---|---|---|---|
| gmpas (first use of the mesh) | 0.41s | 28.2s | 8.24s | 0.99s | 3.71 GB |
| gmpas (mesh in the disk cache) | 0.37s | 0.03s | 8.67s | 1.00s | 3.71 GB |
| uxarray (`to_raster`) | 1.24s | 70.2s | 15.9s | 0.34s | 28.2 GB |
| uxarray (`polygons`, datashader) | 1.12s | 68.9s | 140s | 10.4s | 68.1 GB |
| [mosaic](https://github.com/E3SM-Project/mosaic) (polygons) | 0.59s | 87.5s | 200s | 207s | 49.3 GB |
| mpasviewer (polygons) | 0.58s | 5.72s | 309s | 321s | 44.9 GB |

### Why it is fast

1. **Cached geometry.** Building cell polygons from `verticesOnCell` is
   vectorized (no Python loop) and cached to disk. The saving persists across
   sessions and grows with mesh size.
2. **Rasterizing instead of drawing polygons.** Polygon rendering costs
   O(nCells) and stalls on large meshes (309s at 41.9M cells with
   mpasviewer, above). An MPAS mesh is a Voronoi tessellation of its cell centres, so the cell
   containing a point is exactly the nearest cell centre  That makes rendering O(pixels)

*Docs written by a human.*
