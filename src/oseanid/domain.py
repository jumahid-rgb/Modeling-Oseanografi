"""Modul domain: menggabungkan grid, masker darat dan batimetri menjadi domain model.

Hasilnya adalah ``xarray.Dataset`` berstandar CF yang menjadi masukan solver hidrodinamika.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import shapely
from shapely.geometry import Polygon
import xarray as xr
from scipy import ndimage

from . import __version__
from .bathymetry import load_elevation
from .config import ModelConfig
from .grid import Grid
from .location import land_mask, load_land

# Kode sisi batas terbuka pada variabel ``open_boundary``
BOUNDARY_CODES = {"west": 1, "east": 2, "south": 3, "north": 4}


@dataclass(frozen=True)
class DomainReport:
    """Ringkasan pembangunan domain, untuk ditampilkan ke pengguna."""

    shape: tuple[int, int]
    n_sea: int
    n_land: int
    n_removed_basins: int
    n_open_boundary: int
    depth_min: float
    depth_max: float


def open_boundary_cells(sea: np.ndarray, sides: list[str]) -> np.ndarray:
    """Tandai sel laut di tepi domain pada sisi terbuka; kode sesuai ``BOUNDARY_CODES``.

    Sel pojok yang termasuk dua sisi diberi kode sisi yang disebut lebih dulu di ``sides``.
    """
    obc = np.zeros(sea.shape, dtype=np.int8)
    for side in reversed(sides):
        code = BOUNDARY_CODES[side]
        if side == "west":
            obc[:, 0] = np.where(sea[:, 0], code, obc[:, 0])
        elif side == "east":
            obc[:, -1] = np.where(sea[:, -1], code, obc[:, -1])
        elif side == "south":
            obc[0, :] = np.where(sea[0, :], code, obc[0, :])
        elif side == "north":
            obc[-1, :] = np.where(sea[-1, :], code, obc[-1, :])
    return obc


def remove_isolated_basins(sea: np.ndarray, obc: np.ndarray) -> tuple[np.ndarray, int]:
    """Buang genangan laut yang tidak tersambung ke laut utama (danau, tambak, sel terisolasi).

    Komponen yang menyentuh batas terbuka dipertahankan. Bila tidak ada batas terbuka,
    hanya komponen terbesar yang dipertahankan. Sambungan dihitung 4 arah (sisi sel),
    sesuai cara arus mengalir di grid Arakawa C.
    """
    labels, n = ndimage.label(sea)
    if n <= 1:
        return sea, 0
    if obc.any():
        keep_ids = np.unique(labels[(obc > 0) & sea])
    else:
        sizes = np.bincount(labels.ravel())[1:]
        keep_ids = np.array([int(np.argmax(sizes)) + 1])
    keep = np.isin(labels, keep_ids)
    return keep, int(n - keep_ids.size)


def build_domain(cfg: ModelConfig) -> tuple[xr.Dataset, DomainReport]:
    """Bangun domain model dari konfigurasi."""
    d, b = cfg.domain, cfg.bathymetry
    grid = Grid.from_bounds(d.west, d.east, d.south, d.north, d.resolution)

    if cfg.location.land is not None:
        is_land = land_mask(load_land(cfg.location.land, bbox=grid.bounds), grid)
    else:
        is_land = np.zeros(grid.shape, dtype=bool)
    if d.exclude:
        excluded = shapely.union_all([shapely.make_valid(Polygon(p)) for p in d.exclude])
        is_land |= land_mask(excluded, grid)
    depth = load_elevation(b.file, b.variable, b.positive, grid, land_value=b.land_value)

    no_data = ~is_land & np.isnan(depth)
    if no_data.any():
        warnings.warn(
            f"{int(no_data.sum())} sel di luar daratan tidak punya data batimetri dan dianggap darat; "
            "periksa cakupan berkas batimetri",
            stacklevel=2,
        )
    sea = ~is_land & np.isfinite(depth) & (depth > b.dry_threshold)
    obc = open_boundary_cells(sea, list(d.open_boundaries))
    sea, n_removed = remove_isolated_basins(sea, obc)
    obc = np.where(sea, obc, 0).astype(np.int8)
    if not sea.any():
        raise ValueError("Domain tidak memiliki sel laut; periksa batas domain, shapefile dan batimetri")

    depth = np.where(sea, np.maximum(depth, b.min_depth), np.nan)
    ds = to_dataset(grid, depth, sea, obc, cfg)
    report = DomainReport(
        shape=grid.shape,
        n_sea=int(sea.sum()),
        n_land=int((~sea).sum()),
        n_removed_basins=n_removed,
        n_open_boundary=int((obc > 0).sum()),
        depth_min=float(np.nanmin(depth)),
        depth_max=float(np.nanmax(depth)),
    )
    return ds, report


def to_dataset(grid: Grid, depth: np.ndarray, sea: np.ndarray, obc: np.ndarray, cfg: ModelConfig) -> xr.Dataset:
    """Kemas domain sebagai Dataset CF-1.8."""
    codes = sorted(BOUNDARY_CODES.items(), key=lambda kv: kv[1])
    ds = xr.Dataset(
        data_vars={
            "depth": (
                ("lat", "lon"),
                depth,
                {
                    "standard_name": "sea_floor_depth_below_mean_sea_level",
                    "long_name": "Kedalaman dasar laut",
                    "units": "m",
                    "positive": "down",
                },
            ),
            "mask": (
                ("lat", "lon"),
                sea.astype(np.int8),
                {"long_name": "Masker laut", "flag_values": np.array([0, 1], dtype=np.int8), "flag_meanings": "darat laut"},
            ),
            "open_boundary": (
                ("lat", "lon"),
                obc,
                {
                    "long_name": "Sel batas terbuka",
                    "flag_values": np.array([0] + [c for _, c in codes], dtype=np.int8),
                    "flag_meanings": "bukan_batas " + " ".join(name for name, _ in codes),
                },
            ),
            "cell_area": (("lat", "lon"), grid.area, {"long_name": "Luas sel", "units": "m2"}),
            "dx": (("lat",), grid.dx, {"long_name": "Lebar sel arah timur-barat", "units": "m"}),
        },
        coords={
            "lon": ("lon", grid.lon, {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}),
            "lat": ("lat", grid.lat, {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"}),
        },
        attrs={
            "Conventions": "CF-1.8",
            "title": f"Domain model {cfg.name}",
            "source": f"oseanid {__version__}",
            "history": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} dibangun oleh oseanid.domain",
            "grid_resolution_deg": grid.resolution,
            "dy_m": grid.dy,
            "open_boundaries": ",".join(cfg.domain.open_boundaries),
            "min_depth_m": cfg.bathymetry.min_depth,
        },
    )
    return ds
