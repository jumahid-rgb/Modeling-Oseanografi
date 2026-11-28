"""Modul lokasi: membaca shapefile daratan atau garis pantai dan mengubahnya menjadi masker darat.

Masukan yang didukung:

* Poligon daratan (misalnya OSM Land Polygons, GSHHG level 1 poligon, garis pantai BIG
  versi poligon). Ini masukan yang disarankan.
* Garis pantai berupa garis. Hanya garis yang membentuk cincin tertutup (pulau utuh) yang
  bisa dijadikan poligon; garis terbuka diabaikan dengan peringatan, karena tanpa informasi
  tambahan tidak bisa ditentukan sisi mana yang darat.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from .grid import Grid

WGS84 = "EPSG:4326"


def _lines_to_polygons(geoms: gpd.GeoSeries) -> list[BaseGeometry]:
    merged = shapely.line_merge(shapely.union_all(geoms.values))
    polys, _cuts, dangles, invalid = shapely.polygonize_full([merged])
    n_open = len(shapely.get_parts(dangles)) + len(shapely.get_parts(invalid))
    if n_open:
        warnings.warn(
            f"{n_open} garis pantai tidak tertutup diabaikan; gunakan poligon daratan bila tersedia",
            stacklevel=3,
        )
    return list(shapely.get_parts(polys))


def load_land(path: str | Path, bbox: tuple[float, float, float, float] | None = None) -> BaseGeometry:
    """Baca berkas vektor daratan dan kembalikan satu geometri (Multi)Polygon dalam WGS84.

    ``bbox`` = (west, south, east, north); bila diberikan, hasil dipotong ke kotak ini
    (ditambah sedikit margin) agar operasi berikutnya cepat.
    """
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"Berkas {path} tidak berisi geometri")
    if gdf.crs is None:
        warnings.warn("Berkas tidak punya CRS; diasumsikan WGS84 (EPSG:4326)", stacklevel=2)
        gdf = gdf.set_crs(WGS84)
    else:
        gdf = gdf.to_crs(WGS84)

    geoms = gdf.geometry[~gdf.geometry.is_empty & gdf.geometry.notna()]
    kinds = set(geoms.geom_type)
    polys = geoms[geoms.geom_type.isin(["Polygon", "MultiPolygon"])]
    lines = geoms[geoms.geom_type.isin(["LineString", "MultiLineString", "LinearRing"])]
    unsupported = kinds - {"Polygon", "MultiPolygon", "LineString", "MultiLineString", "LinearRing"}
    if unsupported:
        warnings.warn(f"Jenis geometri diabaikan: {sorted(unsupported)}", stacklevel=2)

    parts = [shapely.make_valid(g) for g in polys.values]
    if len(lines):
        parts.extend(_lines_to_polygons(lines))
    if not parts:
        raise ValueError(f"Tidak ada poligon daratan yang bisa dibentuk dari {path}")

    land = shapely.union_all(parts)
    if bbox is not None:
        w, s, e, n = bbox
        margin = 0.01 * max(e - w, n - s)
        land = land.intersection(box(w - margin, s - margin, e + margin, n + margin))
    return land


def land_mask(land: BaseGeometry, grid: Grid) -> np.ndarray:
    """Masker boolean (``True`` = darat) untuk setiap sel, diuji di pusat sel."""
    lon2d, lat2d = grid.mesh()
    if land.is_empty:
        return np.zeros(grid.shape, dtype=bool)
    shapely.prepare(land)
    # intersects_xy juga menghitung titik tepat di garis pantai sebagai darat
    return shapely.intersects_xy(land, lon2d, lat2d)
