"""Membaca grid batimetri (NetCDF atau GeoTIFF) dan memindahkannya ke grid model.

Bila data sumber jauh lebih rapat dari grid model (misalnya GEBCO 15 detik busur ke grid
1/30 derajat), nilai tiap sel model adalah rata-rata semua titik sumber di dalam sel itu.
Bila sumber lebih kasar atau setara, dipakai interpolasi linier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .grid import Grid

_LON_NAMES = ("lon", "longitude", "x", "nav_lon")
_LAT_NAMES = ("lat", "latitude", "y", "nav_lat")


def _find_coord(da: xr.DataArray, names: tuple[str, ...]) -> str:
    for name in da.dims:
        if str(name).lower() in names:
            return str(name)
    raise ValueError(f"Koordinat tidak ditemukan; dimensi yang ada: {list(da.dims)}, dicari salah satu dari {names}")


def _open_elevation(path: Path, variable: str) -> xr.DataArray:
    """Buka berkas batimetri sebagai DataArray (lat, lon) yang terurut naik."""
    if path.suffix.lower() in (".tif", ".tiff"):
        return _open_geotiff(path)
    with xr.open_dataset(path) as ds:
        if variable not in ds:
            raise KeyError(f"Variabel '{variable}' tidak ada di {path}; tersedia: {list(ds.data_vars)}")
        da = ds[variable]
        lon_name, lat_name = _find_coord(da, _LON_NAMES), _find_coord(da, _LAT_NAMES)
        return da.rename({lon_name: "lon", lat_name: "lat"}).transpose("lat", "lon").sortby("lat").sortby("lon")


def _open_geotiff(path: Path) -> xr.DataArray:
    """GeoTIFF satu band dalam derajat lintang-bujur (misalnya unduhan GEBCO format GeoTIFF)."""
    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover - bergantung pada lingkungan
        raise ImportError("Membaca GeoTIFF butuh paket rasterio: pip install 'oseanid[tif]'") from exc
    with rasterio.open(path) as src:
        if src.crs is not None and not src.crs.is_geographic:
            raise ValueError(f"{path} memakai CRS terproyeksi ({src.crs}); ubah dulu ke EPSG:4326")
        if src.transform.b != 0 or src.transform.d != 0:
            raise ValueError(f"{path} berotasi; tidak didukung")
        values = src.read(1, masked=True).astype("float64").filled(np.nan)
        t = src.transform
        lon = t.c + t.a * (np.arange(src.width) + 0.5)
        lat = t.f + t.e * (np.arange(src.height) + 0.5)
    da = xr.DataArray(values, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    return da.sortby("lat").sortby("lon")


def load_elevation(path: str | Path, variable: str, positive: str, grid: Grid) -> np.ndarray:
    """Kembalikan kedalaman (m, positif ke bawah; daratan bernilai negatif) di setiap sel grid.

    Sel tanpa data sumber bernilai NaN.
    """
    da = _open_elevation(Path(path), variable)
    src_res = float(np.median(np.abs(np.diff(da["lon"].values))))
    w, s, e, n = grid.bounds
    pad = 2 * max(grid.resolution, src_res)  # cukup lebar agar interpolasi di tepi punya tetangga
    da = da.sel(lon=slice(w - pad, e + pad), lat=slice(s - pad, n + pad)).load()

    if da.sizes["lon"] < 2 or da.sizes["lat"] < 2:
        raise ValueError("Data batimetri tidak mencakup domain model")

    if src_res < grid.resolution / 2:
        values = _block_mean(da, grid)
    else:
        values = da.interp(lon=grid.lon, lat=grid.lat, method="linear").values

    values = values.astype("float64")
    return -values if positive == "up" else values


def _block_mean(da: xr.DataArray, grid: Grid) -> np.ndarray:
    """Rata-rata titik sumber per sel grid model (binning), mengabaikan NaN."""
    w, s, _, _ = grid.bounds
    ix = np.floor((da["lon"].values - w) / grid.resolution).astype(int)
    iy = np.floor((da["lat"].values - s) / grid.resolution).astype(int)
    ny, nx = grid.shape
    okx = (ix >= 0) & (ix < nx)
    oky = (iy >= 0) & (iy < ny)
    vals = da.values[np.ix_(oky, okx)]
    IY, IX = np.meshgrid(iy[oky], ix[okx], indexing="ij")
    flat = (IY * nx + IX).ravel()
    v = vals.ravel()
    good = np.isfinite(v)
    total = np.bincount(flat[good], weights=v[good], minlength=ny * nx)
    count = np.bincount(flat[good], minlength=ny * nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    mean[count == 0] = np.nan
    return mean.reshape(ny, nx)
