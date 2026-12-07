"""Membaca grid batimetri (NetCDF atau GeoTIFF) dan memindahkannya ke grid model.

Bila data sumber jauh lebih rapat dari grid model (misalnya GEBCO 15 detik busur ke grid
1/30 derajat), nilai tiap sel model adalah rata-rata semua titik sumber di dalam sel itu.
Bila sumber lebih kasar atau setara, dipakai interpolasi linier.

GeoTIFF dalam CRS terproyeksi (misalnya UTM dari survei multibeam) diproyeksikan ulang
langsung ke grid model dengan rata-rata piksel per sel (``rasterio.warp``).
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


def _is_projected_geotiff(path: Path) -> bool:
    if path.suffix.lower() not in (".tif", ".tiff"):
        return False
    import rasterio

    with rasterio.open(path) as src:
        return src.crs is not None and not src.crs.is_geographic


def _warp_projected(path: Path, grid: Grid, land_value: float | None) -> np.ndarray:
    """Proyeksikan ulang GeoTIFF terproyeksi ke grid model (EPSG:4326) dengan rata-rata piksel.

    Mengembalikan ketinggian per sel; sel darat (>= 50% piksel ``land_value``) bernilai +inf,
    sel tanpa piksel sumber bernilai NaN.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    ny, nx = grid.shape
    w, _, _, n = grid.bounds
    dst_transform = from_origin(w, n, grid.resolution, grid.resolution)
    with rasterio.open(path) as src:
        if src.transform.b != 0 or src.transform.d != 0:
            raise ValueError(f"{path} berotasi; tidak didukung")
        raw = src.read(1, masked=True).astype("float64").filled(np.nan)
        src_crs, src_transform = src.crs, src.transform
    is_land = raw == land_value if land_value is not None else np.zeros(raw.shape, dtype=bool)
    sea_vals = np.where(is_land, np.nan, raw)
    covered = np.isfinite(raw).astype("float64")
    covered[~np.isfinite(raw)] = np.nan

    def warp(arr: np.ndarray) -> np.ndarray:
        out = np.full((ny, nx), np.nan)
        reproject(
            arr,
            out,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
        return out[::-1]  # utara-ke-selatan -> lintang naik, sesuai grid model

    elev = warp(sea_vals)
    if land_value is not None:
        land_frac = warp(np.where(np.isfinite(raw), is_land.astype("float64"), np.nan))
        elev = np.where(land_frac >= 0.5, np.inf, elev)
    return elev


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


def load_elevation(
    path: str | Path, variable: str, positive: str, grid: Grid, land_value: float | None = None
) -> np.ndarray:
    """Kembalikan kedalaman (m, positif ke bawah; daratan bernilai negatif) di setiap sel grid.

    Sel tanpa data sumber bernilai NaN. Bila ``land_value`` diisi, piksel bernilai itu dianggap
    darat: sel dengan setengah atau lebih piksel darat menjadi darat (kedalaman -inf), dan
    kedalaman sel laut dirata-rata dari piksel laut saja.
    """
    path = Path(path)
    if _is_projected_geotiff(path):
        elev = _warp_projected(path, grid, land_value)
        depth = -elev if positive == "up" else np.where(np.isinf(elev), -np.inf, elev)
        return depth.astype("float64")

    da = _open_elevation(path, variable)
    src_res = float(np.median(np.abs(np.diff(da["lon"].values))))
    w, s, e, n = grid.bounds
    pad = 2 * max(grid.resolution, src_res)  # cukup lebar agar interpolasi di tepi punya tetangga
    da = da.sel(lon=slice(w - pad, e + pad), lat=slice(s - pad, n + pad)).load()

    if da.sizes["lon"] < 2 or da.sizes["lat"] < 2:
        raise ValueError("Data batimetri tidak mencakup domain model")

    land = None
    if land_value is not None:
        is_land = da == land_value
        land = is_land.where(da.notnull()).astype("float64")
        da = da.where(~is_land)
    if src_res < grid.resolution / 2:
        values = _block_mean(da, grid)
        land_frac = _block_mean(land, grid) if land is not None else None
    else:
        values = da.interp(lon=grid.lon, lat=grid.lat, method="linear").values
        land_frac = land.interp(lon=grid.lon, lat=grid.lat, method="nearest").values if land is not None else None

    values = values.astype("float64")
    depth = -values if positive == "up" else values
    if land_frac is not None:
        depth = np.where(land_frac >= 0.5, -np.inf, depth)
    return depth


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
