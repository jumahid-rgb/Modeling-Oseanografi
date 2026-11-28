"""Nesting satu arah: syarat batas dan keadaan awal model halus dari keluaran model induk.

Model induk (``hydro.nc`` dari ``oseanid run``) menyediakan elevasi dan arus rata-rata
kedalaman di pusat sel. Untuk model anak:

* Di setiap sel batas terbuka, elevasi luar dan kecepatan normal luar (``u`` untuk sisi
  barat/timur, ``v`` untuk sisi selatan/utara) diinterpolasi linier dari induk dalam ruang
  dan waktu. Dipakai bersama batas Flather, sehingga arus induk masuk dan gelombang dari
  dalam tetap bisa keluar.
* Keadaan awal (elevasi dan arus) diinterpolasi dari induk pada waktu mulai, sehingga model
  anak tidak perlu spin-up panjang.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from .domain import BOUNDARY_CODES
from .hydro import BoundaryFn, HydroGrid


def _seconds_since(times: np.ndarray, start: datetime) -> np.ndarray:
    return (times - np.datetime64(start.replace(tzinfo=None), "ns")) / np.timedelta64(1, "s")


def _interp_points(da: xr.DataArray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Interpolasi linier ke titik-titik; titik yang jatuh di sel kering induk memakai tetangga terdekat."""
    pl = xr.DataArray(lon, dims="p")
    pt = xr.DataArray(lat, dims="p")
    lin = da.interp(lon=pl, lat=pt, method="linear")
    near = da.interp(lon=pl, lat=pt, method="nearest")
    out = lin.fillna(near)
    return np.nan_to_num(out.values)


def _check_coverage(parent: xr.Dataset, grid: HydroGrid) -> None:
    lo, la = parent["lon"].values, parent["lat"].values
    if grid.lon.min() < lo.min() or grid.lon.max() > lo.max() or grid.lat.min() < la.min() or grid.lat.max() > la.max():
        raise ValueError("Domain nested berada di luar domain model induk")


def parent_boundary(parent_path: str | Path, grid: HydroGrid, start: datetime) -> BoundaryFn:
    """Fungsi syarat batas ``t -> (eta_ext, un_ext)`` dari keluaran model induk."""
    parent = xr.open_dataset(parent_path)
    _check_coverage(parent, grid)
    jj, ii = np.nonzero(grid.obc > 0)
    codes = grid.obc[jj, ii]
    lon, lat = grid.lon[ii], grid.lat[jj]
    eta = np.stack([_interp_points(parent["eta"].isel(time=k), lon, lat) for k in range(parent.sizes["time"])])
    u = np.stack([_interp_points(parent["u"].isel(time=k), lon, lat) for k in range(parent.sizes["time"])])
    v = np.stack([_interp_points(parent["v"].isel(time=k), lon, lat) for k in range(parent.sizes["time"])])
    normal_is_u = (codes == BOUNDARY_CODES["west"]) | (codes == BOUNDARY_CODES["east"])
    un = np.where(normal_is_u[None, :], u, v)
    tsec = _seconds_since(parent["time"].values, start)
    shape = grid.shape
    warned = [False]

    def fn(t: float):
        if (t < tsec[0] or t > tsec[-1]) and not warned[0]:
            import warnings

            warnings.warn("Waktu simulasi di luar rentang keluaran model induk; nilai ujung dipakai", stacklevel=2)
            warned[0] = True
        k = int(np.clip(np.searchsorted(tsec, t) - 1, 0, len(tsec) - 2))
        w = float(np.clip((t - tsec[k]) / (tsec[k + 1] - tsec[k]), 0.0, 1.0))
        eta_ext = np.zeros(shape)
        un_ext = np.zeros(shape)
        eta_ext[jj, ii] = (1 - w) * eta[k] + w * eta[k + 1]
        un_ext[jj, ii] = (1 - w) * un[k] + w * un[k + 1]
        return eta_ext, un_ext

    return fn


def initial_state_from_parent(
    parent_path: str | Path, grid: HydroGrid, start: datetime
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elevasi (pusat sel) dan kecepatan (sisi sel) awal dari induk pada waktu ``start``."""
    parent = xr.open_dataset(parent_path)
    _check_coverage(parent, grid)
    snap = parent.interp(time=np.datetime64(start.replace(tzinfo=None), "ns"))
    lon2, lat2 = np.meshgrid(grid.lon, grid.lat)
    flat = lambda name: _interp_points(snap[name], lon2.ravel(), lat2.ravel()).reshape(grid.shape)  # noqa: E731
    eta = np.where(grid.sea, flat("eta"), 0.0)
    uc, vc = flat("u"), flat("v")
    ny, nx = grid.shape
    u = np.zeros((ny, nx + 1))
    u[:, 1:nx] = 0.5 * (uc[:, :-1] + uc[:, 1:])
    u[:, 0], u[:, nx] = uc[:, 0], uc[:, -1]
    v = np.zeros((ny + 1, nx))
    v[1:ny, :] = 0.5 * (vc[:-1, :] + vc[1:, :])
    v[0, :], v[ny, :] = vc[0, :], vc[-1, :]
    return eta, np.where(grid.umask, u, 0.0), np.where(grid.vmask, v, 0.0)
