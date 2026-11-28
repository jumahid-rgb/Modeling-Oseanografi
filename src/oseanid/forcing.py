"""Forcing model: pasut di batas terbuka dan angin/tekanan udara.

Semua fungsi forcing menerima ``t`` (detik sejak waktu mulai simulasi) dan mengembalikan larik
di grid model, sesuai antarmuka ``BoundaryFn`` dan ``AtmosFn`` di :mod:`oseanid.hydro`.

Sumber yang didukung:

* Pasut: deret waktu elevasi di beberapa titik (misalnya CSV "series" yang diunduh dari
  situs prediksi pasut seperti Tidara), diinterpolasi ke sel batas terbuka.
* Angin: ERA5 NetCDF (u10, v10, msl; bervariasi di ruang) atau CSV angin satu titik
  (seragam di seluruh domain).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .hydro import AtmosFn, BoundaryFn, HydroGrid

RHO_AIR = 1.225  # kg m-3


# ---------------------------------------------------------------- utilitas waktu


def _to_utc_naive(index: pd.DatetimeIndex, timezone: str) -> pd.DatetimeIndex:
    if index.tz is None:
        index = index.tz_localize(timezone)
    return index.tz_convert("UTC").tz_localize(None)


def _seconds_since(times: pd.DatetimeIndex | np.ndarray, start: datetime) -> np.ndarray:
    t = pd.DatetimeIndex(times)
    return ((t - pd.Timestamp(start)) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def _ramp(t: float, ramp_seconds: float) -> float:
    """Faktor naik halus 0..1 (setengah kosinus) agar model tidak dikejutkan forcing penuh."""
    if ramp_seconds <= 0 or t >= ramp_seconds:
        return 1.0
    return 0.5 * (1 - np.cos(np.pi * max(t, 0.0) / ramp_seconds))


def read_series_csv(
    path: str | Path,
    time_column: str | int = 0,
    value_columns: list[str | int] | None = None,
    timezone: str = "UTC",
) -> pd.DataFrame:
    """Baca CSV deret waktu dengan pemisah otomatis (koma, titik koma, tab).

    Baris yang diawali ``#`` dianggap komentar. ``time_column`` dan ``value_columns`` boleh
    berupa nama kolom atau indeks (0 = kolom pertama). Waktu dikembalikan dalam UTC.
    """
    # utf-8-sig membuang BOM di awal berkas (ada pada unduhan Tidara); tanpa itu baris komentar
    # pertama tidak dikenali sebagai komentar
    df = pd.read_csv(path, sep=None, engine="python", comment="#", skipinitialspace=True, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    def col(c: str | int) -> str:
        if isinstance(c, int):
            return df.columns[c]
        if c not in df.columns:
            raise KeyError(f"Kolom '{c}' tidak ada di {path}; tersedia: {list(df.columns)}")
        return c

    tcol = col(time_column)
    vcols = [col(c) for c in value_columns] if value_columns else [c for c in df.columns if c != tcol][:1]
    times = _to_utc_naive(pd.DatetimeIndex(pd.to_datetime(df[tcol])), timezone)
    out = df[vcols].apply(pd.to_numeric, errors="coerce")
    out.index = times
    out = out.dropna().sort_index()
    if len(out) < 2:
        raise ValueError(f"{path} berisi kurang dari 2 baris data yang valid")
    return out


# ---------------------------------------------------------------- pasut


@dataclass(frozen=True)
class TidePoint:
    lon: float
    lat: float
    time: np.ndarray  # detik sejak mulai
    eta: np.ndarray  # m, relatif terhadap muka laut rata-rata


def tide_points_from_csv(
    points: list[tuple[float, float, Path]],
    start: datetime,
    time_column: str | int = 0,
    value_column: str | int = 1,
    timezone: str = "UTC",
    demean: bool = True,
    scale: float = 1.0,
) -> list[TidePoint]:
    """Baca CSV elevasi pasut per titik.

    ``demean=True`` mengurangi rata-rata deret, sehingga tinggi yang diunduh relatif terhadap
    LAT atau datum lain menjadi relatif terhadap muka laut rata-rata. ``scale`` untuk konversi
    satuan (misalnya 0.01 bila data dalam cm).
    """
    out = []
    for lon, lat, path in points:
        df = read_series_csv(path, time_column, [value_column], timezone)
        eta = df.iloc[:, 0].to_numpy(dtype=float) * scale
        if demean:
            eta = eta - eta.mean()
        out.append(TidePoint(lon=lon, lat=lat, time=_seconds_since(df.index, start), eta=eta))
    return out


def _boundary_weights(grid: HydroGrid, points: list[TidePoint], n_nearest: int = 2, power: float = 2.0):
    """Bobot IDW (k titik terdekat) untuk tiap sel batas terbuka. Jarak dihitung dalam km."""
    jj, ii = np.nonzero(grid.obc > 0)
    plon = np.array([p.lon for p in points])
    plat = np.array([p.lat for p in points])
    k = min(n_nearest, len(points))
    idx = np.zeros((jj.size, k), dtype=int)
    w = np.zeros((jj.size, k))
    for n, (j, i) in enumerate(zip(jj, ii)):
        coslat = np.cos(np.deg2rad(grid.lat[j]))
        d = 111.2 * np.hypot((plon - grid.lon[i]) * coslat, plat - grid.lat[j])
        nearest = np.argsort(d)[:k]
        dn = d[nearest]
        if dn[0] < 1e-6:
            ww = np.zeros(k)
            ww[0] = 1.0
        else:
            ww = 1.0 / dn**power
        idx[n], w[n] = nearest, ww / ww.sum()
    return jj, ii, idx, w


def tide_boundary(grid: HydroGrid, points: list[TidePoint], ramp_seconds: float = 0.0) -> BoundaryFn:
    """Fungsi syarat batas dari deret elevasi titik: interpolasi linier waktu, IDW ruang.

    Di luar rentang waktu data, nilai ujung dipakai dan peringatan dikeluarkan sekali.
    Kecepatan normal luar diisi nol (hanya elevasi yang diketahui).
    """
    if not points:
        raise ValueError("Minimal satu titik pasut diperlukan")
    jj, ii, idx, w = _boundary_weights(grid, points)
    shape = grid.shape
    zeros = np.zeros(shape)
    t_lo = max(p.time[0] for p in points)
    t_hi = min(p.time[-1] for p in points)
    warned = {"done": False}

    def fn(t: float) -> tuple[np.ndarray, np.ndarray]:
        if (t < t_lo or t > t_hi) and not warned["done"]:
            import warnings

            warnings.warn(f"Waktu simulasi {t:.0f} s di luar rentang data pasut [{t_lo:.0f}, {t_hi:.0f}] s", stacklevel=2)
            warned["done"] = True
        values = np.array([np.interp(t, p.time, p.eta) for p in points])
        eta = np.zeros(shape)
        eta[jj, ii] = np.sum(values[idx] * w, axis=1) * _ramp(t, ramp_seconds)
        return eta, zeros

    return fn


# ---------------------------------------------------------------- angin


def wind_stress(u10: np.ndarray, v10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tegangan angin (N m-2) dengan koefisien seret Large & Pond (1981), U dibatasi 25 m/s untuk Cd."""
    speed = np.hypot(u10, v10)
    s = np.minimum(speed, 25.0)
    cd = np.where(s < 11.0, 1.2e-3, (0.49 + 0.065 * s) * 1e-3)
    return RHO_AIR * cd * speed * u10, RHO_AIR * cd * speed * v10


def wind_components(speed: np.ndarray, direction_from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ubah kecepatan dan arah datang (konvensi meteorologi, 0 = dari utara) menjadi (u, v)."""
    rad = np.deg2rad(direction_from_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def point_wind(
    path: str | Path,
    grid: HydroGrid,
    start: datetime,
    time_column: str | int = 0,
    columns: tuple[str | int, str | int] = (1, 2),
    kind: str = "speed_direction",
    timezone: str = "UTC",
    ramp_seconds: float = 0.0,
) -> AtmosFn:
    """Angin satu titik dari CSV, diberlakukan seragam di seluruh domain.

    ``kind='speed_direction'``: kolom kecepatan (m/s) dan arah datang (derajat).
    ``kind='uv'``: kolom u (timur) dan v (utara) dalam m/s.
    """
    df = read_series_csv(path, time_column, list(columns), timezone)
    a, b = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    if kind == "speed_direction":
        u, v = wind_components(a, b)
    elif kind == "uv":
        u, v = a, b
    else:
        raise ValueError(f"kind tidak dikenal: {kind}")
    t = _seconds_since(df.index, start)
    shape = grid.shape
    ones = np.ones(shape)
    zeros = np.zeros(shape)

    def fn(tt: float):
        uu, vv = np.interp(tt, t, u), np.interp(tt, t, v)
        tx, ty = wind_stress(np.array(uu), np.array(vv))
        r = _ramp(tt, ramp_seconds)
        return r * float(tx) * ones, r * float(ty) * ones, zeros

    return fn


_TIME_NAMES = ("time", "valid_time")


class Era5Wind:
    """Angin dan tekanan ERA5 dari NetCDF, diinterpolasi ke grid model sesuai kebutuhan.

    Hanya dua waktu yang mengapit ``t`` yang disimpan di memori, sehingga berkas sebulan
    resolusi jam tidak perlu dimuat seluruhnya.
    """

    def __init__(
        self,
        path: str | Path | list[str | Path],
        grid: HydroGrid,
        start: datetime,
        u: str = "u10",
        v: str = "v10",
        pressure: str | None = "msl",
        ramp_seconds: float = 0.0,
    ) -> None:
        if isinstance(path, (list, tuple)):
            parts = [xr.open_dataset(p).drop_vars(["number", "expver"], errors="ignore") for p in path]
            ds = xr.merge(parts, compat="override", join="outer")
        else:
            ds = xr.open_dataset(path)
        tname = next((n for n in _TIME_NAMES if n in ds.dims or n in ds.coords), None)
        if tname is None:
            raise ValueError(f"Koordinat waktu tidak ditemukan di {path}")
        rename = {tname: "time"}
        for old, new in (("longitude", "lon"), ("latitude", "lat")):
            if old in ds.dims or old in ds.coords:
                rename[old] = new
        ds = ds.rename(rename)
        # ERA5 baru kadang punya dimensi tambahan berukuran 1 (number, expver)
        for extra in [d for d in ds.dims if d not in ("time", "lat", "lon")]:
            ds = ds.isel({extra: 0}) if ds.sizes[extra] == 1 else ds.isel({extra: -1})
        ds = ds.sortby("lat").sortby("time")
        missing = [n for n in (u, v) + ((pressure,) if pressure else ()) if n not in ds]
        if missing:
            raise KeyError(f"Variabel {missing} tidak ada di {path}; tersedia: {list(ds.data_vars)}")
        self.ds = ds
        self.names = (u, v, pressure)
        self.grid = grid
        self.time = _seconds_since(ds["time"].values, start)
        self.ramp_seconds = ramp_seconds
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _fields(self, k: int):
        if k not in self._cache:
            if len(self._cache) > 4:
                self._cache.pop(next(iter(self._cache)))
            snap = self.ds.isel(time=k).interp(lon=self.grid.lon, lat=self.grid.lat, method="linear")
            u, v, p = self.names
            uu = np.nan_to_num(snap[u].values.astype(float))
            vv = np.nan_to_num(snap[v].values.astype(float))
            tx, ty = wind_stress(uu, vv)
            pa = np.nan_to_num(snap[p].values.astype(float), nan=101325.0) if p else np.zeros(self.grid.shape)
            self._cache[k] = (tx, ty, pa)
        return self._cache[k]

    def __call__(self, t: float):
        tt = self.time
        if t <= tt[0]:
            k0 = k1 = 0
            a = 0.0
        elif t >= tt[-1]:
            k0 = k1 = len(tt) - 1
            a = 0.0
        else:
            k1 = int(np.searchsorted(tt, t))
            k0 = k1 - 1
            a = (t - tt[k0]) / (tt[k1] - tt[k0])
        f0, f1 = self._fields(k0), self._fields(k1)
        r = _ramp(t, self.ramp_seconds)
        tx = r * ((1 - a) * f0[0] + a * f1[0])
        ty = r * ((1 - a) * f0[1] + a * f1[1])
        pa = (1 - a) * f0[2] + a * f1[2]
        if self.names[2]:
            # ramp diterapkan pada anomali tekanan terhadap rata-rata domain
            mean = np.mean(pa)
            pa = mean + r * (pa - mean)
        return tx, ty, pa
