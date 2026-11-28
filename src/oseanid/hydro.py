"""Solver hidrodinamika 2D rata-rata kedalaman (persamaan air dangkal) pada grid Arakawa C sferis.

Penempatan variabel (indeks ``j`` lintang, ``i`` bujur):

* ``eta[j, i]``: elevasi muka air di pusat sel, bentuk (ny, nx)
* ``u[j, i]``: kecepatan timur di sisi barat sel ``i``, bentuk (ny, nx + 1)
* ``v[j, i]``: kecepatan utara di sisi selatan sel ``j``, bentuk (ny + 1, nx)

Skema waktu forward-backward: elevasi diperbarui dengan kecepatan lama, lalu ``u`` dengan
elevasi baru, lalu ``v`` dengan elevasi dan ``u`` baru (urutan ini menstabilkan Coriolis).
Gesekan dasar kuadratik dihitung semi-implisit.

Penyederhanaan v0.1 (didokumentasikan agar jelas batasannya):

* Suku adveksi momentum belum dimasukkan. Viskositas horizontal Laplacian bersifat opsional
  (``viscosity``) dan disarankan untuk grid halus agar derau skala grid teredam.
* Belum ada pembasahan dan pengeringan; kedalaman total dibatasi minimal ``MIN_TOTAL_DEPTH``.
* Dinding pantai adalah batas tertutup (kecepatan normal nol).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Literal

import numba
import numpy as np
import xarray as xr

from . import __version__
from .domain import BOUNDARY_CODES

G = 9.81  # m s-2
RHO_WATER = 1025.0  # kg m-3
OMEGA = 7.2921e-5  # rad s-1
EARTH_RADIUS = 6_371_000.0  # m
MIN_TOTAL_DEPTH = 0.5  # m, batas bawah kedalaman total untuk menghindari pembagian nol

BoundaryType = Literal["flather", "clamped"]

# Fungsi syarat batas: t (detik sejak mulai) -> (eta_ext, un_ext), keduanya (ny, nx).
# Hanya nilai di sel batas terbuka yang dipakai. un_ext adalah kecepatan normal luar
# (positif ke arah timur untuk sisi barat/timur, ke utara untuk sisi selatan/utara).
BoundaryFn = Callable[[float], tuple[np.ndarray, np.ndarray]]
# Fungsi forcing atmosfer: t -> (taux, tauy, pa) di pusat sel; tegangan dalam N m-2, tekanan dalam Pa.
AtmosFn = Callable[[float], tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass
class HydroState:
    eta: np.ndarray
    u: np.ndarray
    v: np.ndarray
    time: float = 0.0  # detik sejak mulai


@dataclass
class HydroGrid:
    """Metrik dan masker yang diturunkan dari Dataset domain."""

    h: np.ndarray  # kedalaman diam di pusat sel (m), 0 di darat
    sea: np.ndarray  # bool (ny, nx)
    obc: np.ndarray  # int8 (ny, nx), kode BOUNDARY_CODES
    umask: np.ndarray  # bool (ny, nx + 1)
    vmask: np.ndarray  # bool (ny + 1, nx)
    dxc: np.ndarray  # (ny,) lebar sel di pusat
    dxv: np.ndarray  # (ny + 1,) lebar sisi selatan/utara
    dy: float
    fu: np.ndarray  # (ny,) parameter Coriolis di titik u
    fv: np.ndarray  # (ny + 1,) parameter Coriolis di titik v
    lon: np.ndarray
    lat: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.sea.shape

    @classmethod
    def from_domain(cls, ds: xr.Dataset) -> "HydroGrid":
        lon = ds["lon"].values.astype(float)
        lat = ds["lat"].values.astype(float)
        sea = ds["mask"].values.astype(bool)
        obc = np.where(sea, ds["open_boundary"].values, 0).astype(np.int8)
        h = np.where(sea, np.nan_to_num(ds["depth"].values.astype(float)), 0.0)
        res = float(ds.attrs["grid_resolution_deg"])
        ny, nx = sea.shape

        umask = np.zeros((ny, nx + 1), dtype=bool)
        umask[:, 1:nx] = sea[:, :-1] & sea[:, 1:]
        umask[:, 0] = obc[:, 0] == BOUNDARY_CODES["west"]
        umask[:, nx] = obc[:, -1] == BOUNDARY_CODES["east"]
        vmask = np.zeros((ny + 1, nx), dtype=bool)
        vmask[1:ny, :] = sea[:-1, :] & sea[1:, :]
        vmask[0, :] = obc[0, :] == BOUNDARY_CODES["south"]
        vmask[ny, :] = obc[-1, :] == BOUNDARY_CODES["north"]

        dlam = np.deg2rad(res)
        lat_v = np.concatenate([lat - res / 2, [lat[-1] + res / 2]])
        return cls(
            h=h,
            sea=sea,
            obc=obc,
            umask=umask,
            vmask=vmask,
            dxc=EARTH_RADIUS * np.cos(np.deg2rad(lat)) * dlam,
            dxv=EARTH_RADIUS * np.cos(np.deg2rad(lat_v)) * dlam,
            dy=float(EARTH_RADIUS * dlam),
            fu=2 * OMEGA * np.sin(np.deg2rad(lat)),
            fv=2 * OMEGA * np.sin(np.deg2rad(lat_v)),
            lon=lon,
            lat=lat,
        )

    def max_stable_dt(self, cfl: float = 0.8) -> float:
        """Langkah waktu maksimum (s) dari kriteria CFL gelombang gravitasi pada grid C."""
        c = np.sqrt(G * np.where(self.sea, self.h, 0.0))
        inv = np.sqrt(1.0 / self.dxc[:, None] ** 2 + 1.0 / self.dy**2)
        return float(cfl / np.max(c * inv))

    def cell_volume(self, eta: np.ndarray) -> float:
        """Volume air total (m3) relatif terhadap muka air diam (integral eta)."""
        area = self.dxc[:, None] * self.dy
        return float(np.sum(np.where(self.sea, eta, 0.0) * area))


@numba.njit(cache=True, parallel=True)
def _step(
    eta, u, v, h, sea, obc, umask, vmask, dxc, dxv, dy, fu, fv,
    taux, tauy, pa, eta_ext, un_ext, dt, cd, clamped, ah,
):  # pragma: no cover - dikompilasi Numba; diuji lewat Simulation
    ny, nx = eta.shape
    g = 9.81
    rho = 1025.0
    dmin = 0.5

    # --- Kontinuitas: fluks volume melalui sisi sel (kedalaman total di sisi = rata-rata) ---
    eta_new = eta.copy()
    for jj in numba.prange(ny):
        j = np.int64(jj)
        area = dxc[j] * dy
        for i in range(nx):
            if not sea[j, i]:
                continue
            # sisi barat (i) dan timur (i + 1)
            fw = 0.0
            if umask[j, i]:
                if i == 0:
                    dw = h[j, i] + eta[j, i]
                else:
                    dw = 0.5 * (h[j, i - 1] + eta[j, i - 1] + h[j, i] + eta[j, i])
                fw = max(dw, dmin) * u[j, i] * dy
            fe = 0.0
            if umask[j, i + 1]:
                if i == nx - 1:
                    de = h[j, i] + eta[j, i]
                else:
                    de = 0.5 * (h[j, i] + eta[j, i] + h[j, i + 1] + eta[j, i + 1])
                fe = max(de, dmin) * u[j, i + 1] * dy
            fs = 0.0
            if vmask[j, i]:
                if j == 0:
                    ds_ = h[j, i] + eta[j, i]
                else:
                    ds_ = 0.5 * (h[j - 1, i] + eta[j - 1, i] + h[j, i] + eta[j, i])
                fs = max(ds_, dmin) * v[j, i] * dxv[j]
            fn = 0.0
            if vmask[j + 1, i]:
                if j == ny - 1:
                    dn = h[j, i] + eta[j, i]
                else:
                    dn = 0.5 * (h[j, i] + eta[j, i] + h[j + 1, i] + eta[j + 1, i])
                fn = max(dn, dmin) * v[j + 1, i] * dxv[j + 1]
            eta_new[j, i] = eta[j, i] - dt * (fe - fw + fn - fs) / area

    if clamped:
        for j in range(ny):
            for i in range(nx):
                if obc[j, i] > 0:
                    eta_new[j, i] = eta_ext[j, i]

    # --- Momentum u (dengan eta baru) ---
    u_new = u.copy()
    for jj in numba.prange(ny):
        j = np.int64(jj)
        for i in range(nx + 1):
            if not umask[j, i]:
                u_new[j, i] = 0.0
                continue
            if i == 0 or i == nx:
                ic = 0 if i == 0 else nx - 1
                if clamped:
                    u_new[j, i] = 0.0
                else:
                    d = max(h[j, ic] + eta_new[j, ic], dmin)
                    c = np.sqrt(g / d)
                    sign = -1.0 if i == 0 else 1.0
                    u_new[j, i] = un_ext[j, ic] + sign * c * (eta_new[j, ic] - eta_ext[j, ic])
                continue
            d = max(0.5 * (h[j, i - 1] + eta_new[j, i - 1] + h[j, i] + eta_new[j, i]), dmin)
            vu = 0.25 * (v[j, i - 1] + v[j, i] + v[j + 1, i - 1] + v[j + 1, i])
            grad = -g * (eta_new[j, i] - eta_new[j, i - 1]) / dxc[j]
            grad -= (pa[j, i] - pa[j, i - 1]) / (rho * dxc[j])
            wind = 0.5 * (taux[j, i - 1] + taux[j, i]) / (rho * d)
            speed = np.sqrt(u[j, i] ** 2 + vu**2)
            visc = 0.0
            if ah > 0.0:
                uc0 = u[j, i]
                ue = u[j, i + 1] if umask[j, i + 1] else uc0
                uw = u[j, i - 1] if umask[j, i - 1] else uc0
                un = u[j + 1, i] if j + 1 < ny and umask[j + 1, i] else uc0
                us = u[j - 1, i] if j > 0 and umask[j - 1, i] else uc0
                visc = ah * ((ue - 2 * uc0 + uw) / dxc[j] ** 2 + (un - 2 * uc0 + us) / dy**2)
            rhs = u[j, i] + dt * (grad + fu[j] * vu + wind + visc)
            u_new[j, i] = rhs / (1.0 + dt * cd * speed / d)

    # --- Momentum v (dengan eta dan u baru) ---
    v_new = v.copy()
    for jj in numba.prange(ny + 1):
        j = np.int64(jj)
        for i in range(nx):
            if not vmask[j, i]:
                v_new[j, i] = 0.0
                continue
            if j == 0 or j == ny:
                jc = 0 if j == 0 else ny - 1
                if clamped:
                    v_new[j, i] = 0.0
                else:
                    d = max(h[jc, i] + eta_new[jc, i], dmin)
                    c = np.sqrt(g / d)
                    sign = -1.0 if j == 0 else 1.0
                    v_new[j, i] = un_ext[jc, i] + sign * c * (eta_new[jc, i] - eta_ext[jc, i])
                continue
            d = max(0.5 * (h[j - 1, i] + eta_new[j - 1, i] + h[j, i] + eta_new[j, i]), dmin)
            uv = 0.25 * (u_new[j - 1, i] + u_new[j - 1, i + 1] + u_new[j, i] + u_new[j, i + 1])
            grad = -g * (eta_new[j, i] - eta_new[j - 1, i]) / dy
            grad -= (pa[j, i] - pa[j - 1, i]) / (rho * dy)
            wind = 0.5 * (tauy[j - 1, i] + tauy[j, i]) / (rho * d)
            speed = np.sqrt(v[j, i] ** 2 + uv**2)
            visc = 0.0
            if ah > 0.0:
                vc0 = v[j, i]
                ve = v[j, i + 1] if i + 1 < nx and vmask[j, i + 1] else vc0
                vw = v[j, i - 1] if i > 0 and vmask[j, i - 1] else vc0
                vn = v[j + 1, i] if vmask[j + 1, i] else vc0
                vs = v[j - 1, i] if vmask[j - 1, i] else vc0
                dxj = dxv[j]
                visc = ah * ((ve - 2 * vc0 + vw) / dxj**2 + (vn - 2 * vc0 + vs) / dy**2)
            rhs = v[j, i] + dt * (grad - fv[j] * uv + wind + visc)
            v_new[j, i] = rhs / (1.0 + dt * cd * speed / d)

    return eta_new, u_new, v_new


def _zeros_boundary(shape: tuple[int, int]) -> BoundaryFn:
    z = np.zeros(shape)
    return lambda t: (z, z)


def _zeros_atmos(shape: tuple[int, int]) -> AtmosFn:
    z = np.zeros(shape)
    return lambda t: (z, z, z)


@dataclass
class Simulation:
    """Menjalankan solver 2D di atas sebuah domain."""

    grid: HydroGrid
    dt: float
    drag_coefficient: float = 0.0025
    boundary_type: BoundaryType = "flather"
    boundary: BoundaryFn | None = None
    atmosphere: AtmosFn | None = None
    viscosity: float = 0.0  # m2/s, viskositas horizontal Laplacian (meredam derau skala grid)
    state: HydroState = field(init=False)

    def __post_init__(self) -> None:
        ny, nx = self.grid.shape
        self.state = HydroState(eta=np.zeros((ny, nx)), u=np.zeros((ny, nx + 1)), v=np.zeros((ny + 1, nx)))
        if self.boundary is None:
            self.boundary = _zeros_boundary((ny, nx))
        if self.atmosphere is None:
            self.atmosphere = _zeros_atmos((ny, nx))
        limit = self.grid.max_stable_dt(cfl=1.0)
        if self.dt > limit:
            raise ValueError(f"dt={self.dt:.2f} s melebihi batas CFL {limit:.2f} s untuk domain ini")

    def step(self) -> None:
        s, g = self.state, self.grid
        t_new = s.time + self.dt
        eta_ext, un_ext = self.boundary(t_new)
        taux, tauy, pa = self.atmosphere(s.time)
        s.eta, s.u, s.v = _step(
            s.eta, s.u, s.v, g.h, g.sea, g.obc, g.umask, g.vmask, g.dxc, g.dxv, g.dy, g.fu, g.fv,
            np.asarray(taux, dtype=float), np.asarray(tauy, dtype=float), np.asarray(pa, dtype=float),
            np.asarray(eta_ext, dtype=float), np.asarray(un_ext, dtype=float),
            float(self.dt), float(self.drag_coefficient), self.boundary_type == "clamped", float(self.viscosity),
        )
        s.time = t_new
        if not np.isfinite(s.eta).all():
            raise FloatingPointError(f"Solver tidak stabil pada t={s.time:.0f} s; perkecil dt")

    def run(self, duration: float, output_interval: float, start: datetime | None = None) -> xr.Dataset:
        """Jalankan selama ``duration`` detik dan simpan keadaan tiap ``output_interval`` detik."""
        n_steps = int(round(duration / self.dt))
        every = max(int(round(output_interval / self.dt)), 1)
        snaps = [self._snapshot()]
        for k in range(1, n_steps + 1):
            self.step()
            if k % every == 0:
                snaps.append(self._snapshot())
        return self._to_dataset(snaps, start or datetime(2000, 1, 1))

    def _snapshot(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        s, g = self.state, self.grid
        uc = 0.5 * (s.u[:, :-1] + s.u[:, 1:])
        vc = 0.5 * (s.v[:-1, :] + s.v[1:, :])
        nan = np.nan
        return (
            s.time,
            np.where(g.sea, s.eta, nan).astype("float32"),
            np.where(g.sea, uc, nan).astype("float32"),
            np.where(g.sea, vc, nan).astype("float32"),
        )

    def _to_dataset(self, snaps, start: datetime) -> xr.Dataset:
        times = [start + timedelta(seconds=t) for t, *_ in snaps]
        stack = lambda k: np.stack([s[k] for s in snaps]).astype("float32")  # noqa: E731
        dims = ("time", "lat", "lon")
        return xr.Dataset(
            data_vars={
                "eta": (dims, stack(1), {
                    "standard_name": "sea_surface_height_above_mean_sea_level",
                    "long_name": "Elevasi muka air", "units": "m"}),
                "u": (dims, stack(2), {
                    "standard_name": "barotropic_eastward_sea_water_velocity",
                    "long_name": "Kecepatan arus rata-rata kedalaman arah timur", "units": "m s-1"}),
                "v": (dims, stack(3), {
                    "standard_name": "barotropic_northward_sea_water_velocity",
                    "long_name": "Kecepatan arus rata-rata kedalaman arah utara", "units": "m s-1"}),
                "depth": (("lat", "lon"), np.where(self.grid.sea, self.grid.h, np.nan), {
                    "standard_name": "sea_floor_depth_below_mean_sea_level", "units": "m", "positive": "down"}),
            },
            coords={
                "time": ("time", np.array(times, dtype="datetime64[ns]")),
                "lon": ("lon", self.grid.lon, {"standard_name": "longitude", "units": "degrees_east"}),
                "lat": ("lat", self.grid.lat, {"standard_name": "latitude", "units": "degrees_north"}),
            },
            attrs={
                "Conventions": "CF-1.8",
                "source": f"oseanid {__version__}, solver 2D air dangkal grid Arakawa C",
                "dt_s": self.dt,
                "drag_coefficient": self.drag_coefficient,
                "boundary_type": self.boundary_type,
                "comment": "u dan v dirata-rata dari sisi sel ke pusat sel",
            },
        )
