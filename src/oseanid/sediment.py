"""Sebaran TSS (padatan tersuspensi) rata-rata kedalaman, dikopel dengan solver arus 2D.

Persamaan yang diselesaikan untuk massa sedimen per sel ``M = C * H * A``::

    dM/dt = -div(F C) + div(Kh H grad C) A + S - D + E

* Adveksi volume berhingga dengan fluks volume ``F`` yang sama dengan persamaan kontinuitas
  solver arus (dirata-rata selama satu langkah transport), sehingga massa kekal. Nilai di sisi
  sel memakai rekonstruksi MUSCL dengan pembatas minmod (orde dua, tanpa osilasi).
* Difusi horizontal Fickian dengan koefisien konstan ``Kh``.
* ``S``: sumber buangan titik (debit x konsentrasi), dimasukkan ke sel yang memuat titik itu.
* ``D``: pengendapan ``ws * C`` per satuan luas (implisit). Bila ``tau_cd`` diisi dipakai
  faktor Krone ``(1 - tau_b / tau_cd)``; bila kosong pengendapan berlangsung terus.
* Peluruhan orde satu ``-k C H A`` (misalnya BOD) bila ``decay_rate`` > 0.
* ``E``: resuspensi Partheniades ``M_e (tau_b / tau_ce - 1)`` hanya dari sedimen buangan yang
  sudah mengendap (``bed``), sehingga keluaran adalah TSS *tambahan* akibat buangan, di atas
  latar alami.

Tegangan geser dasar hanya dari arus: ``tau_b = rho Cd |u|^2`` (gelombang belum dimasukkan).
Satuan internal kg m-3; keluaran dalam mg/L (= g m-3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numba
import numpy as np
import xarray as xr

from . import __version__
from .hydro import MIN_TOTAL_DEPTH, RHO_WATER, HydroGrid, Simulation


@dataclass
class PointSource:
    """Buangan titik: debit (m3/s) dengan konsentrasi (mg/L) antara ``start`` dan ``end``."""

    lon: float
    lat: float
    start: float  # detik sejak awal simulasi
    end: float
    flow: float
    concentration: float  # mg/L = g m-3

    @property
    def load(self) -> float:
        """Laju massa (kg/s)."""
        return self.flow * self.concentration * 1e-3


@dataclass
class SedimentParams:
    settling_velocity: float = 5e-4  # m/s
    critical_erosion_stress: float = 0.2  # Pa
    critical_deposition_stress: float | None = None  # Pa; None = pengendapan terus-menerus
    erosion_rate: float = 1e-4  # kg m-2 s-1
    diffusivity: float = 10.0  # m2/s
    drag_coefficient: float = 0.0025
    decay_rate: float = 0.0  # 1/s, peluruhan orde satu (mis. BOD)


@numba.njit(cache=True, parallel=True)
def _face_fluxes(eta, u, v, h, umask, vmask, dxv, dy):  # pragma: no cover - Numba
    """Fluks volume (m3/s) di sisi sel, persis seperti pada persamaan kontinuitas solver arus."""
    ny, nx = eta.shape
    dmin = 0.5
    fu = np.zeros((ny, nx + 1))
    fv = np.zeros((ny + 1, nx))
    for jj in numba.prange(ny):
        j = np.int64(jj)
        for i in range(nx + 1):
            if not umask[j, i]:
                continue
            if i == 0:
                d = h[j, 0] + eta[j, 0]
            elif i == nx:
                d = h[j, nx - 1] + eta[j, nx - 1]
            else:
                d = 0.5 * (h[j, i - 1] + eta[j, i - 1] + h[j, i] + eta[j, i])
            fu[j, i] = max(d, dmin) * u[j, i] * dy
    for jj in numba.prange(ny + 1):
        j = np.int64(jj)
        for i in range(nx):
            if not vmask[j, i]:
                continue
            if j == 0:
                d = h[0, i] + eta[0, i]
            elif j == ny:
                d = h[ny - 1, i] + eta[ny - 1, i]
            else:
                d = 0.5 * (h[j - 1, i] + eta[j - 1, i] + h[j, i] + eta[j, i])
            fv[j, i] = max(d, dmin) * v[j, i] * dxv[j]
    return fu, fv


@numba.njit(cache=True)
def _minmod(a, b):  # pragma: no cover - Numba
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


@numba.njit(cache=True, parallel=True)
def _transport(
    c, vol0, fu, fv, sea, umask, vmask, dxc, dy, depth, kh, dt,
):  # pragma: no cover - Numba
    """Satu langkah adveksi-difusi; kembalikan massa baru (kg) dan volume baru (m3).

    Di batas terbuka, aliran masuk membawa C = 0 dan aliran keluar membawa C sel batas.
    """
    ny, nx = c.shape
    gx = np.zeros((ny, nx + 1))  # fluks massa (kg/s) ke arah timur
    gy = np.zeros((ny + 1, nx))  # fluks massa ke arah utara
    for jj in numba.prange(ny):
        j = np.int64(jj)
        for i in range(nx + 1):
            if not umask[j, i]:
                continue
            f = fu[j, i]
            if i == 0:
                gx[j, i] = f * c[j, 0] if f < 0.0 else 0.0
                continue
            if i == nx:
                gx[j, i] = f * c[j, nx - 1] if f > 0.0 else 0.0
                continue
            iu = i - 1 if f >= 0.0 else i
            idn = i if f >= 0.0 else i - 1
            ifar = iu - 1 if f >= 0.0 else iu + 1
            slope = 0.0
            if 0 <= ifar < nx and sea[j, ifar]:
                slope = _minmod(c[j, idn] - c[j, iu], c[j, iu] - c[j, ifar])
            d = 0.5 * (depth[j, i - 1] + depth[j, i])
            gx[j, i] = f * (c[j, iu] + 0.5 * slope) - kh * d * dy * (c[j, i] - c[j, i - 1]) / dxc[j]
    for jj in numba.prange(ny + 1):
        j = np.int64(jj)
        for i in range(nx):
            if not vmask[j, i]:
                continue
            f = fv[j, i]
            if j == 0:
                gy[j, i] = f * c[0, i] if f < 0.0 else 0.0
                continue
            if j == ny:
                gy[j, i] = f * c[ny - 1, i] if f > 0.0 else 0.0
                continue
            ju = j - 1 if f >= 0.0 else j
            jdn = j if f >= 0.0 else j - 1
            jfar = ju - 1 if f >= 0.0 else ju + 1
            slope = 0.0
            if 0 <= jfar < ny and sea[jfar, i]:
                slope = _minmod(c[jdn, i] - c[ju, i], c[ju, i] - c[jfar, i])
            d = 0.5 * (depth[j - 1, i] + depth[j, i])
            dxf = 0.5 * (dxc[j - 1] + dxc[j])
            gy[j, i] = f * (c[ju, i] + 0.5 * slope) - kh * d * dxf * (c[j, i] - c[j - 1, i]) / dy
    mass = np.empty((ny, nx))
    vol1 = np.empty((ny, nx))
    for jj in numba.prange(ny):
        j = np.int64(jj)
        for i in range(nx):
            mass[j, i] = c[j, i] * vol0[j, i] - dt * (gx[j, i + 1] - gx[j, i] + gy[j + 1, i] - gy[j, i])
            vol1[j, i] = vol0[j, i] - dt * (fu[j, i + 1] - fu[j, i] + fv[j + 1, i] - fv[j, i])
    return mass, vol1


@dataclass
class TssModel:
    """Sebaran TSS buangan yang berjalan bersama ``Simulation``."""

    grid: HydroGrid
    params: SedimentParams
    sources: list[PointSource]
    name: str = "tss"
    c: np.ndarray = field(init=False)  # kg m-3
    bed: np.ndarray = field(init=False)  # kg m-2, sedimen buangan di dasar
    released: float = field(default=0.0, init=False)  # kg
    decayed: float = field(default=0.0, init=False)  # kg yang hilang karena peluruhan

    def __post_init__(self) -> None:
        g = self.grid
        self.c = np.zeros(g.shape)
        self.bed = np.zeros(g.shape)
        self.area = g.dxc[:, None] * g.dy * np.ones(g.shape)
        self._src_cells = []
        for s in self.sources:
            j = int(np.argmin(np.abs(g.lat - s.lat)))
            i = int(np.argmin(np.abs(g.lon - s.lon)))
            if not g.sea[j, i]:
                raise ValueError(f"Sumber di ({s.lon}, {s.lat}) jatuh di sel darat")
            self._src_cells.append((j, i))

    def depth(self, eta: np.ndarray) -> np.ndarray:
        return np.where(self.grid.sea, np.maximum(self.grid.h + eta, MIN_TOTAL_DEPTH), 0.0)

    def step(self, eta0, eta1, fu, fv, uc, vc, t0: float, dt: float) -> None:
        """Majukan TSS dari ``t0`` ke ``t0 + dt`` dengan fluks volume rata-rata ``fu``, ``fv``."""
        g, p = self.grid, self.params
        d0 = self.depth(eta0)
        vol0 = d0 * self.area
        mass, vol1 = _transport(self.c, vol0, fu, fv, g.sea, g.umask, g.vmask, g.dxc, g.dy, d0, p.diffusivity, dt)
        # sumber titik
        for s, (j, i) in zip(self.sources, self._src_cells):
            overlap = max(0.0, min(t0 + dt, s.end) - max(t0, s.start))
            if overlap > 0:
                mass[j, i] += s.load * overlap
                self.released += s.load * overlap
        vol1 = np.where(g.sea, np.maximum(vol1, MIN_TOTAL_DEPTH * self.area), 1.0)
        c = np.where(g.sea, np.maximum(mass, 0.0) / vol1, 0.0)
        d1 = vol1 / self.area
        # pengendapan dan resuspensi (per satuan luas)
        tau = RHO_WATER * p.drag_coefficient * (uc**2 + vc**2)
        ws = np.full(c.shape, p.settling_velocity)
        if p.critical_deposition_stress is not None:
            ws = ws * np.clip(1.0 - tau / p.critical_deposition_stress, 0.0, 1.0)
        c_dep = c / (1.0 + ws * dt / d1)
        self.bed += (c - c_dep) * d1
        ero = p.erosion_rate * np.clip(tau / p.critical_erosion_stress - 1.0, 0.0, None) * dt
        ero = np.minimum(ero, self.bed)
        self.bed -= ero
        c = np.where(g.sea, c_dep + ero / d1, 0.0)
        if p.decay_rate > 0:
            c_new = c * np.exp(-p.decay_rate * dt)
            self.decayed += float(np.sum((c - c_new) * d1 * self.area))
            c = c_new
        self.c = c

    def suspended_mass(self, eta: np.ndarray) -> float:
        return float(np.sum(self.c * self.depth(eta) * self.area))


def run_coupled(
    sim: Simulation,
    tss: TssModel | list[TssModel],
    duration: float,
    output_interval: float,
    start: datetime,
    transport_dt: float = 300.0,
    stop_below: float | None = None,
    stop_after: float = 0.0,
    log=None,
    label: str = "TSS",
) -> tuple[xr.Dataset, xr.Dataset, dict]:
    """Jalankan arus dan TSS bersama.

    ``tss`` boleh berupa daftar model, satu per fraksi ukuran butir; semuanya memakai arus
    yang sama dan TSS total adalah jumlahnya.

    Bila ``stop_below`` (mg/L) diisi, simulasi berhenti pada langkah transport pertama setelah
    ``stop_after`` detik ketika konsentrasi maksimum di seluruh perairan < ``stop_below``;
    keadaan saat itu ikut disimpan sebagai keluaran terakhir.
    """
    models = tss if isinstance(tss, list) else [tss]
    dt = sim.dt
    sub = max(int(round(transport_dt / dt)), 1)
    every = max(int(round(output_interval / dt)), 1)
    n_steps = int(round(duration / dt))
    g = sim.grid
    hydro_snaps = [sim._snapshot()]
    tss_snaps = [_tss_snapshot(models, sim)]
    fu_acc = np.zeros((g.shape[0], g.shape[1] + 1))
    fv_acc = np.zeros((g.shape[0] + 1, g.shape[1]))
    eta_block = sim.state.eta.copy()
    t_block = sim.state.time
    nacc = 0
    info = {"stopped_at": None, "max_series": []}
    for k in range(1, n_steps + 1):
        s = sim.state
        fu, fv = _face_fluxes(s.eta, s.u, s.v, g.h, g.umask, g.vmask, g.dxv, g.dy)
        fu_acc += fu
        fv_acc += fv
        nacc += 1
        sim.step()
        if k % sub == 0 or k == n_steps:
            s = sim.state
            uc = 0.5 * (s.u[:, :-1] + s.u[:, 1:])
            vc = 0.5 * (s.v[:-1, :] + s.v[1:, :])
            for m in models:
                m.step(eta_block, s.eta, fu_acc / nacc, fv_acc / nacc, uc, vc, t_block, nacc * dt)
            fu_acc[:] = 0.0
            fv_acc[:] = 0.0
            nacc = 0
            eta_block = s.eta.copy()
            t_block = s.time
            cmax = float(np.max(sum(m.c for m in models))) * 1e3
            info["max_series"].append((s.time, cmax))
            if stop_below is not None and s.time > stop_after and cmax < stop_below:
                info["stopped_at"] = s.time
                hydro_snaps.append(sim._snapshot())
                tss_snaps.append(_tss_snapshot(models, sim))
                break
        if k % every == 0:
            hydro_snaps.append(sim._snapshot())
            tss_snaps.append(_tss_snapshot(models, sim))
            if log is not None and int(round(sim.state.time)) % 21600 == 0:
                cmax = float(np.max(sum(m.c for m in models))) * 1e3
                log(
                    f"  {start + timedelta(seconds=sim.state.time):%Y-%m-%d %H:%M}  {label} maks {cmax:.3g} mg/L, "
                    f"|eta| maks {float(np.max(np.abs(sim.state.eta))):.2f} m"
                )
    info["released_kg"] = sum(m.released for m in models)
    info["suspended_kg"] = sum(m.suspended_mass(sim.state.eta) for m in models)
    info["bed_kg"] = sum(float(np.sum(m.bed * m.area)) for m in models)
    info["decayed_kg"] = sum(m.decayed for m in models)
    return sim._to_dataset(hydro_snaps, start), _tss_dataset(tss_snaps, models, start, label), info


def _tss_snapshot(models: list[TssModel], sim: Simulation):
    sea = models[0].grid.sea
    per = np.stack([np.where(sea, m.c * 1e3, np.nan) for m in models]).astype("float32")
    bed = np.where(sea, sum(m.bed for m in models) * 1e3, np.nan).astype("float32")
    return sim.state.time, per.sum(axis=0), bed, per


def _tss_dataset(snaps, models: list[TssModel], start: datetime, label: str = "TSS") -> xr.Dataset:
    times = [start + timedelta(seconds=t) for t, *_ in snaps]
    dims = ("time", "lat", "lon")
    grid = models[0].grid
    p = models[0].params
    data = {
        "tss": (dims, np.stack([s[1] for s in snaps]), {
            "long_name": f"{label} tambahan akibat buangan (rata-rata kedalaman)", "units": "mg L-1"}),
        "bed_mass": (dims, np.stack([s[2] for s in snaps]), {
            "long_name": "Sedimen buangan yang mengendap di dasar", "units": "g m-2"}),
    }
    if len(models) > 1:
        data["tss_fraction"] = (("time", "fraction", "lat", "lon"), np.stack([s[3] for s in snaps]), {
            "long_name": "TSS tambahan per fraksi", "units": "mg L-1"})
    return xr.Dataset(
        data,
        coords={
            "time": ("time", np.array(times, dtype="datetime64[ns]")),
            "lon": ("lon", grid.lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "lat": ("lat", grid.lat, {"standard_name": "latitude", "units": "degrees_north"}),
            "fraction": ("fraction", [m.name for m in models]),
            "settling_velocity": ("fraction", [m.params.settling_velocity for m in models], {"units": "m s-1"}),
        },
        attrs={
            "Conventions": "CF-1.8",
            "source": f"oseanid {__version__}, modul TSS adveksi-difusi",
            "critical_erosion_stress_Pa": p.critical_erosion_stress,
            "erosion_rate_kg_m2_s": p.erosion_rate,
            "diffusivity_m2_s": p.diffusivity,
            "parameter": label,
            "decay_rate_per_day": p.decay_rate * 86400.0,
        },
    )
