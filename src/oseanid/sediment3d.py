"""Transport TSS kuasi-3D (lapisan sigma) di atas arus 2D rata-rata kedalaman.

Kolom air dibagi menjadi ``N`` lapisan sigma dengan tebal sama (``k = 0`` lapisan dasar).
Arus tiap lapisan diturunkan dari arus rata-rata kedalaman ``U`` dengan profil power-law 1/7::

    u(s) = U (1 + 1/7) s^(1/7),   s = jarak dari dasar / kedalaman total

sehingga rata-rata kolom tetap ``U`` dan jumlah fluks lapisan sama persis dengan fluks
kontinuitas solver 2D. Kecepatan vertikal (fluks antarmuka sigma) dihitung dari selisih
divergensi tiap lapisan terhadap rata-rata kolom, sehingga konsentrasi seragam tetap seragam
dan massa kekal.

Proses vertikal diselesaikan implisit (algoritme Thomas per kolom):

* difusi vertikal parabolik ``Kz = kappa u* H s (1 - s) + Kz_min`` dengan ``u* = sqrt(Cd) |U|``;
* pengendapan ``ws C`` dari lapisan atas ke bawah, dan dari lapisan dasar ke ``bed``.

Peluruhan orde satu (misalnya BOD) diterapkan di semua lapisan bila ``decay_rate`` > 0, seperti model 2D.

Resuspensi tidak dimodelkan. Pembelokan arus oleh angin (geser permukaan) tidak dimasukkan:
profil arus hanya mengikuti gesekan dasar. Ini cocok untuk sumber dekat dasar di perairan
dangkal yang didominasi pasut.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hydro import MIN_TOTAL_DEPTH, HydroGrid
from .sediment import PointSource, SedimentParams, _transport

KAPPA = 0.41


def layer_velocity_factors(n: int, power: float = 1 / 7) -> np.ndarray:
    """Rasio kecepatan rata-rata lapisan terhadap kecepatan rata-rata kolom (rata-rata = 1)."""
    s = np.linspace(0.0, 1.0, n + 1)
    p = 1.0 + power
    return (s[1:] ** p - s[:-1] ** p) / (s[1:] - s[:-1])


def _thomas(lower, diag, upper, rhs):
    """Selesaikan sistem tridiagonal sepanjang sumbu 0 untuk semua kolom sekaligus."""
    n = diag.shape[0]
    c = np.empty_like(diag)
    d = np.empty_like(rhs)
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for k in range(1, n):
        m = diag[k] - lower[k] * c[k - 1]
        c[k] = upper[k] / m if k < n - 1 else 0.0
        d[k] = (rhs[k] - lower[k] * d[k - 1]) / m
    x = np.empty_like(rhs)
    x[-1] = d[-1]
    for k in range(n - 2, -1, -1):
        x[k] = d[k] - c[k] * x[k + 1]
    return x


@dataclass
class Tss3DModel:
    """Satu fraksi TSS dalam ``nlayers`` lapisan sigma; antarmuka sama dengan ``TssModel``.

    ``source_layers``: indeks lapisan tempat buangan dilepas (0 = dasar), dibagi rata.
    ``record_every``: selang (s) penyimpanan konsentrasi 3D; ``None`` = tidak disimpan.
    """

    grid: HydroGrid
    params: SedimentParams
    sources: list[PointSource]
    nlayers: int = 10
    source_layers: tuple[int, ...] = (0,)
    kz_min: float = 1e-4
    record_every: float | None = None
    name: str = "tss"
    released: float = field(default=0.0, init=False)
    decayed: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        g = self.grid
        n = self.nlayers
        self.c3 = np.zeros((n, *g.shape))  # kg m-3
        self.bed = np.zeros(g.shape)
        self.area = g.dxc[:, None] * g.dy * np.ones(g.shape)
        self.fac = layer_velocity_factors(n)
        self.cmax3 = np.zeros((n, *g.shape))
        self.records: list[tuple[float, np.ndarray]] = []
        self._src_cells = []
        for s in self.sources:
            j = int(np.argmin(np.abs(g.lat - s.lat)))
            i = int(np.argmin(np.abs(g.lon - s.lon)))
            if not g.sea[j, i]:
                raise ValueError(f"Sumber di ({s.lon}, {s.lat}) jatuh di sel darat")
            self._src_cells.append((j, i))
        if self.record_every:
            self.records.append((0.0, (self.c3 * 1e3).astype("float32")))

    @property
    def c(self) -> np.ndarray:
        """Konsentrasi rata-rata kedalaman (kg m-3), untuk ``run_coupled``."""
        return self.c3.mean(axis=0)

    def depth(self, eta: np.ndarray) -> np.ndarray:
        return np.where(self.grid.sea, np.maximum(self.grid.h + eta, MIN_TOTAL_DEPTH), 0.0)

    def step(self, eta0, eta1, fu, fv, uc, vc, t0: float, dt: float) -> None:
        g, p, n = self.grid, self.params, self.nlayers
        d0 = self.depth(eta0)
        vol0 = d0 * self.area / n
        mass = np.empty_like(self.c3)
        vol1 = np.empty_like(self.c3)
        for k in range(n):
            f = self.fac[k] / n
            mass[k], vol1[k] = _transport(self.c3[k], vol0, fu * f, fv * f, g.sea, g.umask, g.vmask,
                                          g.dxc, g.dy, d0 / n, p.diffusivity, dt)
        for s, (j, i) in zip(self.sources, self._src_cells):
            overlap = max(0.0, min(t0 + dt, s.end) - max(t0, s.start))
            if overlap > 0:
                m = s.load * overlap
                for k in self.source_layers:
                    mass[k, j, i] += m / len(self.source_layers)
                self.released += m
        # fluks antarmuka sigma: kelebihan volume tiap lapisan dipindah ke atas (upwind)
        floor = MIN_TOTAL_DEPTH * self.area / n
        vol1 = np.where(g.sea, np.maximum(vol1, floor), 1.0)
        target = vol1.sum(axis=0) / n
        conc = np.maximum(mass, 0.0) / vol1
        q = np.cumsum(vol1 - target, axis=0)[:-1]  # (n-1): volume naik dari k ke k+1
        flux = np.where(q > 0, q * conc[:-1], q * conc[1:])
        mass[:-1] -= flux
        mass[1:] += flux
        c = np.where(g.sea, np.maximum(mass, 0.0) / target, 0.0)
        # difusi vertikal dan pengendapan implisit
        self._layer_vol = target
        h_tot = n * target / self.area
        hl = h_tot / n
        ustar = np.sqrt(p.drag_coefficient) * np.hypot(uc, vc)
        s_if = np.arange(1, n)[:, None, None] / n
        kz = KAPPA * ustar * h_tot * s_if * (1 - s_if) + self.kz_min
        a = kz / hl  # (n-1)
        ws = p.settling_velocity
        r = hl / dt
        lower = np.zeros_like(c)
        upper = np.zeros_like(c)
        diag = np.broadcast_to(r, c.shape).copy() + ws
        lower[1:] = -a
        diag[1:] += a
        diag[:-1] += a
        upper[:-1] = -a - ws
        c_new = _thomas(lower, diag, upper, r * c)
        c_new = np.where(g.sea, np.maximum(c_new, 0.0), 0.0)
        self.bed += ws * c_new[0] * dt
        if p.decay_rate > 0:
            c_dec = c_new * np.exp(-p.decay_rate * dt)
            self.decayed += float(np.sum((c_new - c_dec) * target))
            c_new = c_dec
        self.c3 = c_new
        np.maximum(self.cmax3, c_new, out=self.cmax3)
        if self.record_every:
            t1 = t0 + dt
            if np.floor(t1 / self.record_every + 1e-6) > np.floor(t0 / self.record_every + 1e-6):
                self.records.append((t1, (c_new * 1e3).astype("float32")))

    def suspended_mass(self, eta: np.ndarray) -> float:
        vol = getattr(self, "_layer_vol", self.depth(eta) * self.area / self.nlayers)
        return float(np.sum(self.c3 * vol))
