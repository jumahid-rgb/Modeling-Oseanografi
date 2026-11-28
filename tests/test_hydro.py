"""Uji solver 2D terhadap solusi analitik.

Domain uji berupa kanal persegi di dekat khatulistiwa (f kecil) agar solusi 1D berlaku.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from oseanid.domain import BOUNDARY_CODES
from oseanid.hydro import G, HydroGrid, Simulation


def channel(nx=60, ny=4, res=0.01, depth=10.0, open_sides=(), lat0=0.0):
    lon = 100 + (np.arange(nx) + 0.5) * res
    lat = lat0 - ny * res / 2 + (np.arange(ny) + 0.5) * res
    sea = np.ones((ny, nx), dtype=np.int8)
    obc = np.zeros((ny, nx), dtype=np.int8)
    for side in open_sides:
        code = BOUNDARY_CODES[side]
        if side == "west":
            obc[:, 0] = code
        elif side == "east":
            obc[:, -1] = code
    ds = xr.Dataset(
        {
            "depth": (("lat", "lon"), np.full((ny, nx), depth)),
            "mask": (("lat", "lon"), sea),
            "open_boundary": (("lat", "lon"), obc),
        },
        coords={"lon": lon, "lat": lat},
        attrs={"grid_resolution_deg": res},
    )
    return HydroGrid.from_domain(ds)


def zero_crossings_period(t, x):
    s = np.sign(x)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    # interpolasi linier waktu persilangan
    tc = t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])
    return 2 * np.mean(np.diff(tc))


def test_seiche_period_and_mass_conservation():
    g = channel()
    L = g.dxc.mean() * g.shape[1]
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0)
    x = (np.arange(g.shape[1]) + 0.5) / g.shape[1]
    sim.state.eta[:] = 0.1 * np.cos(np.pi * x)[None, :]
    v0 = g.cell_volume(sim.state.eta)

    t_expected = 2 * L / np.sqrt(G * 10.0)
    times, probe = [], []
    for _ in range(int(3 * t_expected / sim.dt)):
        sim.step()
        times.append(sim.state.time)
        probe.append(sim.state.eta[1, 0])

    assert zero_crossings_period(np.array(times), np.array(probe)) == pytest.approx(t_expected, rel=0.01)
    assert g.cell_volume(sim.state.eta) == pytest.approx(v0, abs=1e-6 * abs(v0) + 1e-3)
    # tanpa gesekan, amplitudo tidak boleh tumbuh
    assert np.max(np.abs(sim.state.eta)) <= 0.1 * 1.02


def test_bottom_friction_damps_seiche():
    g = channel(depth=5.0)
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.01)
    x = (np.arange(g.shape[1]) + 0.5) / g.shape[1]
    sim.state.eta[:] = 0.5 * np.cos(np.pi * x)[None, :]
    for _ in range(4000):
        sim.step()
    assert np.max(np.abs(sim.state.eta)) < 0.25


def test_flather_boundary_lets_wave_leave():
    g = channel(nx=80, open_sides=("west", "east"))
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0)
    x = np.arange(g.shape[1])
    sim.state.eta[:] = 0.2 * np.exp(-(((x - 40) / 5.0) ** 2))[None, :]
    L = g.dxc.mean() * g.shape[1]
    for _ in range(int(1.5 * L / np.sqrt(G * 10.0) / sim.dt)):
        sim.step()
    assert np.max(np.abs(sim.state.eta)) < 0.02  # >90% energi sudah keluar


def test_clamped_tide_matches_standing_wave():
    """Kanal tertutup di timur, elevasi pasut dipaksakan di sel barat: gelombang berdiri analitik."""
    g = channel(nx=50, depth=20.0, res=0.01, open_sides=("west",))
    ny, nx = g.shape
    period = 12 * 3600.0  # kL sekitar 0,6: jauh dari resonansi
    omega = 2 * np.pi / period
    amp = 0.5
    ramp = 2 * period

    def boundary(t):
        a = amp * min(t / ramp, 1.0) * np.sin(omega * t)
        return np.full((ny, nx), a), np.zeros((ny, nx))

    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0, boundary_type="clamped", boundary=boundary)
    k = omega / np.sqrt(G * 20.0)
    dx = g.dxc.mean()
    x_wall = nx * dx
    x0, x_end = 0.5 * dx, (nx - 0.5) * dx
    expected = amp * np.cos(k * (x_wall - x_end)) / np.cos(k * (x_wall - x0))

    total = 6 * period
    peak = 0.0
    while sim.state.time < total:
        sim.step()
        if sim.state.time > total - period:
            peak = max(peak, abs(sim.state.eta[1, -1]))
    assert peak == pytest.approx(expected, rel=0.05)


def test_wind_setup_balances_pressure_gradient():
    """Angin tetap di kanal tertutup: kemiringan muka air = tau / (rho g H)."""
    g = channel(nx=40, depth=10.0)
    ny, nx = g.shape
    tau = 0.2
    z = np.zeros((ny, nx))
    # gesekan besar hanya untuk meredam seiche awal; keseimbangan akhir (u = 0) tidak bergantung padanya
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.05,
                     atmosphere=lambda t: (np.full((ny, nx), tau), z, z))
    for _ in range(20000):
        sim.step()
    slope = np.polyfit(np.arange(nx) * g.dxc.mean(), sim.state.eta[1], 1)[0]
    assert np.max(np.abs(sim.state.u)) < 1e-3  # sudah tunak
    assert slope == pytest.approx(tau / (1025.0 * G * 10.0), rel=0.05)


def test_dt_above_cfl_rejected():
    g = channel()
    with pytest.raises(ValueError, match="CFL"):
        Simulation(g, dt=2 * g.max_stable_dt(cfl=1.0))


def test_run_returns_cf_dataset():
    g = channel(nx=20)
    sim = Simulation(g, dt=0.5 * g.max_stable_dt())
    sim.state.eta[:] = 0.01
    ds = sim.run(duration=600, output_interval=300)
    assert ds.sizes["time"] == 3
    assert set(ds.data_vars) >= {"eta", "u", "v", "depth"}
    assert ds["u"].attrs["units"] == "m s-1"


def test_rotating_basin_stays_stable_and_conserves_mass():
    """Cekungan persegi di 6 derajat LS (f tidak nol), tanpa gesekan: massa kekal, energi tidak tumbuh."""
    g = channel(nx=30, ny=30, res=0.05, depth=40.0, lat0=-6.0)
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0)
    y, x = np.mgrid[0:30, 0:30]
    sim.state.eta[:] = 0.3 * np.exp(-(((x - 15) ** 2 + (y - 15) ** 2) / 20.0))
    v0 = g.cell_volume(sim.state.eta)

    def energy(s):
        pe = 0.5 * G * np.sum(s.eta**2)
        ke = 0.5 * 40.0 * (np.sum(s.u**2) + np.sum(s.v**2)) / G * G
        return pe + ke

    e0 = energy(sim.state)
    for _ in range(int(2 * 86400 / sim.dt)):  # dua hari, lebih dari satu periode inersia
        sim.step()
    assert g.cell_volume(sim.state.eta) == pytest.approx(v0, rel=1e-9)
    assert energy(sim.state) <= 1.05 * e0
    # rotasi menahan sebagian anomali (penyesuaian geostrofik), tidak semuanya tersebar
    assert np.max(np.abs(sim.state.eta)) > 0.01


def test_viscosity_damps_grid_scale_noise():
    """Derau kecepatan skala grid harus teredam oleh viskositas horizontal, tanpa mengubah volume."""
    g = channel(nx=40, ny=6, res=0.001, depth=50.0)
    rng = np.random.default_rng(0)
    runs = {}
    for ah in (0.0, 20.0):
        sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0, viscosity=ah)
        sim.state.v[1:-1, :] = 0.05 * rng.standard_normal(sim.state.v[1:-1, :].shape)
        sim.state.u[:] = np.where(g.umask, 0.05 * rng.standard_normal(sim.state.u.shape), 0.0)
        v0 = g.cell_volume(sim.state.eta)
        for _ in range(200):
            sim.step()
        assert np.isclose(g.cell_volume(sim.state.eta), v0, atol=1e-6 * g.dxc.mean() * g.dy)
        runs[ah] = np.sqrt(np.mean(sim.state.u**2) + np.mean(sim.state.v**2))
    assert runs[20.0] < 0.5 * runs[0.0]
