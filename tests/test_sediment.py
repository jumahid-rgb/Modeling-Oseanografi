"""Uji modul TSS: kekekalan massa, konsistensi dengan kontinuitas, adveksi, pengendapan, resuspensi."""

from __future__ import annotations

from datetime import datetime

import numpy as np

from oseanid.sediment import PointSource, SedimentParams, TssModel, _transport, run_coupled
from oseanid.hydro import Simulation

from .test_hydro import channel

START = datetime(2025, 1, 1)
NO_EROSION = dict(critical_erosion_stress=1e9, erosion_rate=0.0)


def seiche_sim(g):
    sim = Simulation(g, dt=0.5 * g.max_stable_dt(), drag_coefficient=0.0)
    x = (np.arange(g.shape[1]) + 0.5) / g.shape[1]
    sim.state.eta[:] = 0.2 * np.cos(np.pi * x)[None, :]
    return sim


def test_uniform_concentration_stays_uniform_under_sloshing_flow():
    """Fluks TSS memakai fluks volume kontinuitas, jadi C seragam tetap seragam walau H berubah."""
    g = channel(nx=30, ny=3)
    sim = seiche_sim(g)
    tss = TssModel(g, SedimentParams(settling_velocity=0.0, diffusivity=50.0, **NO_EROSION), [])
    tss.c[:] = 1.0
    run_coupled(sim, tss, 3 * 3600, 3600, START, transport_dt=10 * sim.dt)
    assert np.allclose(tss.c, 1.0, atol=1e-10)


def test_source_mass_conserved_in_closed_basin():
    g = channel(nx=30, ny=3)
    sim = seiche_sim(g)
    src = PointSource(lon=float(g.lon[10]), lat=float(g.lat[1]), start=600.0, end=4200.0, flow=5.0, concentration=300.0)
    tss = TssModel(g, SedimentParams(settling_velocity=0.0, diffusivity=10.0, **NO_EROSION), [src])
    _, out, info = run_coupled(sim, tss, 2 * 3600, 600, START, transport_dt=5 * sim.dt)
    expected = 1.5 * 3600  # kg
    assert np.isclose(info["released_kg"], expected)
    assert np.isclose(info["suspended_kg"], expected, rtol=1e-9)
    assert float(out.tss.min()) >= 0.0


def test_settling_matches_analytic_decay():
    g = channel(nx=10, ny=3, depth=20.0)
    sim = Simulation(g, dt=10.0)
    ws = 1e-3
    tss = TssModel(g, SedimentParams(settling_velocity=ws, diffusivity=0.0, **NO_EROSION), [])
    tss.c[:] = 0.01
    run_coupled(sim, tss, 6 * 3600, 3600, START, transport_dt=60.0)
    expected = 0.01 * np.exp(-ws * 6 * 3600 / 20.0)
    assert np.allclose(tss.c, expected, rtol=0.02)
    # yang hilang dari kolom air berpindah ke dasar
    assert np.allclose(tss.c * 20.0 + tss.bed, 0.01 * 20.0)


def test_advection_moves_patch_at_flow_speed():
    g = channel(nx=80, ny=3, depth=10.0)
    ny, nx = g.shape
    speed = 0.5
    fu = np.where(g.umask, speed * 10.0 * g.dy, 0.0)
    fv = np.zeros((ny + 1, nx))
    area = g.dxc[:, None] * g.dy * np.ones((ny, nx))
    vol = 10.0 * area
    x = np.arange(nx)
    c = np.exp(-0.5 * ((x - 20) / 3.0) ** 2)[None, :].repeat(ny, axis=0)
    m0 = float(np.sum(c * vol))
    dt, n = 300.0, 100
    depth = np.full((ny, nx), 10.0)
    for _ in range(n):
        mass, vol1 = _transport(c, vol, fu, fv, g.sea, g.umask, g.vmask, g.dxc, g.dy, depth, 0.0, dt)
        c = mass / vol1
    centroid = np.sum(c[1] * x) / np.sum(c[1])
    expected = 20 + speed * dt * n / g.dxc[1]
    assert abs(centroid - expected) < 0.5
    assert np.isclose(np.sum(c * vol), m0)
    assert c.min() >= -1e-12 and c.max() <= 1.0 + 1e-12  # tanpa osilasi


def test_resuspension_returns_bed_mass_to_water():
    g = channel(nx=10, ny=3, depth=10.0)
    p = SedimentParams(settling_velocity=0.0, critical_erosion_stress=0.1, erosion_rate=1e-4, diffusivity=0.0)
    tss = TssModel(g, p, [])
    tss.bed[:] = 0.05  # kg m-2
    ny, nx = g.shape
    eta = np.zeros((ny, nx))
    uc = np.full((ny, nx), 0.5)  # tau = 1025*0.0025*0.25 = 0.64 Pa
    tss.step(eta, eta, np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx)), uc, np.zeros((ny, nx)), 0.0, 60.0)
    eroded = 1e-4 * (0.640625 / 0.1 - 1.0) * 60.0
    assert np.allclose(tss.bed, 0.05 - eroded)
    assert np.allclose(tss.c * 10.0, eroded)
    # arus lemah: tidak ada resuspensi
    tss.step(eta, eta, np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx)), uc * 0.1, np.zeros((ny, nx)), 60.0, 60.0)
    assert np.allclose(tss.bed, 0.05 - eroded)


def test_open_boundary_lets_plume_leave():
    g = channel(nx=20, ny=3, depth=10.0, open_sides=("east",))
    ny, nx = g.shape
    fu = np.where(g.umask, 0.5 * 10.0 * g.dy, 0.0)
    fu[:, 0] = 0.0  # dinding barat tertutup; aliran masuk dianggap nol untuk uji ini
    area = g.dxc[:, None] * g.dy * np.ones((ny, nx))
    vol = 10.0 * area
    c = np.zeros((ny, nx))
    c[:, -1] = 1.0
    mass, vol1 = _transport(c, vol, fu, np.zeros((ny + 1, nx)), g.sea, g.umask, g.vmask, g.dxc, g.dy,
                            np.full((ny, nx), 10.0), 0.0, 300.0)
    assert np.sum(mass) < np.sum(c * vol)


def test_fractions_share_flow_and_sum_to_total():
    g = channel(nx=30, ny=3)
    sim = seiche_sim(g)
    src = dict(lon=float(g.lon[10]), lat=float(g.lat[1]), start=0.0, end=3600.0, flow=5.0)
    fast = TssModel(g, SedimentParams(settling_velocity=1e-3, diffusivity=10.0, **NO_EROSION),
                    [PointSource(concentration=200.0, **src)], name="kasar")
    slow = TssModel(g, SedimentParams(settling_velocity=0.0, diffusivity=10.0, **NO_EROSION),
                    [PointSource(concentration=100.0, **src)], name="halus")
    _, out, info = run_coupled(sim, [fast, slow], 2 * 3600, 600, START, transport_dt=5 * sim.dt)
    assert list(out.fraction.values) == ["kasar", "halus"]
    assert np.allclose(out.tss, out.tss_fraction.sum("fraction"), rtol=1e-5)
    assert np.isclose(info["released_kg"], 1.5 * 3600)
    assert np.isclose(info["suspended_kg"] + info["bed_kg"], 1.5 * 3600, rtol=1e-9)
    assert np.isclose(slow.suspended_mass(sim.state.eta), 0.5 * 3600, rtol=1e-9)


def test_first_order_decay_matches_analytic():
    """Peluruhan orde satu (mis. BOD): C = C0 exp(-k t), massa yang hilang tercatat di ``decayed``."""
    g = channel(nx=10, ny=3, depth=20.0)
    sim = Simulation(g, dt=10.0)
    k = 0.35 / 86400
    tss = TssModel(g, SedimentParams(settling_velocity=0.0, diffusivity=0.0, decay_rate=k, **NO_EROSION), [])
    tss.c[:] = 0.01
    m0 = tss.suspended_mass(sim.state.eta)
    _, _, info = run_coupled(sim, tss, 24 * 3600, 3600, START, transport_dt=600.0)
    assert np.allclose(tss.c, 0.01 * np.exp(-k * 24 * 3600), rtol=1e-6)
    assert np.isclose(info["decayed_kg"] + info["suspended_kg"], m0, rtol=1e-9)
