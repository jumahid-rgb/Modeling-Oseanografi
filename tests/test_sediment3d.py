"""Uji transport TSS 3D lapisan sigma: kekekalan massa, keseragaman, pengendapan."""

from __future__ import annotations

from datetime import datetime

import numpy as np

from oseanid.hydro import Simulation
from oseanid.sediment import PointSource, SedimentParams, run_coupled
from oseanid.sediment3d import Tss3DModel, layer_velocity_factors

from .test_hydro import channel
from .test_sediment import NO_EROSION, seiche_sim

START = datetime(2025, 1, 1)


def test_layer_factors_average_to_one():
    f = layer_velocity_factors(10)
    assert np.isclose(f.mean(), 1.0)
    assert np.all(np.diff(f) > 0)  # makin cepat ke permukaan


def test_uniform_concentration_stays_uniform_3d():
    g = channel(nx=30, ny=3)
    sim = seiche_sim(g)
    m = Tss3DModel(g, SedimentParams(settling_velocity=0.0, diffusivity=50.0, **NO_EROSION), [], nlayers=6)
    m.c3[:] = 1.0
    run_coupled(sim, m, 3 * 3600, 3600, START, transport_dt=10 * sim.dt)
    assert np.allclose(m.c3, 1.0, atol=1e-9)


def test_bottom_source_mass_conserved_closed_basin():
    g = channel(nx=30, ny=3)
    sim = seiche_sim(g)
    src = PointSource(lon=float(g.lon[10]), lat=float(g.lat[1]), start=600.0, end=4200.0, flow=5.0, concentration=300.0)
    m = Tss3DModel(g, SedimentParams(settling_velocity=0.0, diffusivity=10.0, **NO_EROSION), [src], nlayers=8)
    _, _, info = run_coupled(sim, m, 2 * 3600, 600, START, transport_dt=5 * sim.dt)
    assert np.isclose(info["released_kg"], 1.5 * 3600)
    assert np.isclose(info["suspended_kg"], 1.5 * 3600, rtol=1e-9)
    assert m.c3[0].max() > m.c3[-1].max()  # sumber dasar: lebih pekat di dasar


def test_settling_moves_mass_to_bed_3d():
    g = channel(nx=6, ny=3, depth=20.0)
    sim = Simulation(g, dt=10.0)
    ws = 1e-3
    m = Tss3DModel(g, SedimentParams(settling_velocity=ws, diffusivity=0.0, **NO_EROSION), [], nlayers=10, kz_min=1.0)
    m.c3[:] = 0.01
    m0 = m.suspended_mass(sim.state.eta)
    _, _, info = run_coupled(sim, m, 6 * 3600, 3600, START, transport_dt=60.0)
    area = float(m.area.sum())
    assert np.isclose(info["suspended_kg"] + float(np.sum(m.bed * m.area)), m0, rtol=1e-9)
    # pencampuran kuat: mendekati peluruhan eksponensial ws/H
    assert np.isclose(info["suspended_kg"], m0 * np.exp(-ws * 6 * 3600 / 20.0), rtol=0.05)
    assert area > 0


def test_first_order_decay_3d():
    """Peluruhan orde satu (mis. BOD) berlaku di semua lapisan dan tercatat di neraca massa."""
    g = channel(nx=6, ny=3, depth=20.0)
    sim = Simulation(g, dt=10.0)
    k = 0.5 / 86400.0
    m = Tss3DModel(g, SedimentParams(settling_velocity=0.0, diffusivity=0.0, decay_rate=k, **NO_EROSION), [], nlayers=5)
    m.c3[:] = 0.01
    m0 = m.suspended_mass(sim.state.eta)
    _, _, info = run_coupled(sim, m, 12 * 3600, 3600, START, transport_dt=60.0)
    assert np.isclose(info["suspended_kg"], m0 * np.exp(-k * 12 * 3600), rtol=1e-6)
    assert np.isclose(info["suspended_kg"] + info["decayed_kg"], m0, rtol=1e-9)
