"""Uji nesting satu arah: model anak di dalam kanal harus mengikuti model induk."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from oseanid.hydro import Simulation
from oseanid.nesting import initial_state_from_parent, parent_boundary

from .test_hydro import channel

START = datetime(2025, 1, 1)


def test_child_reproduces_parent_tide(tmp_path):
    parent_grid = channel(nx=60, ny=4, res=0.01, open_sides=("west",))
    period = 12 * 3600.0
    shape = parent_grid.shape

    def tide(t):
        eta = np.zeros(shape)
        eta[:, 0] = 0.3 * np.sin(2 * np.pi * t / period)
        return eta, np.zeros(shape)

    parent = Simulation(parent_grid, dt=20.0, drag_coefficient=0.0025, boundary_type="clamped", boundary=tide)
    ds = parent.run(24 * 3600, 600, start=START)
    path = tmp_path / "induk.nc"
    ds.to_netcdf(path)

    child_grid = channel(nx=20, ny=4, res=0.01, open_sides=("west", "east"))
    child_grid.lon = parent_grid.lon[20:40].copy()
    child_grid.lat = parent_grid.lat.copy()
    t0 = START + timedelta(hours=12)
    child = Simulation(child_grid, dt=20.0, drag_coefficient=0.0025, boundary_type="flather",
                       boundary=parent_boundary(path, child_grid, t0))
    child.state.eta, child.state.u, child.state.v = initial_state_from_parent(path, child_grid, t0)
    out = child.run(12 * 3600, 600, start=t0)

    ref = ds.eta.sel(time=out.time).isel(lon=slice(20, 40)).values
    err = np.abs(out.eta.values - ref).max()
    assert err < 0.03 * float(np.abs(ds.eta).max())
    ref_u = ds.u.sel(time=out.time).isel(lon=slice(20, 40)).values
    assert np.abs(out.u.values - ref_u).max() < 0.1 * float(np.abs(ds.u).max())
