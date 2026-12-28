"""Jalankan arus 2D + transport TSS 3D lapisan sigma dari konfigurasi ``oseanid`` yang sudah ada.

Konfigurasi dibaca seperti ``oseanid run`` (domain, nesting/pasut, angin, bagian ``tss``),
lalu tiap fraksi dijalankan dengan ``Tss3DModel``. Keluaran di ``output_dir``:

* ``tss.nc``   : TSS rata-rata kedalaman per jam (format sama dengan run 2D);
* ``tss3d.nc`` : TSS per lapisan (time, layer, lat, lon) tiap ``--record-hours``, dan
  ``tss_max`` (layer, lat, lon) = maksimum per lapisan selama simulasi (dicatat tiap langkah transport).

Contoh::

    python scripts/run_tss3d.py examples/tss_hammer_jih/barat.yaml --hours 144 --layers 10 \
        --source-layer bottom --out output/tss3d_jih/barat
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from oseanid.config import load_config
from oseanid.domain import build_domain
from oseanid.forcing import Era5Wind, point_wind
from oseanid.hydro import HydroGrid, Simulation
from oseanid.nesting import initial_state_from_parent, parent_boundary
from oseanid.sediment import PointSource, SedimentParams, run_coupled
from oseanid.sediment3d import Tss3DModel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--hours", type=float, default=None, help="Lama simulasi (bawaan: hydro.duration_hours)")
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--source-layer", choices=["bottom", "all", "surface"], default="bottom")
    ap.add_argument("--kz-min", type=float, default=1e-4, help="Difusivitas vertikal latar (m2/s)")
    ap.add_argument("--record-hours", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    hc, tc = cfg.hydro, cfg.tss
    out = args.out or cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    ds, rep = build_domain(cfg)
    ds.to_netcdf(out / "domain.nc")
    grid = HydroGrid.from_domain(ds)
    dt = hc.dt or grid.max_stable_dt(cfl=hc.cfl)
    every = tc.output_interval_minutes * 60
    dt = every / math.ceil(every / dt)
    print(f"Domain {rep.shape[1]} x {rep.shape[0]} sel x {args.layers} lapisan, dt = {dt:.1f} s", flush=True)
    if cfg.nest is None:
        raise SystemExit("Skrip ini untuk model nested (bagian 'nest')")
    boundary = parent_boundary(cfg.nest.parent, grid, hc.start)
    w = cfg.wind
    atmos = None
    if w is not None and w.type == "era5":
        atmos = Era5Wind(w.file, grid, hc.start, w.u, w.v, w.pressure)
    elif w is not None:
        atmos = point_wind(w.file, grid, hc.start, w.time_column, w.columns, w.kind, w.timezone)
    sim = Simulation(grid, dt=dt, drag_coefficient=hc.drag_coefficient, boundary_type=hc.boundary_type,
                     boundary=boundary, atmosphere=atmos, viscosity=hc.viscosity)
    sim.state.eta, sim.state.u, sim.state.v = initial_state_from_parent(cfg.nest.parent, grid, hc.start)

    t0 = hc.start

    def rel(t):
        return (t.replace(tzinfo=None) - t0.replace(tzinfo=None)).total_seconds()

    sources = [PointSource(s.lon, s.lat, rel(s.start), rel(s.end), s.flow, s.concentration) for s in tc.sources]
    params = SedimentParams(settling_velocity=tc.settling_velocity, critical_erosion_stress=tc.critical_erosion_stress,
                            erosion_rate=0.0, diffusivity=tc.diffusivity, drag_coefficient=hc.drag_coefficient,
                            decay_rate=tc.decay_rate_per_second)
    n = args.layers
    layers = {"bottom": (0,), "surface": (n - 1,), "all": tuple(range(n))}[args.source_layer]
    fracs = tc.fractions or [type("F", (), {"name": "tss", "fraction": 1.0, "settling_velocity": tc.settling_velocity})]
    models = [
        Tss3DModel(grid, replace(params, settling_velocity=f.settling_velocity),
                   [replace(src, concentration=src.concentration * f.fraction) for src in sources],
                   nlayers=n, source_layers=layers, kz_min=args.kz_min,
                   record_every=args.record_hours * 3600, name=f.name)
        for f in fracs
    ]
    hours = args.hours or hc.duration_hours
    print(f"Sumber di lapisan {layers}; {hours:g} jam; fraksi: "
          + ", ".join(f"{f.name} {f.fraction:.0%} ws={f.settling_velocity * 1e3:.3g} mm/s" for f in fracs), flush=True)
    _, tss_ds, info = run_coupled(sim, models, hours * 3600, every, t0, transport_dt=tc.transport_dt,
                                  log=lambda s: print(s, flush=True), label=tc.label)
    tss_ds.to_netcdf(out / "tss.nc")

    times = [t0 + timedelta(seconds=t) for t, _ in models[0].records]
    c3 = np.sum([np.stack([r for _, r in m.records]) for m in models], axis=0)
    sea = grid.sea
    c3 = np.where(sea[None, None], c3, np.nan).astype("float32")
    cmax = np.where(sea[None], sum(m.cmax3 for m in models) * 1e3, np.nan).astype("float32")
    sigma = (np.arange(n) + 0.5) / n
    xr.Dataset(
        {
            "tss": (("time", "layer", "lat", "lon"), c3, {"long_name": f"{tc.label} tambahan per lapisan sigma", "units": "mg L-1"}),
            "tss_max": (("layer", "lat", "lon"), cmax, {
                "long_name": f"{tc.label} maksimum per lapisan selama simulasi (jumlah fraksi, per langkah transport)",
                "units": "mg L-1"}),
            "depth": (("lat", "lon"), np.where(sea, grid.h, np.nan).astype("float32"), {"units": "m"}),
        },
        coords={
            "time": np.array(times, dtype="datetime64[ns]"),
            "layer": np.arange(n),
            "sigma": ("layer", sigma, {"long_name": "posisi tengah lapisan dari dasar (0) ke permukaan (1)"}),
            "lon": grid.lon,
            "lat": grid.lat,
        },
        attrs={"parameter": tc.label, "decay_rate_per_day": params.decay_rate * 86400,
               "source_layers": str(layers), "velocity_profile": "power-law 1/7",
               "vertical_diffusivity": f"parabolik, kappa u* H s(1-s) + {args.kz_min}"},
    ).to_netcdf(out / "tss3d.nc")
    print(f"Massa dibuang {info['released_kg'] / 1e3:.2f} t; melayang {info['suspended_kg'] / 1e3:.2f} t; "
          f"di dasar {info['bed_kg'] / 1e3:.2f} t; terurai {info['decayed_kg'] / 1e3:.3g} t", flush=True)
    print(f"Disimpan ke {out}", flush=True)


if __name__ == "__main__":
    main()
