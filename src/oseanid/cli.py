"""Perintah baris: ``oseanid``."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import typer

from . import __version__
from .config import load_config

app = typer.Typer(help="oseanid: pemodelan arus dan sebaran polutan perairan Indonesia", no_args_is_help=True)


@app.callback()
def _main() -> None:
    """oseanid: pemodelan arus dan sebaran polutan perairan Indonesia."""


@app.command()
def version() -> None:
    """Tampilkan versi oseanid."""
    typer.echo(__version__)


@app.command()
def check(config: Path = typer.Argument(..., exists=True, dir_okay=False, help="Berkas konfigurasi YAML")) -> None:
    """Validasi berkas konfigurasi tanpa menjalankan apa pun."""
    cfg = load_config(config)
    d = cfg.domain
    typer.echo(f"Konfigurasi '{cfg.name}' valid.")
    typer.echo(f"Domain {d.west}..{d.east} BT, {d.south}..{d.north} LU, resolusi {d.resolution:.5f} derajat")
    for label, path in (("Daratan", cfg.location.land), ("Batimetri", cfg.bathymetry.file)):
        if path is None:
            typer.echo(f"{label}: tidak dipakai (daratan dari batimetri)")
            continue
        status = "ada" if path.exists() else "TIDAK DITEMUKAN"
        typer.echo(f"{label}: {path} ({status})")


@app.command()
def domain(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="Berkas konfigurasi YAML"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Berkas NetCDF keluaran"),
) -> None:
    """Bangun domain model (grid, masker darat, batimetri, batas terbuka) dan simpan ke NetCDF."""
    from .domain import build_domain

    cfg = load_config(config)
    ds, rep = build_domain(cfg)
    out = output or cfg.output_dir / "domain.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    ny, nx = rep.shape
    typer.echo(f"Domain {nx} x {ny} sel: {rep.n_sea} laut, {rep.n_land} darat")
    typer.echo(f"Kedalaman {rep.depth_min:.1f} sampai {rep.depth_max:.1f} m")
    typer.echo(f"Sel batas terbuka: {rep.n_open_boundary}; genangan terisolasi dibuang: {rep.n_removed_basins}")
    typer.echo(f"Disimpan ke {out}")


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="Berkas konfigurasi YAML"),
) -> None:
    """Bangun domain lalu jalankan solver arus 2D; hasil disimpan ke output_dir/hydro.nc.

    Pasut (bagian ``tide``) dan angin (bagian ``wind``) bersifat opsional; tanpa keduanya model diam.
    """
    from .domain import build_domain
    from .forcing import Era5Wind, point_wind, tide_boundary, tide_points_from_csv
    from .hydro import HydroGrid, Simulation

    cfg = load_config(config)
    if cfg.hydro is None:
        raise typer.BadParameter("Konfigurasi tidak punya bagian 'hydro'", param_hint="config")
    hc = cfg.hydro
    ds, rep = build_domain(cfg)
    grid = HydroGrid.from_domain(ds)
    dt = hc.dt or grid.max_stable_dt(cfl=hc.cfl)
    # sesuaikan dt agar interval keluaran tepat kelipatan langkah waktu
    out_every = (cfg.tss.output_interval_minutes if cfg.tss else hc.output_interval_minutes) * 60
    dt = out_every / math.ceil(out_every / dt)
    typer.echo(f"Domain {rep.shape[1]} x {rep.shape[0]} sel, dt = {dt:.1f} s")
    ramp = hc.ramp_hours * 3600

    boundary = None
    if cfg.tide is not None:
        tc = cfg.tide
        pts = tide_points_from_csv(
            [(p.lon, p.lat, p.file) for p in tc.points], hc.start,
            tc.time_column, tc.value_column, tc.timezone, tc.demean, tc.scale,
        )
        boundary = tide_boundary(grid, pts, ramp_seconds=ramp)
        typer.echo(f"Pasut: {len(pts)} titik di batas terbuka")
    elif cfg.nest is not None:
        from .nesting import parent_boundary

        boundary = parent_boundary(cfg.nest.parent, grid, hc.start)
        typer.echo(f"Nesting: batas dari {cfg.nest.parent}")
    elif rep.n_open_boundary:
        typer.echo("Peringatan: ada batas terbuka tetapi tidak ada data pasut; elevasi luar = 0")

    atmos = None
    w = cfg.wind
    if w is not None and w.type == "era5":
        atmos = Era5Wind(w.file, grid, hc.start, w.u, w.v, w.pressure, ramp_seconds=ramp)
        typer.echo("Angin: ERA5 NetCDF")
    elif w is not None:
        atmos = point_wind(w.file, grid, hc.start, w.time_column, w.columns, w.kind, w.timezone, ramp_seconds=ramp)
        typer.echo("Angin: satu titik, seragam di seluruh domain")

    sim = Simulation(grid, dt=dt, drag_coefficient=hc.drag_coefficient, boundary_type=hc.boundary_type,
                     boundary=boundary, atmosphere=atmos, viscosity=hc.viscosity)
    if cfg.nest is not None and cfg.nest.initialize:
        from .nesting import initial_state_from_parent

        sim.state.eta, sim.state.u, sim.state.v = initial_state_from_parent(cfg.nest.parent, grid, hc.start)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.tss is None:
        out_ds = sim.run(hc.duration_hours * 3600, hc.output_interval_minutes * 60, start=hc.start)
    else:
        out_ds = _run_tss(cfg, sim, grid)
    out = cfg.output_dir / "hydro.nc"
    out_ds.to_netcdf(out)
    typer.echo(f"Disimpan ke {out}")


def _run_tss(cfg, sim, grid):
    from .sediment import PointSource, SedimentParams, TssModel, run_coupled

    hc, tc = cfg.hydro, cfg.tss
    t0 = hc.start

    def rel(t):
        return (t.replace(tzinfo=None) - t0.replace(tzinfo=None)).total_seconds()

    sources = [PointSource(s.lon, s.lat, rel(s.start), rel(s.end), s.flow, s.concentration) for s in tc.sources]
    params = SedimentParams(
        settling_velocity=tc.settling_velocity,
        critical_erosion_stress=tc.critical_erosion_stress,
        critical_deposition_stress=tc.critical_deposition_stress,
        erosion_rate=tc.erosion_rate,
        diffusivity=tc.diffusivity,
        drag_coefficient=hc.drag_coefficient,
        decay_rate=tc.decay_rate_per_second,
    )
    if tc.decay_rate > 0:
        typer.echo(
            f"Peluruhan {tc.label}: k20 = {tc.decay_rate:.3g}/hari, theta = {tc.decay_theta}, "
            f"T = {tc.water_temperature:.1f} C -> k = {tc.decay_rate_per_second * 86400:.3g}/hari"
        )
    if tc.fractions is None:
        tss = [TssModel(grid, params, sources)]
    else:
        from dataclasses import replace

        tss = [
            TssModel(
                grid,
                replace(params, settling_velocity=f.settling_velocity),
                [replace(src, concentration=src.concentration * f.fraction) for src in sources],
                name=f.name,
            )
            for f in tc.fractions
        ]
        for f in tc.fractions:
            typer.echo(f"  fraksi {f.name}: {f.fraction:.0%}, ws = {f.settling_velocity * 1e3:.3g} mm/s")
    for s, src in zip(tc.sources, sources):
        typer.echo(f"{tc.label}: sumber '{s.name}' {src.load:.3g} kg/s total dari {s.start:%Y-%m-%d %H:%M} s.d. {s.end:%Y-%m-%d %H:%M}")
    hydro_ds, tss_ds, info = run_coupled(
        sim, tss, hc.duration_hours * 3600, tc.output_interval_minutes * 60, hc.start,
        transport_dt=tc.transport_dt, stop_below=tc.stop_below,
        stop_after=max(src.end for src in sources), log=typer.echo, label=tc.label,
    )
    out = cfg.output_dir / "tss.nc"
    tss_ds.to_netcdf(out)
    typer.echo(
        f"Massa dibuang {info['released_kg'] / 1e3:.1f} t; melayang {info['suspended_kg'] / 1e3:.2f} t; "
        f"di dasar {info['bed_kg'] / 1e3:.1f} t; terurai {info['decayed_kg'] / 1e3:.3g} t"
    )
    if tc.stop_below is not None:
        if info["stopped_at"] is None:
            typer.echo(f"Peringatan: TSS maksimum belum turun di bawah {tc.stop_below} mg/L sampai akhir simulasi")
        else:
            when = t0 + timedelta(seconds=info["stopped_at"])
            typer.echo(f"TSS maksimum < {tc.stop_below} mg/L pada {when:%Y-%m-%d %H:%M} UTC; simulasi dihentikan")
    typer.echo(f"Disimpan ke {out}")
    return hydro_ds


if __name__ == "__main__":  # pragma: no cover
    app()
