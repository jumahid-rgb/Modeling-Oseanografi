"""Perintah baris: ``oseanid``."""

from __future__ import annotations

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
                     boundary=boundary, atmosphere=atmos)
    out_ds = sim.run(hc.duration_hours * 3600, hc.output_interval_minutes * 60, start=hc.start)
    out = cfg.output_dir / "hydro.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_ds.to_netcdf(out)
    typer.echo(f"Disimpan ke {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
