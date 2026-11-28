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

    Forcing pasut dan angin belum tersedia di versi ini, sehingga tanpa kondisi awal model akan diam.
    """
    from .domain import build_domain
    from .hydro import HydroGrid, Simulation

    cfg = load_config(config)
    if cfg.hydro is None:
        raise typer.BadParameter("Konfigurasi tidak punya bagian 'hydro'", param_hint="config")
    hc = cfg.hydro
    ds, rep = build_domain(cfg)
    grid = HydroGrid.from_domain(ds)
    dt = hc.dt or grid.max_stable_dt(cfl=hc.cfl)
    typer.echo(f"Domain {rep.shape[1]} x {rep.shape[0]} sel, dt = {dt:.1f} s")
    typer.echo("Catatan: forcing pasut dan angin belum tersedia (direncanakan di PR berikutnya).")
    sim = Simulation(grid, dt=dt, drag_coefficient=hc.drag_coefficient, boundary_type=hc.boundary_type)
    out_ds = sim.run(hc.duration_hours * 3600, hc.output_interval_minutes * 60, start=hc.start)
    out = cfg.output_dir / "hydro.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_ds.to_netcdf(out)
    typer.echo(f"Disimpan ke {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
