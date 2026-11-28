from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from oseanid.forcing import (
    Era5Wind,
    point_wind,
    read_series_csv,
    tide_boundary,
    tide_points_from_csv,
    wind_components,
    wind_stress,
)

from .test_hydro import channel

START = datetime(2025, 1, 1)


def write_tide_csv(path: Path, amp: float, offset: float = 1.2, sep: str = ",", header=("time", "height")):
    t = pd.date_range("2025-01-01", periods=7 * 24 * 6 + 1, freq="10min")
    h = offset + amp * np.sin(2 * np.pi * (t - t[0]).total_seconds() / (12.42 * 3600))
    lines = [f"{header[0]}{sep}{header[1]}"] + [f"{a:%Y-%m-%d %H:%M}{sep}{b:.4f}" for a, b in zip(t, h)]
    path.write_text("# contoh unduhan\n" + "\n".join(lines) + "\n")
    return path


def test_read_series_csv_semicolon_and_timezone(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("waktu;tinggi\n2025-01-01 07:00;1.0\n2025-01-01 08:00;2.0\n")
    df = read_series_csv(p, "waktu", ["tinggi"], timezone="Asia/Jakarta")
    assert df.index[0] == pd.Timestamp("2025-01-01 00:00")  # WIB = UTC+7
    assert df.iloc[:, 0].tolist() == [1.0, 2.0]


def test_read_series_csv_missing_column(tmp_path):
    p = write_tide_csv(tmp_path / "a.csv", 0.5)
    with pytest.raises(KeyError, match="elevasi"):
        read_series_csv(p, "time", ["elevasi"])


def test_tide_points_demean_and_time(tmp_path):
    p = write_tide_csv(tmp_path / "a.csv", 0.5, offset=1.2)
    (pt,) = tide_points_from_csv([(100.0, 0.0, p)], START)
    assert pt.time[0] == 0.0 and pt.time[1] == 600.0
    assert abs(pt.eta.mean()) < 1e-9
    assert (np.max(pt.eta) - np.min(pt.eta)) / 2 == pytest.approx(0.5, abs=0.01)
    assert np.max(pt.eta) < 0.6  # datum 1,2 m sudah dibuang


def test_tide_boundary_idw_between_two_points(tmp_path):
    g = channel(nx=10, ny=11, res=0.1, open_sides=("west",))
    a = write_tide_csv(tmp_path / "a.csv", 0.2)
    b = write_tide_csv(tmp_path / "b.csv", 0.6)
    pts = tide_points_from_csv([(g.lon[0], g.lat[0], a), (g.lon[0], g.lat[-1], b)], START, demean=False)
    pts = [type(p)(p.lon, p.lat, p.time, p.eta - 1.2) for p in pts]  # buang datum secara eksak
    fn = tide_boundary(g, pts)
    t = 12.42 * 3600 / 4  # puncak sinus
    eta, un = fn(t)
    west = eta[:, 0]
    assert west[0] == pytest.approx(0.2, abs=0.01)
    assert west[-1] == pytest.approx(0.6, abs=0.01)
    assert west[5] == pytest.approx(0.4, abs=0.01)  # tengah: bobot sama
    assert np.all(np.diff(west) > 0)
    assert np.all(eta[:, 1:] == 0) and np.all(un == 0)


def test_tide_boundary_ramp_and_out_of_range_warning(tmp_path):
    g = channel(nx=10, open_sides=("west",))
    p = write_tide_csv(tmp_path / "a.csv", 0.5)
    pts = tide_points_from_csv([(g.lon[0], g.lat[0], p)], START)
    fn = tide_boundary(g, pts, ramp_seconds=86400)
    assert np.all(fn(0.0)[0] == 0)
    with pytest.warns(UserWarning, match="di luar rentang"):
        fn(30 * 86400.0)


def test_wind_direction_convention():
    u, v = wind_components(np.array([10.0, 10.0]), np.array([0.0, 90.0]))
    # dari utara -> bertiup ke selatan; dari timur -> bertiup ke barat
    assert u[0] == pytest.approx(0, abs=1e-9) and v[0] == pytest.approx(-10)
    assert u[1] == pytest.approx(-10) and v[1] == pytest.approx(0, abs=1e-9)


def test_wind_stress_magnitude():
    tx, ty = wind_stress(np.array([10.0]), np.array([0.0]))
    assert tx[0] == pytest.approx(1.225 * 1.2e-3 * 100)
    assert ty[0] == 0


def test_point_wind_uniform(tmp_path):
    g = channel(nx=5)
    p = tmp_path / "w.csv"
    p.write_text("time,speed,dir\n2025-01-01 00:00,10,270\n2025-01-01 01:00,20,270\n")
    fn = point_wind(p, g, START)
    tx, ty, pa = fn(1800.0)
    expected = wind_stress(np.array([15.0]), np.array([0.0]))[0][0]  # dari barat -> ke timur
    assert np.allclose(tx, expected) and np.allclose(ty, 0, atol=1e-12) and np.all(pa == 0)


def test_era5_interpolation_in_space_and_time(tmp_path):
    g = channel(nx=10, ny=6, res=0.1)
    lon = np.arange(99.5, 102.0, 0.25)
    lat = np.arange(1.0, -1.01, -0.25)  # menurun seperti ERA5
    time = pd.date_range("2025-01-01", periods=3, freq="h")
    u10 = np.stack([np.full((lat.size, lon.size), v) for v in (5.0, 10.0, 10.0)])
    v10 = np.zeros_like(u10)
    msl = 101000.0 + 10.0 * (lon[None, None, :] - 100.0) + 0 * u10
    ds = xr.Dataset(
        {"u10": (("valid_time", "latitude", "longitude"), u10),
         "v10": (("valid_time", "latitude", "longitude"), v10),
         "msl": (("valid_time", "latitude", "longitude"), msl)},
        coords={"valid_time": time, "latitude": lat, "longitude": lon},
    )
    p = tmp_path / "era5.nc"
    ds.to_netcdf(p)
    fn = Era5Wind(p, g, START)
    tx, ty, pa = fn(1800.0)
    s0, s1 = wind_stress(np.array([5.0]), np.array([0.0]))[0][0], wind_stress(np.array([10.0]), np.array([0.0]))[0][0]
    assert np.allclose(tx, 0.5 * (s0 + s1))
    # gradien tekanan linier terhadap bujur dipertahankan
    assert np.allclose(np.diff(pa, axis=1), 10.0 * 0.1)


def test_era5_from_separate_files(tmp_path):
    """Unduhan CDS baru memisahkan tiap variabel ke berkas sendiri, dengan koordinat 'number'."""
    g = channel(nx=10, ny=6, res=0.1)
    lon = np.arange(99.5, 102.0, 0.25)
    lat = np.arange(1.0, -1.01, -0.25)
    time = pd.date_range("2025-01-01", periods=2, freq="D")
    coords = {"valid_time": time, "latitude": lat, "longitude": lon, "number": 0}
    shape = (time.size, lat.size, lon.size)
    paths = []
    for name, val in (("u10", 6.0), ("v10", 0.0)):
        p = tmp_path / f"{name}.nc"
        xr.Dataset({name: (("valid_time", "latitude", "longitude"), np.full(shape, val))}, coords=coords).to_netcdf(p)
        paths.append(p)
    fn = Era5Wind(paths, g, START, pressure=None)
    tx, ty, pa = fn(3600.0)
    assert np.allclose(tx, wind_stress(np.array([6.0]), np.array([0.0]))[0][0])
    assert np.allclose(ty, 0.0) and np.allclose(pa, 0.0)


def test_tide_drives_flow_in_cli(tmp_path, config_file):
    import yaml
    from typer.testing import CliRunner

    from oseanid.cli import app

    raw = yaml.safe_load(config_file.read_text())
    tide_csv = write_tide_csv(tmp_path / "pasut.csv", 0.5)
    wind_csv = tmp_path / "angin.csv"
    wind_csv.write_text("time,speed,dir\n2025-01-01 00:00,8,90\n2025-01-08 00:00,8,90\n")
    raw["hydro"] = {"start": "2025-01-01T00:00:00", "duration_hours": 12, "output_interval_minutes": 60, "ramp_hours": 2}
    raw["tide"] = {"points": [{"lon": 111.0, "lat": -4.0, "file": tide_csv.name}]}
    raw["wind"] = {"type": "point", "file": wind_csv.name}
    config_file.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["run", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "Pasut: 1 titik" in result.output
    with xr.open_dataset(config_file.parent / "out" / "hydro.nc") as ds:
        assert float(np.nanmax(np.abs(ds["eta"].isel(time=-1)))) > 0.05
        assert float(np.nanmax(np.hypot(ds["u"], ds["v"]))) > 0.01


def test_tidara_series_format(tmp_path):
    """Format unduhan "series CSV" Tidara: BOM, satu baris komentar, kolom date_time dan height_m_above_LAT."""
    p = tmp_path / "tidara_PT_-2.387_109.128_series.csv"
    text = (
        "\ufeff# Tidara tide prediction - Sea point (PT); astronomical tide only; times UTC (UTC+0)\n"
        "date_time,height_m_above_LAT\n"
        "2026-11-28 00:00,1.670\n2026-11-28 00:30,1.781\n2026-11-28 01:00,1.883\n"
    )
    p.write_bytes(text.encode("utf-8"))
    df = read_series_csv(p, "date_time", ["height_m_above_LAT"])
    assert df.index[1] == pd.Timestamp("2026-11-28 00:30")
    assert df.iloc[:, 0].tolist() == [1.670, 1.781, 1.883]
    # kolom berdasarkan indeks juga berfungsi (bawaan konfigurasi)
    (pt,) = tide_points_from_csv([(109.128, -2.387, p)], datetime(2026, 11, 28))
    assert pt.time.tolist() == [0.0, 1800.0, 3600.0]
