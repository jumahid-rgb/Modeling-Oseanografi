"""Uji skrip peta dan tabel di lokasi selain Laut Jawa (Sulawesi Utara, UTM 51N, WITA)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from lokasi import epsg_utm, epsg_utm_grid, nama_utm, selisih_utc  # noqa: E402
from prediksi_pasut import nama_keluaran  # noqa: E402

SOURCE = ["--source", "125.2", "1.44"]


def run(name: str, *args) -> str:
    res = subprocess.run([sys.executable, SCRIPTS / name, *map(str, args)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return res.stdout


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    """Keluaran model buatan: sebaran Gauss dengan puncak 0,9 mg/L di titik buangan."""
    out = tmp_path_factory.mktemp("model") / "kasus"
    out.mkdir()
    lon, lat = 125.2 + np.arange(-20, 21) * 0.00045, 1.44 + np.arange(-15, 16) * 0.00045
    time = pd.date_range("2026-01-02", periods=4, freq="3h")
    x, y = np.meshgrid(lon, lat)
    plume = 0.9 * np.exp(-(((x - 125.2) / 0.002) ** 2 + ((y - 1.44) / 0.002) ** 2))
    c = np.stack([plume * f for f in (0.0, 1.0, 0.5, 0.2)]).astype("float32")
    coords = {"time": time, "lat": lat, "lon": lon}
    d2 = ("lat", "lon")
    xr.Dataset({"tss": (("time", *d2), c)}, coords=coords).to_netcdf(out / "tss.nc")
    xr.Dataset({"mask": (d2, np.ones(x.shape, "int8")), "depth": (d2, np.full(x.shape, 20.0)),
                "cell_area": (d2, np.full(x.shape, 2500.0))}, coords={"lat": lat, "lon": lon}).to_netcdf(out / "domain.nc")
    c3 = np.stack([c, c * 0.5], axis=1)
    xr.Dataset({"tss": (("time", "layer", *d2), c3), "tss_max": (("layer", *d2), c3.max(axis=0)),
                "depth": (d2, np.full(x.shape, 20.0))}, coords=coords).to_netcdf(out / "tss3d.nc")
    return out


def test_utm_zone_from_location():
    assert epsg_utm(107.968, -6.243) == 32748  # JIH
    assert epsg_utm(125.2, 1.44) == 32651
    assert epsg_utm(180.0, 0.0) == 32660
    assert epsg_utm_grid(32749, np.array([107.9]), np.array([-6.2])) == 32749  # pilihan pengguna menang
    assert [nama_utm(e) for e in (32748, 32651, 23830)] == ["UTM 48S", "UTM 51N", "EPSG:23830"]


def test_timezones():
    assert [selisih_utc(z) / pd.Timedelta(hours=1) for z in ("WIB", "WITA", "WIT", "UTC")] == [7, 8, 9, 0]


def test_tide_output_name():
    t = pd.Timestamp("2026-08-01")
    assert nama_keluaran(Path("U_tidara_PT_2.1_125.2_2026-01-01_series.csv"), t) == "U_tidara_PT_2.1_125.2_2026-08-01_series.csv"
    assert nama_keluaran(Path("utara.csv"), t) == "utara_2026-08-01.csv"


@pytest.mark.parametrize("threshold", [0.1, 1.0])
def test_low_threshold_area(run_dir, tmp_path, threshold):
    out = run("area_ambang_tss.py", run_dir, *SOURCE, "--threshold", threshold, "--tz", "WITA", "--out-dir", tmp_path)
    if threshold == 1.0:
        assert "tidak pernah melebihi" in out
        return
    assert (tmp_path / "peta_area_tss_gt0_1mgL.png").exists()
    tab = pd.read_csv(tmp_path / "luas_tss_gt0_1mgL_per_jam.csv")
    assert tab["waktu_WITA"].iloc[0] == "2026-01-02 08:00:00"
    # luas lingkaran Gauss di atas ambang: pi r^2 ln(puncak/ambang)
    expected = np.pi * (0.002 * 111195) ** 2 * np.log(0.9 / threshold)
    assert tab["luas_m2"].max() == pytest.approx(expected, rel=0.05)


def test_class_map_default_prefix_and_geotiff_zone(run_dir):
    import rasterio

    run("peta_kelas_tss.py", run_dir, *SOURCE, "--levels", 0.1, 0.3, 0.6, "--tif", "--no-gif", "--tz", "WITA")
    assert (run_dir / "peta_tss_maksimum_kelas.png").exists()
    with rasterio.open(run_dir / "tss_kenaikan_maksimum_utm51n.tif") as src:
        assert src.crs.to_epsg() == 32651


def test_radius_table_uses_given_source(run_dir, tmp_path):
    (tmp_path / "2d" / "jan").mkdir(parents=True)
    (tmp_path / "2d" / "jan" / "nested").symlink_to(run_dir)
    (tmp_path / "3d").mkdir()
    (tmp_path / "3d" / "jan").symlink_to(run_dir)
    csv = tmp_path / "radius.csv"
    run("tabel_radius_hidrostatik.py", *SOURCE, "--cases", "jan=29", "--dir2d", tmp_path / "2d", "--dir3d", tmp_path / "3d",
        "--radii", 1, 200, "--dye", 100, "--out", csv)
    tab = pd.read_csv(csv).query("model == '2D' and parameter == 'Fluorescein (mg/L)'").set_index("radius_m")["nilai"]
    assert tab[1] == pytest.approx(0.9 / 100 * 100, rel=0.01)  # persen air buangan x dosis pewarna
    assert tab[200] == pytest.approx(0.9 * np.exp(-(200 / (0.002 * 111195)) ** 2), rel=0.03)
