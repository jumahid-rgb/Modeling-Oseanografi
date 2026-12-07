from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

from oseanid.bathymetry import load_elevation
from oseanid.cli import app
from oseanid.config import load_config
from oseanid.domain import BOUNDARY_CODES, build_domain, open_boundary_cells, remove_isolated_basins
from oseanid.grid import Grid

from .conftest import E, N, S, W


def test_block_mean_matches_analytic_depth(bathy_nc: Path):
    g = Grid.from_bounds(W, E, -5.4, N, 0.05)
    depth = load_elevation(bathy_nc, "elevation", "up", g)
    expected = 10.0 + 40.0 * (g.lat + 5.5)  # linier, jadi rata-rata sel = nilai di pusat sel
    assert np.allclose(depth, expected[:, None], atol=1e-3)


def test_linear_interp_when_source_is_coarse(bathy_nc: Path):
    g = Grid.from_bounds(W, E, -5.4, N, 1 / 240)  # lebih rapat dari sumber 1/120
    depth = load_elevation(bathy_nc, "elevation", "up", g)
    expected = 10.0 + 40.0 * (g.lat + 5.5)
    assert np.allclose(depth, expected[:, None], atol=1e-3)


def test_missing_variable_raises(bathy_nc: Path):
    g = Grid.from_bounds(W, E, S, N, 0.1)
    with pytest.raises(KeyError, match="depth"):
        load_elevation(bathy_nc, "depth", "up", g)


def test_open_boundary_codes_and_corners():
    sea = np.ones((4, 5), dtype=bool)
    obc = open_boundary_cells(sea, ["north", "east"])
    assert (obc[-1, :] == BOUNDARY_CODES["north"]).all()  # pojok timur-laut milik 'north'
    assert (obc[:-1, -1] == BOUNDARY_CODES["east"]).all()
    assert (obc[:-1, :-1] == 0).all()


def test_remove_isolated_basins_without_open_boundary_keeps_largest():
    sea = np.zeros((5, 5), dtype=bool)
    sea[0:2, 0:3] = True  # 6 sel
    sea[4, 4] = True  # 1 sel terisolasi
    kept, n = remove_isolated_basins(sea, np.zeros_like(sea, dtype=np.int8))
    assert n == 1 and kept.sum() == 6


def test_build_domain(config_file: Path):
    cfg = load_config(config_file)
    ds, rep = build_domain(cfg)
    sea = ds["mask"].values.astype(bool)

    # danau di daratan tidak ikut sebagai laut; laut utara ada
    assert rep.n_sea == sea.sum() > 0
    lon2d, lat2d = np.meshgrid(ds.lon, ds.lat)
    assert not sea[lat2d < -5.5].any()
    assert sea[lat2d > -5.0].sum() > 0

    depth = ds["depth"].values
    assert np.isnan(depth[~sea]).all()
    assert np.nanmin(depth) >= cfg.bathymetry.min_depth
    assert ds["depth"].attrs["positive"] == "down"

    obc = ds["open_boundary"].values
    assert (obc[-1, :][sea[-1, :]] == BOUNDARY_CODES["north"]).all()
    assert (obc[:-1, :] == 0).all()
    assert ds.attrs["Conventions"] == "CF-1.8"


def test_cli_domain_writes_netcdf(config_file: Path, tmp_path: Path):
    out = tmp_path / "hasil" / "domain.nc"
    result = CliRunner().invoke(app, ["domain", str(config_file), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "laut" in result.output
    with xr.open_dataset(out) as ds:
        assert set(ds.data_vars) >= {"depth", "mask", "open_boundary", "cell_area", "dx"}


def test_cli_check(config_file: Path):
    result = CliRunner().invoke(app, ["check", str(config_file)])
    assert result.exit_code == 0, result.output
    assert "valid" in result.output


def test_warns_when_bathymetry_does_not_cover_domain(config_file: Path):
    cfg = load_config(config_file)
    cfg = cfg.model_copy(update={"domain": cfg.domain.model_copy(update={"north": -2.5})})  # sumber berhenti di -3
    with pytest.warns(UserWarning, match="tidak punya data batimetri"):
        build_domain(cfg)


def test_cli_run_writes_hydro(config_file: Path):
    import yaml

    raw = yaml.safe_load(config_file.read_text())
    raw["hydro"] = {"start": "2025-01-01T00:00:00", "duration_hours": 1, "output_interval_minutes": 30}
    config_file.write_text(yaml.safe_dump(raw))
    result = CliRunner().invoke(app, ["run", str(config_file)])
    assert result.exit_code == 0, result.output
    out = config_file.parent / "out" / "hydro.nc"
    with xr.open_dataset(out) as ds:
        assert ds.sizes["time"] == 3
        assert str(ds["time"].values[0]).startswith("2025-01-01")


def test_exclude_polygon_removes_sea_and_disconnected_part(config_file: Path):
    cfg = load_config(config_file)
    base, _ = build_domain(cfg)
    # potong selebar domain di lat -4.8..-4.7: laut di selatannya terputus dari batas utara
    cut = [(109.0, -4.8), (113.0, -4.8), (113.0, -4.7), (109.0, -4.7)]
    cfg = cfg.model_copy(update={"domain": cfg.domain.model_copy(update={"exclude": [cut]})})
    ds, rep = build_domain(cfg)
    sea = ds["mask"].values.astype(bool)
    lat2d = np.meshgrid(ds.lon, ds.lat)[1]
    assert not sea[lat2d < -4.7].any()  # bagian selatan terputus dan dibuang
    assert sea[lat2d > -4.6].sum() == base["mask"].values.astype(bool)[lat2d > -4.6].sum()
    assert rep.n_removed_basins >= 1


def test_geotiff_matches_netcdf(tmp_path, bathy_nc):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    da = xr.open_dataset(bathy_nc)["elevation"].sortby("lat", ascending=False)
    res = float(abs(da.lon[1] - da.lon[0]))
    tif = tmp_path / "gebco.tif"
    values = da.values.astype("int16")
    values[0, 0] = -32767  # nodata
    profile = dict(driver="GTiff", height=values.shape[0], width=values.shape[1], count=1, dtype="int16",
                   crs="EPSG:4326", nodata=-32767,
                   transform=from_origin(float(da.lon[0]) - res / 2, float(da.lat[0]) + res / 2, res, res))
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(values, 1)
    grid = Grid.from_bounds(110.0, 112.0, -6.0, -4.0, 1 / 30)
    from_nc = load_elevation(bathy_nc, "elevation", "up", grid)
    from_tif = load_elevation(tif, "elevation", "up", grid)
    assert np.allclose(from_tif, from_nc, atol=1.0)  # beda hanya pembulatan int16


def _write_utm_tif(path, values, left, top, res):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    profile = dict(driver="GTiff", height=values.shape[0], width=values.shape[1], count=1, dtype="float32",
                   crs="EPSG:32748", nodata=-9999.0, transform=from_origin(left, top, res, res))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values.astype("float32"), 1)


def test_projected_geotiff_reprojected_with_land_value(tmp_path):
    pytest.importorskip("rasterio")
    from pyproj import Transformer

    # Kotak UTM 48S 10 x 10 km, 25 m: kedalaman -10 m, separuh selatan darat (0)
    left, top, res, n = 821_000.0, 9_315_000.0, 25.0, 400
    values = np.full((n, n), -10.0)
    values[n // 2 :, :] = 0.0
    tif = tmp_path / "mbes.tif"
    _write_utm_tif(tif, values, left, top, res)

    to_ll = Transformer.from_crs("EPSG:32748", "EPSG:4326", always_xy=True)
    lon_w, lat_s = to_ll.transform(left + 1000, top - n * res + 1000)
    lon_e, lat_n = to_ll.transform(left + n * res - 1000, top - 1000)
    grid = Grid.from_bounds(lon_w, lon_e, lat_s, lat_n, 0.00045)
    depth = load_elevation(tif, "elevation", "up", grid, land_value=0.0)

    _, y_mid = Transformer.from_crs("EPSG:4326", "EPSG:32748", always_xy=True).transform(
        np.full(grid.lat.size, grid.lon.mean()), grid.lat
    )
    north = y_mid > top - n * res / 2 + 60
    south = y_mid < top - n * res / 2 - 60
    assert np.allclose(depth[north], 10.0)  # laut: rata-rata piksel laut
    assert np.all(np.isneginf(depth[south]))  # darat: dari land_value, bukan kedalaman 0


def test_domain_without_land_file(tmp_path):
    pytest.importorskip("rasterio")
    from pyproj import Transformer

    left, top, res, n = 821_000.0, 9_315_000.0, 25.0, 200
    values = np.full((n, n), -8.0)
    values[:40, :40] = 0.0  # pulau kecil di sudut barat laut
    tif = tmp_path / "mbes.tif"
    _write_utm_tif(tif, values, left, top, res)
    to_ll = Transformer.from_crs("EPSG:32748", "EPSG:4326", always_xy=True)
    lon_w, lat_s = to_ll.transform(left + 200, top - n * res + 200)
    lon_e, lat_n = to_ll.transform(left + n * res - 200, top - 200)
    cfg_file = tmp_path / "jih.yaml"
    cfg_file.write_text(
        f"name: jih\noutput_dir: out\nlocation:\n  land: null\n"
        f"bathymetry: {{file: mbes.tif, positive: up, land_value: 0.0, min_depth: 2.0}}\n"
        f"domain: {{west: {lon_w}, east: {lon_e}, south: {lat_s}, north: {lat_n}, resolution: 0.00045,"
        f" open_boundaries: [north, south, east, west]}}\n"
    )
    ds, rep = build_domain(load_config(cfg_file))
    assert rep.n_land > 0 and rep.n_sea > rep.n_land
    assert np.nanmin(ds["depth"].values) == pytest.approx(8.0)
