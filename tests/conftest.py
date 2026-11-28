"""Data sintetis kecil untuk pengujian: sebuah 'pulau' dan 'danau' di atas cekungan laut."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
import yaml
from shapely.geometry import Polygon, box

# Domain uji: 110..112 BT, -6..-4 LU
W, E, S, N = 110.0, 112.0, -6.0, -4.0


@pytest.fixture
def land_shp(tmp_path: Path) -> Path:
    """Daratan di sisi selatan (pantai lurus di lat -5.5) dengan 'danau' tertutup, ditambah satu pulau."""
    coast = box(109.5, -6.5, 112.5, -5.5)
    lake = box(110.9, -5.9, 111.1, -5.7)  # lubang di daratan: genangan terisolasi
    mainland = coast.difference(lake)
    island = Polygon([(111.4, -4.6), (111.6, -4.6), (111.6, -4.4), (111.4, -4.4)])
    gdf = gpd.GeoDataFrame({"name": ["daratan", "pulau"]}, geometry=[mainland, island], crs="EPSG:4326")
    path = tmp_path / "land.shp"
    gdf.to_file(path)
    return path


@pytest.fixture
def bathy_nc(tmp_path: Path) -> Path:
    """Batimetri gaya GEBCO (negatif di laut), resolusi 1/120 derajat, makin dalam ke utara."""
    res = 1 / 120
    lon = np.arange(109.0, 113.0, res) + res / 2
    lat = np.arange(-7.0, -3.0, res)[::-1] + res / 2  # sengaja menurun, seperti sebagian produk
    lon2d, lat2d = np.meshgrid(lon, lat)
    elev = -10.0 - 40.0 * (lat2d + 5.5)  # -10 m di garis pantai, -70 m di lat -4
    elev = np.where(lat2d < -5.5, 20.0, elev)  # daratan
    ds = xr.Dataset({"elevation": (("lat", "lon"), elev.astype("float32"))}, coords={"lon": lon, "lat": lat})
    path = tmp_path / "bathy.nc"
    ds.to_netcdf(path)
    return path


@pytest.fixture
def config_file(tmp_path: Path, land_shp: Path, bathy_nc: Path) -> Path:
    cfg = {
        "name": "uji",
        "output_dir": "out",
        "location": {"land": land_shp.name},
        "domain": {"west": W, "east": E, "south": S, "north": N, "resolution": 0.05, "open_boundaries": ["north"]},
        "bathymetry": {"file": bathy_nc.name, "variable": "elevation", "positive": "up", "min_depth": 5.0},
    }
    path = tmp_path / "uji.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path
