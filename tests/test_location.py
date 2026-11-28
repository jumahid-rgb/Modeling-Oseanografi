from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, box

from oseanid.grid import Grid
from oseanid.location import land_mask, load_land

from .conftest import E, N, S, W


def test_load_polygons_and_mask(land_shp: Path):
    land = load_land(land_shp, bbox=(W, S, E, N))
    g = Grid.from_bounds(W, E, S, N, 0.05)
    mask = land_mask(land, g)
    lon2d, lat2d = g.mesh()
    # pantai lurus di lat -5.5: semua sel di selatannya darat, kecuali danau
    south = lat2d < -5.5
    in_lake = (lon2d > 110.9) & (lon2d < 111.1) & (lat2d > -5.9) & (lat2d < -5.7)
    assert mask[south & ~in_lake].all()
    assert not mask[in_lake].any()
    # pulau tertutup masker
    assert mask[(np.abs(lon2d - 111.5) < 0.08) & (np.abs(lat2d + 4.5) < 0.08)].all()
    # laut terbuka di utara
    assert not mask[(lat2d > -5.4) & (lon2d < 111.2)].any()


def test_closed_coastline_lines_become_land(tmp_path: Path):
    ring = box(110.5, -5.0, 111.0, -4.5).exterior
    gdf = gpd.GeoDataFrame(geometry=[LineString(ring.coords)], crs="EPSG:4326")
    path = tmp_path / "coast.shp"
    gdf.to_file(path)
    land = load_land(path)
    assert land.area == pytest.approx(0.25)


def test_open_coastline_lines_warn(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        geometry=[LineString([(110, -5), (112, -5)]), LineString(box(111, -4.8, 111.2, -4.6).exterior.coords)],
        crs="EPSG:4326",
    )
    path = tmp_path / "coast.shp"
    gdf.to_file(path)
    with pytest.warns(UserWarning, match="tidak tertutup"):
        land = load_land(path)
    assert land.area == pytest.approx(0.04)


def test_reprojects_to_wgs84(tmp_path: Path, land_shp: Path):
    gdf = gpd.read_file(land_shp).to_crs("EPSG:32749")  # UTM 49S
    path = tmp_path / "utm.shp"
    gdf.to_file(path)
    a = load_land(land_shp, bbox=(W, S, E, N))
    b = load_land(path, bbox=(W, S, E, N))
    assert a.symmetric_difference(b).area < 1e-6
