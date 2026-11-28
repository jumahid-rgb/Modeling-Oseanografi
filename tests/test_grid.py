import numpy as np
import pytest

from oseanid.grid import EARTH_RADIUS, Grid


def test_grid_shape_and_centres():
    g = Grid.from_bounds(105.0, 117.5, -8.5, -2.0, 1 / 30)
    assert g.shape == (195, 375)
    assert g.lon[0] == pytest.approx(105.0 + 1 / 60)
    assert g.bounds == pytest.approx((105.0, -8.5, 117.5, -2.0))


def test_metrics_near_equator():
    g = Grid.from_bounds(110, 111, -0.5, 0.5, 0.1)
    # 0.1 derajat sekitar 11,1 km
    assert g.dy == pytest.approx(EARTH_RADIUS * np.deg2rad(0.1))
    assert g.dx.max() == pytest.approx(g.dy, rel=1e-4)


def test_cell_area_sums_to_spherical_patch():
    g = Grid.from_bounds(110, 112, -6, -4, 0.05)
    expected = EARTH_RADIUS**2 * np.deg2rad(2.0) * (np.sin(np.deg2rad(-4)) - np.sin(np.deg2rad(-6)))
    assert g.area.sum() == pytest.approx(expected, rel=1e-10)
    # luas sel kira-kira dx * dy
    assert g.area[0, 0] == pytest.approx(g.dx[0] * g.dy, rel=1e-3)
