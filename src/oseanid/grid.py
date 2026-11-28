"""Grid teratur lintang-bujur (sferis) untuk model 2D.

Grid menyimpan titik pusat sel. Untuk solver Arakawa C nanti, elevasi ada di pusat sel,
kecepatan u di sisi timur/barat dan v di sisi utara/selatan; metrik di sini sudah cukup
untuk menurunkan posisi-posisi tersebut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS = 6_371_000.0  # m, jari-jari bumi rata-rata


@dataclass(frozen=True)
class Grid:
    """Grid teratur; ``lon`` dan ``lat`` adalah koordinat pusat sel (derajat)."""

    lon: np.ndarray
    lat: np.ndarray
    resolution: float

    @classmethod
    def from_bounds(cls, west: float, east: float, south: float, north: float, resolution: float) -> "Grid":
        """Buat grid yang menutupi kotak [west, east] x [south, north].

        Jumlah sel dibulatkan ke bilangan bulat terdekat; tepi grid tetap di ``west`` dan ``south``.
        """
        nx = max(int(round((east - west) / resolution)), 2)
        ny = max(int(round((north - south) / resolution)), 2)
        lon = west + (np.arange(nx) + 0.5) * resolution
        lat = south + (np.arange(ny) + 0.5) * resolution
        return cls(lon=lon, lat=lat, resolution=float(resolution))

    @property
    def shape(self) -> tuple[int, int]:
        """(ny, nx), urutan baris lintang lalu kolom bujur."""
        return (self.lat.size, self.lon.size)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) tepi luar grid."""
        h = self.resolution / 2
        return (self.lon[0] - h, self.lat[0] - h, self.lon[-1] + h, self.lat[-1] + h)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Larik 2D (lon, lat) berbentuk ``shape``."""
        return np.meshgrid(self.lon, self.lat)

    @property
    def dx(self) -> np.ndarray:
        """Lebar sel arah timur-barat (m) per baris lintang, bentuk (ny,)."""
        return EARTH_RADIUS * np.cos(np.deg2rad(self.lat)) * np.deg2rad(self.resolution)

    @property
    def dy(self) -> float:
        """Tinggi sel arah utara-selatan (m), sama untuk semua sel."""
        return float(EARTH_RADIUS * np.deg2rad(self.resolution))

    @property
    def area(self) -> np.ndarray:
        """Luas tiap sel (m^2), bentuk ``shape``; dihitung eksak pada bola."""
        lat_s = np.deg2rad(self.lat - self.resolution / 2)
        lat_n = np.deg2rad(self.lat + self.resolution / 2)
        row = EARTH_RADIUS**2 * np.deg2rad(self.resolution) * (np.sin(lat_n) - np.sin(lat_s))
        return np.repeat(row[:, None], self.lon.size, axis=1)
