"""Skema konfigurasi model, dibaca dari berkas YAML dan divalidasi dengan pydantic.

Semua jalur berkas relatif dihitung dari folder tempat berkas konfigurasi berada,
sehingga satu folder kasus (konfigurasi + data) bisa dipindah utuh.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Side = Literal["west", "east", "south", "north"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LocationConfig(_Strict):
    """Masukan lokasi: shapefile (atau GeoPackage) daratan atau garis pantai."""

    land: Path = Field(description="Berkas vektor poligon daratan atau garis pantai tertutup")


class DomainConfig(_Strict):
    """Batas dan resolusi grid teratur lintang-bujur (derajat, WGS84)."""

    west: float = Field(ge=-180, le=360)
    east: float = Field(ge=-180, le=360)
    south: float = Field(ge=-90, le=90)
    north: float = Field(ge=-90, le=90)
    resolution: float = Field(gt=0, le=5, description="Ukuran sel dalam derajat, misalnya 1/30")
    open_boundaries: list[Side] = Field(
        default_factory=list,
        description="Sisi kotak domain yang berupa laut terbuka (menerima syarat batas)",
    )
    exclude: list[list[tuple[float, float]]] = Field(
        default_factory=list,
        description="Poligon [(bujur, lintang), ...] yang dikeluarkan dari domain (diperlakukan sebagai darat)",
    )

    @model_validator(mode="after")
    def _check_bounds(self) -> "DomainConfig":
        if self.east <= self.west:
            raise ValueError("east harus lebih besar dari west")
        if self.north <= self.south:
            raise ValueError("north harus lebih besar dari south")
        if (self.east - self.west) < 2 * self.resolution or (self.north - self.south) < 2 * self.resolution:
            raise ValueError("domain harus memuat minimal 2 x 2 sel pada resolusi ini")
        if len(set(self.open_boundaries)) != len(self.open_boundaries):
            raise ValueError("open_boundaries berisi sisi yang berulang")
        if any(len(poly) < 3 for poly in self.exclude):
            raise ValueError("setiap poligon exclude butuh minimal 3 titik")
        return self


class BathymetryConfig(_Strict):
    """Grid batimetri NetCDF (misalnya GEBCO atau BATNAS yang sudah diubah ke NetCDF)."""

    file: Path
    variable: str = Field(default="elevation", description="Nama variabel ketinggian/kedalaman")
    positive: Literal["up", "down"] = Field(
        default="up",
        description="'up' bila nilai di laut negatif (konvensi GEBCO), 'down' bila kedalaman positif",
    )
    min_depth: float = Field(default=5.0, gt=0, description="Kedalaman minimum sel laut (m)")
    dry_threshold: float = Field(
        default=0.0,
        ge=0,
        description="Sel dengan kedalaman <= nilai ini dianggap darat walau tidak tertutup poligon (m)",
    )


class HydroConfig(_Strict):
    """Pengaturan solver hidrodinamika 2D."""

    start: datetime = Field(description="Waktu mulai simulasi (UTC)")
    duration_hours: float = Field(gt=0)
    output_interval_minutes: float = Field(default=60.0, gt=0)
    dt: float | None = Field(default=None, gt=0, description="Langkah waktu (s); kosong = otomatis dari CFL")
    cfl: float = Field(default=0.7, gt=0, le=1.0, description="Faktor keamanan bila dt otomatis")
    drag_coefficient: float = Field(default=0.0025, ge=0, description="Koefisien gesekan dasar kuadratik")
    boundary_type: Literal["flather", "clamped"] = "flather"


class ModelConfig(_Strict):
    """Konfigurasi lengkap satu kasus model."""

    name: str
    output_dir: Path = Path("output")
    location: LocationConfig
    domain: DomainConfig
    bathymetry: BathymetryConfig
    hydro: HydroConfig | None = None

    def resolve_paths(self, base: Path) -> "ModelConfig":
        """Kembalikan salinan dengan semua jalur relatif dijadikan absolut terhadap ``base``."""

        def fix(p: Path) -> Path:
            return p if p.is_absolute() else (base / p).resolve()

        return self.model_copy(
            update={
                "output_dir": fix(self.output_dir),
                "location": self.location.model_copy(update={"land": fix(self.location.land)}),
                "bathymetry": self.bathymetry.model_copy(update={"file": fix(self.bathymetry.file)}),
            }
        )


def load_config(path: str | Path) -> ModelConfig:
    """Baca dan validasi berkas konfigurasi YAML."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ModelConfig.model_validate(raw).resolve_paths(path.parent.resolve())
