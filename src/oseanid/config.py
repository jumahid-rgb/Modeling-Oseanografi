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

    land: Path | None = Field(
        default=None,
        description="Berkas vektor poligon daratan atau garis pantai tertutup; kosong = daratan hanya dari batimetri",
    )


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
    """Grid batimetri NetCDF atau GeoTIFF (misalnya GEBCO atau BATNAS).

    Untuk GeoTIFF, ``variable`` diabaikan dan band pertama yang dipakai.
    """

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
    land_value: float | None = Field(
        default=None,
        description=(
            "Nilai piksel sumber yang berarti darat/di luar survei (mis. 0 pada batimetri multibeam). "
            "Sel model menjadi darat bila setengah atau lebih pikselnya bernilai ini; "
            "kedalaman sel laut dirata-rata dari piksel laut saja"
        ),
    )


class HydroConfig(_Strict):
    """Pengaturan solver hidrodinamika 2D."""

    start: datetime = Field(description="Waktu mulai simulasi (UTC)")
    duration_hours: float = Field(gt=0)
    output_interval_minutes: float = Field(default=60.0, gt=0)
    dt: float | None = Field(default=None, gt=0, description="Langkah waktu (s); kosong = otomatis dari CFL")
    cfl: float = Field(default=0.7, gt=0, le=1.0, description="Faktor keamanan bila dt otomatis")
    drag_coefficient: float = Field(default=0.0025, ge=0, description="Koefisien gesekan dasar kuadratik")
    boundary_type: Literal["flather", "clamped"] = Field(
        default="clamped",
        description=(
            "'clamped' memaksakan elevasi pasut di sel batas (disarankan bila hanya elevasi yang diketahui); "
            "'flather' meloloskan gelombang keluar tetapi meredam pasut bila kecepatan luar tidak diketahui"
        ),
    )
    ramp_hours: float = Field(default=24.0, ge=0, description="Lama forcing dinaikkan perlahan dari nol (jam)")
    viscosity: float = Field(
        default=0.0, ge=0, description="Viskositas horizontal (m2/s); disarankan > 0 untuk grid halus atau nested"
    )


class TidePointConfig(_Strict):
    lon: float
    lat: float
    file: Path


class TideConfig(_Strict):
    """Elevasi pasut di batas terbuka dari deret waktu titik (CSV), misalnya unduhan Tidara."""

    type: Literal["points"] = "points"
    points: list[TidePointConfig] = Field(min_length=1)
    time_column: str | int = 0
    value_column: str | int = 1
    timezone: str = Field(default="UTC", description="Zona waktu kolom waktu bila tidak tercantum, mis. Asia/Jakarta")
    demean: bool = Field(default=True, description="Kurangi rata-rata deret (datum LAT ke MSL)")
    scale: float = Field(default=1.0, gt=0, description="Pengali satuan, mis. 0.01 untuk cm")


class Era5WindConfig(_Strict):
    """Angin 10 m dan tekanan permukaan laut ERA5 (NetCDF).

    ``file`` boleh satu berkas atau daftar berkas (misalnya unduhan CDS yang memisahkan
    u10, v10, dan tekanan ke berkas berbeda); semuanya digabung menurut nama variabel.
    """

    type: Literal["era5"]
    file: Path | list[Path]
    u: str = "u10"
    v: str = "v10"
    pressure: str | None = "msl"


class PointWindConfig(_Strict):
    """Angin satu titik (CSV), diberlakukan seragam di seluruh domain."""

    type: Literal["point"]
    file: Path
    time_column: str | int = 0
    columns: tuple[str | int, str | int] = (1, 2)
    kind: Literal["speed_direction", "uv"] = "speed_direction"
    timezone: str = "UTC"


class TssSourceConfig(_Strict):
    """Buangan titik TSS, misalnya buangan serbuk bor dan lumpur pemboran."""

    name: str = "sumber"
    lon: float
    lat: float
    start: datetime = Field(description="Awal buangan (UTC)")
    end: datetime = Field(description="Akhir buangan (UTC)")
    flow: float = Field(gt=0, description="Debit buangan (m3/s)")
    concentration: float = Field(gt=0, description="Konsentrasi TSS buangan (mg/L)")

    @model_validator(mode="after")
    def _check_times(self) -> "TssSourceConfig":
        if self.end <= self.start:
            raise ValueError("end harus setelah start")
        return self


class TssFractionConfig(_Strict):
    """Satu fraksi butir dalam buangan, misalnya cuttings, bentonit, atau barit."""

    name: str
    fraction: float = Field(gt=0, le=1, description="Bagian massa dari konsentrasi buangan (0-1)")
    settling_velocity: float = Field(ge=0, description="Kecepatan endap (m/s)")


class TssConfig(_Strict):
    """Sebaran TSS tambahan akibat buangan (adveksi-difusi, pengendapan, resuspensi)."""

    sources: list[TssSourceConfig] = Field(min_length=1)
    fractions: list[TssFractionConfig] | None = Field(
        default=None, description="Fraksi butir; kosong = satu fraksi dengan settling_velocity"
    )
    settling_velocity: float = Field(default=5e-4, ge=0, description="Kecepatan endap (m/s)")
    critical_erosion_stress: float = Field(default=0.2, gt=0, description="Tegangan geser kritis erosi (Pa)")
    critical_deposition_stress: float | None = Field(
        default=None, gt=0, description="Tegangan geser kritis pengendapan Krone (Pa); kosong = mengendap terus"
    )
    erosion_rate: float = Field(default=1e-4, ge=0, description="Konstanta erosi Partheniades (kg m-2 s-1)")
    diffusivity: float = Field(default=10.0, ge=0, description="Koefisien difusi horizontal (m2/s)")
    transport_dt: float = Field(default=300.0, gt=0, description="Langkah waktu transport (s)")
    output_interval_minutes: float = Field(default=60.0, gt=0)
    stop_below: float | None = Field(
        default=None, gt=0,
        description="Hentikan bila TSS maksimum < nilai ini (mg/L) setelah semua buangan selesai",
    )
    label: str = Field(default="TSS", description="Nama parameter di keluaran dan log, mis. TSS atau BOD")
    decay_rate: float = Field(
        default=0.0, ge=0, description="Laju peluruhan orde satu pada 20 °C (per hari), mis. BOD k1"
    )
    decay_theta: float = Field(default=1.047, gt=0, description="Koefisien suhu Arrhenius untuk peluruhan")
    water_temperature: float = Field(default=20.0, description="Suhu air (°C) untuk koreksi laju peluruhan")

    @property
    def decay_rate_per_second(self) -> float:
        """Laju peluruhan terkoreksi suhu, k20 * theta^(T - 20), dalam 1/s."""
        return self.decay_rate * self.decay_theta ** (self.water_temperature - 20.0) / 86400.0

    @model_validator(mode="after")
    def _check_fractions(self) -> "TssConfig":
        if self.fractions is not None and abs(sum(f.fraction for f in self.fractions) - 1.0) > 1e-6:
            raise ValueError("Jumlah 'fraction' pada tss.fractions harus 1")
        return self


class NestConfig(_Strict):
    """Nesting satu arah: batas dan keadaan awal diambil dari keluaran model induk (hydro.nc)."""

    parent: Path = Field(description="Berkas hydro.nc model induk")
    initialize: bool = Field(default=True, description="Ambil elevasi dan arus awal dari induk")


class ModelConfig(_Strict):
    """Konfigurasi lengkap satu kasus model."""

    name: str
    output_dir: Path = Path("output")
    location: LocationConfig = Field(default_factory=LocationConfig)
    domain: DomainConfig
    bathymetry: BathymetryConfig
    hydro: HydroConfig | None = None
    tide: TideConfig | None = None
    wind: Era5WindConfig | PointWindConfig | None = Field(default=None, discriminator="type")
    tss: TssConfig | None = None
    nest: NestConfig | None = None

    @model_validator(mode="after")
    def _check_forcing(self) -> "ModelConfig":
        if self.nest is not None and self.tide is not None:
            raise ValueError("Pakai salah satu: 'nest' (batas dari model induk) atau 'tide'")
        return self

    def resolve_paths(self, base: Path) -> "ModelConfig":
        """Kembalikan salinan dengan semua jalur relatif dijadikan absolut terhadap ``base``."""

        def fix(p: Path) -> Path:
            return p if p.is_absolute() else (base / p).resolve()

        update = {}
        if self.tide is not None:
            pts = [pt.model_copy(update={"file": fix(pt.file)}) for pt in self.tide.points]
            update["tide"] = self.tide.model_copy(update={"points": pts})
        if self.wind is not None:
            f = self.wind.file
            update["wind"] = self.wind.model_copy(
                update={"file": [fix(p) for p in f] if isinstance(f, list) else fix(f)}
            )
        if self.nest is not None:
            update["nest"] = self.nest.model_copy(update={"parent": fix(self.nest.parent)})
        return self.model_copy(
            update={
                **update,
                "output_dir": fix(self.output_dir),
                "location": self.location.model_copy(
                    update={"land": fix(self.location.land) if self.location.land is not None else None}
                ),
                "bathymetry": self.bathymetry.model_copy(update={"file": fix(self.bathymetry.file)}),
            }
        )


def load_config(path: str | Path) -> ModelConfig:
    """Baca dan validasi berkas konfigurasi YAML."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ModelConfig.model_validate(raw).resolve_paths(path.parent.resolve())
