"""Pengaturan yang bergantung lokasi untuk skrip peta dan tabel: zona waktu tampilan dan zona UTM."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

ZONA_WAKTU = {"WIB": 7, "WITA": 8, "WIT": 9, "UTC": 0}


def tambah_argumen_waktu(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--tz", choices=list(ZONA_WAKTU), default="WIB", help="Zona waktu tampilan (bawaan: WIB)")


def tambah_argumen_utm(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--utm-epsg", type=int, default=None, help="EPSG UTM (bawaan: dihitung dari lokasi)")


def selisih_utc(tz: str) -> pd.Timedelta:
    """Selisih zona waktu ``tz`` terhadap UTC."""
    return pd.Timedelta(hours=ZONA_WAKTU[tz])


def epsg_utm(lon: float, lat: float) -> int:
    """EPSG UTM WGS84 untuk satu titik: 326zz di utara khatulistiwa, 327zz di selatan."""
    zona = min(int(np.floor((lon + 180.0) / 6.0)) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zona


def epsg_utm_grid(epsg: int | None, lon: np.ndarray, lat: np.ndarray) -> int:
    """``epsg`` bila diisi pengguna; bila kosong, zona UTM di tengah grid."""
    return epsg if epsg is not None else epsg_utm(float(np.mean(lon)), float(np.mean(lat)))


def nama_utm(epsg: int) -> str:
    """Nama zona untuk label, mis. ``UTM 48S``; EPSG selain UTM WGS84 ditulis apa adanya."""
    belahan = {326: "N", 327: "S"}.get(epsg // 100)
    if belahan is None or not 1 <= epsg % 100 <= 60:
        return f"EPSG:{epsg}"
    return f"UTM {epsg % 100}{belahan}"
