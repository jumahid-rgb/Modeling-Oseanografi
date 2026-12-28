"""Prediksi pasut di titik batas untuk periode lain dari deret pasut yang ada (analisis harmonik).

Deret Tidara yang tersedia hanya sekitar 15 hari (1-16 Nov 2026). Dengan panjang itu hanya
K1, O1, M2 dan S2 yang terpisah (kriteria Rayleigh); P1, K2 dan N2 diturunkan dari rasio
pasut setimbang (inferensi): P1/K1 = 0,331, K2/S2 = 0,272, N2/M2 = 0,194 dengan beda fase nol.
Analisis dan prediksi memakai UTide (koreksi nodal dan argumen astronomis dihitung otomatis).

Keluaran berformat sama dengan unduhan Tidara (kolom ``date_time``, ``height_m_above_LAT``,
waktu UTC), sehingga bisa langsung dipakai di bagian ``tide.points`` konfigurasi.

Contoh::

    python scripts/prediksi_pasut.py data/pasut/*.csv --start 2026-01-01 --days 18 --out data/pasut_jan2026
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import utide

CONSTITUENTS = ["K1", "O1", "M2", "S2"]
INFERENCE = {
    # turunan: (acuan, rasio amplitudo, beda fase derajat)
    "P1": ("K1", 0.331, 0.0),
    "K2": ("S2", 0.272, 0.0),
    "N2": ("M2", 0.194, 0.0),
}


def read_tidara(path: Path) -> pd.Series:
    df = pd.read_csv(path, comment="#", encoding="utf-8-sig")
    t = pd.to_datetime(df.iloc[:, 0])
    return pd.Series(df.iloc[:, 1].to_numpy(float), index=t)


def nama_keluaran(path: Path, awal: pd.Timestamp) -> str:
    """Nama Tidara (``..._<tanggal>_series.csv``) diganti tanggalnya; nama lain ditambah tanggal."""
    tanggal = f"{awal:%Y-%m-%d}"
    baru, n = re.subn(r"\d{4}-\d{2}-\d{2}(?=_series$)", tanggal, path.stem)
    return f"{baru if n else f'{path.stem}_{tanggal}'}{path.suffix}"


def fit(series: pd.Series, lat: float):
    from utide.utilities import Bunch

    infer = Bunch(**{
        "inferred_names": list(INFERENCE),
        "reference_names": [v[0] for v in INFERENCE.values()],
        "amp_ratios": [v[1] for v in INFERENCE.values()],
        "phase_offsets": [v[2] for v in INFERENCE.values()],
    })
    return utide.solve(
        series.index.to_numpy(), series.to_numpy(), lat=lat, constit=CONSTITUENTS, infer=infer,
        method="ols", conf_int="none", trend=False, nodal=True, verbose=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+", help="CSV Tidara (waktu UTC)")
    ap.add_argument("--start", required=True, help="Awal prediksi (UTC), mis. 2026-01-01")
    ap.add_argument("--days", type=float, required=True)
    ap.add_argument("--interval-minutes", type=float, default=60.0)
    ap.add_argument("--lat", type=float, default=-5.0, help="Lintang untuk koreksi nodal (cukup perkiraan)")
    ap.add_argument("--out", type=Path, required=True, help="Folder keluaran")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    t_new = pd.date_range(args.start, periods=int(args.days * 1440 / args.interval_minutes) + 1,
                          freq=f"{args.interval_minutes:g}min")
    for f in args.files:
        obs = read_tidara(f)
        coef = fit(obs, args.lat)
        resid = obs.to_numpy() - utide.reconstruct(obs.index.to_numpy(), coef, verbose=False).h
        pred = utide.reconstruct(t_new.to_numpy(), coef, verbose=False).h
        amps = ", ".join(f"{n} {a:.2f}" for n, a in zip(coef.name, coef.A))
        print(f"{f.name}: RMS sisa {np.sqrt(np.mean(resid**2)) * 100:.1f} cm; amplitudo (m): {amps}")
        out = args.out / nama_keluaran(f, t_new[0])
        with out.open("w", encoding="utf-8") as fh:
            fh.write(f"# Prediksi harmonik dari {f.name} (UTide, {'/'.join(CONSTITUENTS)} + inferensi "
                     f"{'/'.join(INFERENCE)}); times UTC\n")
            fh.write("date_time,height_m_above_LAT\n")
            for t, h in zip(t_new, pred):
                fh.write(f"{t:%Y-%m-%d %H:%M},{h:.3f}\n")


if __name__ == "__main__":
    main()
