"""Tabel sebaran konsentrasi air bekas uji hidrostatik pada radius dari titik buangan (2D dan 3D).

Nilai = maksimum parameter di sepanjang lingkaran radius tersebut selama simulasi (interpolasi
bilinear dari grid 50 m). Keluaran: satu CSV panjang (model, lapisan, parameter, radius, musim).

Contoh::

    python scripts/tabel_radius_hidrostatik.py --out plots/tabel_radius/hidrostatik_radius.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from oseanid.hidrostatik import Hydrotest

SEASONS = {"barat": 28.45, "peralihan1": 30.08, "timur": 28.71, "peralihan2": 30.60}
SOURCE = (107.73215472, -5.91397806)


def ring_max(field, lon, lat, radius, utm_epsg=32748):
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
    xs, ys = tr.transform(*SOURCE)
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    plon, plat = inv.transform(xs + radius * np.cos(th), ys + radius * np.sin(th))
    fi = (plon - lon[0]) / (lon[1] - lon[0])
    fj = (plat - lat[0]) / (lat[1] - lat[0])
    return float(map_coordinates(np.nan_to_num(field), [fj, fi], order=1, mode="nearest").max())


def fields(pct, temp):
    chem = Hydrotest(temp_c=temp)
    f = np.nan_to_num(pct) / 100.0
    m = chem.mix(f)
    return {"Fluorescein (mg/L)": m["fluorescein"], "Bisulfit (mg/L)": m["bisulfit_awal"],
            "Defisit DO (mg/L)": m["defisit_do"], "Penurunan pH": chem.ph_ambient - chem.ph(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir2d", type=Path, default=Path("output/hidrostatik"))
    ap.add_argument("--dir3d", type=Path, default=Path("output/hidrostatik3d"))
    ap.add_argument("--radii", type=float, nargs="+", default=[50, 100, 200, 300, 400, 500, 1000, 2000, 3000, 5000])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for s, temp in SEASONS.items():
        d2 = xr.open_dataset(args.dir2d / s / "nested" / "tss.nc")
        cases = [("2D", "rata-rata kedalaman", np.nanmax(d2["tss"].values, axis=0), d2["lon"].values, d2["lat"].values)]
        d3 = xr.open_dataset(args.dir3d / s / "tss3d.nc")
        pm = d3["tss_max"].values
        n = pm.shape[0]
        for name, k in [("permukaan", n - 1), ("tengah", n // 2 - 1), ("dasar", 0)]:
            cases.append(("3D", name, pm[k], d3["lon"].values, d3["lat"].values))
        for model, layer, pct, lon, lat in cases:
            for param, fld in fields(pct, temp).items():
                for r in args.radii:
                    rows.append({"model": model, "lapisan": layer, "parameter": param, "radius_m": r, "musim": s,
                                 "nilai": ring_max(fld, lon, lat, r)})
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.pivot_table(index=["model", "lapisan", "parameter", "radius_m"], columns="musim", values="nilai").to_string())


if __name__ == "__main__":
    main()
