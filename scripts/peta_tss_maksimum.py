"""Peta sebaran TSS maksimum yang pernah terjadi di tiap sel selama simulasi.

Pemakaian:
    python scripts/peta_tss_maksimum.py output/jih_nested --vmax 5 --levels 0.01 0.1 1 20 \
        --source 107.968 -6.243 --out peta_tss_maksimum.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap, LogNorm, Normalize

from lokasi import epsg_utm_grid, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu



def _id(x: float) -> str:
    return f"{x:.3g}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scale", choices=["log", "linear"], default="linear")
    ap.add_argument("--vmin", type=float, default=0.01, help="Nilai di bawah ini tidak diwarnai (mg/L)")
    ap.add_argument("--vmax", type=float, default=5.0)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.01, 0.1, 1.0, 20.0])
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), default=None)
    ap.add_argument("--tif", action="store_true", help="Simpan juga GeoTIFF (WGS84 dan UTM)")
    tambah_argumen_utm(ap)
    ap.add_argument("--utm-res", type=float, default=50.0, help="Resolusi GeoTIFF UTM (m)")
    ap.add_argument("--param", default="TSS", help="Nama parameter di label dan tag GeoTIFF, mis. BOD")
    ap.add_argument("--title", default="TSS maksimum yang pernah terjadi akibat buangan pemboran")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)

    tss = xr.open_dataset(args.run_dir / "tss.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = tss["lon"].values, tss["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    cmax = tss["tss"].max("time").values
    times = pd.to_datetime(tss["time"].values).round("min") + lokal

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ax.set_facecolor("#dfeef7")
    cmap = plt.get_cmap("YlOrBr").copy()
    norm = LogNorm(args.vmin, args.vmax) if args.scale == "log" else Normalize(0.0, args.vmax)
    pm = ax.pcolormesh(lon, lat, np.where(cmax >= args.vmin, cmax, np.nan), cmap=cmap, norm=norm, shading="auto")
    ax.pcolormesh(lon, lat, np.where(dom["mask"].values == 0, 1.0, np.nan),
                  cmap=ListedColormap(["#c9c2b0"]), shading="auto")
    levels = sorted(set(args.levels))
    palette = ["#1f77b4", "#2ca02c", "#7b3294", "#e41a1c", "#000000"]
    colors = [palette[min(k, len(palette) - 1)] for k in range(len(levels))]
    widths = [1.0] * (len(levels) - 1) + [2.0]
    cs = ax.contour(lon, lat, np.nan_to_num(cmax), levels=levels, colors=colors, linewidths=widths)
    ax.clabel(cs, fmt=_id, fontsize=7)
    if args.source:
        ax.plot(*args.source, marker="*", color="red", mec="k", ms=14)
    ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("Bujur (°BT)")
    ax.set_ylabel("Lintang (°)")
    ax.set_title(
        f"{args.title}\n{times[0]:%d %b %Y %H:%M} – {times[-1]:%d %b %Y %H:%M} {args.tz}; "
        f"nilai tertinggi {_id(float(np.nanmax(cmax)))} mg/L; kontur {' / '.join(_id(x) for x in levels)} mg/L",
        fontsize=10,
    )
    fig.colorbar(pm, ax=ax, extend="max", label=f"{args.param} maksimum (mg/L)", shrink=0.85)
    out = args.out or args.run_dir / "peta_tss_maksimum.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Disimpan ke {out}")
    if args.tif:
        write_geotiffs(cmax, dom["mask"].values.astype(bool), lon, lat, out.with_suffix(""), args.utm_epsg, args.utm_res,
                        args.param)


def write_geotiffs(values, sea, lon, lat, stem: Path, utm_epsg: int, utm_res: float, param: str = "TSS",
                   units: str = "mg/L", description: str | None = None) -> None:
    """Tulis nilai maksimum (bawaan mg/L, float32, nodata -9999 di darat) ke GeoTIFF WGS84 dan UTM."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    nodata = -9999.0
    res = float(lon[1] - lon[0])
    data = np.where(sea, np.nan_to_num(values), nodata)[::-1].astype("float32")  # baris pertama = utara
    transform = from_origin(lon[0] - res / 2, lat[-1] + res / 2, res, res)
    profile = {"driver": "GTiff", "height": data.shape[0], "width": data.shape[1], "count": 1,
               "dtype": "float32", "nodata": nodata, "compress": "deflate"}
    tags = {"units": units,
            "description": description or f"{param} maksimum per sel selama simulasi (tambahan akibat buangan)"}
    wgs = stem.parent / f"{stem.name}_wgs84.tif"
    with rasterio.open(wgs, "w", crs="EPSG:4326", transform=transform, **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(**tags)
    left, bottom = lon[0] - res / 2, lat[0] - res / 2
    right, top = lon[-1] + res / 2, lat[-1] + res / 2
    t_utm, w, h = calculate_default_transform("EPSG:4326", f"EPSG:{utm_epsg}", data.shape[1], data.shape[0],
                                              left, bottom, right, top, resolution=utm_res)
    out = np.full((h, w), nodata, dtype="float32")
    reproject(data, out, src_transform=transform, src_crs="EPSG:4326", src_nodata=nodata,
              dst_transform=t_utm, dst_crs=f"EPSG:{utm_epsg}", dst_nodata=nodata, resampling=Resampling.nearest)
    suffix = {326: f"utm{utm_epsg % 100}n", 327: f"utm{utm_epsg % 100}s"}.get(utm_epsg // 100, f"epsg{utm_epsg}")
    utm = stem.parent / f"{stem.name}_{suffix}.tif"
    with rasterio.open(utm, "w", crs=f"EPSG:{utm_epsg}", transform=t_utm, **{**profile, "height": h, "width": w}) as dst:
        dst.write(out, 1)
        dst.update_tags(**tags)
    print(f"GeoTIFF: {wgs}, {utm}")


if __name__ == "__main__":
    main()
