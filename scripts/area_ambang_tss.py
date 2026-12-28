"""Area yang pernah melebihi ambang TSS selama simulasi: peta, luas, dan poligon.

Pemakaian:
    python scripts/area_ambang_tss.py output/jih_nested --threshold 20 \
        --source 107.968 -6.243 --out-dir output/jih_nested/ambang_20

Keluaran: peta PNG, poligon GeoJSON dan shapefile (WGS84 dan UTM), serta CSV luas per jam.
Poligon adalah gabungan sel grid yang TSS-nya pernah > ambang pada salah satu keluaran
(per jam), jadi tepinya mengikuti sel grid model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from matplotlib.colors import ListedColormap

from lokasi import epsg_utm_grid, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu



def _id(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _ribuan(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def cells_to_polygon(mask: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> shapely.Geometry:
    """Gabungkan sel-sel bernilai True menjadi (multi)poligon lintang-bujur."""
    hx, hy = abs(lon[1] - lon[0]) / 2, abs(lat[1] - lat[0]) / 2
    jj, ii = np.nonzero(mask)
    boxes = [shapely.box(lon[i] - hx, lat[j] - hy, lon[i] + hx, lat[j] + hy) for j, i in zip(jj, ii, strict=True)]
    return shapely.union_all(boxes) if boxes else shapely.Polygon()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--threshold", type=float, default=20.0, help="Ambang TSS (mg/L)")
    tambah_argumen_utm(ap)
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--depth-contours", action="store_true", help="Gambar kontur kedalaman berlabel")
    ap.add_argument("--pad-km", type=float, default=1.0, help="Jarak tepi peta dari area ambang (km)")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)

    thr = args.threshold
    tag = f"{thr:g}".replace(".", "_")
    out = args.out_dir or args.run_dir / f"ambang_{tag}mgL"
    out.mkdir(parents=True, exist_ok=True)

    tss = xr.open_dataset(args.run_dir / "tss.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = tss["lon"].values, tss["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    times = pd.to_datetime(tss["time"].values).round("min")
    over = (tss["tss"] > thr).values
    cmax = tss["tss"].max("time").values
    hours = over.sum(axis=0)
    env = hours > 0
    if not env.any():
        print(f"TSS tidak pernah melebihi {thr:g} mg/L")
        return

    poly = cells_to_polygon(env, lon, lat)
    gdf = gpd.GeoDataFrame(
        {"ambang": [thr], "satuan": ["mg/L"], "keterangan": [f"Area yang pernah TSS > {thr:g} mg/L (keluaran per jam)"]},
        geometry=[poly], crs="EPSG:4326",
    )
    gutm = gdf.to_crs(args.utm_epsg)
    area_m2 = float(gutm.area.iloc[0])
    gdf["luas_m2"] = gutm["luas_m2"] = area_m2
    gdf.to_file(out / f"area_tss_gt{tag}mgL_wgs84.geojson", driver="GeoJSON")
    gdf.to_file(out / f"area_tss_gt{tag}mgL_wgs84.shp")
    gutm.to_file(out / f"area_tss_gt{tag}mgL_utm.shp")

    # luas per jam
    kolom_waktu = f"waktu_{args.tz}"
    cell_area = gpd.GeoSeries([cells_to_polygon(np.ones((1, 1), bool), lon[[i, i + 1]], lat[[j, j + 1]])
                               for j, i in [(len(lat) // 2, len(lon) // 2)]], crs=4326).to_crs(args.utm_epsg).area.iloc[0]
    series = pd.DataFrame({kolom_waktu: times + lokal, "jumlah_sel": over.sum(axis=(1, 2))})
    series["luas_m2"] = series["jumlah_sel"] * cell_area
    series.to_csv(out / f"luas_tss_gt{tag}mgL_per_jam.csv", index=False)
    peak = series.loc[series["luas_m2"].idxmax()]
    first = series.loc[series["jumlah_sel"] > 0, kolom_waktu]

    # peta
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.set_facecolor("#dfeef7")
    land = np.where(dom["mask"].values == 0, 1.0, np.nan)
    pm = ax.pcolormesh(lon, lat, np.where(env, hours, np.nan), cmap="YlOrRd", shading="auto", vmin=0)
    ax.pcolormesh(lon, lat, land, cmap=ListedColormap(["#c9c2b0"]), shading="auto")
    w, s, e, n = poly.bounds
    pad_lon = args.pad_km / (111.32 * np.cos(np.deg2rad(lat.mean())))
    pad_lat = args.pad_km / 110.57
    dl = None
    if args.depth_contours:  # hanya di sekitar jendela peta agar setiap garis mendapat label
        ix = (lon >= w - 2 * pad_lon) & (lon <= e + 2 * pad_lon)
        iy = (lat >= s - 2 * pad_lat) & (lat <= n + 2 * pad_lat)
        depth = dom["depth"].values[np.ix_(iy, ix)]
        step = 0.5 if np.nanmax(depth) - np.nanmin(depth) < 4 else 1.0
        levels = np.arange(np.floor(np.nanmin(depth)), np.nanmax(depth) + step, step)
        dl = ax.contour(lon[ix], lat[iy], depth, levels=levels, colors="#1f4e79", linewidths=0.8, linestyles="--")
    acuan = [1.0] if thr > 1.0 else []  # kontur acuan 1 mg/L hanya bila di bawah ambang
    ax.contour(lon, lat, cmax, levels=[*acuan, thr],
               colors=["#7b3294", "#e41a1c"][-len(acuan) - 1:], linewidths=[1, 2][-len(acuan) - 1:])
    gpd.GeoSeries([poly], crs=4326).boundary.plot(ax=ax, color="k", lw=1.5)
    if args.source:
        ax.plot(*args.source, marker="*", color="red", mec="k", ms=14, label="titik buangan")
    ax.set_xlim(w - pad_lon, e + pad_lon)
    ax.set_ylim(s - pad_lat, n + pad_lat)
    ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
    ax.ticklabel_format(useOffset=False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    # label kedalaman: satu per garis, di titik garis yang paling dekat ke tengah jendela peta
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    spots = []
    for segs in dl.allsegs if dl is not None else []:
        best = None
        for seg in segs:
            inside = seg[(seg[:, 0] > x0) & (seg[:, 0] < x1) & (seg[:, 1] > y0) & (seg[:, 1] < y1)]
            if len(inside) < 5:
                continue
            k = len(inside) // 2
            cand = inside[k] if best is None or len(inside) > best[1] else best[0]
            best = (cand, max(len(inside), best[1] if best else 0))
        if best is not None:
            spots.append(tuple(best[0]))
    if spots:
        ax.clabel(dl, fmt=lambda x: f"{x:g} m", fontsize=8, inline_spacing=3, manual=spots)
    ax.set_xlabel("Bujur (°BT)")
    ax.set_ylabel("Lintang (°)")
    ha = area_m2 / 1e4
    ax.set_title(
        f"Area yang pernah TSS > {thr:g} mg/L: {_id(ha, 2)} ha ({_ribuan(area_m2)} m²)\n"
        f"garis hitam = batas sel; merah = kontur {thr:g} mg/L" + (", ungu = 1 mg/L" if acuan else "") + " dari TSS maksimum"
        + ("\ngaris putus-putus biru = kedalaman (m terhadap MSL)" if args.depth_contours else ""),
        fontsize=10,
    )
    fig.colorbar(pm, ax=ax, label=f"Lama TSS > {thr:g} mg/L (jam)", shrink=0.8)
    fig.savefig(out / f"peta_area_tss_gt{tag}mgL.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Luas area yang pernah > {thr:g} mg/L: {area_m2:,.0f} m2 ({ha:.2f} ha), {int(env.sum())} sel")
    print(f"Batas: {w:.5f}-{e:.5f} BT, lintang {s:.5f} s.d. {n:.5f}")
    print(f"Luas sesaat terbesar: {peak['luas_m2']:,.0f} m2 pada {peak[kolom_waktu]:%d %b %Y %H:%M} {args.tz}")
    print(f"Pertama/terakhir > ambang: {first.min():%d %b %H:%M} / {first.max():%d %b %H:%M} {args.tz}")
    print(f"Lama maksimum di satu sel: {int(hours.max())} jam")
    print(f"Keluaran di {out}")


if __name__ == "__main__":
    main()
