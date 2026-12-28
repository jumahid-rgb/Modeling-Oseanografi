"""Animasi GIF sebaran TSS dari keluaran ``oseanid run`` (tss.nc, hydro.nc, domain.nc).

Pemakaian:
    python scripts/animasi_tss.py output/jih_nested --step-hours 3 --out tss_animasi.gif

Butuh matplotlib dan imageio. Waktu ditampilkan dalam WIB; pakai --tz untuk WITA, WIT atau UTC.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap, LogNorm, Normalize

from lokasi import selisih_utc, tambah_argumen_waktu



def _id(x: float) -> str:
    """Angka dengan koma desimal (format Indonesia)."""
    return f"{x:.3g}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="Folder keluaran berisi tss.nc, hydro.nc dan domain.nc")
    ap.add_argument("--out", type=Path, default=None, help="Berkas GIF (bawaan: <run_dir>/tss_animasi.gif)")
    ap.add_argument("--step-hours", type=float, default=3.0, help="Selang antar-bingkai (jam)")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--vmin", type=float, default=0.01, help="Batas bawah skala warna dan kontur ambang (mg/L)")
    ap.add_argument("--vmax", type=float, default=100.0)
    ap.add_argument("--scale", choices=["log", "linear"], default="log", help="Skala warna TSS")
    ap.add_argument("--levels", type=float, nargs="+", default=[0.1, 1.0],
                    help="Kontur tambahan di atas --vmin (mg/L), mis. 0.1 1 20")
    ap.add_argument("--depth-contours", type=float, default=0.0,
                    help="Selang kontur kedalaman berlabel (m); 0 = tidak digambar")
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), default=None)
    ap.add_argument("--param", default="TSS", help="Nama parameter di label, mis. BOD")
    ap.add_argument("--title", default="TSS tambahan akibat buangan")
    ap.add_argument("--discharge-end", default=None, help="Akhir buangan (UTC, ISO) untuk keterangan judul")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)

    tss = xr.open_dataset(args.run_dir / "tss.nc")
    hydro = xr.open_dataset(args.run_dir / "hydro.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = tss["lon"].values, tss["lat"].values
    land = np.where(dom["mask"].values == 0, 1.0, np.nan)
    times = pd.to_datetime(tss["time"].values).round("min")
    # waktu keluaran bisa meleset beberapa mikrodetik; bulatkan ke menit sebelum memilih bingkai
    minutes = np.round((times - times[0]) / pd.Timedelta(minutes=1)).astype(int)
    step_min = int(round(args.step_hours * 60))
    pick = [i for i in range(len(times)) if minutes[i] % step_min == 0]
    if pick[-1] != len(times) - 1:
        pick.append(len(times) - 1)
    end = pd.Timestamp(args.discharge_end) if args.discharge_end else None

    q = max(1, len(lon) // 22)
    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_under((1, 1, 1, 0))
    aspect = 1 / np.cos(np.deg2rad(lat.mean()))
    norm = LogNorm(args.vmin, args.vmax) if args.scale == "log" else Normalize(0.0, args.vmax)
    frames = []
    for i in pick:
        t = times[i]
        c = tss["tss"].isel(time=i).values
        h = hydro.sel(time=tss["time"].values[i], method="nearest")
        u, v = h["u"].values, h["v"].values
        fig, ax = plt.subplots(figsize=(9.5, 7.2))
        ax.set_facecolor("#dfeef7")
        pm = ax.pcolormesh(lon, lat, np.where(c >= args.vmin, c, np.nan), cmap=cmap,
                           norm=norm, shading="auto")
        ax.pcolormesh(lon, lat, land, cmap=ListedColormap(["#c9c2b0"]), shading="auto")
        if args.depth_contours > 0:
            dep = dom["depth"].values
            dl = ax.contour(lon, lat, dep, levels=np.arange(args.depth_contours, np.nanmax(dep), args.depth_contours),
                            colors="#4a6f8a", linewidths=0.5, linestyles="--")
            ax.clabel(dl, fmt=lambda x: f"{x:g} m", fontsize=7)
        if np.nanmax(c) >= args.vmin:
            levels = sorted({args.vmin, *args.levels})
            palette = ["#1f77b4", "#2ca02c", "#7b3294", "#e41a1c", "#000000"]
            colors = [palette[min(k, len(palette) - 1)] for k in range(len(levels))]
            widths = [1.0] * (len(levels) - 1) + [2.0]  # kontur tertinggi ditebalkan
            cs = ax.contour(lon, lat, np.nan_to_num(c), levels=levels, colors=colors, linewidths=widths)
            ax.clabel(cs, fmt=_id, fontsize=7)
        qv = ax.quiver(lon[::q], lat[::q], u[::q, ::q], v[::q, ::q], color="0.35", scale=4, width=0.0025)
        ax.quiverkey(qv, 0.82, -0.1, 0.2, "0,2 m/s", labelpos="E")
        if args.source:
            ax.plot(*args.source, marker="*", color="red", mec="k", ms=14)
        ax.set_aspect(aspect)
        ax.set_xlabel("Bujur (°BT)")
        ax.set_ylabel("Lintang (°)")
        state = ""
        if end is not None:
            state = " (buangan berlangsung)" if t < end else " (setelah buangan)"
        cmax = float(np.nanmax(c))
        ax.set_title(
            f"{args.title}, {(t + lokal):%d %b %Y %H:%M} {args.tz}{state}\n"
            f"{args.param} maksimum {_id(cmax)} mg/L; kontur {' / '.join(_id(x) for x in sorted({args.vmin, *args.levels}))} mg/L",
            fontsize=10,
        )
        fig.colorbar(pm, ax=ax, extend="max", label=f"{args.param} (mg/L)", shrink=0.85)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
    h0 = min(f.shape[0] for f in frames)
    w0 = min(f.shape[1] for f in frames)
    frames = [f[:h0, :w0] for f in frames]
    out = args.out or args.run_dir / "tss_animasi.gif"
    imageio.mimsave(out, frames, duration=1000 / args.fps, loop=0)
    print(f"{len(frames)} bingkai -> {out}")


if __name__ == "__main__":
    main()
