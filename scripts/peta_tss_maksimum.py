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

WIB = pd.Timedelta(hours=7)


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
    ap.add_argument("--title", default="TSS maksimum yang pernah terjadi akibat buangan pemboran")
    args = ap.parse_args()

    tss = xr.open_dataset(args.run_dir / "tss.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = tss["lon"].values, tss["lat"].values
    cmax = tss["tss"].max("time").values
    times = pd.to_datetime(tss["time"].values).round("min") + WIB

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
        f"{args.title}\n{times[0]:%d %b %Y %H:%M} – {times[-1]:%d %b %Y %H:%M} WIB; "
        f"nilai tertinggi {_id(float(np.nanmax(cmax)))} mg/L; kontur {' / '.join(_id(x) for x in levels)} mg/L",
        fontsize=10,
    )
    fig.colorbar(pm, ax=ax, extend="max", label="TSS maksimum (mg/L)", shrink=0.85)
    out = args.out or args.run_dir / "peta_tss_maksimum.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Disimpan ke {out}")


if __name__ == "__main__":
    main()
