"""Peta TSS berkelas (gaya peta sebaran limbah pemboran) dalam koordinat UTM: GIF animasi dan peta maksimum.

Warna mengikuti contoh pengguna: kelas diskret dari ungu tua (terendah) sampai merah (di atas kelas
tertinggi), nilai di bawah kelas terendah berwarna latar biru muda, sumbu dalam meter UTM dengan grid
putus-putus, dan lingkaran jarak dari sumber (bawaan 500 m, 1 km, 2 km).

Pemakaian::

    python scripts/peta_kelas_tss.py output/tss_hammer_jih/barat --source 107.968 -6.2428 \
        --levels 0.001 0.003 0.005 0.0075 0.01 0.0125 0.015 0.0175 0.02 --title "... Musim Barat"

Menghasilkan ``tss_animasi_kelas.gif`` dan ``peta_tss_maksimum_kelas.png`` di folder run (atau --prefix).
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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from pyproj import Transformer

from lokasi import epsg_utm_grid, nama_utm, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu

BACKGROUND = "#bff3f3"
LAND = "#c9c2b0"
# ungu tua, biru, biru sedang, biru kehijauan, hijau toska, hijau, hijau muda, kuning, merah
PALETTE = ["#4b0fa6", "#1a1ae6", "#1f5fd6", "#1d8fb5", "#18ab86", "#2ec43a", "#93e05a", "#f2f21e", "#ff0000"]


def _fmt(x: float) -> str:
    return f"{x:.3g}".replace(".", ",")


def _palette(n: int) -> list[str]:
    """``n`` warna dari palet contoh (diinterpolasi bila jumlah kelas berbeda)."""
    if n == len(PALETTE):
        return PALETTE
    cmap = ListedColormap(PALETTE)
    return [matplotlib.colors.to_hex(cmap(i / max(n - 1, 1))) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="Folder keluaran berisi tss.nc dan domain.nc")
    ap.add_argument("--levels", type=float, nargs="+", required=True,
                    help="Batas kelas naik (mg/L); kelas terakhir = di atas nilai terakhir")
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), required=True)
    ap.add_argument("--circles", type=float, nargs="*", default=[500.0, 1000.0, 2000.0], help="Jari-jari (m)")
    tambah_argumen_utm(ap)
    ap.add_argument("--title", default=None, help="Judul (bawaan: Sebaran <param>)")
    ap.add_argument("--param", default="TSS")
    ap.add_argument("--step-hours", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--prefix", type=str, default=None, help="Awalan jalur keluaran (bawaan: <run_dir>/)")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--background", type=float, default=0.0,
                    help="Konsentrasi rona (mg/L) untuk GeoTIFF total dan keterangan judul")
    ap.add_argument("--scale-factor", type=float, default=1.0,
                    help="Kalikan hasil (model linear), mis. untuk konsentrasi sumber lain")
    ap.add_argument("--tif", action="store_true", help="Simpan GeoTIFF kenaikan dan total (WGS84 dan UTM)")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)
    args.title = args.title or f"Sebaran {args.param}"

    tss = xr.open_dataset(args.run_dir / "tss.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = tss["lon"].values, tss["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{args.utm_epsg}", always_xy=True)
    lon2, lat2 = np.meshgrid(lon, lat)
    x, y = tr.transform(lon2, lat2)
    xs, ys = tr.transform(*args.source)
    land = dom["mask"].values == 0

    levels = sorted(args.levels)
    colors = _palette(len(levels))
    bounds = levels + [levels[-1] * 1e6]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)
    labels = [f"{_fmt(a)} - {_fmt(b)}" for a, b in zip(levels[:-1], levels[1:])] + [f"Above {_fmt(levels[-1])}"]
    handles = [Patch(color=c, label=lb) for c, lb in zip(colors[::-1], labels[::-1])]
    handles.append(Patch(color=BACKGROUND, label=f"Below {_fmt(levels[0])}", ec="0.6"))

    def draw(c: np.ndarray, title: str):
        fig, ax = plt.subplots(figsize=(9.5, 7.6))
        ax.set_facecolor(BACKGROUND)
        ax.pcolormesh(x, y, np.where((c >= levels[0]) & ~land, c, np.nan), cmap=cmap, norm=norm, shading="auto")
        ax.pcolormesh(x, y, np.where(land, 1.0, np.nan), cmap=ListedColormap([LAND]), shading="auto")
        th = np.linspace(0, 2 * np.pi, 361)
        for r in args.circles:
            ax.plot(xs + r * np.cos(th), ys + r * np.sin(th), "k--", lw=0.8)
            lab = f"{r / 1000:g} km" if r >= 1000 else f"{r:g} m"
            ax.text(xs + r * np.cos(np.deg2rad(-60)), ys + r * np.sin(np.deg2rad(-60)), lab, fontsize=8,
                    rotation=30, ha="center", va="center", bbox=dict(fc=BACKGROUND, ec="none", pad=0.5))
        ax.plot(xs, ys, marker="+", color="k", ms=7, mew=1.0)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        ax.grid(True, color="#3060ff", ls="--", lw=0.6)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set_xlabel(f"[m]  ({nama_utm(args.utm_epsg)})")
        ax.set_ylabel("[m]")
        ax.set_title(title, fontsize=10)
        ax.legend(handles=handles, title=f"Kenaikan {args.param} (mg/L)", loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=8, title_fontsize=8, frameon=True)
        return fig

    prefix = args.prefix or f"{args.run_dir}/"
    rona = f"; rona {_fmt(args.background)} mg/L tidak termasuk" if args.background else ""
    times = pd.to_datetime(tss["time"].values).round("min")

    cmax = tss["tss"].max("time").values * args.scale_factor
    if args.tif:
        import importlib.util

        spec = importlib.util.spec_from_file_location("peta_tss_maksimum", Path(__file__).with_name("peta_tss_maksimum.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sea = dom["mask"].values.astype(bool)
        mod.write_geotiffs(cmax, sea, lon, lat, Path(f"{prefix}tss_kenaikan_maksimum"), args.utm_epsg, 50.0,
                           f"Kenaikan {args.param}")
        if args.background:
            mod.write_geotiffs(cmax + args.background, sea, lon, lat, Path(f"{prefix}tss_total_maksimum"),
                               args.utm_epsg, 50.0, f"{args.param} total (rona {args.background:g} mg/L +)")
    fig = draw(cmax, f"{args.title}\nKonsentrasi maksimum {(times[0] + lokal):%d %b %Y %H:%M} – "
                     f"{(times[-1] + lokal):%d %b %Y %H:%M} {args.tz}; kenaikan tertinggi {_fmt(float(np.nanmax(cmax)))} mg/L{rona}")
    out = Path(f"{prefix}peta_tss_maksimum_kelas.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Disimpan ke {out}")

    if args.no_gif:
        return
    minutes = np.round((times - times[0]) / pd.Timedelta(minutes=1)).astype(int)
    step = int(round(args.step_hours * 60))
    pick = [i for i in range(len(times)) if minutes[i] % step == 0]
    frames = []
    for i in pick:
        c = tss["tss"].isel(time=i).values * args.scale_factor
        fig = draw(c, f"{args.title}\n{(times[i] + lokal):%d %b %Y %H:%M} {args.tz}; kenaikan maksimum {_fmt(float(np.nanmax(c)))} mg/L{rona}")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
    h0 = min(f.shape[0] for f in frames)
    w0 = min(f.shape[1] for f in frames)
    out = Path(f"{prefix}tss_animasi_kelas.gif")
    imageio.mimsave(out, [f[:h0, :w0] for f in frames], duration=1000 / args.fps, loop=0)
    print(f"{len(frames)} bingkai -> {out}")


if __name__ == "__main__":
    main()
