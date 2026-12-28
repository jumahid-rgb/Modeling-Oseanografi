"""Peta dan penampang TSS 3D (keluaran ``scripts/run_tss3d.py``) dengan kelas warna gaya contoh pengguna.

Menghasilkan di ``--prefix``:

* ``tss3d_animasi.gif``: tiap bingkai = peta lapisan dasar (atas) + penampang vertikal sepanjang
  sumbu sebaran (bawah);
* ``peta_tss3d_maksimum.png``: TSS maksimum lapisan dasar, tengah, dan permukaan;
* ``penampang_tss3d_maksimum.png``: penampang vertikal TSS maksimum;
* GeoTIFF maksimum per lapisan (dasar/tengah/permukaan), kenaikan dan total (dengan ``--background``).

Sumbu sebaran: arah utama (PCA) sel yang TSS maksimum lapisan dasarnya di atas kelas terendah,
melewati titik sumber.
"""

from __future__ import annotations

import argparse
import importlib.util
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

from lokasi import epsg_utm_grid, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu

BACKGROUND = "#bff3f3"
LAND = "#c9c2b0"
PALETTE = ["#4b0fa6", "#1a1ae6", "#1f5fd6", "#1d8fb5", "#18ab86", "#2ec43a", "#93e05a", "#f2f21e", "#ff0000"]


def _fmt(x: float) -> str:
    return f"{x:.3g}".replace(".", ",")


def _load_writer():
    spec = importlib.util.spec_from_file_location("peta_tss_maksimum", Path(__file__).with_name("peta_tss_maksimum.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_geotiffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.2, 1.1, 2.2, 3.3, 4.4, 5.6, 6.7, 7.8, 8.9])
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), required=True)
    ap.add_argument("--circles", type=float, nargs="*", default=[500.0, 1000.0, 2000.0])
    ap.add_argument("--section-half-length", type=float, default=2500.0, help="Setengah panjang penampang (m)")
    ap.add_argument("--zoom", type=float, default=3500.0, help="Setengah lebar peta di sekitar sumber (m); 0 = seluruh domain")
    tambah_argumen_utm(ap)
    ap.add_argument("--title", default=None, help="Judul (bawaan: Sebaran <param>)")
    ap.add_argument("--param", default="TSS", help="Nama parameter di label, mis. BOD")
    ap.add_argument("--background", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--prefix", type=Path, required=True)
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--blocky", action="store_true", help="Gambar per sel grid (bawaan: halus, interpolasi bilinear)")
    ap.add_argument("--upsample", type=int, default=4, help="Faktor penghalusan bilinear untuk peta")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)
    args.title = args.title or f"Sebaran {args.param}"

    d3 = xr.open_dataset(args.run_dir / "tss3d.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = d3["lon"].values, d3["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    n = d3.sizes["layer"]
    land = dom["mask"].values == 0
    h = np.nan_to_num(d3["depth"].values)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{args.utm_epsg}", always_xy=True)
    x, y = tr.transform(*np.meshgrid(lon, lat))
    xs, ys = tr.transform(*args.source)
    levels = sorted(args.levels)
    cmap = ListedColormap(PALETTE if len(levels) == len(PALETTE) else
                          [matplotlib.colors.to_hex(ListedColormap(PALETTE)(i / (len(levels) - 1))) for i in range(len(levels))])
    norm = BoundaryNorm(levels + [levels[-1] * 1e6], cmap.N)
    labels = [f"{_fmt(a)} - {_fmt(b)}" for a, b in zip(levels[:-1], levels[1:])] + [f"Above {_fmt(levels[-1])}"]
    handles = [Patch(color=cmap(i), label=lb) for i, lb in enumerate(labels)][::-1]
    handles.append(Patch(color=BACKGROUND, label=f"Below {_fmt(levels[0])}", ec="0.6"))
    cmax = np.nan_to_num(d3["tss_max"].values)
    mid = n // 2 - (1 if n % 2 == 0 else 0)
    pick = {"dasar": 0, "tengah": mid, "permukaan": n - 1}

    # sumbu sebaran dari PCA
    sel = cmax[0] >= levels[0]
    if sel.sum() > 3:
        w = cmax[0][sel]
        px, py = x[sel] - xs, y[sel] - ys
        cov = np.cov(np.vstack([px, py]), aweights=w)
        ev, evec = np.linalg.eigh(cov)
        ux, uy = evec[:, -1]
    else:
        ux, uy = 1.0, 0.0
    if ux < 0:
        ux, uy = -ux, -uy
    L = args.section_half_length
    dist = np.arange(-L, L + 1, 25.0)
    lx, ly = xs + dist * ux, ys + dist * uy
    inv = Transformer.from_crs(f"EPSG:{args.utm_epsg}", "EPSG:4326", always_xy=True)
    llon, llat = inv.transform(lx, ly)
    ii = np.clip(np.round((llon - lon[0]) / (lon[1] - lon[0])).astype(int), 0, len(lon) - 1)
    jj = np.clip(np.round((llat - lat[0]) / (lat[1] - lat[0])).astype(int), 0, len(lat) - 1)
    inside = (llon >= lon[0]) & (llon <= lon[-1]) & (llat >= lat[0]) & (llat <= lat[-1])
    fi = (llon - lon[0]) / (lon[1] - lon[0])
    fj = (llat - lat[0]) / (lat[1] - lat[0])
    from scipy.ndimage import map_coordinates

    def along(field2d):
        """Ambil nilai sepanjang garis penampang (bilinear, atau sel terdekat bila --blocky)."""
        if args.blocky:
            return field2d[jj, ii]
        return map_coordinates(field2d, [fj, fi], order=1, mode="nearest")

    hs = np.where(inside & (along((~land).astype(float)) > 0.5), along(h), 0.0)
    zf = (np.arange(n + 1) / n)[:, None] * hs[None, :] - hs[None, :]  # tepi lapisan (m, negatif ke bawah)
    distf = np.concatenate([dist - 12.5, [dist[-1] + 12.5]])
    zf = np.concatenate([zf, zf[:, -1:]], axis=1)
    xf = np.broadcast_to(distf, zf.shape)
    hmax = float(hs.max()) if hs.max() > 0 else 10.0

    up = max(1, args.upsample)
    if not args.blocky and up > 1:
        from scipy.ndimage import zoom

        xu, yu = zoom(x, up, order=1), zoom(y, up, order=1)
        landu = zoom(land.astype(float), up, order=1)
    else:
        xu, yu, landu = x, y, land.astype(float)
    bounds = levels + [max(levels[-1] * 1e6, 1e9)]

    def smooth(c):
        c = np.where(land, 0.0, np.nan_to_num(c))
        return zoom(c, up, order=1) if (not args.blocky and up > 1) else c

    def plan(ax, c, title, legend=True):
        ax.set_facecolor(BACKGROUND)
        if args.blocky:
            ax.pcolormesh(x, y, np.where((c >= levels[0]) & ~land, c, np.nan), cmap=cmap, norm=norm, shading="auto")
            ax.pcolormesh(x, y, np.where(land, 1.0, np.nan), cmap=ListedColormap([LAND]), shading="auto")
        else:
            ax.contourf(xu, yu, smooth(c), levels=bounds, cmap=cmap, norm=norm)
            ax.contourf(xu, yu, landu, levels=[0.5, 2.0], colors=[LAND])
        th = np.linspace(0, 2 * np.pi, 361)
        for r in args.circles:
            ax.plot(xs + r * np.cos(th), ys + r * np.sin(th), "k--", lw=0.7)
            ax.text(xs + r * np.cos(np.deg2rad(-60)), ys + r * np.sin(np.deg2rad(-60)),
                    f"{r / 1000:g} km" if r >= 1000 else f"{r:g} m", fontsize=7, rotation=30,
                    ha="center", va="center", bbox=dict(fc=BACKGROUND, ec="none", pad=0.4))
        ax.plot(lx[inside], ly[inside], color="k", lw=1.0)
        ax.plot(xs, ys, marker="+", color="k", ms=7, mew=1.0)
        if args.zoom > 0:
            ax.set_xlim(max(x.min(), xs - args.zoom), min(x.max(), xs + args.zoom))
            ax.set_ylim(max(y.min(), ys - args.zoom), min(y.max(), ys + args.zoom))
        else:
            ax.set_xlim(x.min(), x.max())
            ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        ax.grid(True, color="#3060ff", ls="--", lw=0.5)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9)
        if legend:
            ax.legend(handles=handles, title=f"Kenaikan {args.param} (mg/L)", loc="center left", bbox_to_anchor=(1.01, 0.5),
                      fontsize=7, title_fontsize=7)

    def section(ax, c3, title):
        vals = np.where(inside[None, :] & (hs[None, :] > 0), np.stack([along(np.nan_to_num(c)) for c in c3]), np.nan)
        ax.set_facecolor(BACKGROUND)
        if args.blocky:
            ax.pcolormesh(xf, zf, np.where(vals >= levels[0], vals, np.nan), cmap=cmap, norm=norm, shading="flat")
        else:
            v = np.nan_to_num(vals)
            vv = np.vstack([v[:1], v, v[-1:]])  # nilai di dasar dan permukaan = lapisan terdekat
            sig = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
            zc = sig[:, None] * hs[None, :] - hs[None, :]
            ax.contourf(np.broadcast_to(dist, zc.shape), zc, vv, levels=bounds, cmap=cmap, norm=norm)
        ax.fill_between(dist, -hs, -hmax * 1.15, color="#8a7f6a", step=("mid" if args.blocky else None))
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_xlim(-L, L)
        ax.set_ylim(-hmax * 1.1, 0.5)
        ax.set_xlabel(f"Jarak dari sumber sepanjang sumbu sebaran (m); arah +: {np.degrees(np.arctan2(ux, uy)) % 360:.0f}° dari utara",
                      fontsize=8)
        ax.set_ylabel("Kedalaman (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#3060ff", ls="--", lw=0.5)
        ax.set_title(title, fontsize=9)

    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    times = pd.to_datetime(d3["time"].values).round("h")
    period = f"{(times[0] + lokal):%d %b %Y %H:%M} – {(times[-1] + lokal):%d %b %Y %H:%M} {args.tz}"
    rona = f"; rona {_fmt(args.background)} mg/L tidak termasuk" if args.background else ""

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (nm, k) in zip(axs, pick.items()):
        plan(ax, cmax[k], f"Lapisan {nm} (lapisan {k + 1} dari {n}); maks {_fmt(float(cmax[k].max()))} mg/L",
             legend=(nm == "permukaan"))
    fig.suptitle(f"{args.title}\n{args.param} maksimum per lapisan, {period}{rona}", fontsize=10)
    fig.savefig(f"{args.prefix}peta_tss3d_maksimum.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    section(ax, cmax, f"{args.title}: penampang vertikal {args.param} maksimum ({period})")
    ax.legend(handles=handles, title=f"Kenaikan {args.param} (mg/L)", loc="center left", bbox_to_anchor=(1.01, 0.5),
              fontsize=7, title_fontsize=7)
    fig.savefig(f"{args.prefix}penampang_tss3d_maksimum.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    writer = _load_writer()
    sea = ~land
    for nm, k in pick.items():
        writer(cmax[k], sea, lon, lat, Path(f"{args.prefix}tss3d_kenaikan_maks_{nm}"), args.utm_epsg, 50.0,
               f"Kenaikan {args.param} lapisan {nm}")
        if args.background:
            writer(cmax[k] + args.background, sea, lon, lat, Path(f"{args.prefix}tss3d_total_maks_{nm}"),
                   args.utm_epsg, 50.0, f"{args.param} total lapisan {nm} (rona {args.background:g} mg/L +)")

    if args.no_gif:
        return
    frames = []
    for i in range(d3.sizes["time"]):
        c3 = np.nan_to_num(d3["tss"].isel(time=i).values)
        fig = plt.figure(figsize=(9.5, 10.5))
        ax1 = fig.add_axes([0.08, 0.36, 0.7, 0.58])
        ax2 = fig.add_axes([0.08, 0.05, 0.7, 0.24])
        plan(ax1, c3[0], f"{args.title}\n{(times[i] + lokal):%d %b %Y %H:%M} {args.tz}; lapisan dasar, maks "
                         f"{_fmt(float(c3[0].max()))} mg/L{rona}")
        section(ax2, c3, "Penampang vertikal sepanjang garis hitam")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=72)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))
    imageio.mimsave(f"{args.prefix}tss3d_animasi.gif", frames, duration=1000 / args.fps, loop=0)
    print(f"{len(frames)} bingkai -> {args.prefix}tss3d_animasi.gif")


if __name__ == "__main__":
    main()
