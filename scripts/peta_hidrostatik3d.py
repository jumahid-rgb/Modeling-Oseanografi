"""Peta per lapisan, penampang melintang dan GIF air bekas uji hidrostatik dari run 3D (lapisan sigma).

Masukan: folder keluaran ``scripts/run_tss3d.py`` berisi ``tss3d.nc`` (tracer = persen air buangan per
lapisan) dan ``domain.nc``. Parameter kimia dihitung dengan :mod:`oseanid.hidrostatik` (sama dengan
``peta_hidrostatik.py``). Tidak menulis GeoTIFF.

Keluaran per parameter (fluorescein, bisulfit, defisit_do, penurunan_ph) di ``--prefix``:

* ``peta3d_<param>_maksimum.png``: maksimum lapisan permukaan, tengah, dasar;
* ``penampang3d_<param>_maksimum.png``: penampang melintang (vertikal) maksimum sepanjang sumbu sebaran;
* ``animasi3d_<param>.gif`` (parameter di ``--gif``): peta lapisan permukaan + penampang tiap rekaman.

Contoh::

    python scripts/peta_hidrostatik3d.py output/hidrostatik3d/barat --temp 28.45 \
        --source 107.73215 -5.91398 --title "Musim Barat (Januari 2026)" --prefix plots/hidrostatik3d/barat_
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
from scipy.ndimage import map_coordinates, zoom

from lokasi import epsg_utm_grid, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu
from oseanid.hidrostatik import Hydrotest

BACKGROUND = "#bff3f3"
LAND = "#c9c2b0"
PALETTE = ["#4b0fa6", "#1a1ae6", "#1f5fd6", "#1d8fb5", "#18ab86", "#2ec43a", "#93e05a", "#f2f21e", "#ff0000"]


# Kelas 3D: batas bawah sama dengan peta 2D (permintaan pengguna), batas atas lebih tinggi karena
# konsentrasi lapisan permukaan sekitar 10 kali rata-rata kedalaman.
LEVELS3D = {
    "fluorescein": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 1.5e-2, 2e-2],
    "bisulfit": [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.15, 0.2],
    "defisit_do": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3e-2],
    "penurunan_ph": [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3],
}


def _load_2d():
    spec = importlib.util.spec_from_file_location("peta_hidrostatik", Path(__file__).with_name("peta_hidrostatik.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fmt(x: float) -> str:
    return f"{x:.3g}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--salinity", type=float, default=32.5)
    ap.add_argument("--ph-ambient", type=float, default=8.1)
    ap.add_argument("--bisulfite", type=float, default=500.0, help="Dosis NaHSO3 di air uji (mg/L)")
    ap.add_argument("--dye", type=float, default=50.0, help="Dosis fluorescein di air uji (mg/L)")
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), required=True)
    ap.add_argument("--circles", type=float, nargs="*", default=[500.0, 1000.0, 2000.0])
    ap.add_argument("--section-half-length", type=float, default=5000.0, help="Setengah panjang penampang (m)")
    ap.add_argument("--zoom", type=float, default=0.0, help="Setengah lebar peta (m); 0 = seluruh domain")
    ap.add_argument("--upsample", type=int, default=4)
    tambah_argumen_utm(ap)
    ap.add_argument("--title", default="")
    ap.add_argument("--prefix", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--gif", nargs="*", default=["fluorescein", "defisit_do"])
    ap.add_argument("--after-hours", type=float, nargs="*", default=[],
                    help="Buat panel flushing (peta permukaan + penampang) pada jam-jam setelah buangan berakhir")
    ap.add_argument("--end-hours", type=float, default=24.0, help="Akhir buangan, jam sejak awal simulasi")
    ap.add_argument("--flush-param", default="fluorescein")
    ap.add_argument("--only-flushing", action="store_true", help="Hanya buat panel flushing")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)

    m2 = _load_2d()
    LEVELS, NAMES = LEVELS3D, m2.NAMES
    chem = Hydrotest(bisulfite_dose=args.bisulfite, dye_dose=args.dye, temp_c=args.temp,
                     salinity=args.salinity, ph_ambient=args.ph_ambient)

    def fields(p: np.ndarray) -> dict[str, np.ndarray]:
        f = np.nan_to_num(p) / 100.0
        m = chem.mix(f)
        return {"fluorescein": m["fluorescein"], "bisulfit": m["bisulfit_awal"], "defisit_do": m["defisit_do"],
                "penurunan_ph": chem.ph_ambient - chem.ph(f)}

    d3 = xr.open_dataset(args.run_dir / "tss3d.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = d3["lon"].values, d3["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    n = d3.sizes["layer"]
    land = dom["mask"].values == 0
    h = np.nan_to_num(d3["depth"].values) if "depth" in d3 else np.nan_to_num(dom["depth"].values)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{args.utm_epsg}", always_xy=True)
    x, y = tr.transform(*np.meshgrid(lon, lat))
    xs, ys = tr.transform(*args.source)
    pmax = np.nan_to_num(d3["tss_max"].values)  # persen, (layer, lat, lon)
    fmax = fields(pmax)  # monoton terhadap f
    mid = n // 2 - (1 if n % 2 == 0 else 0)
    pick = {"permukaan": n - 1, "tengah": mid, "dasar": 0}

    # sumbu sebaran: arah utama (PCA) persen air buangan maksimum lapisan permukaan
    ref = pmax[n - 1]
    sel = ref >= ref.max() * 1e-3
    if sel.sum() > 3:
        px, py = x[sel] - xs, y[sel] - ys
        ev, evec = np.linalg.eigh(np.cov(np.vstack([px, py]), aweights=ref[sel]))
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
    inside = (llon >= lon[0]) & (llon <= lon[-1]) & (llat >= lat[0]) & (llat <= lat[-1])
    fi = (llon - lon[0]) / (lon[1] - lon[0])
    fj = (llat - lat[0]) / (lat[1] - lat[0])

    def along(field2d):
        return map_coordinates(field2d, [fj, fi], order=1, mode="nearest")

    hs = np.where(inside & (along((~land).astype(float)) > 0.5), along(h), 0.0)
    hmax = float(hs.max()) if hs.max() > 0 else 10.0
    up = max(1, args.upsample)
    xu, yu = zoom(x, up, order=1), zoom(y, up, order=1)
    landu = zoom(land.astype(float), up, order=1)

    def style(key):
        levels = LEVELS[key]
        cmap = ListedColormap(PALETTE)
        bounds = levels + [levels[-1] * 1e6]
        norm = BoundaryNorm(bounds, cmap.N)
        labels = [f"{_fmt(a)} - {_fmt(b)}" for a, b in zip(levels[:-1], levels[1:])] + [f"Di atas {_fmt(levels[-1])}"]
        handles = [Patch(color=c, label=lb) for c, lb in zip(PALETTE[::-1], labels[::-1])]
        handles.append(Patch(color=BACKGROUND, label=f"Di bawah {_fmt(levels[0])}", ec="0.6"))
        return levels, bounds, cmap, norm, handles

    def plan(ax, c, key, title, legend=True):
        levels, bounds, cmap, norm, handles = style(key)
        ax.set_facecolor(BACKGROUND)
        cu = zoom(np.where(land, 0.0, np.nan_to_num(c)), up, order=1)
        if cu.max() >= levels[0]:
            ax.contourf(xu, yu, cu, levels=bounds, cmap=cmap, norm=norm)
        if landu.max() > 0.5:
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
            name, unit = NAMES[key]
            ax.legend(handles=handles, title=f"{name}\n({unit})", loc="center left", bbox_to_anchor=(1.01, 0.5),
                      fontsize=7, title_fontsize=7)

    def section(ax, c3, key, title, legend=False):
        levels, bounds, cmap, norm, handles = style(key)
        vals = np.where(inside[None, :] & (hs[None, :] > 0), np.stack([along(np.nan_to_num(c)) for c in c3]), 0.0)
        ax.set_facecolor(BACKGROUND)
        vv = np.vstack([vals[:1], vals, vals[-1:]])
        sig = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
        zc = sig[:, None] * hs[None, :] - hs[None, :]
        if vv.max() >= levels[0]:
            ax.contourf(np.broadcast_to(dist, zc.shape), zc, vv, levels=bounds, cmap=cmap, norm=norm)
        ax.fill_between(dist, -hs, -hmax * 1.15, color="#8a7f6a")
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_xlim(-L, L)
        ax.set_ylim(-hmax * 1.1, 0.5)
        ax.set_xlabel(f"Jarak dari titik buangan sepanjang garis hitam (m); arah +: "
                      f"{np.degrees(np.arctan2(ux, uy)) % 360:.0f}° dari utara", fontsize=8)
        ax.set_ylabel("Kedalaman (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#3060ff", ls="--", lw=0.5)
        ax.set_title(title, fontsize=9)
        if legend:
            name, unit = NAMES[key]
            ax.legend(handles=handles, title=f"{name}\n({unit})", loc="center left", bbox_to_anchor=(1.01, 0.5),
                      fontsize=7, title_fontsize=7)

    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    times = pd.to_datetime(d3["time"].values).round("h")
    period = f"{(times[0] + lokal):%d %b %Y %H:%M} – {(times[-1] + lokal):%d %b %Y %H:%M} {args.tz}"
    if args.after_hours:
        key = args.flush_param
        name, unit = NAMES[key]
        hrs = np.asarray((times - times[0]) / pd.Timedelta(hours=1), dtype=float)
        k = len(args.after_hours)
        fig = plt.figure(figsize=(15, 4.6 * k))
        letters = "abcdefghij"
        for r, ah in enumerate(args.after_hours):
            i = int(np.argmin(np.abs(hrs - (args.end_hours + ah))))
            c3 = fields(d3["tss"].isel(time=i).values)[key]
            top = 1 - (r + 0.1) / k
            ax1 = fig.add_axes([0.03, top - 0.8 / k, 0.33, 0.8 / k])
            ax2 = fig.add_axes([0.42, top - 0.68 / k, 0.44, 0.5 / k])
            lab = f"{ah:g} jam" if ah >= 1 else f"{ah * 60:g} menit"
            plan(ax1, c3[n - 1], key, f"({letters[r]}) {lab} setelah pembuangan berakhir, "
                                      f"{(times[i] + lokal):%d %b %Y %H:%M} {args.tz}\nlapisan permukaan, maks "
                                      f"{_fmt(float(c3[n - 1].max()))} {unit}", legend=False)
            section(ax2, c3, key, f"({letters[r]}) Penampang melintang sepanjang garis hitam; maks seluruh lapisan "
                                  f"{_fmt(float(c3.max()))} {unit}", legend=True)
        fig.suptitle(f"{name}: kondisi setelah pembuangan berakhir, {args.title}", fontsize=12, y=1 + 0.25 / k)
        out = f"{args.prefix}flushing3d_{key}.png"
        fig.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Disimpan ke {out}")
        if args.only_flushing:
            return

    summary = {}
    for key, c3 in fmax.items():
        name, unit = NAMES[key]
        fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
        for ax, (nm, k) in zip(axs, pick.items()):
            plan(ax, c3[k], key, f"Lapisan {nm} (lapisan {k + 1} dari {n}); maks {_fmt(float(c3[k].max()))} {unit}",
                 legend=(nm == "dasar"))
            summary[f"{key}_maks_{nm}"] = float(c3[k].max())
        fig.suptitle(f"{name} maksimum per lapisan, {args.title}\n{period}", fontsize=10)
        fig.savefig(f"{args.prefix}peta3d_{key}_maksimum.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 4.2))
        section(ax, c3, key, f"{name} maksimum, penampang melintang, {args.title} ({period})", legend=True)
        fig.savefig(f"{args.prefix}penampang3d_{key}_maksimum.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    do_min = chem.do_ambient - fmax["defisit_do"]
    ph_min = chem.ph_ambient - fmax["penurunan_ph"]
    summary.update({
        "persen_air_buangan_maks": float(pmax.max()),
        "pengenceran_minimum_kali": float(100.0 / pmax.max()) if pmax.max() > 0 else np.inf,
        "DO_jenuh_mg_L": round(chem.do_ambient, 3),
        "DO_minimum_mg_L": float(do_min.min()),
        "pH_minimum": float(ph_min.min()),
        "sel_DO_lt_5": int((do_min < 5).sum()),
        "sel_pH_lt_7": int((ph_min < 7).sum()),
    })
    pd.Series(summary).to_csv(f"{args.prefix}ringkasan3d.csv", header=["nilai"])
    for k, v in summary.items():
        print(f"{k}: {v}")

    for key in args.gif:
        name, unit = NAMES[key]
        frames = []
        for i in range(d3.sizes["time"]):
            c3 = fields(d3["tss"].isel(time=i).values)[key]
            fig = plt.figure(figsize=(9.5, 10.5))
            ax1 = fig.add_axes([0.08, 0.36, 0.7, 0.58])
            ax2 = fig.add_axes([0.08, 0.05, 0.7, 0.24])
            plan(ax1, c3[n - 1], key, f"{name}, {args.title}\n{(times[i] + lokal):%d %b %Y %H:%M} {args.tz}; lapisan permukaan, "
                                      f"maks {_fmt(float(c3[n - 1].max()))} {unit}")
            section(ax2, c3, key, "Penampang melintang sepanjang garis hitam")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=72)
            plt.close(fig)
            buf.seek(0)
            frames.append(imageio.imread(buf))
        out = f"{args.prefix}animasi3d_{key}.gif"
        imageio.mimsave(out, frames, duration=1000 / args.fps, loop=0)
        print(f"{len(frames)} bingkai -> {out}")


if __name__ == "__main__":
    main()
