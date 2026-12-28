"""Peta, GIF, GeoTIFF dan ringkasan air bekas uji hidrostatik dari keluaran tracer konservatif.

Masukan: folder run nested berisi ``tss.nc`` (tracer = persen air buangan, 100 = air buangan murni)
dan ``domain.nc``. Parameter kimia dihitung dengan :mod:`oseanid.hidrostatik`:

* fluorescein (mg/L), konservatif;
* bisulfit residual sebelum bereaksi dengan O2 laut (mg/L NaHSO3), batas atas;
* defisit DO (mg/L) dan DO minimum, reaksi seketika tanpa reaerasi;
* penurunan pH dan pH minimum (sistem karbonat, PyCO2SYS).

Peta digambar halus (interpolasi bilinear); GeoTIFF memakai nilai asli per sel.

Contoh::

    python scripts/peta_hidrostatik.py output/hidrostatik/barat/nested --temp 28.45 \
        --source 107.73215 -5.91398 --title "Musim Barat (Januari)" --prefix plots/hidrostatik/barat_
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
from scipy.ndimage import zoom

from lokasi import epsg_utm_grid, nama_utm, selisih_utc, tambah_argumen_utm, tambah_argumen_waktu
from oseanid.hidrostatik import Hydrotest

BACKGROUND = "#bff3f3"
LAND = "#c9c2b0"
PALETTE = ["#4b0fa6", "#1a1ae6", "#1f5fd6", "#1d8fb5", "#18ab86", "#2ec43a", "#93e05a", "#f2f21e", "#ff0000"]

# Kelas bawaan (sama untuk semua musim agar bisa dibandingkan)
LEVELS = {
    "fluorescein": [1e-4, 2e-4, 3e-4, 5e-4, 7.5e-4, 1e-3, 1.5e-3, 2e-3, 2.5e-3],
    "bisulfit": [1e-3, 2e-3, 3e-3, 5e-3, 7.5e-3, 1e-2, 1.5e-2, 2e-2, 2.5e-2],
    "defisit_do": [1e-4, 2e-4, 3e-4, 5e-4, 7.5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3],
    "penurunan_ph": [1e-5, 2e-5, 3e-5, 5e-5, 7.5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4],
}
NAMES = {
    "fluorescein": ("Fluorescein", "mg/L"),
    "bisulfit": ("Bisulfit residual (NaHSO3, sebelum bereaksi)", "mg/L"),
    "defisit_do": ("Defisit oksigen terlarut", "mg/L"),
    "penurunan_ph": ("Penurunan pH", "unit pH"),
}


def _fmt(x: float) -> str:
    return f"{x:.3g}".replace(".", ",")


def _load_geotiff_writer():
    spec = importlib.util.spec_from_file_location("peta_tss_maksimum", Path(__file__).with_name("peta_tss_maksimum.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_geotiffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--temp", type=float, required=True, help="Suhu air laut (C), mis. SST ERA5 bulan itu")
    ap.add_argument("--salinity", type=float, default=32.5)
    ap.add_argument("--ph-ambient", type=float, default=8.1)
    ap.add_argument("--bisulfite", type=float, default=500.0, help="Dosis NaHSO3 di air uji (mg/L)")
    ap.add_argument("--dye", type=float, default=50.0, help="Dosis fluorescein di air uji (mg/L)")
    ap.add_argument("--source", type=float, nargs=2, metavar=("LON", "LAT"), required=True)
    ap.add_argument("--circles", type=float, nargs="*", default=[500.0, 1000.0, 2000.0])
    ap.add_argument("--zoom", type=float, default=0.0, help="Setengah lebar peta di sekitar sumber (m); 0 = seluruh domain")
    ap.add_argument("--upsample", type=int, default=4)
    tambah_argumen_utm(ap)
    ap.add_argument("--title", default="")
    ap.add_argument("--prefix", type=Path, required=True, help="Awalan jalur keluaran, mis. plots/hidrostatik/barat_")
    ap.add_argument("--step-hours", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--gif", nargs="*", default=["fluorescein", "defisit_do"], help="Parameter yang dibuat GIF")
    ap.add_argument("--gif-hours", type=float, default=0.0, help="Batasi GIF ke N jam pertama (0 = semua)")
    ap.add_argument("--no-tif", action="store_true", help="Jangan tulis GeoTIFF")
    tambah_argumen_waktu(ap)
    args = ap.parse_args()
    lokal = selisih_utc(args.tz)

    chem = Hydrotest(bisulfite_dose=args.bisulfite, dye_dose=args.dye, temp_c=args.temp,
                     salinity=args.salinity, ph_ambient=args.ph_ambient)
    ds = xr.open_dataset(args.run_dir / "tss.nc")
    dom = xr.open_dataset(args.run_dir / "domain.nc")
    lon, lat = ds["lon"].values, ds["lat"].values
    args.utm_epsg = epsg_utm_grid(args.utm_epsg, lon, lat)
    sea = dom["mask"].values.astype(bool)
    land = ~sea
    times = pd.to_datetime(ds["time"].values).round("min")
    pct = ds["tss"].values  # persen air buangan
    cell_area = float(np.nanmean(dom["cell_area"].values))

    def fields(p: np.ndarray) -> dict[str, np.ndarray]:
        f = np.nan_to_num(p) / 100.0
        m = chem.mix(f)
        return {
            "fluorescein": m["fluorescein"],
            "bisulfit": m["bisulfit_awal"],
            "defisit_do": m["defisit_do"],
            "penurunan_ph": chem.ph_ambient - chem.ph(f),
        }

    pmax = np.nanmax(pct, axis=0)
    fmax = fields(pmax)  # semua parameter monoton terhadap f, jadi maksimum per sel = dari f maksimum

    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{args.utm_epsg}", always_xy=True)
    lon2, lat2 = np.meshgrid(lon, lat)
    x, y = tr.transform(lon2, lat2)
    xs, ys = tr.transform(*args.source)
    up = max(1, args.upsample)
    xu, yu = zoom(x, up, order=1), zoom(y, up, order=1)
    landu = zoom(land.astype(float), up, order=1)

    def draw(c: np.ndarray, key: str, title: str):
        levels = LEVELS[key]
        name, unit = NAMES[key]
        colors = PALETTE
        cmap = ListedColormap(colors)
        bounds = levels + [levels[-1] * 1e6]
        norm = BoundaryNorm(bounds, cmap.N)
        labels = [f"{_fmt(a)} - {_fmt(b)}" for a, b in zip(levels[:-1], levels[1:])] + [f"Di atas {_fmt(levels[-1])}"]
        handles = [Patch(color=co, label=lb) for co, lb in zip(colors[::-1], labels[::-1])]
        handles.append(Patch(color=BACKGROUND, label=f"Di bawah {_fmt(levels[0])}", ec="0.6"))
        fig, ax = plt.subplots(figsize=(9.5, 7.6))
        ax.set_facecolor(BACKGROUND)
        cu = zoom(np.where(land, 0.0, np.nan_to_num(c)), up, order=1)
        if np.nanmax(cu) >= levels[0]:
            ax.contourf(xu, yu, cu, levels=bounds, cmap=cmap, norm=norm)
        if landu.max() > 0.5:
            ax.contourf(xu, yu, landu, levels=[0.5, 2.0], colors=[LAND])
        th = np.linspace(0, 2 * np.pi, 361)
        for r in args.circles:
            ax.plot(xs + r * np.cos(th), ys + r * np.sin(th), "k--", lw=0.8)
            lab = f"{r / 1000:g} km" if r >= 1000 else f"{r:g} m"
            ax.text(xs + r * np.cos(np.deg2rad(-60)), ys + r * np.sin(np.deg2rad(-60)), lab, fontsize=8,
                    rotation=30, ha="center", va="center", bbox=dict(fc=BACKGROUND, ec="none", pad=0.5))
        ax.plot(xs, ys, marker="+", color="k", ms=7, mew=1.0)
        if args.zoom > 0:
            ax.set_xlim(xs - args.zoom, xs + args.zoom)
            ax.set_ylim(ys - args.zoom, ys + args.zoom)
        else:
            ax.set_xlim(x.min(), x.max())
            ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        ax.grid(True, color="#3060ff", ls="--", lw=0.6)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set_xlabel(f"[m]  ({nama_utm(args.utm_epsg)})")
        ax.set_ylabel("[m]")
        ax.set_title(title, fontsize=10)
        ax.legend(handles=handles, title=f"{name}\n({unit})", loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=8, title_fontsize=8, frameon=True)
        return fig

    prefix = str(args.prefix)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    period = f"{(times[0] + lokal):%d %b %Y %H:%M} – {(times[-1] + lokal):%d %b %Y %H:%M} {args.tz}"
    write_geotiffs = _load_geotiff_writer()

    for key, c in fmax.items():
        name, unit = NAMES[key]
        fig = draw(c, key, f"{name} maksimum, {args.title}\n{period}; tertinggi {_fmt(float(c[sea].max()))} {unit}")
        out = Path(f"{prefix}peta_{key}_maksimum.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        if not args.no_tif:
            write_geotiffs(c, sea, lon, lat, Path(f"{prefix}{key}_maksimum"), args.utm_epsg, 50.0, name, unit,
                           f"{name} maksimum per sel selama simulasi akibat buangan air uji hidrostatik ({unit})")
    # nilai absolut terburuk
    do_min = chem.do_ambient - fmax["defisit_do"]
    ph_min = chem.ph_ambient - fmax["penurunan_ph"]
    if not args.no_tif:
        write_geotiffs(do_min, sea, lon, lat, Path(f"{prefix}do_minimum"), args.utm_epsg, 50.0, "DO", "mg/L",
                       f"DO minimum per sel (DO jenuh {chem.do_ambient:.2f} mg/L dikurangi defisit maksimum)")
        write_geotiffs(ph_min, sea, lon, lat, Path(f"{prefix}ph_minimum"), args.utm_epsg, 50.0, "pH", "unit pH",
                       f"pH minimum per sel (pH rona {chem.ph_ambient} dikurangi penurunan maksimum)")
        write_geotiffs(pmax, sea, lon, lat, Path(f"{prefix}persen_air_buangan_maksimum"), args.utm_epsg, 50.0,
                       "Air buangan", "%", "Persen air buangan maksimum per sel (100 = air buangan murni)")

    for key in args.gif:
        minutes = np.round((times - times[0]) / pd.Timedelta(minutes=1)).astype(int)
        step = int(round(args.step_hours * 60))
        last = args.gif_hours * 60 if args.gif_hours > 0 else np.inf
        pick = [i for i in range(len(times)) if minutes[i] % step == 0 and minutes[i] <= last]
        name, unit = NAMES[key]
        frames = []
        for i in pick:
            c = fields(pct[i])[key]
            fig = draw(c, key, f"{name}, {args.title}\n{(times[i] + lokal):%d %b %Y %H:%M} {args.tz}; "
                               f"tertinggi {_fmt(float(c[sea].max()))} {unit}")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
            plt.close(fig)
            buf.seek(0)
            frames.append(imageio.imread(buf))
        h0 = min(f.shape[0] for f in frames)
        w0 = min(f.shape[1] for f in frames)
        out = Path(f"{prefix}animasi_{key}.gif")
        imageio.mimsave(out, [f[:h0, :w0] for f in frames], duration=1000 / args.fps, loop=0)
        print(f"{len(frames)} bingkai -> {out}")

    # ringkasan
    i_pk = int(np.argmax(np.nanmax(pct.reshape(len(times), -1), axis=1)))
    summary = {
        "suhu_C": args.temp,
        "DO_jenuh_mg_L": round(chem.do_ambient, 3),
        "bisulfit_residual_air_buangan_mg_L": round(chem.bisulfite_residual, 1),
        "persen_air_buangan_maks": float(pmax[sea].max()),
        "pengenceran_minimum_kali": float(100.0 / pmax[sea].max()) if pmax[sea].max() > 0 else np.inf,
        f"waktu_puncak_{args.tz}": f"{(times[i_pk] + lokal):%Y-%m-%d %H:%M}",
        "fluorescein_maks_mg_L": float(fmax["fluorescein"][sea].max()),
        "bisulfit_maks_mg_L": float(fmax["bisulfit"][sea].max()),
        "defisit_DO_maks_mg_L": float(fmax["defisit_do"][sea].max()),
        "DO_minimum_mg_L": float(do_min[sea].min()),
        "penurunan_pH_maks": float(fmax["penurunan_ph"][sea].max()),
        "pH_minimum": float(ph_min[sea].min()),
        "luas_DO_lt_5_km2": float((do_min[sea] < 5.0).sum() * cell_area / 1e6),
        "luas_pH_lt_7_km2": float((ph_min[sea] < 7.0).sum() * cell_area / 1e6),
        "luas_fluorescein_gt_1e-4_km2": float((fmax["fluorescein"][sea] > 1e-4).sum() * cell_area / 1e6),
        "luas_fluorescein_gt_1e-3_km2": float((fmax["fluorescein"][sea] > 1e-3).sum() * cell_area / 1e6),
        "fluorescein_akhir_maks_mg_L": float(fields(pct[-1])["fluorescein"][sea].max()),
    }
    pd.Series(summary).to_csv(f"{prefix}ringkasan.csv", header=["nilai"])
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
