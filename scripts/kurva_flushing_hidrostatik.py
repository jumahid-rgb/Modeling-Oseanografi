"""Kurva flushing air bekas uji hidrostatik: konsentrasi maksimum terhadap jam setelah pembuangan berakhir.

Memakai ``tss3d.nc`` satu atau beberapa run 3D per musim (mis. run rekaman per jam untuk 72 jam
pertama dan run 7 hari rekaman 3 jam); bila waktu tumpang tindih, run pertama dipakai. Waktu
flushing = jam setelah buangan berakhir sampai maksimum di seluruh lapisan turun di bawah ambang
dan tidak naik lagi.

Contoh::

    python scripts/kurva_flushing_hidrostatik.py --runs output/hidrostatik3d_jam output/hidrostatik3d \
        --end-hours 24 --threshold 1e-4 --out plots/hidrostatik3d/kurva_flushing.png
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

SEASONS = {"barat": "Musim Barat (Jan)", "peralihan1": "Peralihan I (Apr)", "timur": "Musim Timur (Agu)",
           "peralihan2": "Peralihan II (Nov)"}


def kasus(teks: str) -> tuple[str, str]:
    """Argumen ``FOLDER=LABEL``, mis. ``barat=Musim Barat (Des)``."""
    nama, _, label = teks.partition("=")
    return nama, label or nama


def series(dirs: list[Path], season: str, dye: float) -> pd.DataFrame:
    parts = []
    for d in dirs:
        f = d / season / "tss3d.nc"
        if not f.exists():
            continue
        ds = xr.open_dataset(f)
        c = ds["tss"].values / 100.0 * dye  # fluorescein mg/L
        nt = c.shape[0]
        parts.append(pd.DataFrame({
            "time": pd.to_datetime(ds["time"].values),
            "maks_semua_lapisan": np.nanmax(c.reshape(nt, -1), axis=1),
            "maks_permukaan": np.nanmax(c[:, -1].reshape(nt, -1), axis=1),
            "maks_dasar": np.nanmax(c[:, 0].reshape(nt, -1), axis=1),
        }))
    if not parts:
        raise SystemExit(f"tss3d.nc untuk '{season}' tidak ditemukan di {', '.join(map(str, dirs))}; atur --cases")
    df = pd.concat(parts).drop_duplicates("time", keep="first").sort_values("time").reset_index(drop=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--cases", type=kasus, nargs="+", default=list(SEASONS.items()), metavar="FOLDER=LABEL",
                    help="Subfolder run dan labelnya (bawaan: empat musim Laut Jawa)")
    ap.add_argument("--end-hours", type=float, default=24.0)
    ap.add_argument("--threshold", type=float, default=1e-4, help="Ambang fluorescein (mg/L)")
    ap.add_argument("--dye", type=float, default=50.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    rows = []
    warna = ["tab:blue", "tab:green", "tab:red", "tab:purple", "tab:orange", "tab:brown", "tab:cyan", "tab:olive"]
    for i, (s, label) in enumerate(args.cases):
        color = warna[i % len(warna)]
        df = series(args.runs, s, args.dye)
        h = (df["time"] - df["time"].iloc[0]) / pd.Timedelta(hours=1) - args.end_hours
        y = df["maks_semua_lapisan"].to_numpy()
        after = h.to_numpy() >= 0
        above = np.where(after & (y >= args.threshold))[0]
        flush = float(h.iloc[above[-1] + 1]) if len(above) and above[-1] + 1 < len(h) else (0.0 if not len(above) else np.nan)
        ax.semilogy(h, y, color=color, label=f"{label}: flushing {flush:.0f} jam" if np.isfinite(flush) else label)
        ax.semilogy(h, df["maks_dasar"], color=color, ls=":", lw=1)
        row = {"musim": label, "waktu_flushing_jam": flush}
        for ah in [0, 1, 3, 6, 12, 24, 48, 72, 120]:
            k = int(np.argmin(np.abs(h.to_numpy() - ah)))
            if abs(h.iloc[k] - ah) <= 1.5:
                row[f"maks_+{ah}j_mg_L"] = float(y[k])
        rows.append(row)
    ax.axhline(args.threshold, color="k", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[1], args.threshold * 1.15, f"ambang {args.threshold:g} mg/L ", ha="right", fontsize=8)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.text(0.5, ax.get_ylim()[1] if False else 0.03, " buangan berakhir", fontsize=8, color="0.3")
    ax.set_ylim(1e-6, 0.1)
    ax.set_xlim(-args.end_hours, None)
    ax.set_xlabel("Jam setelah pembuangan berakhir (negatif = selama pembuangan)")
    ax.set_ylabel("Fluorescein maksimum (mg/L)")
    ax.set_title("Flushing air bekas uji hidrostatik (model 3D): garis penuh = maksimum seluruh lapisan, "
                 "titik-titik = lapisan dasar", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    tab = pd.DataFrame(rows)
    tab.to_csv(args.out.with_suffix(".csv"), index=False)
    print(tab.to_string())


if __name__ == "__main__":
    main()
