"""Kurva DO, pH, bisulfit dan fluorescein terhadap pengenceran air bekas uji hidrostatik.

Menunjukkan pengenceran minimum agar baku mutu biota laut (DO > 5 mg/L, pH 7-8,5) terpenuhi,
lepas dari hasil model sebaran. Contoh::

    python scripts/kurva_pengenceran_hidrostatik.py --temp 29.4 --out plots/hidrostatik/kurva_pengenceran.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oseanid.hidrostatik import Hydrotest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temp", type=float, default=29.4)
    ap.add_argument("--salinity", type=float, default=32.5)
    ap.add_argument("--bisulfite", type=float, default=500.0, help="Dosis NaHSO3 di air uji (mg/L)")
    ap.add_argument("--dye", type=float, default=50.0, help="Dosis fluorescein di air uji (mg/L)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    h = Hydrotest(bisulfite_dose=args.bisulfite, dye_dose=args.dye, temp_c=args.temp, salinity=args.salinity)
    dil = np.logspace(0, 6, 600)  # faktor pengenceran (1 = air buangan murni)
    f = 1.0 / dil
    m = h.mix(f)
    ph = h.ph(f)
    do_lim = dil[np.argmax(m["do"] > 5.0)]
    valid = m["bisulfit_sisa"] <= 0.0  # O2 laut cukup untuk mengoksidasi semua bisulfit
    ox_lim = dil[np.argmax(valid)]

    fig, axs = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    ax = axs[0]
    ax.semilogx(dil, m["do"], color="tab:blue", label="DO (mg/L)")
    ax.axhline(5.0, color="tab:blue", ls=":", lw=1)
    ax.axvline(do_lim, color="tab:blue", ls="--", lw=0.8)
    ax.text(do_lim * 1.15, 1.0, f"DO > 5 mg/L bila\npengenceran > {do_lim:.0f} kali", color="tab:blue", fontsize=8)
    ax.set_ylabel("DO (mg/L)")
    ax2 = ax.twinx()
    # pH hanya digambar bila bisulfit habis teroksidasi; untuk campuran lebih pekat keasaman bisulfit
    # sisa diabaikan model sehingga pH-nya tidak dihitung
    ax2.semilogx(dil[valid], ph[valid], color="tab:red", label="pH")
    ax.axvspan(1, ox_lim, color="0.85", zorder=0)
    ax.text(1.3, 6.0, "bisulfit tersisa;\npH tidak dihitung", fontsize=8, color="0.3")
    ax2.axhline(7.0, color="tab:red", ls=":", lw=1)
    ax2.set_ylabel("pH", color="tab:red")
    ax.set_title(f"Air bekas uji hidrostatik: NaHSO3 {args.bisulfite:g} mg/L, fluorescein {args.dye:g} mg/L; suhu {args.temp:g} C, S {args.salinity:g}\n"
                 f"DO jenuh {h.do_ambient:.2f} mg/L, bisulfit residual air buangan {h.bisulfite_residual:.0f} mg/L", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax = axs[1]
    ax.loglog(dil, m["bisulfit_awal"], label="Bisulfit residual sebelum bereaksi (mg/L)")
    ax.loglog(dil, np.maximum(m["bisulfit_sisa"], 1e-9), label="Bisulfit sisa setelah bereaksi dengan O2 laut (mg/L)")
    ax.loglog(dil, m["fluorescein"], label="Fluorescein (mg/L)")
    ax.loglog(dil, np.maximum(m["defisit_do"], 1e-9), label="Defisit DO (mg/L)")
    ax.set_ylim(1e-5, 1e3)
    ax.set_xlabel("Faktor pengenceran (1 = air buangan murni)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"DO > 5 mg/L bila pengenceran > {do_lim:.1f} kali")
    print(f"Bisulfit habis teroksidasi bila pengenceran > {ox_lim:.1f} kali; pH di sana >= {ph[valid].min():.2f}")
    print(f"Disimpan ke {args.out}")


if __name__ == "__main__":
    main()
