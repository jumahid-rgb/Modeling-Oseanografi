"""Buat berkas angin konstan dari ERA5 rata-rata bulanan (monthly means) untuk satu skenario.

Berkas ERA5 *monthly averaged reanalysis* hanya punya satu nilai per bulan. Untuk skenario
musiman, rata-rata bulan yang dipilih dipakai konstan selama simulasi: berkas keluaran berisi
u10 dan v10 bulan itu pada dua waktu (``--start`` dan ``--end``), sehingga ``Era5Wind`` membaca
angin yang sama di setiap langkah.

Contoh::

    python scripts/angin_bulanan.py Data/era5_bulanan/data_stream-moda_stepType-avgua.nc \
        --month 2026-01 --start 2025-12-31 --end 2026-01-20 --out Data/era5_bulanan/angin_2026-01.nc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path, help="NetCDF ERA5 rata-rata bulanan (u10, v10)")
    ap.add_argument("--month", required=True, help="Bulan yang dipakai, mis. 2026-01")
    ap.add_argument("--start", required=True, help="Waktu awal berkas keluaran (UTC)")
    ap.add_argument("--end", required=True, help="Waktu akhir berkas keluaran (UTC)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ds = xr.open_dataset(args.file)
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    sel = ds[["u10", "v10"]].sel({tname: args.month}).isel({tname: 0}).drop_vars(
        [c for c in ("number", "expver", tname) if c in ds.coords], errors="ignore")
    times = pd.to_datetime([args.start, args.end])
    out = xr.concat([sel, sel], dim=xr.DataArray(times.values, dims="time", name="time"))
    out.attrs["comment"] = f"ERA5 rata-rata bulanan {args.month}, dipakai konstan"
    out.to_netcdf(args.out)
    speed = np.hypot(out.u10, out.v10).isel(time=0)
    print(f"{args.out}: {args.month}, kecepatan rata-rata domain {float(speed.mean()):.2f} m/s")


if __name__ == "__main__":
    main()
