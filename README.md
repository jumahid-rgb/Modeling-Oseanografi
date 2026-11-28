# Modeling Oseanografi (`oseanid`)

Perangkat lunak pemodelan oseanografi dalam Python untuk perairan Indonesia: arus, gelombang dan sebaran polutan.
Alur kerjanya bertahap, terinspirasi alur WebGNOME: lokasi, domain, syarat batas, angin dan iklim, hidrodinamika, lalu polutan.

Studi kasus pertama: **Laut Jawa**, model arus **2D rata-rata kedalaman**, polutan prioritas **TSS** (padatan tersuspensi).

## Status

| Tahap | Isi | Status |
| --- | --- | --- |
| PR 1 | Konfigurasi YAML, CLI, modul lokasi (shapefile ke masker darat), modul domain (grid, batimetri, batas terbuka) | Sudah ada |
| PR 2 | Solver 2D air dangkal (Numba, Arakawa C), keluaran NetCDF CF | Sudah ada |
| PR 3 | Syarat batas pasut (pyTMD, TPXO/FES), forcing angin dan tekanan ERA5 | Berikutnya |
| PR 4 | Modul TSS: adveksi-difusi, sumber sungai, erosi dan pengendapan | Rencana |
| PR 5 | Kasus Laut Jawa lengkap dan validasi | Rencana |

## Instalasi

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Pemakaian

```bash
oseanid check examples/laut_jawa.yaml    # validasi konfigurasi
oseanid domain examples/laut_jawa.yaml   # bangun domain -> output/laut-jawa/domain.nc
oseanid run examples/laut_jawa.yaml      # domain + solver arus 2D -> output/laut-jawa/hydro.nc
```

Keluaran `domain.nc` (CF-1.8) berisi:

| Variabel | Arti |
| --- | --- |
| `depth` | Kedalaman (m, positif ke bawah); NaN di darat |
| `mask` | 1 laut, 0 darat |
| `open_boundary` | Sel batas terbuka: 1 barat, 2 timur, 3 selatan, 4 utara |
| `cell_area` | Luas sel (m²) |
| `dx` | Lebar sel timur-barat per lintang (m); `dy` ada di atribut global |

## Data

Data tidak disimpan di repositori. Untuk contoh Laut Jawa, letakkan di folder `data/`:

- **Daratan:** [OSM Land Polygons](https://osmdata.openstreetmap.de/data/land-polygons.html) versi WGS84 (`data/land-polygons/land_polygons.shp`), atau garis pantai poligon dari Ina-Geoportal BIG.
- **Batimetri:** grid [GEBCO](https://www.gebco.net/data_and_products/gridded_bathymetry_data/) dipotong ke kawasan Indonesia dalam NetCDF (`data/gebco/gebco_indonesia.nc`), atau BATNAS dari BIG setelah diubah ke NetCDF (atur `positive` sesuai konvensinya).

Catatan modul lokasi: poligon daratan adalah masukan yang disarankan. Garis pantai berupa garis hanya bisa dipakai bila membentuk cincin tertutup; garis terbuka diabaikan dengan peringatan.

## Solver arus 2D

Persamaan air dangkal rata-rata kedalaman pada grid Arakawa C sferis, skema forward-backward, gesekan dasar kuadratik semi-implisit, Coriolis, tegangan angin dan gradien tekanan udara. Batas terbuka tipe Flather (radiasi + elevasi luar) atau `clamped` (elevasi dipaksakan).

Diuji terhadap solusi analitik: periode seiche (galat < 1%), kekekalan massa, gelombang berdiri pasut di kanal (galat sekitar 0,2%), kemiringan muka air akibat angin, dan keluarnya gelombang melalui batas Flather. Pada grid Laut Jawa 375 × 195 sel, simulasi 30 hari butuh sekitar 4 menit (diukur pada data sintetis).

Batasan versi ini: belum ada suku adveksi momentum, viskositas horizontal, maupun pembasahan dan pengeringan.
