# Modeling Oseanografi (`oseanid`)

Perangkat lunak pemodelan oseanografi dalam Python untuk perairan Indonesia: arus, gelombang dan sebaran polutan.
Alur kerjanya bertahap, terinspirasi alur WebGNOME: lokasi, domain, syarat batas, angin dan iklim, hidrodinamika, lalu polutan.

Studi kasus pertama: **Laut Jawa**, model arus **2D rata-rata kedalaman**, polutan prioritas **TSS** (padatan tersuspensi).

## Status

| Tahap | Isi | Status |
| --- | --- | --- |
| PR 1 | Konfigurasi YAML, CLI, modul lokasi (shapefile ke masker darat), modul domain (grid, batimetri, batas terbuka) | Sudah ada |
| PR 2 | Solver 2D air dangkal (Numba, Arakawa C), keluaran NetCDF CF | Sudah ada |
| PR 3 | Pasut dari deret titik (CSV, mis. Tidara), angin ERA5 NetCDF atau CSV satu titik | Sudah ada |
| PR 4 | Modul TSS: adveksi-difusi, erosi dan pengendapan (debit sungai sementara nol) | Berikutnya |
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
- **Batimetri:** grid [GEBCO](https://www.gebco.net/data_and_products/gridded_bathymetry_data/) dipotong ke kawasan Indonesia dalam NetCDF atau GeoTIFF (GeoTIFF butuh `pip install -e .[tif]`), atau BATNAS dari BIG setelah diubah ke NetCDF (atur `positive` sesuai konvensinya).

- **Pasut:** CSV deret waktu elevasi di beberapa titik dekat batas terbuka, misalnya "Download series CSV" dari [Tidara](https://syahperdana.github.io/tidara/) (unduh manual; pilih UTC, interval 10–30 menit, rentang menutupi seluruh simulasi). Elevasi di sel batas diinterpolasi dari dua titik terdekat (IDW). Rata-rata deret dibuang (`demean`) sehingga datum LAT menjadi muka laut rata-rata.
- **Angin:** ERA5 single levels (`u10`, `v10`, `msl`) dalam NetCDF dari Copernicus Climate Data Store (boleh satu berkas atau daftar berkas per variabel; bila hanya ada tekanan permukaan `sp`, set `pressure: null` karena `sp` di darat dipengaruhi ketinggian), atau CSV angin satu titik (waktu, kecepatan m/s, arah datang derajat) yang diberlakukan seragam di seluruh domain. Tegangan angin memakai koefisien seret Large & Pond (1981).

Catatan modul lokasi: poligon daratan adalah masukan yang disarankan. Garis pantai berupa garis hanya bisa dipakai bila membentuk cincin tertutup; garis terbuka diabaikan dengan peringatan.

## Solver arus 2D

Persamaan air dangkal rata-rata kedalaman pada grid Arakawa C sferis, skema forward-backward, gesekan dasar kuadratik semi-implisit, Coriolis, tegangan angin dan gradien tekanan udara. Batas terbuka tipe Flather (radiasi + elevasi luar) atau `clamped` (elevasi dipaksakan).

Diuji terhadap solusi analitik: periode seiche (galat < 1%), kekekalan massa, gelombang berdiri pasut di kanal (galat sekitar 0,2%), kemiringan muka air akibat angin, dan keluarnya gelombang melalui batas Flather. Pada grid Laut Jawa 375 × 195 sel, simulasi 30 hari butuh sekitar 4 menit (diukur pada data sintetis).

Syarat batas `clamped` (bawaan) memaksakan elevasi pasut di sel batas. Pilihan ini disarankan bila yang diketahui hanya elevasi: pada uji kanal, `flather` tanpa kecepatan luar menghasilkan amplitudo sekitar 16% lebih kecil dari solusi analitik, sedangkan `clamped` hanya berselisih 0,2%. Gantinya, gelombang yang dibangkitkan angin terpantul di batas `clamped`.

Batasan versi ini: belum ada suku adveksi momentum, viskositas horizontal, maupun pembasahan dan pengeringan.

## TSS dan model nested

- `tss` di konfigurasi menjalankan sebaran TSS tambahan dari buangan titik (debit, konsentrasi, waktu), bersama solver arus. Bisa multi-fraksi butir (`fractions`), masing-masing dengan kecepatan endap sendiri; pengendapan `ws*C`, resuspensi Partheniades hanya dari endapan buangan. Keluaran `tss.nc` (mg/L dan massa endapan g/m2). `stop_below` menghentikan run saat TSS maksimum turun di bawah ambang setelah buangan selesai.
- `nest` mengambil syarat batas (elevasi dan arus normal, batas Flather) dan keadaan awal dari `hydro.nc` model induk. Untuk grid halus isi `hydro.viscosity` (mis. 10 m2/s) agar derau skala grid di dekat batas teredam.
- Contoh: `examples/laut_jawa_nested_sumur.yaml` (40 x 20 km, grid 100 m, sumur eksplorasi Laut Jawa).
- Contoh: `examples/jih_nested.yaml` (13,4 x 11,4 km, grid 50 m) memakai batimetri multibeam JIH 25 m dalam UTM 48S. GeoTIFF terproyeksi diproyeksikan ulang otomatis ke grid model (rata-rata piksel). `bathymetry.land_value: 0` menandai piksel darat; `location.land: null` berarti daratan hanya dari batimetri.
- Animasi GIF: `python scripts/animasi_tss.py output/jih_nested --step-hours 3 --levels 0.1 1 20 --scale linear --vmax 5 --source 107.968 -6.243` (butuh `matplotlib` dan `imageio`).
- Peta TSS maksimum: `python scripts/peta_tss_maksimum.py output/jih_nested --source 107.968 -6.243 --tif` (nilai tertinggi per sel selama simulasi, skala linier; `--tif` menyimpan GeoTIFF WGS84 dan UTM).
- Area ambang: `python scripts/area_ambang_tss.py output/jih_nested --threshold 20` membuat peta, luas, CSV luas per jam, dan poligon GeoJSON/shapefile (WGS84 dan UTM 48S) area yang pernah melebihi ambang.

### Memakai skrip di lokasi lain

- Zona UTM dihitung otomatis dari lokasi keluaran model; `--utm-epsg` hanya untuk menggantinya.
- Waktu tampilan bawaan WIB; pakai `--tz WITA`, `--tz WIT` atau `--tz UTC`. Masukan model selalu UTC.
- `tabel_radius_hidrostatik.py` meminta `--source LON LAT` dan `--cases FOLDER=SUHU ...`; `kurva_flushing_hidrostatik.py` menerima `--cases FOLDER=LABEL ...`.
- Peluruhan orde satu (`decay_rate`, mis. BOD) berlaku di model 2D dan 3D (`run_tss3d.py`).
- Paket untuk skrip peta: `pip install -e .[peta]`.

## Buangan air uji hidrostatik pipa

- `examples/hidrostatik/` : empat musim (Jan/Apr/Agu/Nov 2026), model induk Laut Jawa lalu nested 50 m (270 × 230 sel) berbatimetri GEBCO yang berpusat di titik buangan. Debit 20 m3/jam selama 24 jam, 10 hari. Tracer konservatif = persen air buangan.
- `src/oseanid/hidrostatik.py` : kimia pascaproses. NaHSO3 6,50 mg per mg O2 (2 HSO3- + O2 -> 2 SO4^2- + 2 H+), DO jenuh Garcia & Gordon (1992), alkalinitas Lee et al. (2006), pH dengan PyCO2SYS (`pip install -e .[kimia]`). Reaksi seketika tanpa reaerasi, fluorescein tanpa peluruhan foto (batas atas).
- `python scripts/peta_hidrostatik.py output/hidrostatik/barat/nested --temp 28.45 --source 107.73215 -5.91398 --title "Musim Barat" --prefix plots/hidrostatik/barat_` : peta maksimum (halus, bilinear), GIF, GeoTIFF WGS84/UTM dan ringkasan CSV.
- `python scripts/kurva_pengenceran_hidrostatik.py --out plots/hidrostatik/kurva_pengenceran.png` : DO, pH, bisulfit dan fluorescein terhadap faktor pengenceran.
- 3D (10 lapisan sigma, sumber di lapisan permukaan, 7 hari): `python scripts/run_tss3d.py examples/hidrostatik/barat.yaml --hours 168 --layers 10 --source-layer surface --out output/hidrostatik3d/barat`, lalu `python scripts/peta_hidrostatik3d.py output/hidrostatik3d/barat --temp 28.45 --source 107.73215 -5.91398 --prefix plots/hidrostatik3d/barat_` (peta per lapisan, penampang melintang, GIF; tanpa GeoTIFF).
