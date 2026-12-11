# FIREGUARD ID v3 — Laporan Uji Aplikasi Lengkap, Draf Narasi Fitur & Legenda Data/Visualisasi

**Branch:** `prototype-v3`  
**Entrypoint:** `src/application/app.py` (Dashboard Streamlit 12 Halaman) & `src/application/api.py` (Backend FastAPI terpisah)  
**Target Pengujian:** `http://localhost:8502` (Chrome DevTools End-to-End Verification across Pages `P01`–`P12`)  
**Status Akhir:** **12/12 Halaman LULUS (`hasError: false`, `0` error JS/WebGL)** setelah perbaikan deployment & UI.

---

## BAGIAN 1 — Diagnosis & Perbaikan Error Deployment Streamlit Cloud

### 1.1 Akar Masalah
Log deployment Streamlit Community Cloud mencatat:
```text
Error loading ASGI app. Attribute "api" not found in module "app".
Get "http://localhost:8501/healthz": read tcp ... connection reset by peer
```
**Penyebab Teknis:**  
Pada `streamlit >= 1.53` hingga `1.68.0` (yang terinstal otomatis oleh `requirements.txt` `streamlit>=1.44.0`), perintah `streamlit run` menjalankan pemindai AST (`streamlit.web.server.app_discovery.discover_asgi_app()`) sebelum menyalakan server Tornado. Karena file lama `src/application/app.py` mengimpor `FastAPI` dan memiliki baris `api = FastAPI(...)` di dalam fungsi `create_api()`, AST scanner mengira `app.py` adalah aplikasi ASGI Uvicorn sehingga mencoba mengeksekusi `uvicorn app:api`. Karena `api` adalah variabel lokal fungsi dan bukan atribut modul, Uvicorn gagal total dan endpoint kesehatan port `8501` terputus.

### 1.2 Perbaikan yang Diterapkan & Dipush ke `prototype-v3`
1. **Pemisahan Modul Backend (`src/application/api.py` vs `src/application/app.py`):**
   - Memindahkan seluruh definisi `create_api()` dan `app = create_api()` ke `src/application/api.py`.
   - Mempertahankan *lazy proxy* `create_api()` di `src/application/app.py` tanpa impor `FastAPI` di level AST file sehingga `discover_asgi_app()` mengembalikan `is_asgi_app = False`, sementara seluruh uji unit API (`tests/unit/test_api.py` & `tests/integration/test_pipeline_contracts.py`) tetap lulus tanpa perubahan.
2. **Temuan & Perbaikan Tambahan Saat Uji Interaktif Browser (`P12` & `P01`):**
   - **Guard `FutureWarning` Plotly/Pandas (`src/application/app.py`):** Saat berinteraksi dengan grafik `px.bar()`, `pandas 2.2.3` memancarkan `FutureWarning` internal (`length-1 tuple to get_group`) dari `plotly.express._core`. Ditambahkan filter pengaman eksplisit pada `run_streamlit_dashboard()` agar warning internal tersebut tidak pernah tereskalasi menjadi exception di `P01` maupun `P12`.
   - **Perbaikan Orientasi Tabel Mode B (`p12_3d_deployment_simulator.py:452`):** Mengubah pembacaan `per_cluster_weights` dari `pd.DataFrame(dict)` menjadi `pd.DataFrame(list(pcw_raw.values()))` agar setiap klaster tampil rapi per baris tanpa memicu `pyarrow.lib.ArrowInvalid` (`str` vs `int64`).
3. **Verifikasi Otomatis & Browser:**
   - `tests/unit/test_v3_deployment_ui_and_perf.py`: `3 passed` (setelah fix akhir `380f8dc`).
   - `tests/unit/test_api.py`, `test_pipeline_contracts.py`, `test_v2_streamlit_app.py`: `18 passed` (setelah pemisahan `api.py`).
   - Uji interaktif Chrome (`http://localhost:8502`): Seluruh `P01`–`P12` bebas error hingga *full page reload*.

---

## BAGIAN 2 — Laporan Pengujian Aplikasi & Pembahasan Setiap Halaman (`P01`–`P12`)

| Halaman | Status Uji Browser | Komponen & Fitur yang Diuji | Ringkasan Pembahasan & Cara Kerja |
|---|---|---|---|
| **P01 — Executive Overview** | **PASS** | 5 KPI ringkasan, *Priority Tier* & *Vulnerability Class* Plotly bar chart, status runtime manifest (`549,75s`), tabel `SRC-01`..`SRC-10`, guardrail & limitasi | Menyajikan potret eksekutif Provinsi Riau (`853` sel grid, `15.510` deteksi N20, `249` sel nol-deteksi, `85` sel Tier-1 kritis, baseline terpilih `K-Means k=3`) serta status kelengkapan tiap sumber data tanpa menyamarkan data sintetis/parsial. |
| **P02 — Dataset Explorer** | **PASS** | 5 tab (`Source Provenance`, `QA Duplicates & Outliers`, `Feature Dictionary`, `v2 Eligibility`, `Table Inspector`); combobox 4 dataset parquet (`853×125` ke `853×36`) + slider preview `10..200` + export CSV | Mengaudit asal-usul `SRC-01..10` (`595.676` baris raw -> `15.510` terklip Riau seluas `89.874,50 km²`, `0` duplikat), memisahkan fitur `2.0.0-baseline` (`4` fitur) vs `2.1.0-extended` (`11+` fitur), dan memeriksa baris data mentah/terproses. |
| **P03 — EDA & Spatial Analysis** | **PASS** | Multiselect `Spatial Blocks` (`NE/NW/SE/SW`), slider `Minimum Active Years` (`0..5`), checkbox `Include Zero-Detection Cells` (`853` -> `604` sel aktif), peta sebar interaktif, heatmap korelasi, 5 gambar EDA | Mengeksplorasi tren tahunan (lonjakan `2023` & `2025`), siklus kemarau bimodal (`Feb–Mar` & `Jul–Sep`), ekor kanan FRP, fenomena *zero inflation* (`249/853 = 29,2%`), serta autokorelasi spasial positif (*Global Moran's I = `0,2020`*). |
| **P04 — Model Design** | **PASS** | 3 tab desain model (`K-Means`, `HDBSCAN`, `DEC/IDEC`), JSON hyperparameter & arsitektur neural, tabel `Post-Clustering Multi-Attribute Cluster Distributions` | Menjelaskan *hypothesis space* dan *inductive bias* ketiga algoritma: K-Means (partisi sferis Voronoi penuh 100%), HDBSCAN (densitas MST & isolasi *noise `-1`* `191` sel), dan IDEC (`SymmetricAutoencoder 4->32->16->4`, `1.524` parameter). Menegaskan nomor klaster bukan urutan risiko. |
| **P05 — Model Optimization** | **PASS** | 3 tab tuning (`DEC`, `K-Means k=2..8`, `HDBSCAN 120-Config Sweep`), kurva epoch *Pretraining MSE* & *Joint KL+MSE*, tabel eksperimen & ablasi | Menampilkan proses pencarian konfigurasi optimal berbasis multi-kriteria dan batasan keseimbangan (memilih K-Means `k=3`, HDBSCAN `(15, 10, eom, eps=0)`, dan IDEC `k=3, gamma_recon=0.1` dengan konvergensi `200` epoch). |
| **P06 — Model Evaluation** | **PASS** | Tabel komparasi terpadu, 2 grafik Plotly (metrik & waktu log-scale), perbandingan 4 vs 11 fitur, 4 tab laporan (`Stability`, `Spatial-Block CV`, `Sensitivity`, `Error Analysis`) | Membuktikan mengapa K-Means `k=3` (`Sil=0,5442`, `DBI=0,7144`, `Seed ARI=1,000`, `Spatial ARI=0,9725`) menjadi baseline utama dibandingkan 11 fitur (`Sil=0,2219`, `noise=75,15%`), serta membedah `87,34%` konkordansi tier K-Means vs DEC (`108` sel divergen). |
| **P07 — Vulnerability & Prioritization** | **PASS** | 4 tab (`Cluster Profiles & Vulnerability`, `Priority Tiers & Factors`, `Weight Sensitivity`, `Interactive Map`), slider `Top N` (`10..100`), radio peta Leaflet `04` vs `05` | Memisahkan pemeringkatan kerentanan historis (*post-hoc*) dari prioritas intervensi 4 faktor (kerentanan, persistensi multi-tahun, koridor ketetanggaan, dan proksi jarak Pekanbaru). |
| **P08 — Infrastructure Optimization** | **PASS** | Dropdown 6 modul (`Module 1`–`Module 6`), JSON skenario sintetis, tabel sweep, uji batas *infeasibility* HiGHS, grafik Pareto CAPEX-vs-Coverage, 2 peta Leaflet | Mendemonstrasikan optimasi OR (MCLP lokasi markas, kapasitas S/M/L, armada truk/tanker/pompa, kru 2-shift, relay komunikasi `55/110 km`, dan kurva Pareto anggaran) lengkap dengan banner peringatan `SYNTHETIC SCENARIO`. |
| **P09 — Geospatial Map Explorer** | **PASS** | Dropdown 8 peta HTML Leaflet (`01`–`08`), selektor `Inspect Grid Cell ID` (`GRID_0033`, `GRID_0575`, dst.), tabel manifest visualisasi | Menyatukan ke-8 peta interaktif EPSG:4326 dan inspektor telemetri tingkat sel (`853` sel terurut peringkat prioritas). |
| **P10 — Reproducibility & Environment** | **PASS** | Diagnostik Python/CUDA/RAM, versi paket, manifest run `outputs/system_run_manifest.json`, panduan CLI & Colab | Menyediakan jejak audit reproduktifitas (`seed=42`, schema `2.0.0-baseline` / `2.1.0-extended`, hardware CUDA RTX 4050, dan instruksi eksekusi ulang). *(Catatan kecil: teks keterangan halaman di `p10` masih menyebut "11-Page", fitur berjalan normal 12 halaman).* |
| **P11 — Report Evidence Center** | **PASS** | 3 tab (`L-M-O-P Mapping`, `Academic Completeness`, `Export Center`), 15 tombol unduh langsung (`.csv`, `.json`, `.png`, `.md`) | Memetakan setiap temuan penelitian di aplikasi ke bab dokumen EAS (`FINAL_REPORT_LMOP.md`) dan memfasilitasi pengunduhan artefak otentik. |
| **P12 — 3D Strategic Deployment Simulator** | **PASS** | Kanvas ganda WebGL (MapLibre + deck.gl), selektor model (`K-Means`/`HDBSCAN`/`DEC`), `Mode A` vs `Mode B` (`per_cluster_weights`), *Noise Policy*, 15 layer, ekstrusi 3D, parameter MILP (`Target Bases`, `Radius`, `Threshold`, `Budget`), tambah/duplikasi/hapus markas, *Grid & Base Inspector*, 5 tab analitik + ekspor | Simulator strategis interaktif 3D terintegrasi penuh dengan backend `src/deployment/`: setiap klik peta atau perubahan slider/model langsung menghitung ulang cakupan sel, waktu respons proksi, kapasitas, alokasi armada/kru, anggaran CAPEX/OPEX, serta status kelayakan (`FEASIBLE` / `PARTIALLY_FEASIBLE` / `INFEASIBLE`). |

---

## BAGIAN 3 — Draf Narasi Penjelasan Setiap Fitur (Siap Pakai untuk Presentasi)

Gunakan draf berikut saat memaparkan aplikasi secara langsung di hadapan penguji atau pemangku kepentingan:

### Narasi Pembuka (Halaman 1 — Executive Overview)
> *"Halaman 1 merupakan ringkasan eksekutif dari sistem intelijen karhutla Provinsi Riau untuk mendukung SDG 13 Target 13.1. Di atas, kita melihat angka inti: Riau dibagi menjadi 853 sel grid 0,1°, memuat 15.510 deteksi anomali termal VIIRS NOAA-20 (2021–2025), dengan 249 sel nol-deteksi dan 85 sel Tier-1 prioritas kritis. Dua grafik batang langsung memperlihatkan distribusi kelas prioritas dan kerentanan, sementara tabel di bawah membuktikan keterbukaan status data—bahwa infrastruktur dan armada (SRC-10) masih berstatus skenario sintetis, bukan inventaris lapangan resmi BPBD."*

### Halaman 2 & 3 — Audit Data & Eksplorasi Spasio-Temporal (`P02` & `P03`)
- **Kegunaan:** Memastikan integritas data satelit sebelum pemodelan dan membuktikan pola geografis-musiman api secara statistik.
- **Cara Menggunakan & Dampak Output:** *"Di Halaman 2 Tab Table Inspector, kita dapat mengganti dataset dari `extended` (125 kolom) ke `analytical` (36 kolom) untuk mengaudit fitur asli atau mengunduh CSV. Di Halaman 3, saat kita mematikan centang **Include Zero-Detection Cells**, jumlah sel yang ditampilkan pada peta sebar otomatis tersaring dari `853` menjadi `604` sel aktif tanpa mengurangi total `15.510` hotspot—membuktikan bahwa `29,2%` wilayah Riau tidak memiliki deteksi terekam namun tetap harus diawasi. Peta kepadatan dan grafik musiman menunjukkan puncak kemarau Februari–Maret serta Juli–September, dengan Moran's I `0,2020` yang membuktikan hotspot mengumpul secara spasial."*

### Halaman 4, 5 & 6 — Desain, Optimasi & Evaluasi Model (`P04`, `P05`, `P06`)
- **Kegunaan:** Menjelaskan bagaimana K-Means, HDBSCAN, dan Deep Embedded Clustering (IDEC) dirancang, dituning, dan diadu secara adil tanpa kebocoran target atau kesalahan interpretasi label.
- **Cara Menggunakan & Dampak Output:** *"Pada Halaman 4 dan 5, tiap tab membedah tiga algoritma berbeda. Nomor klaster (0, 1, 2) sengaja tidak diartikan otomatis sebagai tingkat risiko melainkan diprofilkan ulang pasca-klastering di tabel distribusi. Pada tab optimasi IDEC, kita bisa melihat kurva penurunan MSE pretraining (120 epoch) dan penyusutan KL + Reconstruction Loss hingga konvergen pada epoch ke-200. Di Halaman 6, kita membandingkan ketiganya secara adil: K-Means `k=3` terpilih sebagai baseline operasional utama karena mencakup 100% wilayah dengan Silhouette fitur `0,5442`, stabilitas multi-seed sempurna (`ARI = 1,000`), dan transfer antar-kuadran `0,9725`. Sebaliknya, ekspansi ke 11 fitur lingkungan menurunkan Silhouette menjadi `0,2219` dan memicu `75,15%` noise di HDBSCAN, sehingga skema 4 fitur dipertahankan."*

### Halaman 7, 8 & 9 — Kerentanan, Prioritas, Optimasi OR M1–M6 & Peta Leaflet (`P07`, `P08`, `P09`)
- **Kegunaan:** Menghubungkan hasil klastering ML menjadi skor prioritas intervensi serta perencanaan alokasi sumber daya Operations Research (MCLP/MILP).
- **Cara Menggunakan & Dampak Output:** *"Di Halaman 7, slider **Top N** menyaring sel berperingkat tertinggi untuk melihat kontribusi 4 faktor pembentuk prioritas. Plot sebar `Vulnerability vs Priority Score` memperlihatkan mengapa dua sel dengan kerentanan mirip bisa memiliki prioritas berbeda akibat faktor jarak akses dan koridor tetangga. Di Halaman 8, dropdown **Module 1–6** memperlihatkan solusi optimasi hingga uji batas kegagalan—misalnya pada batas anggaran `18.000M IDR` solver HiGHS melaporkan `Infeasible`, dan pada `Module 6` grafik Pareto memperlihatkan kurva kenaikan cakupan terhadap anggaran CAPEX+OPEX sintetis. Di Halaman 9, ke-8 peta interaktif Leaflet dan Grid Inspector memungkinkan pemeriksaan per sel, seperti `GRID_0033` (peringkat 1) dan `GRID_0575` (peringkat 2)."*

### Halaman 10 & 11 — Reproduktifitas & Pusat Bukti Laporan (`P10` & `P11`)
- **Kegunaan:** Memastikan transparansi ilmiah dan kemudahan verifikasi laporan akademik EAS L–M–O–P.
- **Cara Menggunakan & Dampak Output:** *"Halaman 10 mencatat lingkungan eksekusi (`seed=42`, skema fitur, dan checksum manifest) agar seluruh eksperimen bisa diulang identik. Halaman 11 menyediakan matriks pemetaan L–M–O–P serta 15 tombol unduh instan untuk mengambil tabel CSV, eksperimen JSON, gambar grafik, dan laporan Markdown."*

### Halaman 12 — Simulator Deployment Strategis 3D (`P12`) *(Fitur Utama Interaktif)*
- **Kegunaan:** Memungkinkan perencana menguji penempatan markas pemadam kebakaran secara interaktif di peta 3D Provinsi Riau dan melihat dampaknya secara *real-time* terhadap cakupan klaster, waktu tanggap proksi, kapasitas, kru, armada, dan anggaran.
- **Cara Menggunakan & Dampak tiap Kontrol terhadap Output:**
  1. **Clustering Model (`K-Means` / `HDBSCAN` / `DEC`):** Mengubah segmentasi klaster pada peta 3D, tabel *Cluster Coverage Breakdown*, serta komparasi antar-model. Jika memilih **HDBSCAN**, muncul kontrol **Noise (-1) Policy** (`include_as_demand`, `exclude_noise`, `evaluate_separately`) karena ke-191 sel noise memuat `79,06%` hotspot historis.
  2. **Demand Evaluation Mode (`Mode A` vs `Mode B`):**
     - Pada **Mode A (*Shared Priority Baseline*)**, ketiga model memakai bobot demand `priority_score` yang sama sehingga pergeseran angka cakupan semata-mata mencerminkan perbedaan klaster; dalam uji kita dengan 10 markas optimal cakupan demand bernilai `33,59%`.
     - Saat diganti ke **Mode B (*Model-Aware Demand*)**, sistem memadukan `50/50` skor prioritas dengan indeks aktivitas *post-hoc* klaster dan menampilkan tabel *per-cluster weights*. Akibatnya bobot demand terfokus pada zona aktif sehingga cakupan terukur meningkat ke `34,76%` (K-Means) / `34,78%` (DEC) / `34,08%` (HDBSCAN) beserta perubahan alokasi OPEX tahunan.
  3. **Kontrol 3D (`3D Extrusion Indicator`, `Polygon Fill Coloring`, `Height Scale`, `15 Tactical Layers`, & `Camera Presets`):** Mengubah arti ketinggian balok 3D (mis. dari *Active Demand Weight* ke *Hotspot Density* atau *Zonal DEM Elevation*) serta pewarnaan poligon tanpa mengubah perhitungan backend.
  4. **Deployment Parameters & Aksi Peta (`Target Bases (p)`, `Coverage Radius`, `Response Threshold`, `Budget Limit`, `Add Hypothetical Base` / klik peta, `Run MILP Opt`, `Reset Default`):**
     - Mengurangi `Target Bases` dari `10` ke `8` dan menggeser radius/ambang saat **Run MILP Opt** langsung menurunkan cakupan sel (`23,68%` -> `20,05%`) dan CAPEX (`57.800M` -> `54.800M`).
     - Menambah satu markas hipotetis baru via **Add Hypothetical Base** (cth. koordinat Pekanbaru `0.5071, 101.4478`) menaikkan markas valid (`10 -> 11`), menciptakan `13` sel cakupan tumpang tindih (*overlap*), menaikkan cakupan demand (`34,76%` -> `35,05%`), anggaran (`57.800M` -> `59.300M`, util `91,2%`), dan mengubah status skenario menjadi `FEASIBLE`.
  5. **Tab Analitik Bawah (`Cluster Coverage`, `Cross-Model`, `Budget & Base Count Tradeoff`, `Saved Scenario`, `Guardrails`):** Klik **Run Base-Count & Budget Tradeoff Sweep** menjalankan 9 skenario (`p=5,8,10` × budget `15k/35k/65k`) untuk memetakan titik transisi dari `INFEASIBLE` menuju `FEASIBLE`, sedangkan **Save Scenario to Comparison** menyimpan konfigurasi aktif agar dapat dibandingkan dan diunduh ke CSV.

---

## BAGIAN 4 — Legenda Lengkap Fitur Data, Istilah Model & Elemen Visualisasi

### 4.1 Legenda Fitur Data & Kolom Utama (`riau_spatial_priorities.parquet` & `v2.0.0-baseline`)
| Istilah / Fitur | Satuan / Tipe | Definisi Teknis | Peran dalam Sistem |
|---|---|---|---|
| `grid_id` | String (`GRID_0000`–`GRID_0852`) | ID unik sel fishnet `0,1° × 0,1°` (`~11,1 × 11,1 km`) yang berpotongan dengan Provinsi Riau (`853` sel). | *Primary key* penggabung antar seluruh tabel, model, dan peta. |
| `riau_intersection_area_km2` | `km²` (float) | Luas irisan daratan Provinsi Riau pada sel grid dihitung dengan proyeksi authalik WGS84. | Penyebut kalkulasi densitas agar sel tepi/pantai adil. |
| `hotspot_count` | Count (int) | Jumlah total deteksi anomali termal VIIRS NOAA-20 (2021–2025) di dalam sel (`15.510` total). | Indikator intensitas deteksi mentah (bukan jumlah kejadian api unik). |
| `hotspot_density_km2` | `det/km²` | `hotspot_count / riau_intersection_area_km2`. **Fitur Input Model #1** (di-`log1p` + `StandardScaler`). | Mengukur kepadatan spasial anomali termal per luas daratan. |
| `fire_days` | Hari (int) | Jumlah tanggal kalender unik terjadinya minimal 1 deteksi hotspot di sel. **Fitur Input Model #2** (di-`log1p` + `StandardScaler`). | Mengukur durasi/frekuensi kejadian api lintas waktu. |
| `active_years_count` | Tahun (`0`–`5`) | Jumlah tahun berbeda (`2021`–`2025`) dengan minimal 1 deteksi. **Fitur Input Model #3** (linear *tanpa* `log1p`). | Mengukur persistensi kebakaran lintas-tahun (kronis vs insidental). |
| `frp_total_density_mw_km2` | `MW/km²` | Kumulatif *Fire Radiative Power* (Megawatt) dibagi luas irisan sel. **Fitur Input Model #4** (di-`log1p` + `StandardScaler`). | Mengukur total energi panas radiatif api di dalam grid. |
| `frp_p90_mw` / `mean_frp_mw` | `MW` | Kuantil ke-90 / rerata FRP per deteksi (bernilai `NaN` struktural pada `249` sel nol deteksi). | Profil tingkat keparahan energi termal *post-hoc*. |
| `dry_season_share` | Rasio `[0..1]` | Proporsi deteksi pada bulan puncak kemarau Riau (`Feb–Mar`, `Jul–Sep`). `NaN` bila nol deteksi. | Interpretasi pola musiman klaster *post-hoc*. |
| `high_conf_share` | Rasio `[0..1]` | Proporsi deteksi berlabel QA `high confidence`. **Dilarang masuk model** (*QA metadata only*). | Menjaga audit kualitas data tanpa membocorkan bias sensor ke model. |
| `has_zero_detections` | Boolean | `True` untuk `249` sel tanpa deteksi selama 2021–2025 (`0` hotspot). | Peringatan *QA caveat* bahwa ketiadaan deteksi tidak menjamin nol risiko. |
| `spatial_block` | `NE / NW / SE / SW` | Pembagian 4 kuadran spasial terhadap median koordinat (`center_lon`, `center_lat`) Provinsi Riau. | Partisi *Leave-One-Quadrant-Out* pada evaluasi spasial. |
| `vulnerability_score` & `class` | `[0..1]` & 4 Kelas | Skor agregasi relatif *post-hoc* dari profil intensitas & persistensi klaster/grid. | Menggambarkan kerentanan historis relatif, terpisah dari biaya intervensi. |
| `priority_score` & `priority_rank` | `[0..1]` & `1..853` | Gabungan `factor_vulnerability`, `factor_persistence`, `factor_spatial_corridor`, dan `factor_remoteness_proxy`. | Bobot *demand* baseline (**Mode A**) dalam optimasi markas & P12. |
| `dem_glo90_mean_m` | Meter dpl | Rerata elevasi sel grid dari Copernicus DEM GLO-90 (~90 m). | Konteks topografi/ketinggian zonal (bukan survei kelayakan konstruksi). |
| `osm_*` & `peat_*` | Ratio / `km` / `km/km²` | Kepadatan jalan/pos pemadam OSM (`PARTIAL`) dan fraksi Kesatuan Hidrologis Gambut (`PARTIAL`). | Konteks aksesibilitas & lahan gambut (terpisah dari model utama). |

### 4.2 Legenda Istilah Model, Metrik Evaluasi & Skenario P12
- **`cluster_kmeans` / `cluster_hdbscan` / `cluster_dec`**: ID numerik hasil partisi masing-masing algoritma (`0..2` atau `0..7` dan `-1`). Angka ID bersifat nominal dan dipetakan *post-hoc* ke tier deskriptif (`Low Observed Activity`, `Moderate / Recurrent`, `High / Chronic-Intense`, atau `Density Anomaly / Noise`).
- **HDBSCAN `Noise (-1)` (`is_hdbscan_noise = True`)**: `191` sel (`22,39%` wilayah) yang gagal memenuhi kepadatan seragam inti klaster, namun menghimpun **`79,06%`** total hotspot. Bukan wilayah risiko rendah; pada P12 dikontrol lewat kebijakan **`include_as_demand`**, **`exclude_noise`**, atau **`evaluate_separately`**.
- **Silhouette Score `[-1..1]`**: Mengukur seberapa rapat titik dalam satu klaster dibanding klaster tetangga. Di aplikasi selalu dipisahkan cakupannya: *Feature Space (853 sel)* vs *Non-Noise Subset (662 sel)* vs *Latent Space IDEC (4D z)*.
- **Davies-Bouldin Index (DBI)** *(lebih kecil lebih baik)* & **Calinski-Harabasz Index (CHI)** *(lebih besar lebih baik)*: Ukuran kekompakan intra-klaster vs pemisahan antar-klaster.
- **Adjusted Rand Index (ARI)** & **NMI**: Kesamaan dua partisi label (`1.0` identik sempurna). Dipakai untuk stabilitas multi-seed dan *Spatial Fold Transfer ARI*.
- **Mode A vs Mode B Demand**: `Mode A` memakai `priority_score` seragam untuk semua model; `Mode B` membobot ulang `50% baseline priority + 50% faktor aktivitas klaster` lalu menormalisasi jumlah demand total agar anggaran tetap sebanding.
- **Status Kelayakan Skenario P12**:
  - `FEASIBLE`: Seluruh kendala anggaran, kapasitas tier, armada, kru 2-shift, batas geografis Riau, dan jarak terpenuhi.
  - `PARTIALLY_FEASIBLE`: Penempatan geografis & anggaran dasar masuk akal namun menyisakan kekurangan sebagian (mis. beberapa sel *demand* belum tercakup staf 2-shift atau kapasitas).
  - `INFEASIBLE`: Melanggar kendala keras (cth. total CAPEX melebihi *Budget Limit* atau 0 markas valid).
  - `SITE_FEASIBILITY_UNKNOWN`: Status default titik dalam batas Riau karena peta tidak memiliki data geoteknik/tata ruang konstruksi lapangan.

### 4.3 Legenda Elemen Visualisasi & Peta (`P01`–`P12`)
| Komponen Visualisasi | Warna / Simbol / Bentuk | Makna Visual |
|---|---|---|
| **Peta 3D P12 — `Vulnerability` / `Priority Tiers` Fill** | Merah `[239, 68, 68]` | `High / Chronic-Intense` atau **Tier 1 — Immediate Critical Action** (`priority_rank <= 85`). |
| | Oranye/Amber `[245, 158, 11]` | `Moderate / Recurrent` atau **Tier 2 — High Operational Priority**. |
| | Cyan/Biru Muda `[34, 211, 238]` | `Low Observed Activity` atau **Tier 3 — Moderate Preparedness**. |
| | Abu-Abu Gelap `[71, 85, 105]` | `No Detections Observed (QA Caveat)` / **Tier 4 — Baseline Monitoring** (`249` sel nol). |
| | Putih Terang `[255, 255, 255]` | Sel grid yang sedang dipilih (*Selected Grid Cell*) pada inspektor. |
| **Peta 3D P12 — `Coverage Status` Fill** | Cyan Terang `[34, 211, 238]` vs Merah `[239, 68, 68]` | Sel yang **TERCAKUP (`COVERED`)** radius & ambang waktu markas vs **TIDAK TERCAKUP (`UNCOVERED`)**. |
| **Peta 3D P12 — `Zonal DEM Elevation` Fill** | Gradasi Biru-Toska -> Kuning/Merah Hangat | Elevasi rata-rata zona sel `0 m` s.d. `>=300 m` dpl (Copernicus DEM GLO-90). |
| **Peta 3D P12 — Tinggi Ekstrusi Kolom 3D** | Tinggi Balok vertikal (`elev_m`) | **Bukan relief permukaan gunung asli!** Merepresentasikan besaran indikator analitis (*Active Demand*, *Priority Score*, *Hotspot Density*, *FRP Density*) yang dinormalisasi ke skala visual `0..28 km × Extrusion Scale`, atau *Zonal Mean Elevation* (`TERRAIN_ELEVATION_UNAVAILABLE`). |
| **Peta 3D P12 — Layer Tambahan & Marker** | Lingkaran Radius & Outline Merah | **Coverage Radius Zones** (zona cakupan geodesik `radius_km`), sedangkan **Unserved Demand Outlines** menandai sel ber-demand positif yang belum terlayani. |
| | Titik Hotspot VIIRS | Lokasi koordinat historis teratas (diurutkan dari FRP tertinggi hingga batas slider *Render Cap*). |
| | Marker Markas (`OPT_*` / `USER_*` / `DUP_*`) | Posisi stasiun deployment: `OPTIMIZED_HYPOTHETICAL_SITE` (hasil solver), `USER_HYPOTHETICAL_SITE` (klik/input user), `VERIFIED_CANDIDATE` (kandidat MCLP), dan `EXISTING_FACILITY` (titik pos pemadam OSM yang bersifat parsial). |
| **Peta Leaflet (`01`–`08` di P07–P09)** | Poligon Batas, Klaster, Ring Radius & Garis Relay | Seluruh peta web 2D dalam koordinat `EPSG:4326`; lingkaran jangkauan markas pada Peta 08 memakai radius proksi `35 km` / `60 menit` (dengan `detour_factor = 1,35` dan kecepatan `45 km/jam`), serta garis penghubung relay komunikasi `55 km / 110 km`. |
| **Grafik Statistik (P01, P03, P05, P06, P08, P12)** | Kurva Line, Stacked Bar, Scatter Pareto, & Heatmap | Sumbu-X & Y selalu menyatakan unit terukur (`Epoch`, `k`, `Cells`, `Budget M IDR`, `Demand Coverage %`), dengan pemisahan skala logaritmik pada grafik waktu latih vs inferensi (P06) serta pembedaan kurva *KL Loss* vs *Recon MSE* (P05). |
