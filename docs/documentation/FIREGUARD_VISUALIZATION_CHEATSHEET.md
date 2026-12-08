# FIREGUARD ID v3 — Quick Reference Visualization Cheatsheet

> **Kartu Belajar Cepat Sebelum Presentasi / Sidang EAS (`prototype-v3`).**
> Berisi intisari seluruh **59 elemen visual** pada [`README.md`](../../README.md) ([manifest lengkap](../../reports/documentation/README_VISUALIZATION_READING_MANIFEST.csv)). Untuk penjelasan mendalam 9-bagian tiap grafik, rujuk [`README_VISUALIZATION_READING_GUIDE.md`](README_VISUALIZATION_READING_GUIDE.md).

---

## 1. Kerangka Utama & Identitas (`HEADER`, `DIAG-01`, `TBL-01..03`, `TBL-16`)

| ID | Visualisasi | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **APP-P12** | Hero 3D Tactical Viewport | Tinggi balok (`Active Demand`), warna klaster `K-Means`, banner kuning sintetis/terrain | WebGL aktif (`1069×900` canvas, `0` JS errors) | Puncak antarmuka v3 yang menyatukan klasterisasi ML & simulasi markas MILP | Tinggi kolom = nilai analitik (`TERRAIN_ELEVATION_UNAVAILABLE`), watermark CARTO di headless |
| **DIAG-01** | Flowchart Siklus `L–M–O–P–OR–v3` | Panah putus-putus umpan balik `P2 -> A3` (*anti-leakage & ablation*) | Menyatukan 10 sumber -> 3 model -> 6 modul MILP -> P12 | Pipeline berumpan balik yang memisahkan penemuan pola ML dari Riset Operasi | Data ML murni tak bersumber dari asumsi sintetis OR |
| **TBL-01..03** | Identitas, Ringkasan Eksekutif & Traceability | Kolom Prodi (`Teknologi Rekayasa Perangkat Lunak`), SHA `a263251`, & `98 passed pytest` | 12 halaman app, `853` sel, `15,510` deteksi | Proyek terverifikasi penuh lintas kode, data, & test suite | `FINAL_REPORT_LMOP.md` masih menulis `Teknologi Informasi` (`v2`); slot video manual |
| **TBL-16** | Peta Direktori Repository | Jalur relatif langsung ke `src/`, `config/`, `scripts/`, `notebooks/`, `reports/` | `10` notebook analitik (`01–07`) dijalankan `100%` | Navigasi cepat seluruh kode dan bukti eksperimen | `00_colab_quickstart.ipynb` (`0/5` eksekusi) masih menarget `v2` |

---

## 2. Tahap `[L]` — Data Understanding, Provenans & EDA

| ID | Visualisasi | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **FIG-01** | Domain Studi & 4 Kuadran | Garis poligon GADM `89,874.5 km²`, `1` lubang dalam, bintang Hub Pekanbaru | `853` sel `0.1°`: `NE=150`, `NW=281`, `SE=293`, `SW=129` | Partisi geografis kuadran mencegah kebocoran autokorelasi validasi | GADM 4.1 adalah batas akademik, bukan legal BIG/Kemendagri |
| **FIG-02 & TBL-04** | Audit 10 Sumber & `NaN` Jujur | Panel A `SYNTHETIC (SRC-10)`, Panel B `0% NaN` di matriks `853×4` | `6 AVAILABLE`, `3 PARTIAL` (MODIS/BIG/OSM), `1 SYNTHETIC` | Nilai hilang alami tak ditimpa nol palsu; input inti bersih | `SRC-04` Open-Meteo memakai `best_match=ecmwf_ifs`; `SRC-08` absen di 3 kab/kota utara |
| **EDA-01** | Tren Tahunan & QA Confidence | Angka puncak batang `2021–2025` & tumpukan warna `l/n/h` | `2022=1,715`, `2023=3,308`, `2025=4,004`; `95.0%` `nominal`, `2.3%` `high` | Fluktuasi antar-tahun ekstrem menuntut fitur multi-tahun | `confidence` adalah QA metadata saja & dilarang masuk model |
| **EDA-02** | Siklus Musiman Bimodal | Dua pita kemarau (`Feb–Mar`, `Jul–Sep`) + lebar pita min-max | Puncak rata-rata di **bulan ke-7 (Juli)** (>2,100 min-max) | Riau memiliki 2 puncak kebakaran kemarau selaras iklim ekuatorial | Rata-rata menyembunyikan lonjakan tahun kering El Niño |
| **EDA-03** | Distribusi Grid & Zero Inflation | **Sumbu Y Logaritmik** di panel kiri + batang `0` vs `4–5 tahun` di kanan | **249 sel (29.2%) nol deteksi**; `215` sel aktif 4–5 th; ekor ke `~7/km²` | Data amat *right-skewed* -> memaksa transformasi `log1p` | Nol deteksi $\neq$ bebas risiko (limit awan/kanopi/lintasan) |
| **EDA-04** | FRP (`log10`) & Korelasi `log1p` | Konversi $10^x$ di histogram + angka korelasi pasangan fitur | Puncak `~3–5 MW`; `r(density,frp)=0.90`, `r(days,years)=0.9244` | Sumbu intensitas ruang-energi dan ketahanan tahunan saling melengkapi | Skala *raw* `r(days,years)=0.407`; korelasi $\neq$ kausalitas |
| **EDA-05** | Sebaran Spasial & Moran's I | Skala warna gelap (`inferno_r`) & pengelompokan tetangga | **Global Moran's I = `0.2020`** (*queen-adjacent*, signifikan positif) | Hotspot menggerombol geografis -> validasi silang acak dilarang | Moran's I `0.202` adalah ukuran global, bukan penunjuk kausal |
| **MAP-01** | Peta Leaflet VIIRS Mentah | Ukuran titik = FRP (`max 291.9 MW`, med `3.20 MW`), warna = QA | `15,510` deteksi terklip bersih dari `595,676` baris raw IDN | Peta pengamatan dasar sebelum pemodelan dan agregasi grid | Deteksi termal satelit bukan jumlah kejadian terbakar unik |

---

## 3. Tahap `[M]` & `[O]` — Arsitektur Model & Tuning Hyperparameter

| ID | Visualisasi | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **TBL-05 & FIG-04** | Perbandingan & Profil K-Means `k=3` | Kontras tinggi batang biru (`% sel`) vs merah (`% hotspot`) & label angka di Panel B | `C2` (**9.14% sel = 78**) memuat **62.60% hotspot (9,709)**, `43.92` hari, `8.44 MW/km²` | K-Means k=3 mengisolasi inti kronis-intensif yang sangat terpusat | ID `0/1/2` bukan urutan risiko (`C1` Low, `C0` Mod, `C2` High) |
| **FIG-06** | Persistensi HDBSCAN & Peta Noise `-1` | Log-scale persistensi `C1..C7`, kotak catatan `C0 point-mass`, & sel **magenta `-1`** | `C4` paling persisten (`164.59`); **191 sel `-1` memuat `79.06%` hotspot (`12,262`)** | Noise `-1` HDBSCAN adalah lokasi ekstrem/transisi paling rawan, bukan aman | `C0` (`249` nol) berjarak `0` -> $\lambda_{\max}=\infty$ (`None`); `Sil` hitung `662` sel saja |
| **DIAG-02** | Arsitektur Neural DEC / IDEC | Lapisan simetris `4→32→16→4→16→32→4`, tanpa BatchNorm/Dropout | Total tepat **`1,524` param** (`756+756+12`); cabang $Z$ menuju Decoder & Student-$t$ | Autoencoder ringan menjaga manifold `4D` tanpa *over-parameterization* | Tetap peka terhadap inisialisasi bobot GPU CUDA (`5-seed ARI=0.6877`) |
| **FIG-03 & TBL-06** | Sweep K-Means `k=2..8` | Garis merah `k=3`, penurunan inersia, lembah `DBI`, & `FAIL < 5%` (`k=5..8`) | `k=3` (`Composite=0.9278`): WCSS `-46.1%`, `DBI=0.7144`, `Seed ARI=1.0`, `Spat ARI=0.9725` | `k=3` mengalahkan `default_k=4` di semua metrik internal & spasial | `k=7..8` `Sil ~0.55` gagal gate karena menciptakan klaster serpihan `<4%` |
| **FIG-05 & TBL-07** | Grid Search 120 Run HDBSCAN | Kolom kanan `ms=15` (semua merah `>25%` noise) & batas `x=25%` di Panel D | `76/120` lolos gate; Pemenang **`(15, 10, eom, 0.0)`** (`Sil=0.6433, Noise=22.39%`) | Gerbang `noise<=25%` menolak puncak semu `Sil=0.7336` (`noise=32.36%`) | Pilihan lain `(20,10,eom)` mirip tapi *Fold ARI* sedikit lebih rendah (`0.9454`) |
| **MOD-DEC-01/02, FIG-07, TBL-08** | Kurva DEC, PCA Laten & Ablasi `γ` | Gerigi 10-epoch (pembaruan $P$), stop dini `ep=200`, & **batang merah `Recon MSE` di `γ=0.0`** | Pretrain `1.058 -> 0.00084`; `γ=0.1` MSE **`0.0195`** vs `γ=0.0` MSE **`1.2812 / 1.4256`** | `γ_recon = 0.1` mencegah *feature drift*; `k=3` komposit tertinggi (`0.6168`) | `Sil_Latent (0.8777)` terangkat oleh objektif KL, bukan ukuran mentah di ruang fitur |

---

## 4. Tahap `[P]` — Evaluasi Terpadu, Validasi Spasial & *Error Analysis*

| ID | Visualisasi | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **EVAL-01 & TBL-09** | Evaluasi Dual-Space Terpadu | Kolom `Cakupan Sampel` & tanda `*HDBSCAN excl. noise`, serta log biaya komputasi | KM unggul di full 853 sel (`DBI 0.7144`, `Seed ARI 1.0`, `Spat ARI 0.9725`) | **K-Means (`k=3`) terpilih sebagai *Primary Operational Baseline*** | `0.6433*` HDBSCAN = `662` sel; `0.8777` DEC = ruang laten (di ruang fitur `0.4802`) |
| **EVAL-02** | Peta Klaster 3 Model Berdampingan | **Cocokkan `n=...` di legenda**, jangan sekadar warna biru/cokelat! | `Low KM` (`446`, cokelat) ≈ `Low DEC` (`444`, biru); `High DEC` (`169`) > `High KM` (`78`) | Kesepakatan struktural kuat di zona rendah; DEC lebih sensitif di zona batas | ID warna mengikuti nomor klaster mentah yang tertukar antara `C0` dan `C1` |
| **FIG-08 & TBL-10** | Leave-One-Quadrant CV & Ablasi 11-Feat | Gap sempit sekitar `0` (`Panel B`), trade-off waktu (`C`), & kejatuhan batang oranye (`D`) | Mean gap KM `-0.0062` & DEC `-0.0135`; **`11-feat`: Sil KM `0.222` & noise HDB `75.15%`** | Model lolos validasi blok geografis; fitur lingkungan mendilusi sinyal termal | Penurunan DEC di kuadran `SW` (`0.7723`) akibat sedikitnya sel kronis (`5` sel `C2`) |
| **FIG-09** | Ketidaksepakatan Batas (`108` sel) | Matriks 3×3 (`90` sel pindah `Mod -> High` di DEC) & tangga median Panel C | **Konkordansi `87.34%` (`745/853`, `ARI=0.7700`)**; `108` sel punya median `13` hari api | Perselisihan terjadi sehat persis di zona transisi `Moderate–High`, bukan acak | Zona perselisihan `108` sel perlu ditandai sebagai area waspada batas |

---

## 5. Tahap `[OR]` — Kerentanan, Prioritisasi & 6 Modul MILP

| ID | Visualisasi | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **VULN-01, FIG-12, MAP-04, TBL-11** | Profil & Peta Kerentanan Post-Hoc | Kenaikan monotonis kotak (`VULN-01`), baris `HDBSCAN -1` pekat (`FIG-12`), & checkbox QA (`MAP-04`) | `15` profil terverifikasi; HDBSCAN `-1` (`25.46` hari, `4.195 MW/km²`) melampaui `C1..C7` | Kategori kerentanan mencerminkan kesenjangan fisik nyata pasca-klaster | `Zero-Det (249)` bertanda `QA Caveat`; label bukan probabilitas kebakaran |
| **FIG-10, MAP-05, TBL-12** | Prioritisasi 4-Faktor & Sensitivitas | Batas vertikal **`0.776` (`Tier-1 Cutoff`)** & kestabilan `Spearman ρ` (`Panel C`) | `85` Tier-1 dari `362.6335`; **`20/20` Top-20 = noise `-1`**; sensitivitas **`ρ >= 0.9874`** | Prioritas memadukan kerentanan+koridor+jarak serta tahan perubahan bobot | Jarak keterpencilan memakai proksi garis lurus ke Hub Pekanbaru |
| **FIG-11 & TBL-13** | 6 Modul MILP `M1–M6` (`HiGHS`) | Label merah `INFEASIBLE` di `18B CAPEX`, garis batas `40 kru/base`, & pelandaian `Rapid 35km` | M1 `33.59%` (`10` base); M3/M4 `100%` (Phase 8); M6 Pareto `43.98% → 100%` (`15B–65B`) | Optimasi eksak MILP mengungguli heuristik naif `+9.82 s.d. +40.73 pp` | **100% `SYNTHETIC_SCENARIO`**; v3 *decoupled* M3+M4 sisakan `9.66` unstaffed |
| **FIG-11B & MAP-08** | Peta Lokasi Base, Relay & Cakupan | Sel merah muda `Uncovered Tier-1` & tabel Pareto interaktif bawah `MAP-08` | `10` markas jangkau `202` sel (`38/85` Tier-1); `8` relay hubungkan `10/10` markas via `110km` | Memvisualisasikan cakupan `35 km`, celah geografis tersisa, & konektivitas Pekanbaru | Peta HTML lama `07_optimized_infrastructure.html` punya bug JS `g.lon_rep_lon` (`FIG-11B` ganti dari Parquet) |

---

## 6. Aplikasi 12 Halaman & Simulator 3D (`P01`–`P12`, `v3`)

| ID | Halaman / Elemen | Hal Utama yang Diperhatikan | Temuan Kunci | Kesimpulan 1-Kalimat | Caveat Wajib |
|---|---|---|---|---|---|
| **APP-P01, P03, P05..P09, TBL-14** | Halaman Dashboard v3 (`P01`–`P11`) | Banner guardrails, kolom `metric_scope`, kotak kuning `SYNTHETIC`, 3 tab P05 & P07 | Seluruh 12 halaman lulus `AppTest`; P01–P09 terekam bersih via Playwright Chromium | Ekosistem terpadu untuk inspeksi data, kurva, peta Leaflet, dan ekspor evidence | `P01` sub-caption masih `v2`; `P08` mewarisi error JS `g.lon_rep_lon` dari Peta 07 |
| **DIAG-03, APP-P12, APP-P12B, TBL-15, APP-INT-04** | **Page 12 — Simulator 3D v3** | Peta WebGL `MapLibre + deck.gl`, kotak peringatan oranye HUD, `Mode A vs Mode B`, KPI Zona E | Mode A sama (`33.59%`), **Mode B ubah demand (`KM 34.76% / HDB 34.08% / DEC 34.78%`)**; Peak `41.76 MB` | Simulator strategi interaktif berbasis data & model ML terverifikasi dengan kontrol penuh | **Analytical extrusion** $\neq$ terrain (`TERRAIN_ELEVATION_UNAVAILABLE`); `9.66 unstaffed`; watermark CARTO headless; drag fisik `NOT_VERIFIED` |
