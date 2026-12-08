# FIREGUARD ID v3 — Visualization Reading Guide QA & Acceptance Report

- **Branch Audit:** `prototype-v3` (Base commit panduan `9bbd70d050013a5446d8e43f88eff86ec2687067` atas baseline kode `a263251bda9eeb17f8c5325798b5c19f5eebf4ee`)
- **Branch Referensi Dilindungi:** `prototype` & `prototype-v2` tidak tersentuh
- **Validator Otomatis:** [`scripts/documentation/validate_reading_guide_qa.py`](../../scripts/documentation/validate_reading_guide_qa.py) & [`reports/documentation/_reading_guide_qa_results.json`](_reading_guide_qa_results.json)

---

## 1. Statistik Inventarisasi Visualisasi (`README.md`)

Total elemen visual diinventarisasi dalam [`README_VISUALIZATION_READING_MANIFEST.csv`](README_VISUALIZATION_READING_MANIFEST.csv): **`59` item** *(ditambah `5` lencana SVG jarak jauh `shields.io` pada header README yang dicatat terpisah)*:

| Kategori Visualisasi | Jumlah Ditemukan | `PASSED` | `PARTIAL` | `NOT_VERIFIED` | `FAILED` / Missing | Penjelasan Status Non-`PASSED` |
|---|---:|---:|---:|---:|---:|---|
| **Gambar PNG Tertanam (36/36)** | **36** | 34 | 2 | 0 | 0 | `APP-P12` (`PARTIAL`: basemap tile CARTO menampilkan watermark *API KEY REQUIRED* di Chrome headless; overlay `deck.gl` 100% aktif) & `APP-P08` (`PARTIAL`: halaman normal, namun menyematkan `07_optimized_infrastructure.html` yang error JS `g.lon_rep_lon`) |
| **Diagram Mermaid (`DIAG-01..03`)** | **3** | 3 | 0 | 0 | 0 | Ketiga blok sintaksis valid (`flowchart TD` & `flowchart LR`) & terverifikasi terhadap kode `dec_model.py`, `pipeline.py`, & `src/deployment/` |
| **Tabel Terstruktur (`TBL-01..16`)** | **16** | 16 | 0 | 0 | 0 | Seluruh baris & angka cocok langsung dengan JSON/CSV/Parquet repositori (`v2_source_status.csv`, `*_experiments.json`, `module*_report.json`, `v3_benchmark_telemetry.json`) |
| **Grup Interaktif App/HTML (`APP-INT-01..04`)** | **4** | 2 | 1 | 1 | 0 | `APP-INT-03` (`PARTIAL`: peta HTML `02/03/06` bersih, peta `07` bug JS `g.lon_rep_lon`); `APP-INT-04` (`NOT_VERIFIED`: interaksi drag/klik pointer fisik manusia di `Page 12` WebGL desktop belum diverifikasi langsung) |
| **TOTAL KESELURUHAN** | **59** | **55** | **3** | **1** | **0** | **0 file gambar hilang**; **59/59 terbahas di Main Reading Guide** |

---

## 2. Validasi Teknis Dokumen & Tautan Relatif

| Berkas Deliverable | Baris | Ukuran | Tautan Relatif Valid | Tautan File Rusak | Anchor `#` Rusak | Code Fences Seimbang | Klaim Klasifikasi Terlarang |
|---|---:|---:|---:|---:|---:| :---: |---:|
| [`docs/documentation/README_VISUALIZATION_READING_GUIDE.md`](../../docs/documentation/README_VISUALIZATION_READING_GUIDE.md) | 921 | 162,480 B | **148** | **0** | **0** | `True` (`1` Mermaid) | **0** |
| [`docs/documentation/FIREGUARD_VISUALIZATION_CHEATSHEET.md`](../../docs/documentation/FIREGUARD_VISUALIZATION_CHEATSHEET.md) | 74 | 11,946 B | **3** | **0** | **0** | `True` | **0** |
| [`docs/documentation/FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md`](../../docs/documentation/FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md) | 75 | 11,507 B | **3** | **0** | **0** | `True` | **0** |
| [`reports/documentation/README_VISUALIZATION_READING_MANIFEST.csv`](README_VISUALIZATION_READING_MANIFEST.csv) | 60 (59 item) | — | 36 PNG valid on disk | **0** | — | — | **0** |

---

## 3. Audit Inkonsistensi & Keterbatasan yang Ditemukan Selama Pemeriksaan

1. **Bug JS pada HTML Statis `07_optimized_infrastructure.html` (`src/visualization/maps.py`):** Menyebabkan galat `Invalid LatLng object: (0.9367, undefined)` akibat `g.lon_rep_lon` (seharusnya `g.land_rep_lon`); turut direkam pada tangkapan `APP-P08`. Dijelaskan transparan di Guide Modul 6 & Cheatsheet tanpa memanipulasi `outputs/` lama; README menggunakan `FIG-11B` (dari Parquet murni) sebagai pengganti sah.
2. **Perbedaan Label Versi Warisan di UI/Laporan Lama:** `p01_overview.py` L24 sub-caption & `p10_reproducibility.py` L59 masih memuat string `v2`/`11-Page` walau app berjalan di **FIREGUARD ID v3 (`12` halaman)**, serta `FINAL_REPORT_LMOP.md` L10 masih menulis `Teknologi Informasi` dibanding commit `44f9287` (`Teknologi Rekayasa Perangkat Lunak`).
3. **Skala Korelasi (`Raw` vs `log1p`) & Mismatch Legenda Warna `EVAL-02`:** Korelasi `r(fire_days, active_years_count)` bernilai `0.407` pada skala mentah vs `0.9244` setelah `log1p` (`EDA-04`); sementara warna biru/cokelat pada `EVAL-02` antara K-Means dan DEC tertukar karena pemetaan warna memakai `cluster_id` acak (`C0` K-Means = Moderate `329` vs `C0` DEC = Low `444`). Keduanya dijelaskan eksplisit agar pembaca tidak salah tafsir.
4. **Basemap CARTO Headless & Interaksi Fisik `Page 12`:** Watermark *API KEY REQUIRED* tampil di tile basemap CARTO headless Chrome (`APP-P12`), dan interaksi pointer manual *Click-to-Place* / *Drag* pada desktop interaktif tetap diberi status jujur `NOT_VERIFIED` pada level browser manual (logika state & *engine* penuh telah lulus via `98` tes `pytest`).

---

## 4. Matriks Acceptance Criteria (Section 12 Master Prompt)

| # | Kriteria Penerimaan | Status | Bukti Pendukung |
|---:|---|---|---|
| 1 | Seluruh visualisasi README telah diinventarisasi | `PASSED` | [`README_VISUALIZATION_READING_MANIFEST.csv`](README_VISUALIZATION_READING_MANIFEST.csv) (`59/59` item) |
| 2 | Setiap visualisasi memiliki penjelasan cara membaca | `PASSED` | `uncovered_manifest_ids_in_guide = []` di Reading Guide |
| 3 | Seluruh grafik memiliki interpretasi sumbu dan metrik | `PASSED` | Modules 1–6 di Reading Guide (`EDA-01..04`, `FIG-02..11`, `MOD-DEC`, `EVAL-01`, `VULN-01`) |
| 4 | Seluruh peta memiliki interpretasi spasial dan legenda | `PASSED` | `FIG-01`, `EDA-05`, `MAP-01/04/05/08`, `EVAL-02`, `FIG-06B`, `FIG-11B` |
| 5 | Seluruh diagram memiliki penjelasan alur | `PASSED` | `DIAG-01` (Bagian 0), `DIAG-02` (Modul 2C), `DIAG-03` (Modul 8) + Storytelling Diagram |
| 6 | Seluruh tabel memiliki penjelasan kolom dan nilai penting | `PASSED` | `TBL-01..16` (100% dibahas beserta definisi metrik & *metric scope*) |
| 7 | Ketiga algoritma dijelaskan secara konseptual & implementatif | `PASSED` | Modul 2A (`K-Means`), 2B (`HDBSCAN` murni MST), 2C (`DEC/IDEC` `1,524` params) |
| 8 | Hyperparameter tuning dijelaskan berdasarkan hasil aktual | `PASSED` | Modul 3 (`k=2..8`, `120` run HDBSCAN gate `<=25%`, DEC `lr/bs/gamma` & ablasi) |
| 9 | Evaluasi model dijelaskan secara kritis | `PASSED` | Modul 4 (pemisahan *feature vs latent* & *662 vs 853*, *Spatial CV*, *108* batas sel) |
| 10 | Hubungan clustering hingga optimasi dijelaskan | `PASSED` | Modul 5–6 & Bagian Penutup *Cross-Visualization Storytelling* |
| 11 | Dashboard 12 halaman dibahas sesuai bukti yang tersedia | `PARTIAL` | Modul 7 membahas `P01–P12` berdasar kode & `9` screenshot Chromium; 4 halaman pendukung (`APP-INT-01`) & bug Map `07` di `P08` dicatat transparan |
| 12 | Simulator 3D dijelaskan dengan benar (*extrusion* $\neq$ *terrain*) | `PARTIAL` | Modul 8 membahas detail arsitektur, `Mode A vs B`, KPI Zone E, & pembedaan mutlak `TERRAIN_ELEVATION_UNAVAILABLE`; interaksi pointer manual desktop tetap `NOT_VERIFIED` |
| 13 | Seluruh caveat metodologis dipertahankan | `PASSED` | 12 Aturan Emas + kotak peringatan *Interpretation Warning* di tiap visual krusial |
| 14 | Tersedia narasi presentasi akademis | `PASSED` | [`FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md`](../../docs/documentation/FIREGUARD_ACADEMIC_PRESENTATION_NOTES.md) & Section E Guide |
| 15 | Tersedia *potential examiner questions* | `PASSED` | `18 / 18` pertanyaan penguji & jawaban berbasis bukti di Guide |
| 16 | Tersedia glosarium & formula matematis | `PASSED` | `35` istilah (`Definisi Sederhana`, `Teknis`, `Penerapan`, `Visual`) + 5 blok formula |
| 17 | Seluruh 5 berkas output wajib tersedia | `PASSED` | Guide, Reading Manifest, Cheatsheet, Presentation Notes, & QA Report tersedia di disk |
| 18 | QA Report selesai & diverifikasi otomatis | `PASSED` | `validate_reading_guide_qa.py` mengonfirmasi `0` file rusak, `0` anchor rusak, `0` klaim terlarang |

> **Ringkasan Status Keseluruhan:** `16` kriteria berstatus **`PASSED`**, `2` kriteria integratif UI/3D browser fisik berstatus **`PARTIAL`** secara jujur sesuai kondisi verifikasi desktop manual (`APP-P08`, CARTO headless watermark, & pointer drag `APP-INT-04`), serta `0 FAILED` / `0 BLOCKED`.
