# Dokumentasi Perbaikan Deployment Streamlit Cloud — FIREGUARD ID v3

**URL Deployment:** `https://fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app/`  
**Repository & Branch:** `ghof-am/fireguard-id` (`prototype-v3`)  
**Entrypoint:** `src/application/app.py`  
**Status Akhir:** **RESOLVED & RUNNING** *(Sinkronisasi sukses pada commit `6697291`, `380f8dc`, dan `3fdbb7b`)*

---

## 1. Kronologi & Gejala Kegagalan Awal

Meskipun proses instalasi `162` paket Python pada container Streamlit Community Cloud selesai bersih (`Python 3.14.10`, `streamlit==1.68.0`, `fastapi==0.167.0`, `uvicorn==0.56.0`, `starlette==1.10.0`, `pandas==3.1.2`, `plotly==7.2.0`, `pyarrow==24.0.0`), container aplikasi selalu gagal saat pemeriksaan kesehatan (`healthcheck`):

```text
[00:48:54] ❗️ The service has encountered an error while checking the health of the Streamlit app:
Get "http://localhost:8501/healthz": read tcp 127.0.0.1:40548->127.0.0.1:8501: read: connection reset by peer
Error loading ASGI app. Attribute "api" not found in module "app".
```

**Dampak:** Aplikasi tidak pernah menyala di port `8501` walaupun proses build/instalasi dependensi sudah berhasil.

---

## 2. Akar Masalah Teknis (*Root Cause*)

1. **Perbedaan Versi Lokal vs Streamlit Cloud:**
   Di `requirements.txt`, versi Streamlit ditulis tanpa batas atas (`streamlit>=1.44.0`). Secara lokal terpasang `streamlit 1.44.1`, sedangkan Streamlit Cloud otomatis memasang versi terbaru **`streamlit==1.68.0`** bersama `starlette==1.10.0` dan `uvicorn==0.56.0`.
2. **Mekanisme *AST ASGI Auto-Discovery* pada Streamlit >= 1.53 (`1.68.0`):**
   Sebelum menyalakan dashboard Streamlit normal, CLI Streamlit `1.68.0` memanggil `streamlit.web.server.app_discovery.discover_asgi_app(Path(main_script_path))`. Fungsi `_find_asgi_app_assignments()` memindai seluruh pohon AST (`ast.walk(tree)`) dari `src/application/app.py` untuk mencari penugasan konstruktor ASGI yang dikenal (`FastAPI(...)`, `Starlette(...)`, `st.App(...)`).
3. **Bentrok Desain File Tunggal (`app.py` sebelumnya):**
   Sebelumnya, `src/application/app.py` menggabungkan dua peran dalam satu file:
   - Mengimpor `from fastapi import FastAPI, HTTPException` dan mendefinisikan `api = FastAPI(...)` (variabel **lokal** di dalam fungsi `create_api()`), serta `app = create_api()`.
   - Mendefinisikan `run_streamlit_dashboard()`.
   Akibat `ast.walk(tree)` menelusuri hingga ke dalam badan fungsi `create_api()`, pemindai AST mendeteksi `api = FastAPI(...)` dan menyimpulkan bahwa `src/application/app.py` adalah module ASGI Uvicorn dengan string impor **`app:api`**.
4. **Kegagalan Boot Uvicorn:**
   Streamlit Cloud kemudian memanggil `bootstrap.run_asgi_app("app:api", ...)`, tetapi atribut `api` tidak ada di level modul `app.py` (karena `api` berada di lingkup lokal `create_api()`). Uvicorn berhenti dengan galat:
   `Error loading ASGI app. Attribute "api" not found in module "app".`
   sehingga `/healthz` pada port `8501` mengalami *connection reset*.

```mermaid
flowchart LR
    A["streamlit run src/application/app.py (v1.68.0)"] --> B["discover_asgi_app() memindai AST app.py"]
    B -- "SEBELUM FIX: temukan `api = FastAPI(...)` di AST" --> C["Mode ASGI: uvicorn app:api"]
    C -- "Attribute 'api' bukan variabel global modul" --> D["CRASH & /healthz connection reset"]
    B -- "SESUDAH FIX: 0 FastAPI AST di app.py" --> E["Mode Dashboard: run_streamlit_dashboard()"]
    E --> F["12 Halaman Streamlit Live di :8501"]
```

---

## 3. Daftar Perbaikan yang Dilakukan

### Perbaikan 1 — Dekopling Backend FastAPI dari Entrypoint Streamlit (`Commit 6697291`)
- **File baru `src/application/api.py` (`121` baris):**
  Memindahkan seluruh logika endpoint REST API (`_load_decision_data`, `create_api`, `/health`, `/summary`, `/priorities/top`, `/grid/{grid_id}`, `/optimization/summary`, dan `app = create_api()`) ke modul tersendiri `src/application/api.py` (dapat dijalankan terpisah melalui `uvicorn src.application.api:app`).
- **Pembaruan `src/application/app.py` (`-105/+11` baris):**
  - Menghapus total impor `FastAPI` serta pemanggilan `FastAPI(...)` dan `app = create_api()` dari AST `src/application/app.py`.
  - Mengubah `create_api()` di `app.py` menjadi *lazy factory wrapper*:
    ```python
    def create_api(repo_root: Path | None = None) -> Any:
        from src.application.api import create_api as _build_api
        return _build_api(repo_root=repo_root)
    ```
  - **Hasil:** Pemeriksaan AST pada `src/application/app.py` mengembalikan `fastapi imports in app.py AST: []` sehingga `discover_asgi_app()` melihat file ini murni sebagai dashboard Streamlit, sementara seluruh uji unit & kontrak yang mengimpor `from src.application.app import create_api` tetap 100% kompatibel.

### Perbaikan 2 — Guard *FutureWarning* Grafik Plotly & Orientasi Tabel Mode B (`Commit 380f8dc`)
Selama pengujian browser end-to-end lintas 12 halaman pasca-pemisahan `api.py`, ditemukan dua bug runtime yang juga memengaruhi stabilitas dashboard pada pengguna interaktif:

1. **Perlindungan `FutureWarning` pada `run_streamlit_dashboard()` (`src/application/app.py` +9 baris):**
   - **Masalah:** Pemanggilan `plotly.express.bar()` (`p12_3d_deployment_simulator.py:656` dan `p01_overview.py:56`) memicu `FutureWarning` internal pada kombinasi `plotly` + `pandas` (`Pass (name,) instead of name` di `grouped.get_group`), yang dalam kondisi filter warning tertentu tereskalasi menjadi exception tak tertangani dan merusak render halaman.
   - **Solusi:** Menambahkan:
     ```python
     warnings.filterwarnings("default", category=FutureWarning)
     warnings.filterwarnings(
         "ignore",
         message=".*length-1 tuple to get_group.*",
         category=FutureWarning,
     )
     ```
2. **Perbaikan Orientasi DataFrame `Mode B` (`src/application/pages/p12_3d_deployment_simulator.py` +3/-1 baris):**
   - **Masalah:** Saat mengaktifkan `Mode B — Model-Aware Demand` di Halaman 12, `result.demand_weight_meta["per_cluster_weights"]` berbentuk `dict[cluster_id, dict_metrics]`, namun dipassing langsung ke `pd.DataFrame(...)`. Akibatnya ID klaster menjadi nama kolom dan tipe data `int`/`str`/`bool`/`float` tercampur di satu kolom, menimbulkan `pyarrow.lib.ArrowInvalid: Could not convert 'Cluster 0 ...' with type str: tried to convert to int64`.
   - **Solusi:** Mengonversi dictionary menjadi daftar baris (`list(pcw_raw.values()) if isinstance(pcw_raw, dict) else list(pcw_raw)`) sebelum membentuk `pd.DataFrame(pcw_rows)`.

---

## 4. Bukti Verifikasi (Lokal & Streamlit Cloud)

1. **Log Streamlit Community Cloud (`fireguard-idgit-ldc8t3jryt7qfgrdnqrffk.streamlit.app/`):**
   - Sebelum perbaikan (`00:48:54`): Gagal dengan `Error loading ASGI app. Attribute "api" not found in module "app".`
   - Setelah push `6697291` (`01:05:04`–`01:05:07`), `380f8dc` (`01:15:21`–`01:15:24`), dan `3fdbb7b` (`01:24:44`–`01:24:46`): Streamlit Cloud menarik pembaruan dari GitHub dan melaporkan **`🔄 Updated app!`** secara bersih tanpa galat startup maupun `/healthz`.
2. **Verifikasi Otomatis (`pytest`):**
   - `python -m pytest tests/unit/test_api.py tests/integration/test_pipeline_contracts.py tests/unit/test_v2_streamlit_app.py -q` -> **`18 passed in 30.97s`**.
   - `python -m pytest tests/unit/test_v3_deployment_data_and_models.py tests/unit/test_v3_deployment_engine.py tests/unit/test_v3_deployment_ui_and_perf.py -q` -> **`23 passed in 307.39s`**.
   - `python -m pytest tests/unit/test_v3_deployment_ui_and_perf.py -q` (pasca `380f8dc`) -> **`3 passed in 190.09s`**.
3. **Verifikasi Browser Chrome (`http://localhost:8502`):**
   - Seluruh 12 halaman (`P01`–`P12`), Mode A vs Mode B, kontrol MILP, WebGL MapLibre/deck.gl, serta reload halaman `P01` terverifikasi `hasError: false` (`0` JS/WebGL/PyArrow/FutureWarning error).

---

## 5. Catatan Pemeliharaan Agar Tidak Terulang

- **Jangan menempatkan konstruktor ASGI (`FastAPI(...)`, `Starlette(...)`, `st.App(...)`)** maupun impornya di level AST file entrypoint Streamlit (`src/application/app.py`). Gunakan selalu modul terpisah (`src/application/api.py`) jika ingin menyertakan backend API dalam repository yang sama.
- Jika suatu saat ingin membatasi perubahan perilaku major Streamlit antar-rilis di Cloud, pertimbangkan menyematkan batas atas minor atau pin versi yang teruji di `requirements.txt` apabila ada pemecahan kompatibilitas baru di rilis mendatang.
