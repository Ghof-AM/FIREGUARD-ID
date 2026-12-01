# FIREGUARD ID v2 — Phase 3 Google Colab Readiness & Execution Report

**Report Timestamp (UTC):** `2026-12-01T14:59:00Z` (`2026-12-01T21:59:00+07:00`) *(updated from initial `2026-12-01T02:19:15Z` offline report)*  
**Author / Verifier:** `qa_finalizer` (Priority 5) + `colab_sync` (live Colab browser verification sync)  
**Branch / Baseline:** `prototype-v2` (commit `7cbdf04`, branched from `prototype` @ `45b1627`, untouched)  
**Companion Manifest:** [`reports/finalization_v2/colab_execution_manifest.csv`](colab_execution_manifest.csv)  
**Live Cloud Execution Verdict:** **`PASSED_CPU_LIVE` (Cells 1–5 Verified Live on Google Colab CPU Fallback)** *(Offline compatibility checks **PASSED**; live browser execution of Cells 1–5 **PASSED** on `Google Compute Engine Python 3` CPU fallback [`2` cores, `12.67 GB` RAM, `107.72 GB` Disk]; T4 GPU `RuntimeService/CreateAssignment` **`TIMED_OUT / NOT_VERIFIED`** [`>3m` pending]; optional Cell 6 `stages=['all']` & `cloudflared` tunnel **`NOT_RUN`**.)*

---

## 1. Honest Execution Status Summary (Section 7.1 & 7.5)

| Scope | Status | Evidence & Basis |
|---|---|---|
| **Offline Colab Compatibility & Packaging** | **`PASSED` (Verified Locally & via `pytest`)** | `requirements-colab.txt`, `notebooks/00_colab_quickstart.ipynb` (`nbformat` `4.4` valid), `docs/COLAB_SETUP.md`, `src/utils.py` (`is_colab_runtime()`, `get_hardware_diagnostics()`, `resolve_path()` `FIREGUARD_*_DIR` overrides, `tempfile.gettempdir()`), and `tests/unit/test_v2_colab_and_dec.py` (`4/4` pass). |
| **Live Google Colab VM Execution — Cells 1–5 Quickstart** | **`PASSED_CPU_LIVE` (`2026-12-01T14:59Z`)** | Executed `https://colab.research.google.com/github/Ghof-AM/FIREGUARD-ID/blob/prototype-v2/notebooks/00_colab_quickstart.ipynb` (cloning `prototype-v2` commit `7cbdf04` into `/content/FIREGUARD-ID`) in an authenticated Colab browser session after clicking `"Tetap jalankan"` (`"Run anyway"`). Cells 1–5 completed cleanly (~30s total) on CPU fallback (`12.91s` stage sum, `0` warnings/errors). |
| **Live Google Colab T4 GPU Runtime Allocation** | **`TIMED_OUT / NOT_VERIFIED`** | `GPU T4` was selected and clicked, but `RuntimeService/CreateAssignment` remained `[pending]` for `>3m` before page reload connected to CPU fallback (`torch 2.14.1+cpu`, `cuda_available: false`, `gpu_name: null`). |
| **Live Optional Cell 6 (`stages=['all']` & `cloudflared` Tunnel)** | **`NOT_RUN`** | Full clustering/MILP (`stages=['all']`) on Colab and `cloudflared` Quick Tunnel (`COLAB-09`) were left untouched after Cells 1–5 quickstart succeeded. |

> [!IMPORTANT]
> `notebooks/00_colab_quickstart.ipynb` remains an unmodified clean unexecuted template in git (`0/5` executed code cells, `execution_count=null`, `outputs=[]`), while live browser verification evidence from `2026-12-01T14:59Z` is documented transparently in this report and [`colab_execution_manifest.csv`](colab_execution_manifest.csv).

---

## 2. Offline Colab Compatibility Verification

### 2.1 Dependency & Package Safety (`requirements-colab.txt`)
Inspected [`requirements-colab.txt`](../../requirements-colab.txt) (`22` declared runtime/app packages with conservative lower bounds):
- **Preserves Colab Pre-Installed CUDA PyTorch:** Intentionally omits `torch`, `torchvision`, and `torchaudio` so `pip install -q -r requirements-colab.txt` does **not** overwrite Google Colab's pre-installed CUDA PyTorch binary or trigger ABI kernel-restart prompts.
- **Lower-Bound Compatibility:** Uses Colab-safe lower bounds (`pandas>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.11.0` for HiGHS `milp`, `scikit-learn>=1.3.0` for built-in `HDBSCAN`, `shapely>=2.0.0`, `pyarrow>=14.0.0`, `streamlit>=1.38.0`, `fastapi>=0.110.0`, `nbformat>=5.9.0`, `nbclient>=0.10.0`, `python-dotenv>=1.0.0`, `tifffile>=2024.0.0`, `requests>=2.31.0`).
- **Clean Venv Verification:** Verified in Phase 2 (`02_CLEAN_EXECUTION_REPORT.md`) that all 24 dependencies across `requirements.txt` / `requirements-colab.txt` import cleanly with `0` FIREGUARD dependency conflicts.

### 2.2 Notebook Schema & Cell Audit (`notebooks/00_colab_quickstart.ipynb`)
Validated via `nbformat.read(..., as_version=4)` + `nbformat.validate(nb)`:
- **Format:** `nbformat 4.4`, `7` cells total (`2` markdown, `5` code), `0` Windows path leaks (`C:\Users`).
- **Cell-by-Cell Inspection:**
  1. **Cell 0 (Markdown):** Documents pilot area, SDG 13.1, and unsupervised + MILP scope.
  2. **Cell 1 (Code — Environment & Clone):** Detects `'google.colab' in sys.modules or os.path.exists('/content')`, clones `prototype-v2` into `/content/FIREGUARD-ID` when in Colab, and `os.chdir`s into the repo.
  3. **Cell 2 (Code — Colab Dependencies):** Installs `requirements-colab.txt` only when `IN_COLAB` is `True`.
  4. **Cell 3 (Code — Optional Drive Persistence):** `USE_DRIVE = False` by default; when enabled in Colab, mounts `/content/drive` and sets `FIREGUARD_OUTPUT_DIR=/content/drive/MyDrive/FIREGUARD-ID/outputs`.
  5. **Cell 4 (Code — Hardware Diagnostics):** Invokes `src.utils.get_hardware_diagnostics()` to log Python version, OS, logical cores, RAM (`GB`), `is_colab`, `drive_mounted`, `temp_dir`, `torch_version`, `cuda_available`, `gpu_name`, and package versions.
  6. **Cell 5 (Code — Fast Pipeline Check):** Runs `run_pipeline(stages=['data', 'features', 'eda', 'vulnerability', 'prioritization', 'visualization'], execution_mode='cached')`. *(Note: omits `clustering` and `optimization` by default for fast smoke execution; Cell 6 documents `run_pipeline(stages=['all'], execution_mode='cached')` and CLI `--mode cached|full_acquisition|offline`.)*
  7. **Cell 6 (Markdown — Full Pipeline & `cloudflared` Preview):** Documents full `--stages all` execution and read-only `cloudflared` HTTPS tunnel launch for Streamlit port `8501`.

### 2.3 Cross-Platform Path & Persistence Audit (`src/utils.py` & `docs/COLAB_SETUP.md`)
- **`MPLCONFIGDIR`:** `src/utils.py` line 21 sets `os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())`, avoiding any Windows `AppData` path construction on Colab Linux (`/tmp`).
- **Directory Overrides:** `resolve_path()` (lines 34–51) redirects `data/...` via `FIREGUARD_DATA_DIR` and `outputs/...` via `FIREGUARD_OUTPUT_DIR` when set, while defaulting cleanly to repository-relative paths. *(Limitation noted in Phase 2: `reports/` is not redirected by an env var and remains relative to `repo_root`, which works cleanly inside `/content/FIREGUARD-ID`.)*
- **Hardware Auto-Detection:** `src/models/dec_model.py` automatically selects `cuda` if `torch.cuda.is_available()` and falls back cleanly to `cpu` (`tests/unit/test_v2_colab_and_dec.py` verifies CPU execution).
- **Secret Hygiene:** `docs/COLAB_SETUP.md` instructs reading `FIRMS_MAP_KEY` via Colab `userdata.get('FIRMS_MAP_KEY')` and never commits secrets into notebooks.

---

## 3. Resource Footprint & Observed / Estimated Colab Runtime & Cost Profile

Storage counts below were measured directly on disk (`2026-12-01`), Cells 1–5 CPU fallback timings were **observed live on Google Colab (`2026-12-01T14:59Z`, commit `7cbdf04`)**, while T4 GPU and full `stages=['all']` durations remain engineering estimates because T4 allocation timed out (`>3m`) and Cell 6 (`stages=['all']` / `cloudflared`) was not executed:

| Resource / Stage | Measured Local Footprint / Duration | Colab Free T4 GPU (12.7 GB RAM) | Colab CPU-Only Fallback (Live Observed `2026-12-01T14:59Z`) | Status |
|---|---|---|---|---|
| **Disk — Tracked Repo + `data/raw` + `data/processed` + `data/split` + `outputs`** | `data/raw`: `49.47 MB` (`6` files); `data/processed`: `4.47 MB` (`15` files); `data/split`: `0.28 MB` (`15` files); `outputs`: `5.86 MB` (`48` files) | `~60–80 MB` clone + deps (`<1%` of `107.72 GB` Colab disk) | `~60–80 MB` (`107.72 GB` Colab disk reported) | **Measured / Live Disk Verified** |
| **Disk — Full `data/external/` (incl. gitignored raw tile caches)** | `269.38 MB` (`643` files) | `~270 MB` if synced from Drive / re-acquired (`<0.5%` of `107.72 GB` disk) | `~270 MB` | **Measured on disk** |
| **Pipeline Fast Subset (`data,features,eda,vuln,prio,viz`, `--mode cached`)** | `10.745 s` (Phase 2 isolated `offline` run; `~10–15 s` local) | `~15–30 s` *(estimate; T4 `TIMED_OUT / NOT_VERIFIED`)* | **`12.91 s` stage sum** (`~15 s` Cell 5; **`~30 s` total Cells 1–5**) | **Observed Live (CPU Fallback)** |
| **Full Pipeline (`--stages all --mode cached`)** | `549.748 s` (`~9m 10s` on RTX 4050 local) | `~8–12 min` *(estimate; `NOT_RUN`)* | `~12–18 min` *(estimate; `NOT_RUN`)* | **Estimated (`NOT_RUN`)** |
| **Peak / Available RAM** | Fits cleanly inside `15.71 GB` host RAM (853-cell matrix is `853 × 4` / `853 × 125`) | `< 2.5 GB` peak *(estimate; `12.67 GB` tier)* | **`12.67 GB` VM RAM** (`0` OOMs across Cells 1–5) | **Observed VM RAM / Estimated Peak** |
| **Compute Cost** | `$0` (local) | `$0` (Free Tier T4; `TIMED_OUT` >3m) | **`$0` (Free Tier CPU Fallback)** | **Observed Live ($0)** |

---

## 4. Verbatim Live Google Colab Browser Execution Record (`2026-12-01T14:59Z` / `21:59 WIB`)

- **Notebook URL Verified:** `https://colab.research.google.com/github/Ghof-AM/FIREGUARD-ID/blob/prototype-v2/notebooks/00_colab_quickstart.ipynb` (cloning `prototype-v2` commit `7cbdf04` into `/content/FIREGUARD-ID`).
- **Account & Trust Gate:** Authenticated Google Colab browser session; clicked `"Tetap jalankan"` (`"Run anyway"`).
- **Runtime Allocation & T4 Timeout Honesty Note:**
  - `GPU T4` was selected and clicked, but `RuntimeService/CreateAssignment` remained `[pending]` for `>3m` before page reload connected to CPU fallback (`TIMED_OUT / NOT_VERIFIED`).
  - Connected Runtime: `Google Compute Engine Python 3` CPU fallback (`2` logical CPU cores, `12.67 GB` RAM, `107.72 GB` Disk; `torch 2.14.1+cpu`, `cuda_available: false`, `gpu_name: null`).
- **Cell-by-Cell Observed Execution (`~30s` total across Cells 1–5 once connected):**
  1. **Cell 1 (`~2s`):** Python `3.13.18`, `Running in Google Colab: True`, `Working Directory: /content/FIREGUARD-ID`.
  2. **Cell 2 (`~5s`):** `pip install -q -r requirements-colab.txt` -> `Dependency check complete.`
  3. **Cell 3 (`<1s`):** `USE_DRIVE = False` -> `Using repository-local data/ and outputs/ directories.`
  4. **Cell 4 (`~8s`) `get_hardware_diagnostics()`:**
     - `python_version="3.13.18"`, `os_platform="Linux-6.6.159+-x86_64-with-glibc2.39"`, `cpu_logical_cores=2`, `is_colab=true`, `drive_mounted=false`, `temp_dir="/tmp"`, `ram_gb=12.67`, `torch_version="2.14.1+cpu"`, `cuda_available=false`, `gpu_name=null`.
     - Packages: `numpy 2.4.6`, `pandas 2.2.3`, `scipy 1.16.3`, `sklearn 1.6.1`, `shapely 2.2.0`, `pyarrow 23.0.1`, `yaml 6.0.3`, `matplotlib 3.10.0`, `seaborn 0.13.2`, `plotly 5.24.1`, `streamlit 1.67.0`, `fastapi 0.141.1`, `pytest 8.4.2`.
  5. **Cell 5 (`~15s` cell execution) `run_pipeline(stages=['data', 'features', 'eda', 'vulnerability', 'prioritization', 'visualization'], execution_mode='cached')`:**
     - Zero warnings/errors; loaded `595676` raw VIIRS -> clipped `15510` hotspots -> `853` grid cells (`4` locked baseline features, `(853, 125)` extended) -> `Moran's I=0.2020` -> vulnerability, prioritization, and all `8` Leaflet maps + visualization/system manifests.
     - Observed stage timings (s): `{'data': 3.554, 'features': 2.07, 'eda': 4.864, 'vulnerability': 0.702, 'prioritization': 0.145, 'visualization': 1.575}` (sum `12.91s`).
  6. **Optional Cell 6 (`stages=['all']` & `cloudflared` tunnel `COLAB-09`):** **`NOT_RUN`** (left untouched after Cells 1–5 quickstart succeeded).
- **Optional Future Re-Verification:** If T4 GPU allocation and live Streamlit preview are desired later, re-select **Runtime -> Change runtime type -> T4 GPU**, run `run_pipeline(stages=['all'], execution_mode='cached')`, and launch `cloudflared tunnel --url http://localhost:8501` per Cell 6 (terminating `streamlit`/`cloudflared` afterward).
