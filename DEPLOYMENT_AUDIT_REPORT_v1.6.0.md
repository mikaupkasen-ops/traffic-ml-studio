# LAPORAN AUDIT MENYELURUH, KEAMANAN, MULTIUSER, DAN KESIAPAN DEPLOYMENT
## Traffic ML Studio (Target Publikasi `mikaupkasen-ops/traffic-ml-studio`)

**Tanggal Audit:** 1 Desember 2026  
**Lingkungan Audit:** Windows • Python 3.10.0 • `scikit-learn 1.7.2` • `xgboost 3.2.0` • `streamlit 1.65.0`  
**Repository Target:** `https://github.com/mikaupkasen-ops/traffic-ml-studio.git` (Branch remote: `main`, commit awal `88a200f17ea5e8a324a867713c30bff01bda16c0`)

---

## 1. AUDIT MENYELURUH PROJECT (TAHAP 1)

Pemindaian rekursif dilakukan terhadap seluruh berkas non-virtualenv: **230 berkas** (**70 berkas Python**, **0 syntax error**).

### Matriks Status Audit Per Komponen

| No | Area / Modul Audit | Lokasi File | Kategori Status | Temuan Teknis & Tindak Lanjut |
|---|---|---|---|---|
| 1 | Struktur folder & dependensi modul | Seluruh direktori proyek | **Aman** | Struktur paket modular bersih; `pytest.ini` menetapkan `pythonpath = .`. |
| 2 | Entry point aplikasi | `app.py` | **Aman** | Berjalan langsung melalui `streamlit run app.py` dari root repository tanpa path absolut. |
| 3 | Import Python (47 modul) | 70 berkas `.py` | **Perlu konfigurasi** | `scipy` dan pin versi `scikit-learn==1.7.2` + `xgboost==3.2.0` diperlukan pada `requirements.txt` untuk menjamin kecocokan deserialisasi `.joblib` di Linux. |
| 4 | Modul Random Forest | `models/random_forest.py` | **Aman** | Wrapper `RandomForestRegressor` stabil, *thread-safe* saat inferensi read-only, tidak dimodifikasi. |
| 5 | Modul XGBoost | `models/xgboost_model.py` | **Aman** | Wrapper `XGBRegressor` stabil, *thread-safe* saat inferensi read-only, tidak dimodifikasi. |
| 6 | Modul Preprocessing | `preprocessing/preprocessing.py` | **Aman** | `TrafficInputTransformer` memvalidasi 8 fitur fisik tanpa mengubah data sumber. |
| 7 | Optimasi Hyperparameter | `optimization/hyperparameter_optimizer.py`, `ui/hyperparameter_view.py` | **Perlu perbaikan** *(Diperbaiki)* | Ditemukan penggunaan `eval()` pada `ui/hyperparameter_view.py:85` saat parsing `Best_Parameters`. Telah diganti dengan `ast.literal_eval()` yang aman dari injeksi kode. |
| 8 | Optimasi Sinyal Lalu Lintas | `optimization/signal_optimizer.py`, `ui/signal_optimization_view.py` | **Perlu perbaikan** *(Diperbaiki)* | Sebelumnya membuat instance `TrafficPredictionEngine` duplikat terpisah di RAM. Telah disatukan memakai `get_shared_prediction_engine()`. |
| 9 | Modul Visualisasi (2D & 3D) | `visualization/visualization.py`, `ui/traffic_3d_view.py`, `ui/components/traffic_3d/` | **Aman** | Matplotlib memakai backend headless `Agg`; Plotly kompatibel penuh; Three.js r128 + OrbitControls 100% vendored offline (tanpa ketergantungan CDN eksternal). |
| 10 | Modul Evaluasi Model | `evaluation/evaluation.py`, `ui/model_evaluation.py` | **Aman** | Membaca artefak resmi lewat path relatif `PROJECT_ROOT`. |
| 11 | Batch Prediction & History | `ui/batch_prediction_view.py`, `prediction/prediction_engine.py` | **Perlu perbaikan** *(Diperbaiki)* | (a) Sebelumnya menulis CSV unggahan pengguna permanen ke `results/predictions_output/` (`export_csv=True`), berisiko tabrakan/kebocoran data antar-pengguna; diubah ke `export_csv=False` (in-memory). (b) Dataset tanpa target (seperti `sample_intersection.csv`) sebelumnya diblokir `NOT COMPATIBLE`; diperbaiki agar inferensi batch memvalidasi 8 fitur fisik dan memanggil `apply_mapping()`. (c) Ditambahkan batas ukuran file 10 MB & 50.000 baris serta dukungan Excel `.xlsx`. |
| 12 | Export Laporan | `ui/export_report_view.py` | **Aman** | Menggunakan `st.download_button` in-memory; menangani berkas yang belum ada secara elegan. |
| 13 | Modul Simulasi | `simulation/*.py`, `ui/simulation_view.py` | **Perlu perbaikan** *(Diperbaiki)* | Sebelumnya berbagi satu instance `@st.cache_resource SimulationRunner()` yang menulis XML/JSON ke `dataset/simulation/` & `results/simulation/` secara bersama. Diperbaiki agar tiap run di UI berjalan dalam `tempfile.TemporaryDirectory()` terisolasi dengan pembersihan otomatis. Binary native SUMO bersifat opsional (fallback ke mesin kinematik internal). |
| 14 | Halaman & Komponen UI (11 Menu) | `ui/*.py` | **Perlu perbaikan** *(Diperbaiki)* | 4 dekorator `@st.cache_resource` terpisah sebelumnya menduplikasi model 4x di RAM (~1.13 GB). Disatukan via `get_shared_prediction_engine()` (~388–428 MB RSS puncak). |
| 15 | Path Lokal & Direktori Kerja | Seluruh modul | **Aman** | Menggunakan `Path(__file__).resolve().parent.parent`; tidak ada path absolut Windows yang memblokir eksekusi Linux (referensi `C:\Program Files...` hanya berupa teks panduan opsional di `sumo_manager.py`). |
| 16 | Session State Streamlit | 5 berkas UI (22 referensi) | **Aman** | `st.session_state` otomatis terisolasi per sesi browser oleh arsitektur Streamlit; tidak ada kebocoran antar-pengguna. |
| 17 | Cache Streamlit | `ui/components.py`, `ui/*.py` | **Aman** | `@st.cache_resource` hanya menyimpan engine model read-only & status SUMO; `@st.cache_data` hanya memuat CSV artefak statis proyek, bukan unggahan pengguna. |
| 18 | Environment Variables & Secrets | `simulation/sumo_manager.py` | **Aman** | Hanya membaca `os.environ.get("SUMO_HOME")` (opsional). Tidak menggunakan Firebase, database lokal, atau API key eksternal. |
| 19 | Integrasi API / Layanan Eksternal | `ui/components.py:73` | **Aman** | Hanya memuat font Google Fonts Inter melalui CSS (aman dengan fallback system font jika offline). |
| 20 | Pengujian Otomatis | `tests/` (21 berkas + 1 berkas baru) | **Aman** | Seluruh test suite baseline (176 test) lulus 100%; ditambahkan test keamanan, upload, dan isolasi multiuser. |
| 21 | Validasi Hosting Publik Live | URL Hosting | **Belum dapat diverifikasi** | Menunggu persetujuan `git push` dan aktivasi deployment oleh pemilik akun GitHub/Streamlit Cloud. |

---

## 2. PEMERIKSAAN KEAMANAN & PRIVASI (TAHAP 2)

Pemindaian pola rahasia (*regex secret scan*) dilakukan pada seluruh berkas `.py`, `.js`, `.html`, `.css`, `.json`, `.toml`, `.ini`, `.txt`, dan `.log`:

- **API Keys / Tokens / Passwords / Private Keys:** **0 temuan**.
- **Berkas `.env` / `.streamlit/secrets.toml` / `.pem` / `.key` / `.db` / `.sqlite`:** **0 berkas ditemukan**.
- **Temuan Keamanan Kode:** 1 temuan `eval()` di `ui/hyperparameter_view.py:85` $\to$ **Sudah diperbaiki** menjadi `ast.literal_eval()`.
- **Temuan Path Lokal pada Log:** `logs/experiment.log` berisi path mesin pengembang lokal $\to$ **Dikecualikan via `.gitignore`** (`logs/` dan `*.log`).
- **Klasifikasi File untuk Repository Publik:**
  - **Wajib Diunggah:** Source code (`app.py`, `main.py`, `dataset/*.py`, `models/`, `preprocessing/`, `prediction/`, `optimization/`, `evaluation/`, `simulation/`, `visualization/`, `experiments/`, `ui/`, `tests/`), dataset contoh (`dataset/dummy_traffic.csv`, `dataset/sample_intersection.csv`), model terlatih resmi (`saved_models/synthetic_*.joblib/.json` + baseline `random_forest_*.joblib` & `xgboost_*.joblib`), artefak hasil evaluasi resmi (`results/metrics/`, `results/predictions/`, `results/optimization/`, `results/figures/`, `results/reports/`, `results/synthetic/`), dokumentasi, dan konfigurasi hosting (`requirements.txt`, `.streamlit/config.toml`, `render.yaml`, `.gitignore`, `README.md`).
  - **Dikecualikan via `.gitignore`:** `venv/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env*`, `.streamlit/secrets.toml`, `logs/`, `scratch/`, `saved_models/external_*` (artefak sementara hasil pytest), `results/predictions_output/*.csv`, `results/simulation/**/*.json`, `results/simulation/*.sumocfg`, `uploads/`, `user_uploads/`, `data/private/`, `*.db`, `*.sqlite*`.

---

## 3. ANALISIS KAPASITAS HOSTING: STREAMLIT COMMUNITY CLOUD VS RENDER (TAHAP 4)

### Profil Sumber Daya Aktual Terukur
- **Total ukuran file `saved_models/` yang dipublikasikan:** ~190.1 MB (file terbesar: `synthetic_random_forest_queue_length_optimized.joblib` = **52.17 MB** dan `synthetic_random_forest_delay_optimized.joblib` = **52.04 MB**).
  - Kedua file tersebut berada **di bawah batas keras GitHub 100 MB** (GitHub hanya menampilkan peringatan lunak > 50 MB; push standar berhasil tanpa Git LFS).
- **Konsumsi Memori (RSS) Terukur di Python 3.10:**
  - Base Python + library: **142.3 MB**
  - Setelah memuat seluruh 8 model aktif melalui shared engine: **387.6 MB RSS** (puncak sesaat: **427.6 MB**).
  - Sebelum optimasi shared cache, 4 engine terpisah berpotensi menembus **~1.13 GB** (OOM). Setelah konsolidasi `get_shared_prediction_engine()`, penggunaan RAM tetap aman di bawah kuota **1 GB Streamlit Community Cloud**.

### Perbandingan Platform Hosting

| Kriteria | Streamlit Community Cloud (Gratis) | Render — Web Service |
|---|---|---|
| **Kesesuaian Awal** | **Direkomendasikan** untuk tahap awal (dosen pembimbing & publik ringan) | Alternatif kuat untuk trafik multiuser tinggi / SLA lebih stabil |
| **Batas RAM** | ~1 GB RAM (cukup karena peak RSS ~428 MB pasca optimasi cache) | Free: **512 MB** (sangat ketat, rawan OOM saat banyak user); Starter (\$7/bln): **512 MB**; Standard (\$25/bln): **2 GB** |
| **Startup & Sleep** | Hibernasi otomatis jika tidak diakses; bangun otomatis saat dibuka | Free tier *spin down* setelah 15 menit idle; berbayar selalu aktif |
| **Build & Start** | Otomatis dari `requirements.txt` + `app.py` | Terkonfigurasi melalui `render.yaml` (`streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`) |
| **Biaya** | **\$0 (Gratis)** untuk repository Public | Free (\$0, ketat RAM) atau berbayar mulai **\$7–\$25/bulan** |
| **Disk Permanen** | Ephemeral (hilang saat reboot) — aman karena aplikasi memproses upload in-memory | Ephemeral kecuali menambah Persistent Disk berbayar |

---

## 4. KESIAPAN MULTIUSER & ISOLASI UPLOAD (TAHAP 5)

| Persyaratan Multiuser | Status Verifikasi | Mekanisme Implementasi |
|---|---|---|
| Upload mandiri per pengguna (CSV/Excel) | **Terverifikasi** | `st.file_uploader` + `validate_and_load_uploaded_dataframe()` di Menu 2 & Menu 9 |
| Isolasi sesi Pengguna A vs Pengguna B | **Terverifikasi** | Data unggahan & hasil hanya disimpan pada `st.session_state` per sesi browser; cache global tidak menyimpan data pengguna |
| Tidak menimpa file di disk server | **Terverifikasi** | Batch prediction menggunakan `export_csv=False` (in-memory); Simulasi UI menggunakan `tempfile.TemporaryDirectory()` per eksekusi |
| Pembatasan tipe & ukuran berkas | **Terverifikasi** | Whitelist ekstensi `.csv/.xlsx/.xls`, batas aplikasi **10 MB** & **50.000 baris**, batas server Streamlit **20 MB** |
| Penanganan berkas kosong/rusak | **Terverifikasi** | Deteksi 0 byte, fallback encoding (`utf-8`/`utf-8-sig`/`latin1`/`cp1252`), error message ramah pengguna |
| Tidak mengeksekusi berkas unggahan sebagai kode | **Terverifikasi** | Parsing murni melalui `pandas.read_csv` / `pandas.read_excel` pada `io.BytesIO`; `eval()` telah dihapus |
| Penyimpanan permanen riwayat | **Non-permanen (Ephemeral)** | Riwayat disimpan pada `st.session_state` saja. Jika di masa depan diperlukan riwayat permanen lintas sesi, diperlukan database eksternal (misal PostgreSQL/Supabase) dengan autentikasi & persetujuan privasi pengguna |
