# AUDIT REPORT — TRAFFIC ML STUDIO v1.6.0
## Audit Menyeluruh Arsitektur, Pipeline RF & XGBoost, Kesiapan Dataset Baru, dan Evaluasi Ilmiah

- **Tanggal Audit:** 1 Desember 2026
- **Commit Baseline Terverifikasi:** `dd5edb8c336df88c51c94c7bfdcec3cbb2d24766` (lokal `main` sinkron 100% dengan `origin/main`)
- **Repository GitHub:** `https://github.com/mikaupkasen-ops/traffic-ml-studio`
- **URL Aplikasi Publik:** `https://traffic-ml-studio.streamlit.app/` (**ONLINE & AKTIF**, terverifikasi 0 Python traceback saat pemeriksaan live Menu 1, 2, 3, 5, 9, 11)
- **Hasil Pengujian Baseline (`pytest -q`):** **185 passed, 0 failed, 0 skipped, 48 warnings** (112,40 detik)
- **Status Kode Pada Tahap Audit Ini:** **Read-Only** (0 perubahan pada source code, model, atau dataset)

---

## 1. ARSITEKTUR AKTUAL

Traffic ML Studio dibangun dengan arsitektur modular Python + Streamlit yang memisahkan antarmuka web (`ui/`), mesin eksperimen & pelatihan (`experiments/`, `models/`, `optimization/`), mesin inferensi (`prediction/`), pemrosesan data (`dataset/`, `preprocessing/`), evaluasi (`evaluation/`), visualisasi (`visualization/`), dan mikrosimulasi (`simulation/`).

### Skema Aktual yang Terverifikasi dari Kode & Metadata Model
- **8 Fitur Fisik Input Wajib (`TrafficInputTransformer.DEFAULT_FEATURES`):**
  1. `Traffic_Volume` (smp/jam)
  2. `Capacity` (smp/jam)
  3. `Degree_of_Saturation` (rasio $Q/c$)
  4. `Cycle_Time` (detik)
  5. `Effective_Green_Time` (detik)
  6. `Red_Time` (detik)
  7. `Green_Ratio` (rasio $g/C \in (0, 1)$)
  8. `Approach_Lanes` (jumlah lajur $\ge 1$)
- **2 Target Prediksi Regresi (`STANDARD_TARGET_COLUMNS`):**
  1. `Delay` (detik/smp)
  2. `Queue_Length` (meter)
- **8 Model Terlatih Aktif di `saved_models/` (Sintetis Webster & Akcelik, `dummy_traffic.csv` 1.500 baris, `scikit-learn==1.7.2`, `xgboost==3.2.0`):**
  - Baseline (4 file `.joblib` + 4 `.json`): `synthetic_random_forest_{delay,queue_length}`, `synthetic_xgboost_{delay,queue_length}`
  - Optimized / Tuned 5-Fold CV (4 file `.joblib` + 4 `.json`): `synthetic_random_forest_{delay,queue_length}_optimized`, `synthetic_xgboost_{delay,queue_length}_optimized`
  - *Catatan Integritas Ilmiah:* Seluruh 8 model bawaan dilatih pada **data sintetis** (`dummy_traffic.csv`), **bukan** data pengukuran lapangan empiris.

---

## 2. PETA ALIRAN DATA AKTUAL VS TARGET

```mermaid
flowchart TD
    A["Upload Dataset Baru (CSV / XLSX)<br/>Menu 2 atau Menu 9"] --> B["validate_and_load_uploaded_dataframe()<br/>ui/components.py"]
    B --> B1["❌ P1: pd.read_csv() tanpa sep=None<br/>CSV delimiter ';' (Excel ID) gagal terpisah"]
    B --> C["schema_mapper.py<br/>suggest_column_mapping() & generate_compatibility_report()"]
    C --> C1["❌ P1: Dataset tanpa target diberi status<br/>'NOT COMPATIBLE' di Menu 2"]
    C --> C2["❌ P1: Belum ada UI konfirmasi mapping manual<br/>untuk kolom tidak dikenal / ambigu"]

    C --> D{"Cabang Alur Berdasarkan Target"}
    D -- "Skenario B: Tanpa Target (Inferensi)" --> E["Menu 9: apply_mapping() -> TrafficPredictionEngine.predict_batch()"]
    E --> E1["TrafficInputTransformer.validate_and_transform()"]
    E1 --> E2["❌ P0/P1: Crash total jika ada 1 NaN,<br/>desimal koma ('0,85'), atau 1 baris anomali fisik"]
    E1 --> E3["❌ P1: Hanya jalankan 1 model (RF ATAU XGB)<br/>Tidak ada komparasi RF vs XGB simultan pada batch"]
    E1 --> E4["✅ Output in-memory + tombol unduh CSV"]

    D -- "Skenario A: Dengan Target (Training & Evaluasi)" --> F["❌ P1: BELUM TERSEDIA DI UI WEB!<br/>Hanya tersedia via CLI main.py / ExperimentRunner"]
    F --> F1["preprocessing.py: preprocess_data()"]
    F1 --> F2["❌ P0: Leakage! handle_missing_values(mean/median)<br/>dijalankan SEBELUM train_test_split()"]
    F1 --> F3["❌ P0: Kolom string/ekstra (mis. Nama_Simpang)<br/>ikut masuk feature_cols -> crash saat RF/XGB fit()"]
    F1 --> F4["split_dataset(80:20, random_state=42) -> RF & XGB Training"]
    F4 --> F5["evaluation.py -> MAE, MSE, RMSE, R²"]

    D -- "Menu 5 (Evaluasi) & Menu 10 (Ekspor)" --> G["❌ P1: Terkunci membaca artefak statis 300 sampel sintetis<br/>Tidak terhubung ke dataset unggahan pengguna via session_state"]
```

---

## 3. DAFTAR MODUL DAN FUNGSINYA

| Paket / Modul | File Utama | Fungsi Aktual | Status Audit |
|---|---|---|---|
| **Entry Point** | `app.py`, `main.py` | Routing 11 menu Streamlit (`app.py`) & CLI eksperimen/tuning/optimasi (`main.py`). | Aman |
| **Dataset Ingestion** | `dataset/dataset_importer.py`, `dataset/schema_mapper.py`, `dataset/generate_dataset.py` | Pembaca CSV (`sep=None`) & XLSX, kamus alias ID/EN (8 fitur + 2 target), validasi unit, laporan kompatibilitas. | **Perlu Perbaikan (P1)** |
| **Preprocessing** | `preprocessing/preprocessing.py` | Validasi fisika (`validate_features`), `handle_missing_values`, `preprocess_data`, `split_dataset`, `TrafficInputTransformer`. | **Perlu Perbaikan (P0/P1)** |
| **Models (RF & XGB)** | `models/random_forest.py`, `models/xgboost_model.py` | Wrapper `RandomForestRegressor` & `XGBRegressor`, `train()`, `predict()`, `get_feature_importance()`, `save()`/`.load()` + metadata JSON. | **Perlu Perbaikan Minor (P2)** |
| **Prediction Engine** | `prediction/prediction_engine.py` | Penemuan file model, cache `_loaded_models`, `predict_single()`, `predict_batch()`. | **Perlu Pengembangan (P1/P2)** |
| **Experiment & Training** | `experiments/experiment_runner.py` | Pipeline CLI 10 tahap (load $\to$ map $\to$ preprocess $\to$ split $\to$ 5-Fold CV $\to$ RF/XGB $\to$ eval $\to$ plot $\to$ report). | **Perlu Perbaikan (P0/P1)** |
| **Optimization** | `optimization/hyperparameter_optimizer.py`, `optimization/signal_optimizer.py`, `optimization/optimization_constraints.py`, `optimization/objective_functions.py` | GridSearchCV/RandomizedSearchCV 5-Fold pada data latih 80%; pencarian kisi alokasi waktu hijau & Pareto Front. | **Perlu Perbaikan Minor (P2)** |
| **Evaluation** | `evaluation/evaluation.py` | Kalkulasi `MAE`, `MSE`, `RMSE`, `R²`, pemilihan model terbaik, dan klasifikasi saturasi DS. | Aman (metrik valid) |
| **Visualization** | `visualization/visualization.py`, `ui/traffic_3d_view.py`, `ui/components/traffic_3d/*` | 14 plot akademik 300 DPI (`Agg`) + visualisasi 3D WebGL Three.js r128 vendored offline. | Aman |
| **Simulation** | `simulation/*.py` | Mesin mikrosimulasi kinematik internal 4-pendekat + adaptor opsional Eclipse SUMO. | Aman (terisolasi temp dir di UI) |
| **UI Dashboard (11 Menu)** | `ui/components.py`, `ui/overview.py`, `ui/dataset_explorer.py`, `ui/traffic_prediction.py`, `ui/model_comparison.py`, `ui/model_evaluation.py`, `ui/hyperparameter_view.py`, `ui/signal_optimization_view.py`, `ui/pareto_front_view.py`, `ui/batch_prediction_view.py`, `ui/export_report_view.py`, `ui/simulation_view.py` | 11 halaman interaktif Streamlit dengan shared read-only engine cache dan validasi upload dasar. | **Perlu Perbaikan (P1/P2/P3)** |

---

## 4. HASIL PENGUJIAN *EDGE CASE* DATASET BARU (TAHAP 2 — READ-ONLY PROBE)

Pengujian langsung terhadap kode aktual dengan 14 skenario dataset uji terkontrol:

| No | Skenario Uji Dataset Baru | Hasil Aktual | Diagnosis |
|---|---|---|---|
| 1 | CSV normal (UTF-8, koma) | **PASS** `(10, 10)` | Valid |
| 2 | Excel `.xlsx` normal (`openpyxl`) | **PASS** `(10, 10)` | Valid |
| 3 | Nama kolom berspasi & huruf besar/kecil | **PASS (Mapping)** / **ISSUE (Status)** | Terpetakan 8/8 fitur, namun status `NOT COMPATIBLE` bila tanpa target |
| 4a | Urutan kolom berbeda + kolom string ekstra (Inferensi) | **PASS** `10 baris` | `TrafficInputTransformer` memilih 8 fitur urut |
| 4b | Kolom string ekstra pada Training (`preprocess_data`) | **FAIL (P0)** | `Intersection_Name` ikut masuk `X` $\to$ crash saat `fit()` RF/XGB |
| 5 | Kolom tidak dikenal (nama lokal kustom) | **ISSUE (P1)** | Tidak ada UI pemetaan kolom manual bagi pengguna |
| 6 | *Missing values* (`NaN`) pada inferensi batch | **FAIL (P1)** | `ValueError` menghentikan seluruh batch; belum ada pembersihan/laporan baris |
| 7 | Baris duplikat pada Training | **PASS (silent)** | Dibuang otomatis (`7 -> 5`) tanpa ringkasan audit baris ke UI |
| 8a | Numerik tersimpan sebagai teks (desimal titik `"0.85"`) | **PASS** | Dikonversi oleh `pd.to_numeric()` |
| 8b | Numerik tersimpan sebagai teks (desimal koma `"0,85"`) | **FAIL (P1)** | `TypeError: Non-numeric values detected` |
| 9 | Nilai ekstrem *oversaturated* (`DS = 2.5`) | **PASS (tanpa peringatan)** | Model pohon memprediksi plateau tanpa peringatan *out-of-domain* |
| 10 | Dataset sangat kecil (`n = 3` training) | **ISSUE (P2)** | `test=1` $\to$ `R² = NaN` (`UndefinedMetricWarning`); CV tidak valid |
| 11 | Dataset tanpa target (`schema_mapper`) | **ISSUE (P1)** | Dilabeli `NOT COMPATIBLE` di Menu 2 meski 8/8 fitur valid |
| 12 | CSV pemisah titik koma `;` (ekspor Excel Indonesia) | **FAIL (P1)** | Terbaca sebagai 1 kolom gabungan di `ui/components.py` |

---

## 5. AUDIT RANDOM FOREST, XGBOOST, & EVALUASI ILMIAH (TAHAP 3, 4, 5)

1. **Random Forest (`models/random_forest.py`):**
   - Menggunakan `RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)`.
   - Baseline & Optimized terpisah per target (`Delay` & `Queue_Length`) tanpa saling mencampur target.
   - `get_feature_importance()` tersedia dan valid, namun **belum ditampilkan** untuk model hasil pelatihan dataset baru di UI.
2. **XGBoost (`models/xgboost_model.py`):**
   - Menggunakan `XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror", random_state=42)`.
   - Kompatibel dengan `xgboost==3.2.0` di Linux & Windows.
   - *Temuan P2:* Pada `hyperparameter_optimizer.py:299-309`, `opt_wrapper.params` tetap menyimpan default constructor dan tidak disinkronkan dengan `best_params` milik `best_estimator`.
3. **Evaluasi Ilmiah (`evaluation/evaluation.py`):**
   - Formula `MAE`, `MSE`, `RMSE = sqrt(MSE)`, dan `R²` (`sklearn.metrics`) **valid dan bebas bug**.
   - Pada eksperimen baseline sintetis (`dummy_traffic.csv`, 0 missing values), split 80:20 (`random_state=42`), 5-Fold CV hanya pada data latih 80%, dan uji independen 20% **bebas data leakage**.
   - **TEMUAN P0:** Pada dataset baru yang memiliki *missing values* jika `missing_strategy` adalah `mean` atau `median`, `preprocess_data()` mengimputasi seluruh dataset **sebelum** `split_dataset()` (**preprocessing leakage**!). Imputasi statistik wajib di-`fit` hanya pada `X_train` lalu di-`transform` ke `X_test`.
   - **TEMUAN P1 (Skenario A / B / C):**
     - **Skenario A (Dataset baru + target `Delay`/`Queue_Length`):** Belum ada antarmuka web bagi dosen/pengguna untuk melatih RF & XGBoost baru secara terisolasi di sesi pengguna, membandingkan metrik uji (`MAE`, `MSE`, `RMSE`, `R²`), serta memprediksi dan mengekspor hasilnya.
     - **Skenario B (Dataset baru tanpa target):** Inferensi batch sudah ada di Menu 9, namun hanya menjalankan 1 model per eksekusi, belum memberi peringatan tegas bahwa model bawaan berbasis data sintetis dan akurasi aktual tidak dapat dihitung tanpa target, serta belum menyediakan laporan pembersihan baris.
     - **Skenario C (Skema tidak kompatibel):** Perlu pemblokiran aman dengan penjelasan kolom kurang/ambigu + UI konfirmasi pemetaan manual tanpa mengisi fitur hilang dengan angka sembarang.

---

## 6. AUDIT HUBUNGAN ANTAR 11 MENU & KEAMANAN MULTIUSER (TAHAP 6 & 10)

- **Konektivitas 11 Menu (Terverifikasi Online di `https://traffic-ml-studio.streamlit.app/`):**
  - Menu 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 seluruhnya terdaftar dan dapat diakses tanpa error.
  - **Celah Integrasi Utama:** Dataset yang diunggah di Menu 2 tidak disimpan ke `st.session_state`, sehingga tidak otomatis tersedia di Menu 9 (Batch), Menu 5 (Evaluasi), maupun Menu 10 (Ekspor).
- **Audit Keamanan & Multiuser (Tahap 10):**
  - `st.session_state` terisolasi per sesi browser; `@st.cache_resource` hanya memegang engine model *read-only* (`get_shared_prediction_engine()`) dan status SUMO; `@st.cache_data` hanya memuat CSV artefak statis proyek.
  - Batch prediction menggunakan `export_csv=False` (in-memory) dan simulasi UI menggunakan `tempfile.TemporaryDirectory()`.
  - `eval()` telah diganti `ast.literal_eval()`.
  - **Catatan Keamanan Tambahan:** Saat fitur pelatihan dataset baru pada sesi pengguna ditambahkan nanti, model terlatih milik pengguna **WAJIB** disimpan strictly di dalam `st.session_state` (memori sesi pengguna) dan **DILARANG** menulis atau menimpa `saved_models/` di disk server agar tidak terjadi kebocoran atau tabrakan antar-pengguna!

---

## 7. DAFTAR TEMUAN TERPRIORITAS (P0, P1, P2, P3)

### Prioritas P0 — Kritis (Leakage, Crash Pipeline, Hasil Salah)
| ID | Temuan | Lokasi File | Dampak terhadap Pengguna | Rekomendasi Perbaikan |
|---|---|---|---|---|
| **P0-1** | **Preprocessing Leakage pada Imputasi Missing Values:** `handle_missing_values(mean/median)` dijalankan di `preprocess_data()` sebelum `split_dataset()`. | `preprocessing/preprocessing.py`, `experiments/experiment_runner.py` | Metrik evaluasi pada dataset nyata dengan *missing values* menjadi bias/tidak sah secara ilmiah. | Sediakan fungsi/pipeline pelatihan yang melakukan split terlebih dahulu, lalu `fit` imputer hanya pada `X_train` dan `transform` ke `X_test` (tanpa mengubah perilaku `dummy_traffic.csv`). |
| **P0-2** | **Crash Training Saat Dataset Baru Memuat Kolom Ekstra / Kategorikal:** `preprocess_data()` memasukkan semua kolom non-target (termasuk `Nama_Simpang`, `Waktu`, dll.) ke `X`. | `preprocessing/preprocessing.py` | Unggahan dataset survei nyata dosen yang punya kolom ID/nama simpang/tanggal langsung crash saat melatih RF/XGBoost. | Seleksi fitur eksplisit hanya dari kolom fitur standar terpetakan (atau numerik tervalidasi dengan opsi konfigurasi jelas) dan pisahkan kolom metadata secara transparan. |
| **P0-3** | **Hardcoded Feature Keys pada `TrafficInputTransformer`:** Baris 516–544 mengakses langsung `ordered_df["Traffic_Volume"]` dkk. tanpa cek keberadaan kolom. | `preprocessing/preprocessing.py` | Crash `KeyError` bila model dilatih pada subset fitur (< 8 fitur). | Gunakan guard `if col in ordered_df.columns:` untuk setiap aturan fisika. |

### Prioritas P1 — Fitur Utama Dataset Baru Gagal / Tidak Lengkap
| ID | Temuan | Lokasi File | Dampak terhadap Pengguna | Rekomendasi Perbaikan |
|---|---|---|---|---|
| **P1-1** | **CSV Delimiter `;` (Excel Indonesia) & Desimal Koma (`"0,85"`) Gagal Dibaca/Diproses.** | `ui/components.py`, `preprocessing/preprocessing.py` | File CSV yang diekspor dari Excel regional Indonesia terbaca sebagai 1 kolom atau gagal `TypeError`. | Gunakan auto-deteksi delimiter (`sep=None, engine="python"` dengan fallback `,` & `;`) dan normalisasi angka desimal koma/spasi secara aman sebelum konversi numerik. |
| **P1-2** | **Tidak Ada UI Pemetaan Kolom Manual & Konfirmasi Ambiguitas:** Pengguna tidak bisa memetakan kolom dengan nama kustom/ambigu. | `dataset/schema_mapper.py`, `ui/dataset_explorer.py`, `ui/batch_prediction_view.py` | Dataset baru dengan penamaan berbeda langsung ditolak tanpa opsi koreksi dari pengguna. | Tambahkan antarmuka pemetaan kolom interaktif (dropdown per fitur/target + deteksi ambiguitas wajib konfirmasi pengguna) dan simpan hasil mapping di `st.session_state`. |
| **P1-3** | **Belum Ada Laporan Audit Pembersihan Baris & Isolasi Baris Anomali pada Inferensi/Training:** 1 baris `NaN` atau anomali menggagalkan seluruh dataset. | `preprocessing/preprocessing.py`, `ui/batch_prediction_view.py` | Pengguna tidak mengetahui berapa baris awal, duplikat, diimputasi, dibuang, atau akhir; 1 sel kosong membatalkan seluruh analisis. | Tambahkan `DatasetCleaningReport` (baris awal, duplikat, imputasi, dibuang/dikarantina beserta alasan, baris akhir) dan opsi strategi *missing values* yang eksplisit di UI. |
| **P1-4** | **Belum Ada Alur Terpadu Skenario A (Training/Evaluasi RF & XGB pada Dataset Berlabel Baru) vs Skenario B (Inferensi Dual-Model RF & XGB pada Dataset Tanpa Target) di Web UI.** | `ui/dataset_explorer.py`, `ui/batch_prediction_view.py`, `ui/model_evaluation.py`, `ui/export_report_view.py`, `prediction/prediction_engine.py` | Dosen pembimbing yang mengunggah dataset miliknya sendiri tidak dapat langsung melatih/mengevaluasi RF vs XGBoost atau membandingkan prediksi batch kedua model berdampingan dan mengekspor laporannya. | Bangun modul pemroses sesi multiuser terisolasi (`dataset/user_dataset_pipeline.py`) + integrasi lintas Menu 2 $\to$ Menu 9 $\to$ Menu 5 $\to$ Menu 10 via `st.session_state` (termasuk peringatan ilmiah tegas saat memakai model sintetis untuk data tanpa target, dan larangan menulis ke `saved_models/` server). |
| **P1-5** | **Status `NOT COMPATIBLE` Menyesatkan untuk Dataset Tanpa Target di Menu 2.** | `dataset/schema_mapper.py`, `ui/dataset_explorer.py` | Pengguna yang mengunggah dataset inferensi valid (8/8 fitur lengkap, 0 target) melihat pesan error merah `NOT COMPATIBLE`. | Tambahkan field eksplisit `inference_ready: bool` & `training_ready: bool` (tanpa memutus kompatibilitas test lama `status`) serta tampilkan status jelas Skenario A / B / C di UI. |

### Prioritas P2 — Evaluasi, Konsistensi, & Robustness
| ID | Temuan | Lokasi File | Dampak | Rekomendasi |
|---|---|---|---|---|
| **P2-1** | **Dataset Sangat Kecil (`n < 10`) & Data Time-Series:** `split_dataset` menghasilkan `test=1` (`R²=NaN`), `run_cv` mengembalikan `0.0` saat `< 2` sampel, dan tidak ada opsi *chronological split* bila ada kolom waktu. | `preprocessing/preprocessing.py`, `experiments/experiment_runner.py` | Skor evaluasi tidak valid atau menyesatkan pada dataset kecil / runtut waktu. | Tambahkan validasi ukuran minimum training, kembalikan `None` (bukan `0.0`) jika CV/R² tidak terdefinisi, dan sediakan opsi *time-ordered split* jika kolom timestamp terdeteksi. |
| **P2-2** | **Peringatan Out-of-Domain pada Ekstrapolasi Tree Model (`DS > 1.42`).** | `prediction/prediction_engine.py`, `ui/batch_prediction_view.py` | Pengguna tidak diberi peringatan saat data barunya melampaui domain data latih sintetis. | Tambahkan kolom/ringkasan bendera *Out-of-Domain Warning* pada hasil prediksi batch. |
| **P2-3** | **Inkonsistensi Versi Metadata & `opt_wrapper.params`:** `Software_Version` tertulis `"v1.3.0"` di `prediction_engine.py`; `opt_wrapper.params` tidak menyalin `best_params` di `hyperparameter_optimizer.py`. | `prediction/prediction_engine.py`, `optimization/hyperparameter_optimizer.py` | Metadata ekspor tampak tertinggal. | Sinkronkan `Software_Version` ke `"v1.6.0"` dan simpan `best_params` aktual pada `opt_wrapper.params`. |
| **P2-4** | **Duplikasi `load_dataset` / `inspect_dataset`** antara `dataset_importer.py` dan `preprocessing.py`. | `preprocessing/preprocessing.py` | Berpotensi membingungkan pemanggil modul internal. | Dokumentasikan / delegasikan secara aman tanpa mematahkan import yang ada. |

### Prioritas P3 — UI, Dokumentasi, & Penyempurnaan
| ID | Temuan | Lokasi File | Rekomendasi |
|---|---|---|---|
| **P3-1** | Label status di Menu 1 masih menampilkan teks statis `117 / 117 Tests (100%)` padahal test suite aktual telah melampaui 185 test. | `ui/overview.py` / `ui/components.py` | Perbarui label ringkasan agar akurat dengan jumlah pengujian aktual. |
| **P3-2** | Nilai desimal KPI card di Menu 5 terbungkus vertikal pada layar 1280px. | `ui/components.py` / `ui/model_evaluation.py` | Sesuaikan `white-space: nowrap` / ukuran font KPI card agar angka tidak patah baris. |
| **P3-3** | Panduan Skenario A / B / C dan format CSV regional Indonesia (delimiter `;`, desimal `,`) di `README.md`. | `README.md` | Perbarui setelah perbaikan P0 & P1 selesai dan teruji. |

---

## 8. DAFTAR FILE YANG PERLU DIPERBAIKI & RENCANA SIKLUS BERTAHAP

Agar perubahan aman, kecil per siklus, selalu lolos seluruh regresi, dan langsung di-deploy setelah verifikasi:

1. **Siklus 1 (P0 + P1 Fondasi Data & Anti-Leakage):**
   - `ui/components.py` (CSV auto-delimiter `;`/`,`, sanitasi aman)
   - `preprocessing/preprocessing.py` (guard subset fitur pada `TrafficInputTransformer`, normalisasi angka desimal koma/teks, pembersihan dengan laporan jumlah baris, *leakage-free* train/test imputation helper, seleksi kolom fitur aman dari kolom metadata/string)
   - `dataset/schema_mapper.py` (field eksplisit `inference_ready`, `training_ready`, `scenario_detected` tanpa merusak kontrak test lama)
   - `tests/test_new_dataset_pipeline.py` (12 skenario dataset uji terkontrol Tahap 7!)
2. **Siklus 2 (P1 Pipeline Dual-Model RF & XGBoost untuk Skenario A, B, C Terisolasi Sesi):**
   - `prediction/prediction_engine.py` (dukungan `predict_dual_batch` RF vs XGBoost + *out-of-domain warning* + sinkronisasi versi `v1.6.0`)
   - `dataset/user_dataset_pipeline.py` *(modul baru khusus sesi multiuser)*: menangani Skenario A (training RF & XGBoost in-memory di sesi pengguna, *leakage-free* split/imputasi, 5-Fold CV adaptif, evaluasi `MAE/MSE/RMSE/R²`, opsi split kronologis), Skenario B (dual inference + peringatan data sintetis), dan Skenario C (blokir aman + diagnosa kolom).
   - `tests/test_user_dataset_scenarios.py` (pengujian penuh Skenario A, B, C, RF/XGB training & inference, anti-leakage, dan isolasi multiuser).
3. **Siklus 3 (P1/P2 Integrasi UI Lintas Menu 2 $\to$ Menu 9 $\to$ Menu 5 $\to$ Menu 10 + P3 Polish):**
   - `ui/dataset_explorer.py` (UI pemetaan kolom manual + konfirmasi ambiguitas + simpan ke `st.session_state` + laporan pembersihan baris)
   - `ui/batch_prediction_view.py` (auto-pakai dataset sesi, Skenario A Training & Evaluasi RF vs XGBoost in-memory, Skenario B Dual Prediction RF vs XGBoost + peringatan sintetis & *out-of-domain*, laporan baris awal–akhir, ekspor CSV)
   - `ui/model_evaluation.py` (tab evaluasi dataset pengguna sesi aktif di samping artefak resmi 300 sampel sintetis)
   - `ui/export_report_view.py` (ekspor laporan Markdown & CSV hasil analisis dataset pengguna sesi aktif)
   - `ui/overview.py`, `CHANGELOG.md`, `README.md`.
