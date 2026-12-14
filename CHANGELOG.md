# CHANGELOG

Semua perubahan dan evolusi pengembangan proyek **Traffic Intersection Prediction** didokumentasikan di sini.

Format mengacu pada standar [Keep a Changelog](https://keepachangelog.com/id-ID/1.0.0/).

---

## [1.6.5] - 2026-12-14 (Menu 12: Diagram Pohon Keputusan Dinamis per Dataset Upload)

### Ditambahkan (Added)
- **Modul Visualisasi Pohon Keputusan Headless (`visualization/decision_tree_visualizer.py`):**
  - Mendukung ekstraksi dan rendering diagram pohon keputusan resolusi tinggi untuk **Random Forest Regressor** (`sklearn.tree.plot_tree` & `export_text`) dan **XGBoost Regressor** (tata letak Matplotlib murni berbasis `booster.trees_to_dataframe()` tanpa ketergantungan biner eksternal Graphviz sehingga 100% kompatibel pada Linux Streamlit Cloud).
  - Menyediakan ringkasan struktur seluruh pohon (`Fitur_Akar`, `Ambang_Akar`, `Kedalaman`, `Total_Node`, `Jumlah_Daun`, `Gain/Sampel`), ekspor aturan IF-THEN seluruh pohon (`.TXT`), ekspor gambar pohon (`.PNG`), serta `compute_tree_structure_fingerprint()` (SHA-256 struktur split) untuk membuktikan perubahan pohon saat dataset baru diunggah.
- **Menu 12 (`ui/decision_tree_view.py`, `ui/components.py`, `app.py`) — Diagram Pohon Keputusan:**
  - Terintegrasi langsung dengan `UserSessionWorkspace` lintas Menu 2, 5, 9, dan 10 serta dilengkapi unggah berkas CSV/Excel multi-sheet langsung di dalam Menu 12.
  - Deteksi otomatis perubahan dataset: ketika berkas berlabel baru diunggah, model RF & XGBoost sesi otomatis dilatih ulang in-memory sehingga seluruh diagram pohon, ambang split, grafik frekuensi fitur akar, dan sidik jari pohon berubah menyesuaikan data baru.
  - Menampilkan **Grid 4 Diagram Sekaligus** (`RF Delay`, `RF Queue_Length`, `XGBoost Delay`, `XGBoost Queue_Length`), **Inspeksi Detail 1 Pohon (`1..N`)**, **Galeri Semua Pohon (4 pohon/halaman)**, **penjelasan otomatis berbasis angka aktual di bawah setiap diagram pohon dan grafik fitur akar** (`explain_rf_tree`, `explain_xgb_tree`, `explain_root_split_chart`), aturan teks IF-THEN, tabel ringkasan CSV, dan opsi terpisah untuk meninjau pohon model bawaan sintetis sebagai referensi.
- **Automated Tests (`tests/test_decision_tree_visualizer.py`):** Menambahkan 13 pengujian baru (total **255 passed, 0 failed, 0 skipped**) yang membuktikan perubahan dinamis pohon & penjelasannya antar-dataset (Low/Medium/High), isolasi multiuser, dan 0 mutasi pada `saved_models/`.

---

## [1.6.4] - 2026-12-01 (Siklus 3: Integrasi UI Lintas Menu 2 → 9 → 5 → 10)

### Ditambahkan & Diintegrasikan (Added & Integrated)
- **Alur Unggah Satu Kali Lintas Menu (`UserSessionWorkspace` bersama via `ui/components.py`):**
  - Menambahkan `get_user_session_workspace()` dan `reset_user_session_workspace()` berbasis `st.session_state["user_workspace"]` yang terisolasi ketat per sesi browser pengguna serta dibagikan lintas **Menu 2 → Menu 9 → Menu 5 → Menu 10** tanpa unggah ulang.
  - Memperluas `UserSessionWorkspace` dengan `active_source_label`, `manual_mapping`, dan `cleaning_preview_report`, serta menjaga model sesi tetap utuh saat rerun ketika dataset dan pemetaan tidak berubah.
- **Menu 2 (`ui/dataset_explorer.py`) — Pemetaan Kolom Manual & Audit Pembersihan:**
  - Menambahkan antarmuka pemetaan kolom manual (8 fitur input + 2 target opsional), deteksi & peringatan eksplisit kolom ambigu tanpa auto-map diam-diam, pratinjau `DatasetCleaningReport` non-destruktif, status Skenario A/B/C, serta sinkronisasi langsung ke `UserSessionWorkspace`.
- **Menu 9 (`ui/batch_prediction_view.py`) — Pembacaan Otomatis Workspace & Perbaikan UX Training:**
  - Otomatis membaca dataset dan pemetaan manual yang sudah dimuat di Menu 2 tanpa unggah ulang.
  - Memperbaiki indikator proses training Skenario A & Dual Inference menggunakan `st.status(..., state="complete")` sehingga indikator selesai bersih, hasil evaluasi langsung tampil pada render pass yang sama tanpa klik tambahan, dan tidak memicu loop retraining.
- **Menu 5 (`ui/model_evaluation.py`) — Pemisahan Tegas Evaluasi Sintetis vs Dataset Pengguna:**
  - Memisahkan evaluasi menjadi dua tab independen: **Tab 1 (`Evaluasi Model Bawaan — Data Sintetis`)** dan **Tab 2 (`Evaluasi Dataset Pengguna — Sesi Aktif`)** lengkap dengan metrik `MAE/MSE/RMSE/R²` (`R² = "Tidak tersedia"` bila tidak terdefinisi), ringkasan perbandingan per target, dan grafik interaktif *Actual vs Predicted* serta *Residual Error*.
- **Menu 10 (`ui/export_report_view.py` & `dataset/user_dataset_pipeline.py`) — Pusat Ekspor Sesi Pengguna:**
  - Menambahkan **Tab 1 (`Ekspor Hasil Sesi Pengguna`)** untuk mengunduh **Laporan Ringkasan Sesi (`.md`)**, **Workbook Excel Multi-Sheet (`.xlsx`)** (`Metadata_Sesi`, `Laporan_Pembersihan`, `Evaluasi_RF_XGB`, `Prediksi_Test_Set`, `Hasil_Dual_Inference`), serta berkas `.csv` terpisah (laporan pembersihan, evaluasi, prediksi, baris karantina). Mendukung ekspor bersih baik dengan maupun tanpa model terlatih.
- **Konsistensi Metadata Versi & Jumlah Pengujian (`ui/components.py`, `ui/export_report_view.py`, `app.py`):**
  - Menghapus label statis `"117 / 117 Tests"` dan `"v1.6.0"` serta menggantinya dengan konstanta terpusat (`APP_VERSION = "v1.6.4"`, `CORE_ENGINE_VERSION = "v1.6.4"`, `VERIFIED_TEST_COUNT = 226`).
  - Memperbaiki CSS `.traffic-kpi-value` agar angka desimal tidak terpecah canggung pada resolusi desktop.
- **Automated Cross-Menu Integration Tests (`tests/test_cross_menu_integration.py`):**
  - Menambahkan 18 pengujian integrasi lintas menu (total 226 tests pada rilis awal Siklus 3) yang memverifikasi seluruh alur Menu 2 → 9 → 5 → 10, isolasi dua sesi pengguna, reset parsial, perbaikan spinner, ekspor dengan/tanpa model, dan 0 mutasi pada `saved_models/`.
- **Audit Kesiapan Produksi & Perbaikan Siklus 4 (`ui/components.py`, `ui/dataset_explorer.py`, `ui/batch_prediction_view.py`, `ui/signal_optimization_view.py`, `dataset/user_model_trainer.py`, `tests/test_production_readiness_siklus4.py`):**
  - **Dukungan Excel Multi-Sheet & Normalisasi Numerik Teks:** Menambahkan `inspect_excel_sheets()` serta pemilih sheet otomatis pada Menu 2 dan Menu 9 saat berkas `.xlsx` memiliki >1 sheet, menerapkan normalisasi angka desimal koma pada sel Excel bertipe teks, dan menangani berkas Excel rusak/`.xls` secara informatif tanpa traceback mentah.
  - **Sinkronisasi Otomatis Dropdown Model & Guard Kompatibilitas Skema:** Menambahkan `check_session_model_compatibility()` dan `resolve_dual_inference_model_selection()` di Menu 9 sehingga setelah training Skenario A selesai, `st.session_state["siklus2_dual_source"]` otomatis menunjuk ke `Model Terlatih Sesi Anda`, kembali bersih saat `Reset Sesi`, dan memblokir pemakaian model sesi lama yang tidak kompatibel saat dataset baru dengan skema berbeda diunggah.
  - **Isolasi Disk Multiuser Menu 7:** Menjalankan simulasi interaktif Menu 7 di dalam `tempfile.TemporaryDirectory` agar tidak menimpa artefak arsip bersama `results/optimization/traffic_signal/`.
  - **Performa Training Cloud 1-vCPU:** Menetapkan `n_jobs=1` di `UserModelTrainer` untuk mencegah *OpenMP/loky thread thrashing* pada Streamlit Community Cloud.
  - **Regression Test Suite Siklus 4:** Menambahkan 16 pengujian baru (10 kondisi Excel `.xlsx`, 5 pengujian dropdown state/kompatibilitas, 1 pengujian isolasi disk Menu 7) dengan total **242 passed, 0 failed, 0 skipped**.

---

## [1.6.3] - 2026-12-01 (Siklus 2: User Dataset Training, Evaluation & Dual Inference)

### Ditambahkan (Added)
- **Pipeline Dataset Pengguna Terisolasi Sesi (`dataset/user_model_trainer.py`, `dataset/user_prediction_engine.py`, `dataset/user_dataset_pipeline.py`):**
  - **Skenario A (Dataset Berlabel — `UserModelTrainer`):** Melatih Random Forest dan XGBoost secara terpisah per target (`Delay` dan/atau `Queue_Length`) 100% in-memory pada sesi pengguna, dengan split anti-leakage (imputasi `mean`/`median` di-`fit` strictly pada `X_train`), dukungan *chronological split* saat kolom waktu terdeteksi, guard jumlah sampel minimum, metrik `MAE/MSE/RMSE/R²` pada *test set* yang identik (`R² = None` / `"Tidak tersedia"` bila tak terdefinisi, bukan `0.0`), serta penjelasan komparatif multi-metrik.
  - **Skenario B (Dual Inference — `UserPredictionEngine`):** Menjalankan Random Forest dan XGBoost secara simultan pada baris input bersih yang identik dengan perbandingan berdampingan, deteksi *Out-of-Domain* terverifikasi, peringatan eksplisit model bawaan sintetis (tanpa metrik akurasi palsu saat target absen), serta dukungan langsung memakai ulang model hasil training sesi pengguna.
  - **Skenario C (Dataset Tidak Kompatibel):** Menghentikan eksekusi secara aman dengan rincian kolom ditemukan, wajib, hilang, ambigu, dan langkah perbaikan tanpa mengisi fitur hilang dengan angka sembarang.
  - **Isolasi Multiuser (`UserSessionWorkspace`):** Dataset, model terlatih sesi, hasil prediksi, dan riwayat tersimpan per `session_id` di memori sesi pengguna tanpa pernah menulis ke `saved_models/`.
- **Integrasi UI Menu 9 (`ui/batch_prediction_view.py`):** Menambahkan deteksi otomatis Skenario A/B/C, panel training & evaluasi in-memory Skenario A, Dual Inference RF vs XGBoost berdampingan, tombol contoh berlabel & tanpa target, serta ekspor laporan sesi `.md` dan `.csv`.
- **Automated Test Suite (`tests/test_user_dataset_scenarios.py`):** Pengujian menyeluruh 17 cakupan wajib Siklus 2 termasuk uji isolasi dua sesi pengguna independen dan verifikasi 0 mutasi pada `saved_models/` produksi.

---

## [1.6.2] - 2026-12-01 (Siklus 1: Fondasi Dataset Baru & Koreksi Anti-Leakage)

### Perbaikan Metodologi Preprocessing (Anti-Leakage)
- **Koreksi Data Leakage pada Imputasi Missing Values (`preprocessing/preprocessing.py`, `experiments/experiment_runner.py`):**
  - Menambahkan `LeakageSafeImputer` dan `split_and_impute_without_leakage()` sehingga imputasi statistik (`mean`/`median`) di-`fit` **strictly pada `X_train` setelah train/test split** dan statistik beku tersebut diterapkan ke `X_test` serta inferensi melalui `TrafficInputTransformer(imputer_stats=...)`.
  - Nilai target (`Delay`, `Queue_Length`) yang kosong tidak pernah diimputasi (baris tanpa ground truth selalu dipisahkan/dibuang).
  - *Catatan Integritas Ilmiah:* Hasil eksperimen baseline sintetis (`dummy_traffic.csv`, 0 nilai hilang) **tidak berubah** karena dataset baseline tidak memiliki missing values; koreksi ini mencegah bias evaluasi pada dataset nyata baru yang memiliki nilai kosong.

### Diperbaiki & Ditambahkan (Fixed & Added)
- **Pemisahan Kolom Metadata/Teks dari Fitur Prediktor (`select_predictor_columns`):** Kolom non-fitur seperti nama simpang, observer, atau kategori teks dipisahkan secara eksplisit agar tidak memicu crash pada pelatihan Random Forest maupun XGBoost.
- **Guard Subset Fitur pada `TrafficInputTransformer`:** Validasi fisika kini memeriksa keberadaan tiap kolom (`if col in ordered_df.columns`) sehingga model dengan subset fitur valid tidak melempar `KeyError`, serta menambahkan `validate_and_transform_with_report()` untuk isolasi baris anomali.
- **Dukungan CSV Delimiter `;` & Desimal Koma (`ui/components.py`, `preprocessing/preprocessing.py`):** Auto-deteksi pemisah koma/titik koma (ekspor Excel regional Indonesia) dan normalisasi angka bertipe teks (`"0,85"`, `"1.250,50"`, spasi, token `"N/A"`/`"-"`).
- **Laporan Audit Pembersihan Data (`DatasetCleaningReport` & `clean_dataset_with_report`):** Pelacakan transparan baris awal, duplikat dibuang, sel numerik dinormalisasi, baris hilang, nilai diimputasi, baris anomali dikarantina beserta alasannya, dan baris akhir.
- **Klasifikasi Skenario Skema (`dataset/schema_mapper.py`):** Menambahkan flag eksplisit `inference_ready`, `training_ready`, dan `scenario_detected` (`A_TRAINING_AND_EVALUATION`, `B_INFERENCE_ONLY`, `C_INCOMPATIBLE_SCHEMA`) tanpa memecah kompatibilitas `status` lama.
- **Test Suite 12 Dataset Terkontrol (`tests/test_new_dataset_pipeline.py`):** 11 pengujian terisolasi (`tmp_path`) mencakup 12 variasi dataset baru, pembuktian matematis anti-leakage, serta pelatihan/inferensi/evaluasi RF & XGBoost.

---

## [1.5.0] - 2026-11-24

### Ditambahkan (Added)
- **Dashboard Web Interaktif Penuh (Tahap 1 & Tahap 2: 10 Menu Interaktif Lengkap)**:
  - Entry point aplikasi web terpadu `app.py` berbasis Streamlit (`streamlit run app.py`).
  - Arsitektur modular di package `ui/` (`components.py`, `overview.py`, `dataset_explorer.py`, `traffic_prediction.py`, `model_comparison.py`, `model_evaluation.py`, `hyperparameter_view.py`, `signal_optimization_view.py`, `pareto_front_view.py`, `batch_prediction_view.py`, `export_report_view.py`).
  - **Menu 1 (Overview)**: Latar belakang penelitian Kota Kupang, ringkasan 8 fitur input & 2 target, inventaris dataset & 16 model tersimpan aktual, metrik evaluasi resmi, diagram alur metodologi interaktif Plotly, dan banner disclaimer ilmiah.
  - **Menu 2 (Dataset Explorer)**: Ingest dataset bawaan atau upload pengguna (CSV multi-encoding & Excel XLSX), pratinjau tabel, analisis missing value & duplikasi, statistik deskriptif, visualisasi histogram & boxplot Plotly, serta audit kompatibilitas skema dwibahasa via `dataset.schema_mapper`.
  - **Menu 3 (Traffic Prediction)**: Formulir inferensi tunggal interaktif (8 variabel input dengan slider, number input, dan satuan fisik), 4 preset skenario simpang, derivasi otomatis Red Time & Green Ratio, visualisasi status Derajat Kejenuhan (DS), indikator zona domain latih & peringatan ekstrapolasi pohon univariat (DS > 1.419), integrasi langsung `TrafficPredictionEngine`, dan kartu hasil estimasi Delay & Queue Length.
  - **Menu 4 (Model Comparison)**: Komparasi simultan *head-to-head* Random Forest vs XGBoost pada parameter input yang sama, kalkulasi selisih absolut dan persentase deviasi, diagram batang komparatif interaktif Plotly, badge rekomendasi model terbaik berdasarkan metrik evaluasi resmi, dan analisis komparatif karakter pohon regresi.
  - **Menu 5 (Model Evaluation)**: Ringkasan metrik data uji independen (20% held-out test set), hasil 5-Fold Cross Validation latih (Mean & Std), scatter plot interaktif Plotly Actual vs Predicted dengan garis referensi ideal $y=x$, dan analisis residual plot interaktif (Residual vs Actual) mendeteksi bias homoskedastisitas.
  - **Menu 6 (Hyperparameter Optimization)**: Penjelajah hasil tuning dari `evaluation_comparison.csv` untuk 4 kombinasi eksperimen, visualisasi delta perbaikan metrik (RMSE, MAE, R²), inspektur parameter terbaik dari metadata JSON, dan penjelasan transparan fenomena regresi generalisasi (misal RF Queue Length) tanpa klaim palsu.
  - **Menu 7 (Signal Optimization)**: Simulasi optimasi alokasi waktu hijau simpang multi-pendekat, konfigurasi waktu siklus dan lost time, pemilihan fungsi objektif (Minimize Delay, Minimize Queue, Multi-Objective Terbobot), integrasi langsung `TrafficSignalOptimizer`, tabel perbandingan komprehensif *Before vs After*, dekomposisi per-pendekat simpang, dan verifikasi konservasi siklus $\sum g_i + L = C$.
  - **Menu 8 (Pareto Front)**: Visualisasi interaktif scatter plot seluruh rencana waktu sinyal kandidat (Trade-off Delay vs Queue Length), kurva non-dominated Pareto Front resmi, penandaan solusi terbaik terbobot dan baseline operasional, rincian alokasi waktu hijau per fase, serta tabel lengkap solusi non-dominated yang dapat diunduh.
  - **Menu 9 (Batch Prediction & History)**: Unggah file CSV batch (atau gunakan `sample_intersection.csv`), validasi kompatibilitas skema otomatis, eksekusi inferensi massal via `TrafficPredictionEngine.predict_batch()`, tabel hasil dengan filter interaktif, tombol unduh CSV, serta sesi riwayat batch prediction.
  - **Menu 10 (Export Report)**: Pusat unduhan berkas (Download Center) untuk seluruh artefak CSV (batch prediction, candidate optimization, model evaluation, Pareto front) dan laporan formal berformat Markdown (`HYPERPARAMETER_OPTIMIZATION_REPORT.md` dan `optimization_report.md`).
- **Automated Testing Suite (Tahap 1 & Tahap 2)**:
  - `tests/test_dashboard_stage1.py`: 7 automated tests memverifikasi integritas modul Tahap 1.
  - `tests/test_dashboard_stage2.py`: 14 automated tests memverifikasi inferensi tunggal, komparasi model, penolakan input cacat, penanganan ekstrapolasi DS ekstrim, model baseline vs tuned, ketersediaan artefak metrik, optimasi sinyal, kelayakan kandidat waktu hijau, sorting Pareto Front, batch prediction, ekspor CSV, proteksi persistensi artefak, dan kompatibilitas CLI `main.py`.
  - Total automated test suite seluruh proyek mencapai **89 automated tests (100% Passed)**.

---

## [1.4.0] - 2026-11-24

### Ditambahkan (Added)
- **Modul Hyperparameter Optimization (`optimization/hyperparameter_optimizer.py`)**:
  - `HyperparameterOptimizer`: Orkestrator pencarian parameter sistematis menggunakan `GridSearchCV` dan `RandomizedSearchCV`.
  - Protokol ketat pencegahan *data leakage*: Penyetelan parameter dan 5-Fold Cross-Validation dieksekusi 100% hanya pada data latih (*training set*, 80%), sementara data uji (*test set*, 20%) dijaga independen untuk evaluasi akhir model terbaik.
  - Ruang pencarian formal untuk Random Forest (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`) dan XGBoost (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`).
  - Evaluasi perbandingan lengkap 4 kombinasi model-target (RF Delay, RF Queue, XGB Delay, XGB Queue) mencakup 25 metrik: MAE, MSE, RMSE, R², Train CV RMSE Mean/Std, Train CV R² Mean/Std, waktu training & optimasi, parameter terbaik, delta, persentase peningkatan, dan status verifikasi (*Improved* vs *Regressed*).
  - Penanganan kasus regresi performa pada held-out test set secara objektif dan transparan (misal RF Queue Length), di mana model baseline tetap dipertahankan sebagai default sistem, dan kedua model disimpan sebagai artefak terpisah.
  - Penyimpanan model hasil tuning secara terisolasi ke `saved_models/` dengan penamaan `_optimized.joblib` dan berkas metadata pendamping `.json` yang mencatat konfigurasi parameter terbaik.
  - Visualisasi komparatif 300 DPI Agg (`01_baseline_vs_optimized_rmse.png`, `02_baseline_vs_optimized_mae.png`, `03_baseline_vs_optimized_r2.png`) dan laporan markdown otomatis `results/optimization/hyperparameter/HYPERPARAMETER_OPTIMIZATION_REPORT.md`.
- **Modul Traffic Signal Optimization (`optimization/signal_optimizer.py`, `optimization_constraints.py`, `objective_functions.py`)**:
  - `TrafficSignalOptimizer`: Mesin optimasi alokasi waktu hijau multi-pendekat berbasis model Machine Learning terlatih.
  - `ApproachConfig` & `SignalConstraints`: Struktur data batasan sinyal simpang bersinyal (waktu siklus, waktu hilang total, waktu kuning, all-red, batas minimum dan maksimum waktu hijau).
  - Dokumentasi eksplisit batasan hijau teknis default (`min_green=12s`, `max_green=70s`) sebagai konfigurasi default operasional yang dapat disesuaikan berdasarkan karakteristik fase dan analisis teknis simpang, bukan batasan keselamatan universal.
  - Penegakan ketat keseimbangan siklus lalu lintas: $\sum g_i + L_{\text{tot}} = C$ dan penolakan kandidat tak layak (*infeasible candidate rejection*) untuk simpang 2-fase maupun multi-fase (>2 fase: 3-fase dan 4-fase).
  - Pendekat dalam fase yang sama berbagi waktu hijau yang identik, dan waktu merah dihitung secara fisik tanpa *double-counting* waktu hilang.
  - Rekalkulasi dinamis kapasitas ($c_{\text{new}} = S \times (g_{\text{new}} / C) = c_{\text{base}} \times (g_{\text{new}} / g_{\text{base}})$) dan Derajat Kejenuhan ($DS_{\text{new}} = Q / c_{\text{new}}$) dengan asumsi arus jenuh ($S$) dan jumlah lajur konstan.
  - Evaluasi fungsi objektif dengan klarifikasi metrik antrean sebagai **Aggregate Queue Length (meter)** lintas pendekat simpang (dengan opsi agregasi `sum`, `mean`, dan `max`).
  - Implementasi komputasi *true non-dominated Pareto Front* (`compute_pareto_front`) untuk menganalisis trade-off Tundaan vs Antrean, dan pelabelan kandidat terbobot sebagai *"Best Candidate under Weighted Objective"*.
  - Deteksi dan pelaporan status kondisi lewat jenuh (*Oversaturated*, $DS > 1.0$) serta peringatan ekstrapolasi domain data latih (*Extrapolation Warning*, $DS > 1.42$).
  - Ekspor hasil evaluasi kandidat (`candidate_results.csv`, `optimization_summary.csv`, `optimization_report.md`, `experiment_metadata.json`).
  - Visualisasi kurva Pareto non-dominated 300 DPI (`01_delay_vs_queue_tradeoff.png`, `02_baseline_vs_optimal_metrics.png`).
- **Pembaruan Antarmuka CLI (`main.py`)**:
  - `--optimize-model`: Mengaktifkan mode penyetelan hiperparameter model.
  - `--optimize-signal`: Mengaktifkan mode optimasi waktu sinyal simpang.
  - Argumen pendukung: `--search-method`, `--n-iter`, `--objective`, `--step`, `--lost-time`, `--min-green`, `--max-green`, `--delay-weight`, `--queue-weight`.
  - Backward compatibility penuh dengan semua flag v1.1.0, v1.2.0, dan v1.3.0.
- **Dataset Sampel Simpang (`dataset/sample_intersection.csv`)**:
  - Konfigurasi geometrik dan lalu lintas simpang 4-pendekat 2-fase standar untuk pengujian modul sinyal.
- **Automated Test Suite v1.4.0 (`tests/test_hyperparameter_optimizer.py` & `tests/test_signal_optimizer.py`)**:
  - 34 skenario pengujian komprehensif baru (12 pengujian hiperparameter + 22 pengujian sinyal lalu lintas).
  - Total pengujian seluruh proyek meningkat menjadi **68 automated tests (100% Passed)**.

---

## [1.3.0] - 2026-11-24

### Ditambahkan (Added)
- **Model Persistence Bundle (`models/random_forest.py` & `models/xgboost_model.py`)**:
  - Metode `.save()` ditingkatkan untuk menyimpan model terlatih, *input transformer* (`TrafficInputTransformer`), dan kamus metadata lengkap (`model_name`, `target_name`, `training_dataset`, `source_type`, `training_date`, `feature_names`, `model_parameters`, `preprocessing_configuration`, `evaluation_metrics`, `software_version`).
  - Pembuatan berkas metadata pendamping `.json` secara otomatis untuk memudahkan audit tanpa melakukan unpickling.
  - Backward compatibility penuh pada `.load()` untuk berkas model lama maupun model baru.
- **TrafficInputTransformer (`preprocessing/preprocessing.py`)**:
  - Transformer inferensi mandiri untuk memvalidasi dan menyeragamkan data input baru tanpa menuntut adanya kolom target.
  - Validasi ketat batasan domain fisik: non-negatif volume lalu lintas, kapasitas $> 0$, derajat kejenuhan $\ge 0$, waktu siklus $> 0$, waktu hijau $> 0$, waktu merah $> 0$, rasio hijau $\in (0, 1)$, lajur $\ge 1$, serta keseimbangan neraca sinyal ($g + r \le C$).
  - Menolak input dengan missing/NaN atau infinite (`inf` / `-inf`) dengan pesan kesalahan informatif.
  - Penataan urutan fitur otomatis sesuai urutan `feature_names` pada saat pelatihan.
  - Menjaga integritas data pengguna tanpa mutasi objek (*no in-place modification*).
- **Prediction Engine Module (`prediction/prediction_engine.py`)**:
  - `TrafficPredictionEngine`: Mesin inferensi produksi untuk memuat model dan transformer tersimpan.
  - `list_available_models()`: Pemindaian dan pelaporan inventaris model tersimpan di direktori `saved_models/`.
  - `predict_single()`: Inferensi untuk satu observasi simpang (format dictionary, pandas Series, atau 1-row DataFrame).
  - `predict_batch()`: Inferensi untuk dataset batch (pandas DataFrame atau berkas CSV).
  - Penambahan kolom estimasi target (`Predicted_Delay`, `Predicted_Queue_Length`), satuan fisik (`Delay_Unit`, `Queue_Length_Unit`), stempel waktu prediksi, versi software, dan model yang digunakan.
  - Ekspor otomatis hasil inferensi ke direktori terisolasi `results/predictions_output/` tanpa mengganggu hasil eksperimen pelatihan.
- **Antarmuka CLI Inferensi (`main.py`)**:
  - Opsi `--predict`: Mengaktifkan mode inferensi prediksi.
  - Opsi `--model`: Memilih algoritma inferensi (`random_forest` atau `xgboost`).
  - Opsi `--sample`: Memasukkan data satu kondisi simpang via baris perintah (`Kolom=Nilai,...` atau JSON).
  - Opsi `--input`: Memasukkan berkas CSV untuk batch prediction.
  - Opsi `--target`: Memfilter target output (`all`, `delay`, `queue_length`).
  - Opsi `--list-models`: Menampilkan inventaris model tersimpan beserta metrik evaluasinya.
  - Opsi `--output`: Menentukan nama berkas CSV ekspor kustom.
- **Automated Test Suite Persistensi & Prediksi (`tests/test_prediction_engine.py`)**:
  - 15 skenario pengujian komprehensif (penyimpanan RF/XGB, pemuatan model & transformer, single prediction, batch prediction, penolakan missing/inf/kolom hilang, model/target tak tersedia, konsistensi urutan fitur, ekspor CSV, perlindungan baseline v1.1.0/v1.2.0, kompatibilitas CLI).
  - Total pengujian seluruh proyek meningkat menjadi **34 automated tests (100% Passed)**.

---

## [1.2.0] - 2026-11-23

### Ditambahkan (Added)
- **Modul Dataset Importer (`dataset/dataset_importer.py`)**:
  - `detect_file_format()`: Deteksi otomatis format file (`.csv`, `.xlsx`, `.xls`).
  - `load_csv()`: Pemuatan data CSV tangguh dengan *auto-detection* multi-encoding (`utf-8`, `utf-8-sig`, `cp1252`, `latin1`).
  - `load_excel()`: Pemuatan berkas Excel XLSX dengan opsi pemilihan sheet berbasis nama (*string*) maupun indeks (*integer*).
  - `load_dataset()`: Antarmuka tunggal terpadu untuk memuat CSV maupun Excel.
  - `inspect_dataset()` & `get_dataset_metadata()`: Ringkasan profil integritas dataset (dimensi, tipe data, missing value, baris duplikat, dan nilai infinite).
- **Modul Schema Mapper (`dataset/schema_mapper.py`)**:
  - `normalize_column_name()`: Normalisasi penamaan kolom (lowercasing, pembuangan spasi & simbol).
  - `suggest_column_mapping()`: Pemetaan cerdas otomatis berbasis sinonim dan alias dwi-bahasa (Indonesia & Inggris).
  - Deteksi ambiguitas kolom: Menolak pemetaan jika terdapat multi-kandidat kolom sumber untuk satu target fitur standar.
  - `validate_mapping()` & `apply_mapping()`: Validasi kelengkapan fitur input wajib dan penggantian nama kolom ke skema standar.
  - `validate_units()`: Pemeriksaan kewajaran satuan (misal deteksi `kendaraan/jam` vs standar `smp/jam`).
  - `generate_compatibility_report()` & `get_mapping_report()`: Audit pra-eksperimen dengan 3 level status (`FULLY COMPATIBLE`, `PARTIALLY COMPATIBLE`, `NOT COMPATIBLE`).
- **Dukungan Eksperimen Fleksibel untuk Target Tunggal (`experiments/experiment_runner.py`)**:
  - Penyesuaian otomatis jika dataset hanya memiliki satu target (`Delay` saja atau `Queue_Length` saja).
  - Model Random Forest dan XGBoost hanya dilatih untuk target yang tersedia tanpa error.
- **Isolasi Hasil Eksperimen Berdasarkan Sumber Data**:
  - Hasil eksperimen sintetis disimpan terisolasi di `results/synthetic/`.
  - Hasil eksperimen data eksternal disimpan di `results/external/`.
  - Hasil eksperimen data survei lapangan empiris Kota Kupang disimpan di `results/empirical/`.
  - Baseline historis v1.0.0 dan v1.1.0 di root `results/` tetap terjaga utuh tanpa tertimpa.
  - Pembuatan berkas `experiment_metadata.json` yang mencatat metadata run, timestamp, durasi, dan parameter.
- **Antarmuka CLI Terpadu (`main.py`)**:
  - Opsi `--dataset`: Menentukan path file dataset CSV/XLSX.
  - Opsi `--sheet`: Menentukan nama sheet atau indeks sheet Excel.
  - Opsi `--source`: Menandai kategori sumber (`synthetic`, `external`, `empirical`).
  - Opsi `--check-only`: Melakukan audit kompatibilitas tanpa melatih model.
  - Opsi `--mapping`: Menentukan pemetaan manual untuk skema kolom non-standar.
- **Test Suite Otomatis Lengkap (`tests/`)**:
  - Konfigurasi `pytest.ini` dan fixtures bersama `tests/conftest.py`.
  - `tests/test_dataset_importer.py`: Pengujian CSV, XLSX, sheet selection, file not found, unsupported format, missing, duplicate, inf.
  - `tests/test_schema_mapper.py`: Pengujian alias matching, unmatched columns, ambiguity handling, manual mapping, unit validation, partial target datasets, rejection dataset tanpa target.
  - `tests/test_pipeline_integration.py`: Pengujian eksekusi end-to-end dataset sintetis, dataset eksternal CSV, dan verifikasi perlindungan baseline lama (19/19 tests passed 100%).

### Diubah & Diperbaiki (Changed & Fixed)
- `visualization/visualization.py`: Beralih ke backend non-GUI headless `matplotlib.use("Agg")` untuk kompatibilitas penuh pada terminal sandbox/server Windows tanpa dependensi Tkinter GUI.
- `preprocessing/preprocessing.py`: Logika deteksi fitur dan target dibuat adaptif terhadap ketersediaan target tunggal maupun ganda.
- `experiments/experiment_runner.py`: Penambahan proteksi dinamis pada 5-Fold CV jika jumlah observasi data latih sangat kecil pada test fixture (`effective_folds = min(cv_folds, len(X_train))`).

---

## [1.1.0] - 2026-11-23

### Diubah & Diperbaiki (Changed & Fixed)
- **Perbaikan Generator Dataset (`dataset/generate_dataset.py`)**:
  - *Bugfix*: Menghilangkan pemotongan paksa `np.maximum(red_time, 15.0)` yang berpotensi melanggar neraca waktu siklus.
  - *Konsistensi Fisik*: Menerapkan batasan fisik waktu hijau ($g \ge 12.0\text{ s}$) dan waktu merah ($r \ge 18.0\text{ s}$) langsung pada rentang pembangkitan rasio hijau ($\lambda$), sehingga persamaan $C = g + r + L$ terpenuhi 100% pada setiap baris data tanpa anomali.
  - *Konsistensi Aljabar*: Memastikan relasi $Q = DS \times c$ selaras secara eksak dengan pembulatan 3 desimal pada $DS$.
  - *Klarifikasi Teori vs Pendekatan Sintetis*: Menjelaskan bahwa formulasi tundaan adalah modifikasi sintetis terinspirasi dari Webster (1958) dengan batas penyebut $\min(x, 0.98)$ dan suku luapan Akcelik (1980)/HCM, bukan implementasi harfiah standar lapangan.
  - *Koreksi Komentar Noise*: Memperbaiki komentar pada kode dari "log-normal noise" menjadi "Normal (Gaussian) distribution" $\mathcal{N}(0, 2.5)$ dan $\mathcal{N}(0, 4.0)$ sesuai dengan fungsi acak `np.random.normal()` yang digunakan.
- **Peningkatan Modul Preprocessing (`preprocessing/preprocessing.py`)**:
  - *Validasi Domain Komprehensif*: Menambahkan pengecekan kolom wajib (`REQUIRED_COLUMNS`), verifikasi semua kolom bertipe numerik, deteksi nilai tak hingga (`inf`), validasi batasan fisik non-negatif, validasi keseimbangan waktu sinyal ($g + r \le C$ dan waktu hilang $L \in [0.0, 15.0]\text{s}$), serta verifikasi konsistensi $Q \approx DS \times c$.
  - *Penanganan Missing Value Terkonfigurasi*: Fungsi `handle_missing_values()` mendukung strategi `'drop'`, `'mean'`, `'median'` dengan pelaporan eksplisit dan peringatan (*warning*) jika jumlah baris yang hilang melampaui 5%, mencegah penghapusan data empiris tanpa disadari.
- **Penyatuan Pipeline & Penghapusan Duplikasi (`main.py` & `experiments/experiment_runner.py`)**:
  - Menjadikan `experiment_runner.py` sebagai mesin utama (*primary engine*) yang mengorkestrasi 13 tahapan eksperimen.
  - Menjadikan `main.py` sebagai *entry point* ramping yang memanggil `ExperimentRunner` dan menampilkan ringkasan terstruktur.
  - Menghapus duplikasi kode pelatihan yang sebelumnya ada di kedua file.
- **Peningkatan Evaluasi & Pelaporan Terpisah (`evaluation/evaluation.py`)**:
  - Pelaporan metrik evaluasi test set (300 sampel) dan pelatihan 5-fold cross-validation (1.200 sampel) dipisahkan secara tegas pada file CSV dan laporan markdown terpisah (`test_metrics.csv` dan `cv_metrics.csv`).
  - Cross-validation kini mencatat nilai *Mean* dan *Standard Deviation* untuk RMSE dan $R^2$.
  - Pemilihan model terbaik mempertimbangkan seluruh metrik (RMSE, MAE, $R^2$, dan stabilitas CV).
  - *Audit Klasifikasi Kejenuhan*: Menegaskan bahwa ambang $DS < 0.85$ dan $DS > 1.00$ merupakan konfigurasi kerja awal dan tidak diklaim sebagai standar MKJI/PKJI terverifikasi lokal sebelum disahkan dengan pedoman empiris Kota Kupang.
- **Dokumentasi & Pelaporan**:
  - Memperbarui `DATASET_DOCUMENTATION.md`, `README.md`, `PROJECT_STATUS.md`, dan `EXPERIMENT_REPORT.md` dengan menandai secara tegas hasil eksperimen awal (v1.0.0) dan hasil revisi terarah (v1.1.0).

---

## [1.0.0] - 2026-11-23

### Ditambahkan (Added)
- **Struktur Proyek**:
  - Inisialisasi arsitektur direktori modular: `dataset/`, `preprocessing/`, `models/`, `evaluation/`, `visualization/`, `experiments/`, `results/`, `saved_models/`, `logs/`.
  - Inisialisasi virtual environment `venv` dengan Python 3.10.
  - Berkas dependensi `requirements.txt` memuat `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`.
  - Berkas `.gitignore` untuk mengabaikan artefak kompilasi Python, lingkungan virtual, dan file sistem.
- **Generator Dataset Sintetis (`dataset/generate_dataset.py`)**:
  - Pembuatan 1.500 baris data lalu lintas simpang bersinyal dengan random seed 42.
  - Berkas dokumentasi `dataset/DATASET_DOCUMENTATION.md`.
- **Modul Preprocessing (`preprocessing/preprocessing.py`)**:
  - Fungsi inspeksi data, validasi, dan pembagian train-test split 80:20.
- **Modul Model Machine Learning (`models/`)**:
  - `models/random_forest.py`: Implementasi `TrafficRandomForest` dual-target.
  - `models/xgboost_model.py`: Implementasi `TrafficXGBoost` dual-target.
- **Modul Evaluasi (`evaluation/evaluation.py`)**:
  - Perhitungan metrik standar regresi: MAE, MSE, RMSE, dan $R^2$.
- **Modul Visualisasi (`visualization/visualization.py`)**:
  - Pembuatan 14 grafik akademik (resolusi 300 DPI).
- **Modul Eksperimen & Main (`experiments/experiment_runner.py` & `main.py`)**:
  - `main.py` terintegrasi dengan pencatatan log di `logs/experiment.log`.
- **Dokumentasi**:
  - `README.md`, `CHANGELOG.md`, `PROJECT_STATUS.md`.
