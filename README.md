# Traffic ML Studio

**Traffic ML Studio** adalah aplikasi web interaktif berbasis **Python** dan **Streamlit** untuk analisis, prediksi, evaluasi komparatif, optimasi waktu sinyal, serta mikrosimulasi 2D/3D persimpangan bersinyal perkotaan menggunakan **Random Forest Regressor** dan **XGBoost Regressor**.

---

## 1. Tujuan Aplikasi

Traffic ML Studio dirancang untuk mendukung penelitian akademik dan analisis teknik lalu lintas pada simpang bersinyal perkotaan (dengan studi kasus pengembangan untuk persimpangan perkotaan seperti Kota Kupang, NTT), meliputi:

- Memprediksi **Tundaan Lalu Lintas (*Traffic Delay*, detik/smp)** dan **Panjang Antrean (*Queue Length*, meter)** berbasis 8 parameter fisik simpang.
- Membandingkan performa **Random Forest Regressor** vs **XGBoost Regressor** (baseline dan hasil *hyperparameter tuning* 5-Fold CV tanpa *data leakage*).
- Mengoptimasi alokasi waktu hijau multi-fase dengan hukum konservasi siklus ($\sum g_i + L_{\text{tot}} = C$) serta memvisualisasikan trade-off **Pareto Front**.
- Menjalankan mikrosimulasi pergerakan kendaraan dan antrean secara interaktif dalam tampilan **3D WebGL (Three.js)** maupun **2D (Plotly)**.
- Memungkinkan dosen pembimbing, peneliti, dan pengguna umum mengunggah dataset lalu lintas masing-masing secara terisolasi di browser.

---

## 2. Teknologi yang Digunakan

- **Bahasa & Runtime:** Python 3.10.x
- **Framework Web UI:** Streamlit (`streamlit`)
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `scikit-learn==1.7.2`), XGBoost (`XGBRegressor`, `xgboost==3.2.0`), Joblib (`joblib`)
- **Komputasi & Data:** NumPy (`numpy`), Pandas (`pandas`), SciPy (`scipy`), OpenPyXL (`openpyxl`)
- **Visualisasi:** Plotly (`plotly`), Matplotlib (`matplotlib`), Seaborn (`seaborn`), Three.js r128 (vendored offline di `ui/components/traffic_3d/`)
- **Pengujian Otomatis:** Pytest (`pytest`)

---

## 3. Struktur Direktori

```text
traffic-ml-studio/
├── app.py                              # Entry point utama dashboard web Streamlit
├── main.py                             # Entry point CLI untuk training, tuning, & optimasi
├── requirements.txt                    # Dependensi Python terverifikasi untuk hosting Linux/lokal
├── render.yaml                         # Blueprint opsional untuk deployment Render
├── pytest.ini                          # Konfigurasi Pytest
├── .streamlit/
│   └── config.toml                     # Konfigurasi server & tema publik (tanpa rahasia)
├── dataset/                            # Dataset sintetis, sample simpang, importer, & schema mapper
│   ├── dummy_traffic.csv               # Dataset sintetis utama (1.500 baris, 10 kolom)
│   ├── sample_intersection.csv         # Contoh input simpang 4-pendekat 2-fase (tanpa target)
│   ├── dataset_importer.py             # Loader multi-format (CSV multi-encoding & Excel XLSX)
│   ├── schema_mapper.py                # Deteksi & pemetaan alias kolom (ID/EN) + validasi skema
│   └── generate_dataset.py             # Generator dataset sintetis (Webster & Akcelik)
├── preprocessing/
│   └── preprocessing.py                # Validasi batasan fisik & TrafficInputTransformer
├── models/
│   ├── random_forest.py                # Wrapper RandomForestRegressor + persistence
│   └── xgboost_model.py                # Wrapper XGBRegressor + persistence
├── prediction/
│   └── prediction_engine.py            # Mesin inferensi single & batch (RF & XGBoost)
├── optimization/
│   ├── hyperparameter_optimizer.py     # GridSearchCV & RandomizedSearchCV (5-Fold CV)
│   ├── optimization_constraints.py     # Konservasi siklus & rekalkulasi kapasitas/DS
│   ├── objective_functions.py          # Fungsi objektif Delay, Queue, Multi-Objective, & Pareto
│   └── signal_optimizer.py             # Pencarian alokasi waktu hijau optimal
├── evaluation/
│   └── evaluation.py                   # Metrik regresi (MAE, MSE, RMSE, R²) & analisis saturasi
├── simulation/                         # Mesin mikrosimulasi internal + adaptor opsional Eclipse SUMO
├── visualization/                      # Pembuatan grafik evaluasi akademik (300 DPI Agg)
├── experiments/                        # Runner eksperimen komparatif terisolasi
├── saved_models/                       # Artefak model terlatih (.joblib) & metadata (.json)
├── results/                            # Artefak metrik, prediksi uji, optimasi, grafik, & laporan
├── ui/                                 # 11 halaman dashboard Streamlit & komponen 3D Three.js
└── tests/                              # Test suite otomatis Pytest
```

---

## 4. Fitur Utama (11 Menu Dashboard)

1. **Gambaran Umum (*Overview*):** Ringkasan metodologi, inventaris dataset, dan katalog model terlatih.
2. **Penjelajah Kumpulan Data (*Dataset Explorer*):** Inspeksi kualitas data, *missing values*, statistik deskriptif, histogram Plotly, dan pemeriksaan kompatibilitas skema untuk dataset bawaan maupun unggahan pengguna.
3. **Prediksi Lalu Lintas (*Traffic Prediction*):** Inferensi tunggal *Traffic Delay* dan *Queue Length* dengan preset kondisi simpang dan validasi neraca waktu siklus $C = g + r + L$.
4. **Perbandingan Model (*Model Comparison*):** Prediksi serentak *head-to-head* Random Forest vs XGBoost beserta analisis deviasi.
5. **Evaluasi Model (*Model Evaluation*):** Tabel metrik uji 300 sampel, 5-Fold CV, grafik *Actual vs Predicted*, dan analisis residual ($e_i = y_i - \hat{y}_i$).
6. **Penyetelan Hyperparameter (*Hyperparameter Tuning*):** Eksplorasi hasil tuning baseline vs optimized tanpa retraining ulang.
7. **Optimasi Waktu Sinyal (*Signal Optimization*):** Inspeksi arsip optimasi dan simulasi interaktif alokasi waktu hijau multi-fase.
8. **Garis Depan Pareto (*Pareto Front*):** Kurva trade-off interaktif antara tundaan simpang dan panjang antrean agregat.
9. **Prediksi Batch & Riwayat (*Batch Prediction*):** Unggah berkas CSV/Excel untuk inferensi massal dalam memori sesi, filter hasil, unduh hasil CSV, serta riwayat sesi aktif.
10. **Laporan Ekspor & Artefak (*Export Report*):** Pusat pengunduhan laporan formal Markdown dan artefak metrik CSV.
11. **Simulasi Lalu Lintas SUMO (*Traffic Simulation*):** Mikrosimulasi pergerakan kendaraan 4-pendekat berbasis mesin kinematik internal dengan visualisasi **3D Three.js** (orbit 360°, preset kamera) dan **2D Plotly**.

---

## 5. Instalasi & Menjalankan Secara Lokal

### Prasyarat
- Python **3.10.x**
- Git

### Langkah Instalasi

```bash
# 1. Clone repository
git clone https://github.com/mikaupkasen-ops/traffic-ml-studio.git
cd traffic-ml-studio

# 2. Buat dan aktifkan virtual environment
python -m venv venv

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# 3. Pasang seluruh dependensi
pip install -r requirements.txt
```

### Menjalankan Aplikasi Web

```bash
streamlit run app.py
```

Aplikasi akan berjalan di `http://localhost:8501`.

### Menjalankan Pengujian Otomatis

```bash
pytest
```

---

## 6. Cara Mengunggah Dataset & Format yang Didukung

Pengguna dapat mengunggah dataset secara mandiri melalui:
- **Menu 2 (Dataset Explorer):** Untuk inspeksi struktur, audit kualitas, distribusi fitur, dan cek kompatibilitas skema.
- **Menu 9 (Prediksi Batch & Riwayat):** Untuk menjalankan inferensi massal `Delay` dan `Queue_Length` serta mengunduh hasil prediksi `.csv`.

### Format Berkas yang Didukung (Sesuai Validasi Kode Aktual)
- **Ekstensi:** `.csv`, `.xlsx`, `.xls`
- **Encoding CSV:** Deteksi bertingkat otomatis `utf-8`, `utf-8-sig`, `latin1`, `cp1252`
- **Batas Ukuran Berkas:** Maksimal **10 MB** per berkas di validasi aplikasi (`maxUploadSize = 20 MB` pada server Streamlit)
- **Batas Baris Sesi:** Maksimal **50.000 baris** per unggahan untuk menjaga stabilitas memori server
- **Isolasi & Privasi Multiuser:** Seluruh berkas unggahan diproses **secara in-memory di dalam sesi masing-masing pengguna** (`st.session_state`), tidak disimpan permanen ke disk server, tidak dieksekusi sebagai kode, dan tidak dapat dilihat oleh pengguna lain.

### Skema Kolom yang Divalidasi

#### 8 Fitur Fisik Wajib (Input Inferensi)
| Nama Kolom Standar | Satuan | Contoh Alias yang Dikenali Otomatis (`schema_mapper.py`) |
|---|---|---|
| `Traffic_Volume` | smp/jam | `volume`, `q`, `flow`, `volume_lalu_lintas`, `arus_lalu_lintas` |
| `Capacity` | smp/jam | `cap`, `kapasitas`, `kapasitas_simpang` |
| `Degree_of_Saturation` | rasio | `ds`, `vc_ratio`, `derajat_kejenuhan` |
| `Cycle_Time` | detik | `cycle`, `cycle_length`, `waktu_siklus` |
| `Effective_Green_Time` | detik | `green_time`, `g`, `waktu_hijau`, `hijau_efektif` |
| `Red_Time` | detik | `red`, `r`, `waktu_merah` |
| `Green_Ratio` | rasio `(0, 1)` | `g_c`, `lambda`, `rasio_hijau` |
| `Approach_Lanes` | lajur (int) | `lanes`, `num_lanes`, `jumlah_lajur` |

#### 2 Kolom Target (Opsional untuk Inferensi Batch; Wajib untuk Pelatihan/Kompatibilitas Penuh)
- `Delay` (detik/smp) — alias: `tundaan`, `traffic_delay`, `avg_delay`
- `Queue_Length` (meter) — alias: `antrean`, `panjang_antrean`, `queue`

#### Batasan Validasi Fisik (`TrafficInputTransformer`)
- Tidak boleh mengandung `NaN` atau `Inf` pada 8 kolom fitur wajib.
- `Traffic_Volume >= 0`, `Capacity > 0`, `Degree_of_Saturation >= 0`, `Approach_Lanes >= 1`.
- `Cycle_Time > 0`, `0 < Green_Ratio < 1`, dan `Effective_Green_Time + Red_Time <= Cycle_Time` (dengan toleransi pembulatan numerik).

---

## 7. Panduan Deployment Publik

### Opsi A — Streamlit Community Cloud (Direkomendasikan untuk Tahap Awal)
1. Pastikan repository `https://github.com/mikaupkasen-ops/traffic-ml-studio` bersifat **Public** dan telah tersinkronisasi pada branch `main`.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub pemilik repository.
3. Klik **Create app** $\to$ **Deploy a public app from GitHub**.
4. Pilih konfigurasi:
   - **Repository:** `mikaupkasen-ops/traffic-ml-studio`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings $\to$ Python version:** `3.10`
5. Klik **Deploy**.

### Opsi B — Render (Alternatif untuk Beban Multiuser Lebih Besar)
Repository ini menyertakan file `render.yaml` siap pakai:
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`
- **Environment Variable:** `PYTHON_VERSION=3.10.14`
- **Catatan RAM:** Memuat seluruh 8 model terlatih (baseline + optimized RF & XGBoost) membutuhkan RSS puncak sekitar **~428 MB**. Paket gratis Render (512 MB RAM) berada sangat dekat dengan batas memori tersebut, sehingga pada Render disarankan paket **Starter (512 MB–2 GB)** atau **Standard (2 GB)** bila banyak pengguna mengakses bersamaan.

---

## 8. Pengaturan Environment Variables & Secrets

Berdasarkan audit kode sumber aktual:
- Aplikasi **tidak memerlukan API key, password, Firebase credentials, atau `.streamlit/secrets.toml`** untuk beroperasi penuh di cloud.
- Satu-satunya variabel lingkungan opsional yang dibaca kode adalah `SUMO_HOME` (pada `simulation/sumo_manager.py`) untuk mendeteksi binary lokal Eclipse SUMO. Pada server Linux cloud tanpa binary SUMO, aplikasi otomatis menggunakan **Microscopic Kinematic Car-Following Engine** internal dengan visualisasi 3D Three.js dan 2D Plotly.
- Jika di masa depan ditambahkan layanan eksternal (misal database eksternal untuk riwayat permanen), simpan kredensial hanya melalui menu **App Settings $\to$ Secrets** (Streamlit Cloud) atau **Environment Variables** (Render), dan jangan pernah melakukan commit berkas `.env` atau `.streamlit/secrets.toml`.

---

## 9. Batasan Aplikasi

- **Model Terlatih:** Model bawaan dilatih pada dataset sintetis berbasis formula Webster & Akcelik (`dataset/dummy_traffic.csv`, 1.500 sampel). Hasil prediksi pada data empiris lapangan perlu ditafsirkan dengan memperhatikan domain data latih (misal $DS \le 1.42$).
- **Riwayat Sesi Tidak Permanen:** Riwayat prediksi batch pada Menu 9 disimpan di `st.session_state` (memori sesi browser aktif) dan akan tereset saat tab ditutup atau server restart. Filesystem pada cloud hosting bersifat *ephemeral*.
- **Ukuran Model & Memori Hosting:** Dua model Random Forest hasil tuning (`*_optimized.joblib`) berukuran ~52 MB masing-masing (di bawah batas keras 100 MB GitHub). Mesin inferensi dibagikan secara *read-only* antar-menu melalui `@st.cache_resource` agar konsumsi RAM tetap efisien (~388–428 MB).
- **Eclipse SUMO Native:** Binary native SUMO tidak terpasang secara bawaan pada server Linux cloud; simulasi berjalan menggunakan mesin mikrosimulasi kinematik internal.

---

## 10. Pelaporan Masalah (*Issue Reporting*)

Apabila menemukan bug, kendala kompatibilitas dataset, atau anomali prediksi:
1. Buka tab **Issues** pada repository GitHub: `https://github.com/mikaupkasen-ops/traffic-ml-studio/issues`.
2. Sertakan informasi berikut:
   - Menu dashboard tempat masalah terjadi.
   - Langkah reproduksi singkat dan tangkapan layar pesan error.
   - Contoh struktur header kolom dataset (tanpa menyertakan data pribadi/rahasia).
