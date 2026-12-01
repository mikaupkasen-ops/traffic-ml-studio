# LAPORAN EKSPERIMEN MACHINE LEARNING (REVISI v1.1.0)
## Traffic Intersection Prediction: Random Forest vs XGBoost

- **Versi Pipeline**: v1.1.0 (Revised Rigorous Pipeline)
- **Waktu Eksekusi**: 2026-11-23 20:13:44
- **Durasi Eksekusi**: 14.43 detik
- **Status Pipeline**: BERHASIL PENUH (SUCCESS)

---

## 1. Karakteristik Dataset & Preprocessing
- **Sumber Data**: Dataset Sintetik Berbasis Rekayasa Lalu Lintas (`dataset\dummy_traffic.csv`)
- **Jumlah Sampel**: 1,500 baris
- **Jumlah Fitur Input**: 8 kolom (`Traffic_Volume`, `Capacity`, `Degree_of_Saturation`, `Cycle_Time`, `Effective_Green_Time`, `Red_Time`, `Green_Ratio`, `Approach_Lanes`)
- **Konsistensi Fisik Sinyal**: $C = g + r + L$ terpenuhi 100% pada seluruh baris tanpa pemotongan paksa.
- **Konsistensi Aljabar**: $Q = DS \times c$ terjaga presisi.
- **Partisi Data**: 80% Training (1200 baris), 20% Testing (300 baris) dengan `random_state=42`.

---

## 2. Hasil Cross-Validation 5-Fold (Strictly Training Set)

| Model | Target | CV RMSE (Mean) | CV RMSE (Std) | CV R² (Mean) | CV R² (Std) |
|:---|:---|:---:|:---:|:---:|:---:|
| Random Forest | Delay | 4.8893 | 0.7406 | 0.9916 | 0.0021 |
| XGBoost | Delay | 6.0347 | 0.8081 | 0.9871 | 0.0032 |
| Random Forest | Queue Length | 37.8143 | 8.1115 | 0.9772 | 0.0081 |
| XGBoost | Queue Length | 42.2914 | 9.9636 | 0.9709 | 0.0120 |

---

## 3. Hasil Evaluasi Independen (Test Set 300 Sampel)

| Model | Target | MAE | MSE | RMSE | R² Score |
|:---|:---|:---:|:---:|:---:|:---:|
| Random Forest | Delay | 3.0219 | 18.2956 | 4.2773 | 0.9932 |
| XGBoost | Delay | 3.6979 | 29.4048 | 5.4226 | 0.9891 |
| Random Forest | Queue Length | 12.8072 | 824.7885 | 28.7191 | 0.9822 |
| XGBoost | Queue Length | 12.6466 | 771.6308 | 27.7782 | 0.9834 |

---

## 4. Penentuan Model Terbaik & Justifikasi Teknis

### A. Target: Delay
- **Model Terbaik**: **Random Forest**
- **Metrik Uji**: RMSE = 4.2773, MAE = 3.0219, R² = 0.9932
- **Justifikasi Lengkap**: Best model for Delay: 'Random Forest' with Test RMSE=4.2773, Test MAE=3.0219, Test R2=0.9932. (Training 5-Fold CV RMSE: 4.8893 +/- 0.7406). Outperformed 'XGBoost' (RMSE=5.4226, MAE=3.6979, R2=0.9891) by lower RMSE delta of 1.1453.

### A. Target: Queue Length
- **Model Terbaik**: **XGBoost**
- **Metrik Uji**: RMSE = 27.7782, MAE = 12.6466, R² = 0.9834
- **Justifikasi Lengkap**: Best model for Queue Length: 'XGBoost' with Test RMSE=27.7782, Test MAE=12.6466, Test R2=0.9834. (Training 5-Fold CV RMSE: 42.2914 +/- 9.9636). Outperformed 'Random Forest' (RMSE=28.7191, MAE=12.8072, R2=0.9822) by lower RMSE delta of 0.9409.


---

## 5. Analisis Kondisi Operasional Simpang (Undersaturated vs Oversaturated)
*Peringatan Audit: Batasan ambang berikut merupakan konfigurasi awal untuk analisis eksploratori dan harus diverifikasi dengan pedoman survei empiris Kota Kupang saat data riil dianalisis.*

- **Undersaturated ($DS < 0.85$)**: Kondisi operasional stabil di mana antrean terurai setiap siklus hijau.
- **Near Capacity ($0.85 \le DS \le 1.00$)**: Kondisi mendekati kapasitas praktis dengan peningkatan tundaan non-linear.
- **Oversaturated ($DS > 1.00$)**: Kondisi lewat jenuh di mana permintaan melampaui kapasitas pendekat.

---

## 6. Daftar Artefak yang Dihasilkan
- **Metrik Model**: `results/metrics/model_comparison.csv`, `test_metrics.csv`, `cv_metrics.csv`
- **Hasil Prediksi Test**: `results/predictions/test_set_predictions.csv`
- **Breakdown Saturasi**: `results/reports/operational_saturation_breakdown.csv`
- **Model Tersimpan**: `saved_models/*.joblib` (4 model biner)
- **Grafik Resolusi Tinggi**: `results/figures/` (14 berkas PNG, 300 DPI)
- **Log Sistem**: `logs/experiment.log`
