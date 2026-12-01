# LAPORAN HASIL HYPERPARAMETER OPTIMIZATION (v1.4.0)

- **Tanggal Eksekusi**: 2026-11-24 07:24:11
- **Metode Pencarian**: `RANDOMIZED` (5-Fold Cross-Validation)
- **Dataset Sumber**: `dataset/dummy_traffic.csv` (Source: `synthetic`)
- **Total Durasi Optimasi**: 394.6 detik

---

## 1. Ringkasan Perbandingan Performa (Baseline vs Optimized)

| Model | Target | Baseline_RMSE | Optimized_RMSE | RMSE_Delta | RMSE_Improvement_Pct | Baseline_R2 | Optimized_R2 | Verdict | Optimization_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | Delay | 4.2773 | 4.19 | 0.0873 | +2.04% | 0.9932 | 0.9935 | Improved | 108.44 |
| Random Forest | Queue_Length | 28.7191 | 29.9086 | -1.1895 | -4.14% | 0.9822 | 0.9807 | Regressed (Baseline Maintained as Default) | 100.03 |
| XGBoost | Delay | 3.6135 | 3.4035 | 0.21 | +5.81% | 0.9952 | 0.9957 | Improved | 22.87 |
| XGBoost | Queue_Length | 29.943 | 25.2645 | 4.6785 | +15.62% | 0.9807 | 0.9863 | Improved | 20.04 |

---

## 2. Konfigurasi Parameter Terbaik yang Ditemukan

### [*] Random Forest — Target: `Delay` (Improved)
- **CV RMSE Terbaik (Data Latih)**: `4.8896 ± 0.7355`
- **Test RMSE**: `4.2773` $\to$ `4.1900` (+2.04%)
- **Test $R^2$**: `0.9932` $\to$ `0.9935`
- **Hiperparameter Terpilih**:
```json
{'n_estimators': 500, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 1.0, 'max_depth': None}
```

### [*] Random Forest — Target: `Queue_Length` (Regressed (Baseline Maintained as Default))
- **CV RMSE Terbaik (Data Latih)**: `37.5806 ± 7.9147`
- **Test RMSE**: `28.7191` $\to$ `29.9086` (-4.14%)
- **Test $R^2$**: `0.9822` $\to$ `0.9807`
- **Hiperparameter Terpilih**:
```json
{'n_estimators': 500, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 1.0, 'max_depth': None}
```

### [*] XGBoost — Target: `Delay` (Improved)
- **CV RMSE Terbaik (Data Latih)**: `4.1664 ± 0.6026`
- **Test RMSE**: `3.6135` $\to$ `3.4035` (+5.81%)
- **Test $R^2$**: `0.9952` $\to$ `0.9957`
- **Hiperparameter Terpilih**:
```json
{'subsample': 0.9, 'reg_lambda': 2.0, 'reg_alpha': 0.1, 'n_estimators': 200, 'min_child_weight': 3, 'max_depth': 4, 'learning_rate': 0.05, 'colsample_bytree': 1.0}
```

### [*] XGBoost — Target: `Queue_Length` (Improved)
- **CV RMSE Terbaik (Data Latih)**: `34.1607 ± 7.7091`
- **Test RMSE**: `29.9430` $\to$ `25.2645` (+15.62%)
- **Test $R^2$**: `0.9807` $\to$ `0.9863`
- **Hiperparameter Terpilih**:
```json
{'subsample': 1.0, 'reg_lambda': 1.0, 'reg_alpha': 0.1, 'n_estimators': 200, 'min_child_weight': 3, 'max_depth': 5, 'learning_rate': 0.1, 'colsample_bytree': 0.9}
```

## 3. Metodologi Pencegahan Data Leakage

1. **Strict Split**: Data uji (20%) dipisahkan sepenuhnya di awal dan tidak pernah dilihat oleh proses pencarian hiperparameter.
2. **In-fold Tuning**: Seleksi parameter terbaik dilakukan 100% menggunakan 5-Fold Cross Validation pada data latih (80%).
3. **Independent Evaluation**: Model akhir dengan parameter terbaik dilatih ulang pada seluruh data latih, lalu dievaluasi pada data uji yang tidak pernah disentuh.
4. **Artifact Persistence**: Model hasil tuning disimpan dengan penamaan `_optimized.joblib` di `saved_models/` terpisah dari model baseline.