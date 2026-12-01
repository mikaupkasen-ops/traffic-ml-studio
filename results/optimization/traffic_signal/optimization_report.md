# LAPORAN HASIL TRAFFIC SIGNAL OPTIMIZATION (v1.4.0)

- **Waktu Eksekusi**: 2026-12-01 20:04:35
- **Model Prediksi**: `xgboost`
- **Fungsi Objektif**: `Weighted Objective (w_delay=0.60, w_queue=0.40)`
- **Waktu Siklus (C)**: `90.0` detik | **Lost Time (L)**: `6.0` detik
- **Kandidat Teruji**: `12` konfigurasi
- **Solusi Pareto (Non-dominated)**: `2` konfigurasi diidentifikasi

---

## 1. Ringkasan Perbandingan (Baseline vs Best Weighted Candidate)

| Condition | Phase_Greens | Intersection_Delay_s | Intersection_Queue_m | Delay_Reduction | Queue_Reduction | Has_Oversaturation | Has_Extrapolation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Timing Plan | 42.0s/42.0s | 31.58 | 286.69 | 0.0s (0.0%) | 0.0m (0.0%) | False | False |
| Best Candidate under Weighted Objective (w_delay=0.60, w_queue=0.40) | 44.0s/40.0s | 30.68 | 279.12 | +0.90s (+2.85%) | +7.57m (+2.64%) | False | False |

---

## 2. Rincian Kinerja per Pendekat Simpang

| Pendekat | Fase | Waktu Hijau | Kapasitas (smp/jam) | DS (x) | Tundaan (detik/smp) | Antrean (meter) | Status Saturasi & Ekstrapolasi |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `Northbound` | Phase 1 | `44.0s` | `1152.6` | `0.824` | `31.67` | `76.75` | Stable (DS <= 1.0) |
| `Southbound` | Phase 1 | `44.0s` | `1152.6` | `0.781` | `26.80` | `71.00` | Stable (DS <= 1.0) |
| `Eastbound` | Phase 2 | `40.0s` | `999.0` | `0.751` | `30.80` | `63.48` | Stable (DS <= 1.0) |
| `Westbound` | Phase 2 | `40.0s` | `999.0` | `0.801` | `33.77` | `67.89` | Stable (DS <= 1.0) |

---

## 3. Asumsi Rekayasa Lalu Lintas & Keterbatasan Metodologis

1. **Perhitungan Kapasitas Dinamis**: Kapasitas baru dihitung secara proporsional $c_{\text{new}} = S \times (g_{\text{new}} / C) = c_{\text{base}} \times (g_{\text{new}} / g_{\text{base}})$ dengan asumsi arus jenuh ($S$) dan jumlah lajur efektif pendekat tetap konstan.
2. **Definisi Panjang Antrean**: Metrik antrean simpang dihitung sebagai **Aggregate Queue Length (meter)**, yaitu akumulasi panjang antrean fisik pendekat di simpang, bukan cacah jumlah kendaraan antre.
3. **Keseimbangan Neraca Waktu**: Seluruh kandidat dijamin mematuhi persamaan siklus $\sum g_i + L_{\text{total}} = C$.
4. **Kondisi Lewat Jenuh ($DS > 1.0$) & Ekstrapolasi ($DS > 1.42$)**: Peringatan ekstrapolasi (`Has_Extrapolation`) merupakan pemeriksaan berbasis rentang satu fitur univariat $DS$ (data latih sintetis: min 0.250, max 1.419), bukan deteksi ekstrapolasi multivariat menyeluruh. Nilai $DS$ di dalam rentang tidak menjamin seluruh kombinasi fitur berada di dalam domain latih. Pada kondisi lewat jenuh dan ekstrapolasi, model pohon keputusan (RF & XGBoost) dapat memprediksi nilai konstan/plateau sehingga hasil optimasi harus diinterpretasikan dengan hati-hati.
5. **Batas Hijau**: Nilai default min_green (12s) dan max_green (70s) merupakan konfigurasi default operasional yang dapat disesuaikan berdasarkan karakteristik fase dan analisis teknis simpang, bukan batas keselamatan universal.
6. **Validasi Lapangan**: Hasil optimasi ini merupakan **estimasi analitis berbasis model Machine Learning**, bukan jaminan fakta empiris di lapangan tanpa pengujian mikrosimulasi atau kalibrasi survei lapangan.