# DOKUMENTASI DATASET SINTETIK LALU LINTAS SIMPANG BERSINYAL (VERSI REVISI v1.1.0)

## 1. Identitas Dataset
- **Nama File**: `dummy_traffic.csv`
- **Lokasi**: `dataset/dummy_traffic.csv`
- **Generator**: `dataset/generate_dataset.py` (Versi Revisi v1.1.0)
- **Jumlah Baris (Samples)**: 1.500 baris observasi
- **Jumlah Kolom (Features & Targets)**: 10 kolom (8 fitur input, 2 target output)
- **Format**: Comma-Separated Values (CSV)
- **Random Seed**: 42 (deterministik dan *reproducible*)

---

## 2. Latar Belakang & Tujuan
Dataset ini merupakan dataset sintetik (*synthetic simulation dataset*) yang dirancang khusus untuk memvalidasi arsitektur komputasi, modul prapemrosesan, pelatihan model, validasi silang (*cross-validation*), evaluasi metrik, dan visualisasi pada proyek komparasi **Random Forest** dan **XGBoost**.

> [!WARNING]
> Dataset ini **BUKAN** data survei lapangan empiris Kota Kupang. Seluruh data dibangkitkan secara terprogram menggunakan pendekatan matematis rekayasa lalu lintas dengan gangguan acak terkontrol. Ketika data lapangan riil tersedia, dataset ini dapat langsung diganti tanpa mengubah arsitektur kode.

---

## 3. Kamus Data & Batasan Fisik (Data Dictionary)

| No | Nama Kolom | Kategori | Tipe Data | Satuan | Rentang Nilai | Definisi & Batasan Fisik |
|:---|:---|:---|:---|:---|:---|:---|
| 1 | `Traffic_Volume` | Feature (Input) | Float64 | smp/jam (pcu/h) | 88.0 – 4.700.0 | Arus kedatangan kendaraan ($Q = DS \times c$). |
| 2 | `Capacity` | Feature (Input) | Float64 | smp/jam (pcu/h) | 350.0 – 4.500.0 | Kapasitas pendekatan ($c = S \times (g/C)$). |
| 3 | `Degree_of_Saturation` | Feature (Input) | Float64 | Rasio ($Q/c$) | 0.250 – 1.420 | Derajat kejenuhan pendekat simpang. |
| 4 | `Cycle_Time` | Feature (Input) | Float64 | Detik (s) | 50.0 – 140.0 | Waktu total satu siklus sinyal ($C$). |
| 5 | `Effective_Green_Time` | Feature (Input) | Float64 | Detik (s) | 12.0 – 85.0 | Waktu hijau efektif pendekat ($g \ge 12.0\text{ s}$). |
| 6 | `Red_Time` | Feature (Input) | Float64 | Detik (s) | 18.0 – 105.0 | Waktu merah efektif ($r = C - g - L \ge 18.0\text{ s}$). |
| 7 | `Green_Ratio` | Feature (Input) | Float64 | Rasio ($g/C$) | 0.150 – 0.650 | Rasio waktu hijau terhadap waktu siklus. |
| 8 | `Approach_Lanes` | Feature (Input) | Int64 | Lajur | 1 – 4 | Jumlah lajur lalu lintas pada pendekat simpang. |
| 9 | `Delay` | Target (Output 1) | Float64 | Detik/smp | 4.0 – 260.0+ | Tundaan rata-rata kendaraan (detik/smp). |
| 10 | `Queue_Length` | Target (Output 2) | Float64 | Meter (m) | 3.0 – 380.0+ | Panjang antrean kendaraan rata-rata (meter). |

---

## 4. Landasan Formulasi & Perbedaan Pendekatan Teori vs Sintetis

### A. Keseimbangan Fisik Waktu Sinyal (Physical Timing Balance)
Pada versi revisi ini, hubungan waktu siklus, waktu hijau, waktu merah, dan *lost time* dijamin memenuhi keseimbangan fisik 100%:
$$C = g + r + L$$
- Waktu hilang (*lost time*, $L$) dibangkitkan pada rentang $3.0 - 6.0\text{ detik}$ (kuning + semua merah).
- Batasan hijau minimum $g \ge 12.0\text{ s}$ dan merah minimum $r \ge 18.0\text{ s}$ diterapkan langsung pada saat pembentukan rasio hijau ($\lambda$), **bukan dengan pemotongan paksa (*clamping*) pasca-pembangkitan**.

### B. Formulasi Tundaan (Delay Formulation)
- **Teori Klasik Webster (1958)**:
  Formulasi asli Webster menghitung tundaan seragam untuk kondisi aliran stabil di bawah jenuh ($x < 1.0$):
  $$d_1 = \frac{C (1 - \lambda)^2}{2 (1 - \lambda x)}$$
  *Keterbatasan Teori*: Formula ini menghasilkan nilai tak hingga ($\infty$) ketika $x \to 1.0$ dan tidak terdefinisi untuk kondisi lewat-jenuh ($x > 1.0$).
- **Pendekatan Sintetis yang Digunakan**:
  1. Komponen seragam $d_1$ dimodifikasi dengan membatasi penyebut pada $\min(x, 0.98)$ untuk menjaga stabilitas numerik.
  2. Komponen luapan (*overflow delay* $d_2$) mengadopsi struktur transformasi koordinat waktu (*time-dependent coordinate transformation*) yang terinspirasi dari **Akcelik (1980)** dan *Highway Capacity Manual* (HCM):
     $$d_2 = 900 \cdot T \cdot \left[ (x - 1) + \sqrt{(x - 1)^2 + \frac{16 k x}{c T}} \right]$$
     di mana periode analisis $T = 0.25\text{ jam}$ (15 menit) dan faktor kalibrasi $k = 0.5$.
  3. Gangguan acak ditambahkan dari **Distribusi Normal (Gaussian)** $\mathcal{N}(\mu=0, \sigma=2.5)$, bukan log-normal, dengan batas bawah fisik $\ge 3.0\text{ detik/smp}$.

### C. Formulasi Panjang Antrean (Queue Length Formulation)
- **Model Pembentukan Antrean Sintetis**:
  1. Antrean seragam ($N_1$, kendaraan) selama fase merah dihitung dari akumulasi kedatangan:
     $$N_1 = \frac{q \cdot r}{1 - (q / S)}$$
     di mana $q = Q / 3600\text{ smp/detik}$ dan $S$ adalah arus jenuh total ($S_{\text{lajur}} \times \text{lanes}$). Denominator dibatasi minimal $0.08$ untuk mencegah pembagian dengan nol.
  2. Antrean residual/luapan ($N_2$, kendaraan) saat arus melampaui kapasitas ($Q > c$):
     $$N_2 = \max(0, (Q - c) \cdot T) \times 0.7$$
  3. Total antrean didistribusikan per lajur:
     $$N_{\text{lane}} = \frac{N_1 + N_2}{\text{lanes}}$$
  4. Konversi panjang fisik antrean (meter):
     $$\text{Queue\_Length} = (N_{\text{lane}} \times \text{space\_per\_vehicle}) + \epsilon_{\text{queue}}$$
     di mana ruang per kendaraan dibangkitkan pada rentang $6.0 - 7.0\text{ meter/smp}$ dan gangguan acak berasal dari Distribusi Normal $\mathcal{N}(0, 4.0)$ dengan batas bawah fisik $\ge 2.0\text{ meter}$.

---

## 5. Catatan Ambang Klasifikasi Kejenuhan
Klasifikasi operasional:
- *Undersaturated*: $DS < 0.85$
- *Near Capacity*: $0.85 \le DS \le 1.00$
- *Oversaturated*: $DS > 1.00$

> [!IMPORTANT]
> Batas ambang $0.85$ dan $1.00$ merupakan **konfigurasi awal untuk analisis eksploratori**. Nilai ini **belum diklaim sebagai standar empiris terverifikasi untuk Kota Kupang**. Ketika survei empiris dilakukan, batasan ini harus disesuaikan dengan pedoman dan kriteria resmi yang disepakati dosen pembimbing.

---

## 6. Ingesti Dataset Multi-Sumber & Pemetaan Skema (v1.2.0)

Mulai versi v1.2.0, sistem mendukung pembacaan dataset eksternal (CSV dan Excel XLSX) dengan beragam variasi penamaan kolom dan struktur file.

### A. Komponen Ingesti Data
1. **Dataset Importer (`dataset/dataset_importer.py`)**:
   - Deteksi otomatis format file (`.csv`, `.xlsx`, `.xls`).
   - Penanganan beragam *encoding* teks CSV (`utf-8`, `utf-8-sig`, `cp1252`, `latin1`).
   - Dukungan pemilihan sheet Excel berbasis nama atau indeks (`--sheet`).
   - Pemeriksaan awal integritas (missing values, baris duplikat, nilai infinite).
2. **Schema Mapper (`dataset/schema_mapper.py`)**:
   - Pemetaan nama kolom cerdas berbasis normalisasi teks dan kamus alias sinonim (Bahasa Indonesia & Bahasa Inggris).
   - Deteksi ambiguitas nama kolom (jika lebih dari satu kolom cocok dengan fitur standar yang sama).
   - Fasilitas pemetaan manual melalui CLI (`--mapping "Standar=KolomSumber"`).
   - Validasi satuan (*unit validation*) dengan peringatan dini (misalnya perbedaan `kendaraan/jam` vs `smp/jam`).

### B. Kamus Kolom Standar dan Alias Didukung

| Fitur Standar | Satuan Standar | Contoh Alias yang Dikenali |
|:---|:---|:---|
| `Traffic_Volume` | smp/jam | `volume`, `arus`, `traffic_flow`, `flow`, `q`, `volume_kendaraan`, `arus_smp` |
| `Capacity` | smp/jam | `kapasitas`, `cap`, `c`, `intersection_capacity`, `kapasitas_smp` |
| `Degree_of_Saturation` | rasio | `ds`, `derajat_kejenuhan`, `saturation_degree`, `v_c_ratio`, `vc_ratio`, `dj` |
| `Cycle_Time` | detik | `cycle_length`, `waktu_siklus`, `c_time`, `c_len`, `siklus` |
| `Effective_Green_Time` | detik | `green_time`, `waktu_hijau`, `green`, `effective_green`, `hijau_efektif`, `g` |
| `Red_Time` | detik | `waktu_merah`, `red`, `all_red`, `merah`, `r` |
| `Green_Ratio` | rasio | `green_to_cycle`, `rasio_hijau`, `g_c`, `lambda`, `green_split` |
| `Approach_Lanes` | lajur | `lanes`, `jumlah_lajur`, `lane_count`, `num_lanes`, `lajur` |
| `Delay` *(Target)* | detik/smp | `traffic_delay`, `tundaan`, `average_delay`, `delay_sec`, `d` |
| `Queue_Length` *(Target)* | meter | `queue`, `panjang_antrean`, `antrean`, `queue_m`, `antrian` |

### C. Tingkat Status Kompatibilitas
- **`FULLY COMPATIBLE`**: Seluruh 8 fitur input dan minimal 1 target tersedia. Mendukung eksperimen komparatif penuh.
- **`PARTIALLY COMPATIBLE`**: Seluruh fitur wajib ada namun salah satu target tidak tersedia (misal hanya ada Delay atau hanya ada Queue Length). Eksperimen berjalan khusus untuk target yang tersedia.
- **`NOT COMPATIBLE`**: Fitur wajib tidak lengkap, kedua target absen, atau terdapat ambiguitas kolom yang belum diselesaikan secara manual. Dataset ditolak dengan pesan rekomendasi perbaikan.

