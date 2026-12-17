# Peramalan Permintaan Mingguan untuk BYN Jaya Perkasa Grosir

> **Catatan eksperimen awal.** Model yang dipakai sekarang adalah Pooled Huber v1.0.0. [Perbandingan terbaru](../README.md#perbandingan-model-prediksi-stok) · [Paket model aktif](../models/stock_forecast/README.md)

Capstone: **Pengelolaan Stok dan Manajemen Kas** untuk UMKM distributor minuman gelasan.
Notebook utama: `_Asah__Capstone_Project.ipynb` (Google Colab).

## 1. Latar belakang dan tujuan

BYN Jaya Perkasa Grosir mendistribusikan minuman gelasan per dus ke toko Madura dan agen. Pencatatan dilakukan manual (buku dan Notes), stok fisik dicek setiap Jumat malam, dan pengiriman dilakukan Rabu dan Jumat.

**Tujuan model:** memprediksi permintaan (dus) per SKU untuk **1 minggu** dan **2 minggu** ke depan sebagai dasar perencanaan stok dan kas.

## 2. Pendekatan singkat

Data transaksi asli BYN belum tersedia, sehingga proyek memakai dataset eksternal sebagai kerangka lalu menyesuaikannya dengan kondisi UMKM:

1. Dataset eksternal: [FMCG Daily Sales Data 2022-2024 (Kaggle)](https://www.kaggle.com/datasets/beatafaron/fmcg-daily-sales-data-to-2022-2024) dipakai dari **perspektif distributor**. `units_sold` ditafsirkan sebagai pesanan toko dan agen ke BYN. Tafsir ini adalah reinterpretasi, bukan definisi resmi dataset.
2. Pola yang tidak ada di data tetapi disebut owner (efek awal bulan, skala volume) **disintesis**.
3. Model dibangun dan dievaluasi secara berurutan waktu untuk menghindari kebocoran data.

## 3. Alur notebook

| Tahap | Isi |
|---|---|
| Data Understanding | Struktur, kualitas data, granularitas, cakupan SKU, pola waktu, promo dan harga, makna stok, korelasi |
| Business Context Alignment | Pemetaan kolom, tabel keputusan (temuan data, info owner, keputusan), asumsi dan batasan |
| Data Preparation | Cleaning, seleksi SKU, agregasi, scaling, sintesis, fitur mingguan, split |
| Modelling 1 minggu | Baseline, Regresi Linear, XGBoost, Random Forest, validasi walk-forward |
| Modelling 2 minggu | Fitur digeser, validasi dengan jeda 1 minggu |
| Evaluasi akhir | Pengujian satu kali pada data uji |
| Penyimpanan model | Pelatihan ulang pada semua data dan ekspor `.joblib` |

## 4. Temuan utama pada data

- Dataset mentah: 190.757 baris, 14 kolom, 21 Januari 2022 sampai 31 Desember 2024, 30 SKU. Satu baris mewakili kombinasi tanggal, SKU, channel, dan wilayah.
- Satu pasangan (tanggal, SKU) memiliki 3 sampai 9 baris. Baris yang hilang tidak berkorelasi dengan level permintaan, bulan, maupun hari, sehingga dianggap hilang secara acak.
- SKU bertambah bertahap (5 SKU pada awal 2022 menjadi 30 SKU pada pertengahan 2023).
- Ada pola musiman bulanan (puncak sekitar Juni-Juli, terendah sekitar November-Desember). Tidak ada pola hari dalam seminggu maupun awal bulan.
- Promo menggandakan penjualan. `price_unit` dan `delivery_days` bernilai acak dan tidak berhubungan dengan penjualan.
- Penjualan tidak pernah melebihi stok; baris dengan stok 0 selalu berpenjualan 0 (stockout).

## 5. Keputusan data preparation

| Langkah | Keputusan |
|---|---|
| Cleaning | Buang baris negatif, baris promo, dan baris stok 0 |
| Seleksi | Kategori Milk dan Juice (8 SKU), periode mulai 1 Mei 2023 |
| Agregasi harian | **Rata-rata** per baris per SKU per hari (bukan penjumlahan) karena jumlah baris tercatat bervariasi acak |
| Scaling | Satu faktor global agar total mingguan kondisi normal sekitar 500 dus |
| Sintesis | Permintaan tanggal 1-10 dikali 1,3 (efek awal bulan dari wawancara owner); rata-rata akhir sekitar 550 dus per minggu |
| Agregasi mingguan | Dijumlah per SKU per minggu (Senin-Minggu), dibulatkan ke bilangan bulat |
| Kolom yang tidak dipakai | `price_unit`, `delivery_days`, `delivered_qty`, `brand`, `segment`, `pack_type`, `channel`, `region` (stok dan promo hanya dipakai untuk penyaringan) |

Tabel hasil: `daily` (4.888 baris, 8 SKU), `weekly` (664 baris), dan `weekly_h2` (656 baris).

## 6. Fitur (tanpa identitas SKU agar mudah dipakai untuk SKU baru)

| Fitur | Model 1 minggu | Model 2 minggu |
|---|---|---|
| Kalender | `early_days`, `month` | `early_days`, `month` |
| Lag permintaan | `lag_1`, `lag_2`, `lag_4` | `lag_2`, `lag_3`, `lag_5` |
| Rata-rata bergulir | `roll4` (4 minggu sebelumnya) | `roll4_h2` (4 minggu yang berakhir 2 minggu sebelumnya) |

Target: `demand` (dus per SKU per minggu). Bulan dikodekan one-hot (`m_1` sampai `m_12`) untuk Regresi Linear.

## 7. Pembagian data dan validasi

- **Split berdasarkan waktu**, bukan acak. Batas: **14 Juli 2024** untuk kedua model.
  - Model 1 minggu: latih 464 baris, uji 200 baris.
  - Model 2 minggu: latih 456 baris, uji 200 baris (25 minggu uji, 14 Juli sampai 29 Desember 2024).
- **Validasi walk-forward** pada data latih: 5 fold, jendela validasi 8 minggu, data latih bertambah. Model 2 minggu memakai **jeda 1 minggu** antara data latih dan validasi.
- Metrik: MAE per SKU, MAE total mingguan (semua SKU), RMSE, R2, dan bias total.
- Baseline: permintaan minggu lalu dan rata-rata 4 minggu terakhir.

## 8. Hasil

**Validasi (rata-rata 5 fold):**

| Model | 1 minggu: MAE total % | 1 minggu: R2 | 2 minggu: MAE total % | 2 minggu: R2 |
|---|---|---|---|---|
| Baseline rata-rata 4 minggu | 11,47 | 0,24 | 10,43 | 0,28 |
| Regresi Linear | **4,70** | **0,70** | **7,76** | **0,52** |
| Random Forest | 5,46 | 0,63 | 7,99 | 0,30 |
| XGBoost | 7,14 | 0,21 | 9,18 | -0,08 |

**Data uji (satu kali, rata-rata total mingguan sekitar 503 dus):**

| Model | 1 minggu: MAE per SKU | 1 minggu: MAE total % | 2 minggu: MAE per SKU | 2 minggu: MAE total % |
|---|---|---|---|---|
| Baseline rata-rata 4 minggu | 6,71 | 10,10 | 6,63 | 9,86 |
| Regresi Linear | 3,95 | 4,18 | 3,84 | 3,63 |
| XGBoost | 3,76 | 2,65 | 3,77 | 2,67 |
| Random Forest | 4,04 | 3,91 | 3,99 | 4,04 |

**Keputusan:** Regresi Linear dipilih berdasarkan validasi (akurasi rata-rata terbaik, paling stabil antar fold, sederhana, dan lebih aman untuk bulan atau SKU yang belum dikenal). Pada data uji XGBoost sedikit lebih akurat dengan selisih kecil. Hal ini dicatat sebagai alternatif, bukan alasan mengganti pilihan.

## 9. Model final

Regresi Linear dilatih ulang pada seluruh data (664 baris untuk 1 minggu, 656 baris untuk 2 minggu) dan disimpan sebagai:

- `model_1minggu_linear.joblib`
- `model_2minggu_linear.joblib`

Setiap file memuat model, daftar dan urutan kolom fitur (`x_columns`), horizon, rentang data latih, konvensi minggu (berakhir hari Minggu), metrik uji sebagai acuan, dan catatan bahwa model dilatih pada data sintetis. Performa yang dilaporkan berasal dari evaluasi pada data uji, bukan dari model final.

## 10. Batasan

- Data **sintetis**: skala dan efek awal bulan (+30%) disuntik. Model yang menangkap efek itu menunjukkan pipeline berjalan, bukan bukti pola pada kondisi nyata.
- Data latih hanya sekitar 1,1 tahun dan data uji 25 minggu, sehingga estimasi akurasi memiliki ketidakpastian. Fold awal validasi tidak representatif.
- Akurasi prediksi 2 minggu hampir setara dengan 1 minggu karena pola pada data sintetis mudah diprediksi. Hal ini belum tentu berlaku pada data nyata.
- Perbedaan agen dan toko Madura tidak dimodelkan; dataset tidak menunjukkan perbedaan pola antar channel.
- Hubungan harga dengan permintaan tidak dimodelkan (keterangan owner dan harga pada dataset tidak informatif).
- Ramadan, hari libur, dan faktor cuaca tidak dimodelkan secara eksplisit (cuaca diwakili `month`).
- Model memerlukan riwayat minimal 4 minggu per SKU (5 minggu untuk model 2 minggu). SKU baru memerlukan perlakuan khusus.

## 11. Cara menjalankan

1. Buka notebook di Google Colab dan jalankan sel **berurutan dari atas**. Jika notebook dibagikan dengan banyak editor, "Run all" dinonaktifkan oleh Colab sehingga sel dijalankan manual (Shift+Enter).
2. Pustaka: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, `joblib`.
3. Gunakan versi `scikit-learn` yang sama saat memuat file `.joblib` di aplikasi.

Variabel penting di notebook: `daily`, `weekly`, `weekly_h2`, `train`, `test`, `train_h2`, `test_h2`, `CUT_DATE`, serta fungsi `evaluate`.

## 12. Rencana lanjutan

- Simulasi stok dan kas berdasarkan prediksi (kapasitas gudang, jadwal restock, bon).
- Aplikasi: Streamlit (dapat di-embed di frontend dengan iframe) atau backend FastAPI yang memuat file `.joblib`.
- Backend memerlukan penyimpanan riwayat permintaan dan pembuat fitur dengan definisi yang sama persis seperti di notebook.
- Pelatihan ulang berkala (misalnya mingguan) saat data baru terkumpul, bukan setiap satu data masuk.
- Validasi ulang dengan catatan transaksi asli owner.
