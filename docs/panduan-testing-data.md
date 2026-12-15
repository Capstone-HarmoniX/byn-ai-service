# AE Benchmark Dataset: Permintaan Harian dan Mingguan BYN Jaya Perkasa Grosir

| | |
|---|---|
| **Versi** | 1.0.0 |
| **Tanggal rilis** | 15 Desember 2026 |
| **Bahasa dokumen** | Indonesia |
| **Format** | CSV (UTF-8, pemisah koma, titik desimal) |
| **Status** | Siap dipakai untuk benchmark. **Bukan** data transaksi nyata |
| **Dokumen terkait** | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md), notebook `AE_Benchmark_Dataset.ipynb` |

## Daftar isi

1. [Ringkasan](#1-ringkasan)
2. [Tujuan dan batas penggunaan](#2-tujuan-dan-batas-penggunaan)
3. [Isi paket](#3-isi-paket)
4. [Komposisi data](#4-komposisi-data)
5. [Asal data dan proses pembuatan](#5-asal-data-dan-proses-pembuatan)
6. [Data sintetis: metode dan skenario](#6-data-sintetis-metode-dan-skenario)
7. [Kualitas dan validasi](#7-kualitas-dan-validasi)
8. [Pencegahan data leakage dan pembagian data](#8-pencegahan-data-leakage-dan-pembagian-data)
9. [Cara memuat data](#9-cara-memuat-data)
10. [Keterbatasan dan peringatan](#10-keterbatasan-dan-peringatan)
11. [Reproduksi](#11-reproduksi)
12. [Etika, privasi, dan lisensi](#12-etika-privasi-dan-lisensi)
13. [Atribusi dan sitasi](#13-atribusi-dan-sitasi)
14. [Riwayat versi](#14-riwayat-versi)

---

## 1. Ringkasan

Dataset ini adalah kumpulan tabel permintaan (dalam dus) per SKU yang disiapkan untuk **tim AE** sebagai bahan benchmarking dalam proyek *Pengelolaan Stok dan Manajemen Kas* untuk BYN Jaya Perkasa Grosir, distributor minuman gelasan per dus untuk toko Madura dan agen.

Data transaksi asli BYN belum tersedia. Sebagai gantinya, dataset publik **FMCG Daily Sales Data 2022-2024** (Kaggle) dipakai dari sisi distributor, dibersihkan, diskalakan ke volume UMKM, lalu **dilengkapi data sintetis berlabel** sampai mencapai target 70.000 baris harian.

Poin penting:

- Seluruh baris diberi kolom `sumber` (`asli` atau `sintetis`) sehingga keduanya selalu dapat dipisahkan.
- Kategori **Milk** dan **Juice** (8 SKU yang dipakai melatih model utama) **tidak ada** di seluruh file, untuk mencegah *data leakage*.
- Sebagian data asli sendiri berasal dari dataset yang sifatnya sintetis (sumber Kaggle), dan efek awal bulan (+30%) disuntikkan berdasarkan wawancara owner. Karena itu dataset ini **tidak mewakili permintaan nyata BYN**.

## 2. Tujuan dan batas penggunaan

**Penggunaan yang sesuai**

- Benchmark kinerja sistem dan pipeline (kecepatan muat, agregasi, penyimpanan, beban).
- Uji ketahanan pipeline atau model terhadap variasi yang dikontrol (lonjakan, pergeseran level, hari yang hilang, level SKU yang berbeda jauh, SKU baru).
- Uji generalisasi ke SKU yang **tidak** dipakai melatih model utama (Yogurt, ReadyMeal, SnackBar).
- Prototipe tampilan, dashboard, dan alur aplikasi.

**Penggunaan yang tidak sesuai**

- Melatih atau menguji model untuk keputusan stok dan kas BYN yang sebenarnya.
- Menyimpulkan perilaku permintaan, musim, atau harga pada bisnis nyata.
- Melaporkan akurasi model sebagai akurasi di dunia nyata.
- Mencampur baris `sintetis` ke data uji yang mewakili data asli tanpa menyebutkannya.

## 3. Isi paket

| File | Isi | Granularitas (satu baris =) | Baris | Kolom | Ukuran |
|---|---|---|---|---|---|
| `ae_daily.csv` | Permintaan harian per SKU | SKU × hari | 70.000 | 8 | 4,2 MB |
| `ae_weekly_1minggu.csv` | Permintaan mingguan dengan fitur model 1 minggu | SKU × minggu | 9.285 | 12 | 0,7 MB |
| `ae_weekly_2minggu.csv` | Permintaan mingguan dengan fitur model 2 minggu | SKU × minggu | 9.179 | 12 | 0,7 MB |
| `ae_mentah_bersih.csv` | Data mentah bersih (kolom asli dataset) | tanggal × SKU × channel × wilayah | 136.387 | 15 | 13,6 MB |

Jumlah di atas berlaku untuk **konfigurasi default** (`TARGET_ROWS_DAILY = 70.000`). Mengubah target atau parameter lain mengubah jumlah baris (lihat [bagian 11](#11-reproduksi)).

Hubungan antar file: `ae_daily.csv` adalah sumber dari kedua tabel mingguan (7 hari dijumlah menjadi 1 minggu). `ae_mentah_bersih.csv` berdiri sendiri dan **tidak** diagregasi maupun diskalakan.

## 4. Komposisi data

### 4.1 Asli dan sintetis (`ae_daily.csv`)

| Sumber | Baris | Porsi | SKU |
|---|---|---|---|
| asli | 18.204 | 26,0% | 22 |
| sintetis | 51.796 | 74,0% | 84 |
| **Total** | **70.000** | 100% | **106** |

Karena data asli hanya seperempat, **mayoritas baris adalah buatan**. Gunakan filter `sumber` sesuai kebutuhan.

### 4.2 Kategori

| Kategori | Baris harian | SKU | Keterangan |
|---|---|---|---|
| Yogurt | 9.512 | 11 | Asli |
| ReadyMeal | 4.467 | 5 | Asli |
| SnackBar | 4.225 | 6 | Asli |
| Sintetis | 51.796 | 84 | Buatan (`SYN-001` sampai `SYN-084`) |

### 4.3 Skenario

| Skenario | Baris harian | SKU | Arti singkat |
|---|---|---|---|
| asli | 18.204 | 22 | Data asli |
| baseline | 20.958 | 32 | Sintetis yang meniru data asli |
| level_lebar | 11.193 | 19 | Sebaran level antar SKU jauh lebih lebar |
| musiman_beda | 6.879 | 13 | Amplitudo musiman berbeda |
| bolong | 6.130 | 8 | Sebagian hari tidak tercatat |
| pergeseran_level | 4.054 | 7 | Level naik atau turun sepanjang periode |
| lonjakan | 2.582 | 5 | Lonjakan permintaan mendadak |

### 4.4 Cakupan waktu

| Bagian | Rentang |
|---|---|
| Harian, data asli | 28 Februari 2022 sampai 31 Desember 2024 |
| Harian, data sintetis | 8 Februari 2022 sampai 31 Desember 2024 |
| Mingguan (tanggal = hari Minggu penutup minggu) | 20 Maret 2022 sampai 29 Desember 2024 (tabel 2 minggu mulai 27 Maret 2022) |
| Mentah | 28 Februari 2022 sampai 31 Desember 2024 |

SKU asli tidak aktif bersamaan; SKU baru muncul bertahap sepanjang 2022 sampai pertengahan 2023.

## 5. Asal data dan proses pembuatan

### 5.1 Sumber

[FMCG Daily Sales Data (2022-2024)](https://www.kaggle.com/datasets/beatafaron/fmcg-daily-sales-data-to-2022-2024) di Kaggle: 190.757 baris, 14 kolom, 30 SKU, lima kategori (Yogurt, Milk, ReadyMeal, SnackBar, Juice). Satu baris sumber mewakili kombinasi tanggal, SKU, channel (3), dan wilayah (3).

### 5.2 Alur

```
Data mentah Kaggle (190.757 baris)
  |
  |-- [1] Buang baris negatif (3) dan baris stok 0 (3.860)  -> 186.894 baris
  |
  |-- [2] Hitung faktor skala dari Milk dan Juice (hanya 1 angka, barisnya tidak diekspor)
  |
  |-- [3] Keluarkan kategori Milk dan Juice                  -> ae_mentah_bersih.csv (136.387 baris)
  |
  |-- [4] Buang baris promo, rata-rata per SKU per hari
  |       skala Bryan + efek awal bulan                      -> data harian asli (18.204 baris)
  |
  |-- [5] Estimasi pola dari data asli (non-minuman) dan
  |       bangkitkan SKU sintetis berskenario                -> 51.796 baris sintetis
  |
  |-- [6] Gabung (70.000 baris), pemeriksaan otomatis        -> ae_daily.csv
  |
  |-- [7] Jumlah per minggu + fitur lag dan rata-rata bergulir
                                                             -> ae_weekly_1minggu.csv, ae_weekly_2minggu.csv
```

### 5.3 Aturan transformasi

| Langkah | Aturan | Alasan |
|---|---|---|
| Buang baris negatif | Baris dengan `stock_available`, `delivered_qty`, atau `units_sold` bernilai minus | Dianggap salah catat |
| Buang baris stok 0 | `stock_available = 0` | Penjualan otomatis 0 karena barang habis, bukan karena tidak ada permintaan |
| Buang baris promo (khusus tabel harian dan mingguan) | `promotion_flag = 1` | Hasil wawancara owner: diskon tidak langsung menaikkan permintaan UMKM |
| Keluarkan Milk dan Juice | Semua baris kedua kategori | Mencegah leakage (dipakai melatih model utama) |
| Agregasi harian | **Rata-rata** `units_sold` per baris per SKU per hari, dikali 9 | Jumlah baris tercatat per hari bervariasi acak, sehingga penjumlahan langsung menyesatkan |
| Skala Bryan | × faktor skala (sekitar 0,0643) | Menyesuaikan ke volume UMKM (target 500 dus per minggu kondisi normal) |
| Efek awal bulan | × 1,3 untuk tanggal 1 sampai 10 | Hasil wawancara owner (permintaan naik sekitar 30%) |
| Agregasi mingguan | Jumlah 7 hari (Senin sampai Minggu), hanya minggu lengkap, dibulatkan ke bilangan bulat | Perencanaan stok bersifat mingguan |

Faktor skala dihitung dengan cara yang sama seperti notebook model utama: target 500 dibagi rata-rata total mingguan 8 SKU (Milk dan Juice) sejak 1 Mei 2023, dengan angka harian = rata-rata per baris × 9.

## 6. Data sintetis: metode dan skenario

Data sintetis dibuat untuk menutup kekurangan jumlah baris dan menambah variasi. Setiap SKU sintetis dibangkitkan harian pada skala `demand_asli`:

```
log(permintaan) = level SKU
                + pola musiman tahunan (2 harmonik sinus-kosinus)
                + komponen lambat (AR(1), bergeser pelan)
                + noise acak
```

**Parameter** (level, bentuk musiman, kekuatan komponen lambat, dan ukuran noise) **diestimasi hanya dari data asli non-minuman** (Yogurt, ReadyMeal, SnackBar) sehingga data sintetis tidak membawa informasi dari SKU latih model. Hasil estimasi pada data asli: level sekitar 145 sampai 176, rasio musiman puncak-dasar sekitar 1,39, komponen lambat dengan koefisien sekitar 0,99 (porsi varians sekitar 0,56), dan noise acak sekitar 0,16 dalam skala log.

Setelah itu setiap SKU sintetis mendapat skenario acak (sesuai proporsi di bawah), tanggal mulai acak (minimal 180 hari data), lalu diberi transformasi yang **sama persis** dengan data asli (faktor skala dan efek awal bulan).

| Skenario | Proporsi SKU | Modifikasi |
|---|---|---|
| baseline | 40% | Tanpa modifikasi |
| level_lebar | 15% | Simpangan baku level antar SKU × 6 |
| musiman_beda | 15% | Amplitudo musiman × acak 0,4 sampai 2,2 |
| lonjakan | 10% | Tiap hari berpeluang 1% mengalami lonjakan × acak 1,5 sampai 3,0 |
| pergeseran_level | 10% | Tren linear acak sebesar -35% sampai +35% (dalam skala log) sepanjang periode |
| bolong | 10% | 3% sampai 6% hari dihapus secara acak |

Proporsi di atas adalah proporsi **target**; jumlah SKU aktual per skenario mengikuti hasil pengacakan (lihat [bagian 4.3](#43-skenario)).

## 7. Kualitas dan validasi

### 7.1 Pemeriksaan otomatis (dijalankan di notebook)

| Pemeriksaan | Hasil |
|---|---|
| Tidak ada kategori yang dikecualikan (Milk, Juice) di tabel harian dan mentah | Lolos |
| Semua `demand_skala_bryan` > 0 | Lolos |
| Tidak ada duplikat pasangan (`sku`, `date`) di tabel harian | Lolos |

Pemeriksaan tambahan pada file hasil ekspor: tidak ada nilai kosong di keempat file, tidak ada baris duplikat, dan tabel mingguan tidak memiliki duplikat (`sku`, `date`).

### 7.2 Kemiripan data sintetis dengan data asli

Dibandingkan pada skala `demand_asli`, hanya skenario `baseline` (skenario lain sengaja berbeda):

| Ukuran | Asli | Sintetis (baseline) |
|---|---|---|
| Rata-rata | 167,0 | 162,1 |
| Simpangan baku | 46,8 | 44,9 |
| Persentil 5 / 50 / 95 | 103,0 / 160,5 / 254,6 | 100,9 / 155,9 / 245,0 |
| Rasio puncak-dasar bulanan | 1,38 | 1,40 |
| Variasi mingguan (CV) | 0,241 | 0,226 |
| Korelasi antar-waktu lag 1 / 7 / 14 hari | 0,62 / 0,59 / 0,56 | 0,57 / 0,53 / 0,49 |

Sebaran, musiman, dan kesinambungan antar-waktu sudah dekat, namun **tidak identik**. Angka di atas dihitung ulang setiap notebook dijalankan.

## 8. Pencegahan data leakage dan pembagian data

**Pagar yang sudah diterapkan**

- Milk dan Juice (SKU latih model utama) tidak ada di file mana pun.
- Parameter data sintetis hanya diestimasi dari non-minuman.
- Seluruh fitur lag dan rata-rata bergulir hanya memakai informasi **sebelum** minggu yang diprediksi (`roll4` memakai 4 minggu sebelumnya, `roll4_h2` memakai 4 minggu yang berakhir 2 minggu sebelumnya).

**Rekomendasi pembagian data**

- Bagi **berdasarkan waktu**, bukan acak. Data deret waktu yang diacak membuat model melihat masa depan.
- Untuk evaluasi yang mewakili data asli, gunakan `sumber == 'asli'`, misalnya 70% periode awal untuk latih dan 30% periode akhir untuk uji.
- Gunakan baris `sintetis` hanya untuk uji beban atau uji ketahanan, dan laporkan secara terpisah.

Catatan: karena dataset sumber dan data sintetis dibuat dengan proses serupa, model yang dilatih di sini akan cenderung terlihat lebih baik daripada kenyataan. Perlakukan hasilnya sebagai indikator kemampuan pipeline.

## 9. Cara memuat data

```python
import pandas as pd

daily = pd.read_csv('ae_daily.csv', parse_dates=['date'])
w1 = pd.read_csv('ae_weekly_1minggu.csv', parse_dates=['date'])
w2 = pd.read_csv('ae_weekly_2minggu.csv', parse_dates=['date'])
raw = pd.read_csv('ae_mentah_bersih.csv', parse_dates=['date'])

# Hanya data asli
daily_asli = daily[daily['sumber'] == 'asli']

# Contoh pembagian berdasarkan waktu pada data asli (70:30)
w = w1[w1['sumber'] == 'asli'].sort_values('date')
cut = w['date'].drop_duplicates().iloc[int(w['date'].nunique() * 0.7)]
train, test = w[w['date'] < cut], w[w['date'] >= cut]
```

## 10. Keterbatasan dan peringatan

1. **Bukan data nyata BYN.** Data sumber bersifat sintetis, dan skala serta efek awal bulan disuntikkan dari wawancara owner.
2. **Mayoritas baris harian adalah sintetis** (74%), dengan struktur SKU yang tidak mencerminkan bisnis nyata (106 SKU).
3. **Variasi sintetis dibuat sengaja**, sehingga tidak mewakili variasi nyata.
4. **Estimator total harian.** `demand_asli` = rata-rata × 9 mengandaikan baris yang tidak tercatat hilang secara acak. Pengujian pada data sumber mendukung asumsi ini (tidak berkorelasi dengan level permintaan, bulan, atau hari), tetapi tetap asumsi.
5. **Hari stok habis dibuang** dari data asli, sehingga permintaan yang tidak terlayani tidak terwakili.
6. **Lag berdasarkan urutan minggu lengkap per SKU.** Jika ada minggu yang hilang di antaranya (hanya terjadi pada SKU sintetis skenario `bolong`), `lag_k` merujuk ke minggu lengkap sebelumnya, bukan tepat k minggu kalender. Ini mempengaruhi 170 baris di `ae_weekly_1minggu.csv` dan 165 baris di `ae_weekly_2minggu.csv`.
7. **Tabel mingguan jauh lebih sedikit dari harian** (7 hari menjadi 1 baris, minggu tidak lengkap dan 4 sampai 5 minggu awal tiap SKU dibuang). Untuk 70.000 baris mingguan, `TARGET_ROWS_DAILY` perlu dinaikkan menjadi sekitar 540.000 (sekitar 7,7 kali lipat); pada nilai itu tabel 1 minggu berisi sekitar 71.100 baris dan tabel 2 minggu sekitar 70.300 baris.
8. **Perbedaan agen dan toko Madura tidak dimodelkan**, begitu pula hubungan harga dengan permintaan, hari libur, dan Ramadan.
9. **Satuan.** Sumber tidak menyebut satuan resmi; `units_sold` ditafsirkan sebagai dus. Mata uang `price_unit` tidak diketahui.

## 11. Reproduksi

Dataset dibuat oleh notebook `AE_Benchmark_Dataset.ipynb` (Google Colab) dari file `FMCG_2022_2024.csv`. Seluruh pengaturan ada di cell parameter paling atas.

| Parameter | Nilai default | Fungsi |
|---|---|---|
| `EXCLUDE_CATEGORIES` | `['Milk', 'Juice']` | Kategori yang dikeluarkan (pagar anti-leakage) |
| `START_DATE` | `2022-01-21` | Awal periode |
| `REF_CATEGORIES`, `REF_START` | `['Milk', 'Juice']`, `2023-05-01` | Hanya untuk menghitung faktor skala |
| `TARGET_WEEKLY` | 500 | Dus per minggu, kondisi normal |
| `EARLY_BOOST` | 1,3 | Pengali tanggal 1 sampai 10 |
| `N_COMBO` | 9 | 3 channel × 3 wilayah |
| `TARGET_ROWS_DAILY` | 70.000 | Jumlah baris harian akhir |
| `SEED` | 42 | Benih angka acak |
| `SCENARIO_MIX` | lihat bagian 6 | Proporsi skenario sintetis |
| `KEEP_PROMO_RAW` | `True` | Baris promo di file mentah |

Dengan parameter dan `SEED` yang sama, hasil sintetis identik. Antar versi NumPy dan pandas dapat terjadi selisih kecil. Versi yang dipakai saat pembuatan: Python 3.12.3, pandas 3.0.6, NumPy 2.5.4. Catat versi di lingkungan Anda dengan `pd.__version__` dan `np.__version__`.

## 12. Etika, privasi, dan lisensi

- **Data pribadi:** tidak ada. Dataset tidak memuat nama toko, pelanggan, nomor telepon, supplier, maupun harga nyata BYN.
- **Kerahasiaan:** nama supplier dan harga BYN dinyatakan rahasia dalam rencana proyek, dan tidak ada di dataset ini. Kolom `price_unit` di file mentah berasal dari dataset publik dan bernilai acak.
- **Lisensi:** belum ditetapkan untuk dataset turunan ini. Data asli berasal dari dataset publik Kaggle, sehingga syarat penggunaannya mengikuti halaman dataset sumber. Tim perlu memastikan lisensi sebelum dataset dipublikasikan di luar tim.

## 13. Atribusi dan sitasi

Data asli berasal dari: *beatafaron. FMCG Daily Sales Data (2022-2024). Kaggle.* https://www.kaggle.com/datasets/beatafaron/fmcg-daily-sales-data-to-2022-2024

Untuk mengutip dataset ini:

> Tim Data Science Capstone BYN. (2026). *AE Benchmark Dataset: Permintaan Harian dan Mingguan BYN Jaya Perkasa Grosir*, versi 1.0.0. Diturunkan dari FMCG Daily Sales Data (2022-2024) oleh beatafaron.

## 14. Riwayat versi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 1.0.0 | 15 Desember 2026 | Rilis pertama: 4 file, 70.000 baris harian, Milk dan Juice dikeluarkan, data sintetis berskenario |

---

*Pemelihara: tim Data Science capstone BYN. Pertanyaan atau temuan masalah data: sampaikan melalui repositori proyek.*
