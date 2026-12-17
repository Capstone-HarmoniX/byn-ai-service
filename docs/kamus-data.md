# Kamus Data: AE Benchmark Dataset

Versi dokumen: 1.0.0 (sesuai versi dataset). Dokumen pendamping: [panduan dataset](panduan-testing-data.md).

## Daftar isi

0. [Konvensi umum](#0-konvensi-umum)
1. [Hubungan antar file](#1-hubungan-antar-file)
2. [Nilai terdaftar (enumerasi)](#2-nilai-terdaftar-enumerasi)
3. [`ae_daily.csv`](#3-ae_dailycsv)
4. [`ae_weekly_1minggu.csv`](#4-ae_weekly_1minggucsv)
5. [`ae_weekly_2minggu.csv`](#5-ae_weekly_2minggucsv)
6. [`ae_mentah_bersih.csv`](#6-ae_mentah_bersihcsv)
7. [Aturan integritas data](#7-aturan-integritas-data)
8. [Glosarium](#8-glosarium)
9. [Riwayat perubahan](#9-riwayat-perubahan)

---

## 0. Konvensi umum

| Hal | Aturan |
|---|---|
| Format file | CSV, baris pertama adalah nama kolom |
| Encoding | UTF-8 |
| Pemisah kolom | Koma (`,`) |
| Pemisah desimal | Titik (`.`), tanpa pemisah ribuan |
| Tanggal | ISO 8601 `YYYY-MM-DD`, tanpa zona waktu |
| Nilai kosong | Tidak ada (0 nilai kosong di semua file). Baris yang tidak punya riwayat lengkap dibuang, bukan diisi |
| Penamaan kolom | Huruf kecil dengan garis bawah (`snake_case`) |
| Urutan baris | Diurutkan berdasarkan `sku` lalu `date` (file harian dan mingguan) |
| Satuan permintaan | **Dus**, kecuali disebutkan lain |
| Definisi minggu | Senin sampai Minggu. Kolom `date` pada tabel mingguan adalah hari **Minggu** penutup minggu |
| Kolom `sumber` | Ada di semua file. Nilai `asli` atau `sintetis` |

Tipe data yang dipakai di dokumen ini: **string**, **date**, **integer**, **float**, dan **enum** (string dengan nilai terbatas, lihat bagian 2).

## 1. Hubungan antar file

```
ae_mentah_bersih.csv      (berdiri sendiri; tanpa agregasi dan tanpa skala)

ae_daily.csv  ──(jumlah 7 hari, minggu lengkap)──►  ae_weekly_1minggu.csv
              └────────────────────────────────────►  ae_weekly_2minggu.csv
```

| File | Grain (satu baris =) | Kunci utama (unik) |
|---|---|---|
| `ae_daily.csv` | 1 SKU pada 1 hari | (`sku`, `date`) |
| `ae_weekly_1minggu.csv` | 1 SKU pada 1 minggu | (`sku`, `date`) |
| `ae_weekly_2minggu.csv` | 1 SKU pada 1 minggu | (`sku`, `date`) |
| `ae_mentah_bersih.csv` | 1 SKU pada 1 hari, 1 channel, 1 wilayah | (`date`, `sku`, `channel`, `region`) |

Kunci asing: `sku` pada file harian dan mingguan merujuk ke kode produk yang sama. SKU asli pada `ae_mentah_bersih.csv` memakai kode yang sama dengan SKU asli pada file lain. Tabel mingguan hanya memuat minggu yang lengkap 7 hari, dan baris dengan riwayat tidak cukup untuk fitur dibuang, sehingga tidak semua (`sku`, minggu) dari `ae_daily.csv` muncul di tabel mingguan.

## 2. Nilai terdaftar (enumerasi)

**`kategori`** (file harian dan mingguan)

| Nilai | Arti | Jenis SKU |
|---|---|---|
| `Yogurt` | Kategori asli dataset sumber | asli |
| `ReadyMeal` | Kategori asli dataset sumber | asli |
| `SnackBar` | Kategori asli dataset sumber | asli |
| `Sintetis` | SKU buatan, tidak punya kategori nyata | sintetis |

Kategori `Milk` dan `Juice` **sengaja tidak ada** (pencegahan data leakage).

**`sumber`**

| Nilai | Arti |
|---|---|
| `asli` | Berasal dari dataset sumber (Kaggle), melalui pembersihan dan transformasi |
| `sintetis` | Dibangkitkan oleh generator pada notebook |

**`skenario`** (file harian dan mingguan)

| Nilai | Arti | Berlaku untuk `sumber` |
|---|---|---|
| `asli` | Bukan skenario; penanda data asli | asli |
| `baseline` | Sintetis yang meniru statistik data asli | sintetis |
| `level_lebar` | Simpangan baku level antar SKU × 6 | sintetis |
| `musiman_beda` | Amplitudo musiman × acak 0,4 sampai 2,2 | sintetis |
| `lonjakan` | Tiap hari berpeluang 1% mengalami lonjakan × acak 1,5 sampai 3,0 | sintetis |
| `pergeseran_level` | Tren linear acak -35% sampai +35% (skala log) sepanjang periode | sintetis |
| `bolong` | 3% sampai 6% hari dihapus acak | sintetis |

**Kolom kategorikal pada file mentah**

| Kolom | Nilai |
|---|---|
| `category` | `Yogurt`, `ReadyMeal`, `SnackBar` |
| `channel` | `Retail`, `E-commerce`, `Discount` |
| `region` | `PL-North`, `PL-Central`, `PL-South` |
| `pack_type` | `Single`, `Multipack`, `Carton` |

---

## 3. `ae_daily.csv`

**Grain:** satu baris per SKU per hari. **Kunci:** (`sku`, `date`). **Ukuran (default):** 70.000 baris × 8 kolom.

| # | Kolom | Tipe | Satuan | Rentang atau nilai | Deskripsi dan rumus |
|---|---|---|---|---|---|
| 1 | `date` | date | - | 2022-02-08 sampai 2024-12-31 | Tanggal. Data asli mulai 2022-02-28, data sintetis mulai 2022-02-08 |
| 2 | `sku` | string | - | 106 nilai unik | Kode produk. Asli: `RE-nnn`, `SN-nnn`, `YO-nnn` (awalan dari kategori). Sintetis: `SYN-001` sampai `SYN-084` |
| 3 | `kategori` | enum | - | `Yogurt`, `ReadyMeal`, `SnackBar`, `Sintetis` | Kategori produk (bagian 2) |
| 4 | `demand_asli` | float | unit, skala dataset sumber | 52,805 sampai 715,267 | Estimasi permintaan total semua channel dan wilayah. **Asli:** rata-rata `units_sold` per baris pada (`sku`, `date`) × 9. **Sintetis:** dibangkitkan langsung pada skala ini. Disimpan 3 desimal |
| 5 | `demand_skala_bryan` | float | dus | 3,437 sampai 58,726 | Permintaan pada skala UMKM BYN: `demand_asli` × faktor skala × (1,3 jika `early_days` = 1, selain itu 1). Faktor skala sekitar 0,0643. Disimpan 3 desimal |
| 6 | `early_days` | integer | - | 0 atau 1 | 1 jika tanggal dalam bulan 1 sampai 10 (awal bulan), selain itu 0. Pada tabel harian ini berupa penanda hari |
| 7 | `sumber` | enum | - | `asli`, `sintetis` | Asal baris |
| 8 | `skenario` | enum | - | 7 nilai (bagian 2) | Skenario pembangkitan; `asli` untuk data asli |

**Statistik ringkas**

| Kolom | Rata-rata | Simpangan baku |
|---|---|---|
| `demand_asli` | 168,15 | 56,79 |
| `demand_skala_bryan` | 11,85 | 4,31 |
| `early_days` | 0,323 (32,3% baris jatuh pada tanggal 1-10) | - |

Jumlah hari per SKU: minimum 189, median 683,5, maksimum 1.058. Data asli memiliki rentang hari per SKU 586 sampai 1.038 tanpa hari yang bolong; data sintetis 189 sampai 1.058 hari (skenario `bolong` memiliki hari yang hilang).

**Contoh baris**

```csv
date,sku,kategori,demand_asli,demand_skala_bryan,early_days,sumber,skenario
2022-04-17,RE-004,ReadyMeal,131.625,8.459,0,asli,asli
2022-04-18,RE-004,ReadyMeal,129.6,8.328,0,asli,asli
2023-08-29,SYN-001,Sintetis,190.3,12.229,0,sintetis,lonjakan
```

---

## 4. `ae_weekly_1minggu.csv`

**Grain:** satu baris per SKU per minggu. **Kunci:** (`sku`, `date`). **Ukuran (default):** 9.285 baris × 12 kolom. **Kegunaan:** fitur untuk memprediksi permintaan **1 minggu ke depan**.

| # | Kolom | Tipe | Satuan | Rentang | Deskripsi dan rumus |
|---|---|---|---|---|---|
| 1 | `sku` | string | - | 106 nilai unik | Kode produk |
| 2 | `date` | date | - | 2022-03-20 sampai 2024-12-29 | Hari **Minggu** penutup minggu (Senin sampai Minggu) |
| 3 | `kategori` | enum | - | 4 nilai | Kategori produk |
| 4 | `sumber` | enum | - | `asli`, `sintetis` | Asal baris |
| 5 | `skenario` | enum | - | 7 nilai | Skenario pembangkitan |
| 6 | `demand` | integer | dus per minggu | 30 sampai 306 | **Target.** Jumlah `demand_skala_bryan` selama 7 hari pada minggu itu, dibulatkan ke bilangan bulat. Hanya minggu dengan data 7 hari penuh |
| 7 | `early_days` | integer | hari | 0 sampai 7 | Jumlah hari dalam minggu itu yang jatuh pada tanggal 1 sampai 10 |
| 8 | `month` | integer | - | 1 sampai 12 | Bulan dari kolom `date` (hari Minggu penutup minggu) |
| 9 | `lag_1` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 1 baris (minggu lengkap) sebelumnya |
| 10 | `lag_2` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 2 minggu lengkap sebelumnya |
| 11 | `lag_4` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 4 minggu lengkap sebelumnya |
| 12 | `roll4` | float | dus per minggu | 35 sampai 269,25 | Rata-rata `demand` 4 minggu sebelumnya (minggu t-1 sampai t-4), **tidak** termasuk minggu ini |

**Aturan penting**

- Fitur lag dan `roll4` **hanya memakai informasi sebelum minggu yang diprediksi** (tidak ada kebocoran).
- Baris yang belum punya riwayat 4 minggu dibuang (4 minggu pertama tiap SKU), sehingga tidak ada nilai kosong.
- "Minggu sebelumnya" dihitung berdasarkan urutan **minggu lengkap** per SKU. Jika ada minggu yang hilang di antaranya (hanya SKU sintetis skenario `bolong`), lag merujuk ke minggu lengkap sebelumnya, bukan tepat k minggu kalender. Dampak: 170 baris.
- Lag disimpan sebagai float (misalnya `61.0`) karena asalnya perhitungan geser; nilainya selalu bilangan bulat.

**Komposisi:** asli 2.498 dan sintetis 6.787; Yogurt 1.307, ReadyMeal 615, SnackBar 576, Sintetis 6.787.

**Contoh baris**

```csv
sku,date,kategori,sumber,skenario,demand,early_days,month,lag_1,lag_2,lag_4,roll4
RE-004,2022-05-22,ReadyMeal,asli,asli,55,0,5,61.0,64.0,55.0,57.75
RE-004,2022-05-29,ReadyMeal,asli,asli,50,0,5,55.0,61.0,51.0,57.75
SYN-001,2023-10-08,Sintetis,sintetis,lonjakan,100,7,10,90.0,84.0,106.0,89.25
```

---

## 5. `ae_weekly_2minggu.csv`

**Grain:** satu baris per SKU per minggu. **Kunci:** (`sku`, `date`). **Ukuran (default):** 9.179 baris × 12 kolom. **Kegunaan:** fitur untuk memprediksi permintaan **2 minggu ke depan**. Fitur digeser satu minggu dibanding file 1 minggu karena permintaan minggu W-1 belum diketahui saat prediksi dibuat.

Kolom 1 sampai 8 (`sku`, `date`, `kategori`, `sumber`, `skenario`, `demand`, `early_days`, `month`) **sama persis definisinya** dengan [`ae_weekly_1minggu.csv`](#4-ae_weekly_1minggucsv). Rentang `date`: 2022-03-27 sampai 2024-12-29. Kolom berikut berbeda:

| # | Kolom | Tipe | Satuan | Rentang | Deskripsi dan rumus |
|---|---|---|---|---|---|
| 9 | `lag_2` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 2 minggu lengkap sebelumnya |
| 10 | `lag_3` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 3 minggu lengkap sebelumnya |
| 11 | `lag_5` | float (bernilai bulat) | dus per minggu | 30 sampai 306 | `demand` SKU yang sama 5 minggu lengkap sebelumnya |
| 12 | `roll4_h2` | float | dus per minggu | 35 sampai 269,25 | Rata-rata `demand` 4 minggu yang berakhir 2 minggu sebelumnya (minggu t-2 sampai t-5) |

**Aturan penting**

- Baris yang belum punya riwayat 5 minggu dibuang (5 minggu pertama tiap SKU).
- Lag berdasarkan urutan minggu lengkap, sehingga catatan tentang minggu yang hilang pada file 1 minggu berlaku juga di sini. Dampak: 165 baris, seluruhnya SKU sintetis.
- Baris yang sama (`sku`, `date`) di kedua file mingguan memiliki nilai `demand`, `early_days`, dan `month` yang identik.

**Komposisi:** asli 2.476 dan sintetis 6.703; Yogurt 1.296, ReadyMeal 610, SnackBar 570, Sintetis 6.703.

**Contoh baris**

```csv
sku,date,kategori,sumber,skenario,demand,early_days,month,lag_2,lag_3,lag_5,roll4_h2
RE-004,2022-05-29,ReadyMeal,asli,asli,50,0,5,61.0,64.0,55.0,57.75
RE-004,2022-06-05,ReadyMeal,asli,asli,59,5,6,55.0,61.0,51.0,57.75
```

---

## 6. `ae_mentah_bersih.csv`

**Grain:** satu baris per kombinasi tanggal, SKU, channel, dan wilayah. **Kunci:** (`date`, `sku`, `channel`, `region`). **Ukuran (default):** 136.387 baris × 15 kolom.

**Asal:** dataset sumber (Kaggle) setelah membuang baris negatif dan baris stok 0, serta mengeluarkan Milk dan Juice. Nilai **tidak diubah, tidak diagregasi, dan tidak diskalakan**. Seluruh baris berasal dari data asli. Baris promo **disertakan** pada konfigurasi default (`KEEP_PROMO_RAW = True`).

| # | Kolom | Tipe | Satuan | Rentang atau nilai | Deskripsi |
|---|---|---|---|---|---|
| 1 | `date` | date | - | 2022-02-28 sampai 2024-12-31 | Tanggal transaksi |
| 2 | `sku` | string | - | 22 nilai unik | Kode produk (Yogurt 11, ReadyMeal 5, SnackBar 6) |
| 3 | `brand` | string | - | 9 nilai unik | Merek, contoh `YoBrand4` |
| 4 | `segment` | string | - | 9 nilai unik | Segmen produk, contoh `Yogurt-Seg2` |
| 5 | `category` | enum | - | `Yogurt`, `ReadyMeal`, `SnackBar` | Kategori produk |
| 6 | `channel` | enum | - | `Retail`, `E-commerce`, `Discount` | Saluran penjualan |
| 7 | `region` | enum | - | `PL-North`, `PL-Central`, `PL-South` | Wilayah |
| 8 | `pack_type` | enum | - | `Single`, `Multipack`, `Carton` | Jenis kemasan. Pada sumber nilainya acak per baris dan bukan atribut tetap produk |
| 9 | `price_unit` | float | mata uang tidak diketahui | 1,50 sampai 9,00 (rata-rata 5,26) | Harga per unit. Bernilai acak per baris dan tidak berhubungan dengan penjualan |
| 10 | `promotion_flag` | integer | - | 0 atau 1 (15,0% baris bernilai 1) | 1 jika sedang promo |
| 11 | `delivery_days` | integer | hari | 1 sampai 5 (rata-rata 3,01) | Lama pengiriman. Bernilai acak, tidak berhubungan dengan variabel lain |
| 12 | `stock_available` | integer | unit | 1 sampai 405 (rata-rata 161,0) | Stok yang tersedia pada hari itu. Selalu positif (baris stok 0 sudah dibuang). Berperan sebagai batas atas penjualan |
| 13 | `delivered_qty` | integer | unit | 1 sampai 366 (rata-rata 179,4) | Jumlah barang yang dikirim. Pada sumber nilainya jauh lebih besar dari penjualan sehingga tidak cocok dibaca sebagai restock gudang |
| 14 | `units_sold` | integer | unit (ditafsirkan sebagai dus) | 0 sampai 139 (rata-rata 21,2) | Unit terjual. Dipakai sebagai ukuran permintaan |
| 15 | `sumber` | enum | - | `asli` (konstan) | Asal baris. Selalu `asli` pada file ini |

**Sebaran kategorikal**

| Kolom | Sebaran baris |
|---|---|
| `category` | Yogurt 71.235; ReadyMeal 33.539; SnackBar 31.613 |
| `channel` | Retail 45.547; E-commerce 45.422; Discount 45.418 |
| `region` | PL-North 45.507; PL-South 45.470; PL-Central 45.410 |
| `pack_type` | Carton 45.575; Multipack 45.437; Single 45.375 |

**Catatan:** hanya 1 baris memiliki `units_sold` = 0 dengan stok positif. Sumber tidak mendefinisikan satuan secara resmi; penafsiran "dus" adalah keputusan proyek.

**Contoh baris**

```csv
date,sku,brand,segment,category,channel,region,pack_type,price_unit,promotion_flag,delivery_days,stock_available,delivered_qty,units_sold,sumber
2022-02-28,YO-029,YoBrand4,Yogurt-Seg2,Yogurt,Retail,PL-North,Single,4.52,0,5,204,212,17,asli
2022-02-28,YO-029,YoBrand4,Yogurt-Seg2,Yogurt,Retail,PL-South,Multipack,8.74,0,1,143,197,19,asli
```

---

## 7. Aturan integritas data

Aturan berikut berlaku pada versi 1.0.0 dan dapat dipakai sebagai uji otomatis saat memuat data.

| # | Aturan | Berlaku pada |
|---|---|---|
| 1 | Tidak ada nilai kosong | Semua file |
| 2 | Tidak ada baris duplikat | Semua file |
| 3 | (`sku`, `date`) unik | `ae_daily.csv`, kedua file mingguan |
| 4 | (`date`, `sku`, `channel`, `region`) unik | `ae_mentah_bersih.csv` |
| 5 | `kategori` dan `category` tidak memuat `Milk` atau `Juice` | Semua file |
| 6 | `demand_asli` > 0 dan `demand_skala_bryan` > 0 | `ae_daily.csv` |
| 7 | `demand_skala_bryan` / `demand_asli` bernilai sekitar 0,0643 jika `early_days` = 0 dan sekitar 0,0835 jika `early_days` = 1 | `ae_daily.csv` |
| 8 | `early_days` ∈ {0, 1} pada file harian; ∈ [0, 7] pada file mingguan | Harian dan mingguan |
| 9 | `date` pada file mingguan selalu hari Minggu | Kedua file mingguan |
| 10 | `month` ∈ [1, 12] | Kedua file mingguan |
| 11 | `sumber = sintetis` ⇔ `kategori = Sintetis` ⇔ `sku` berawalan `SYN-` | Harian dan mingguan |
| 12 | `sumber = asli` ⇔ `skenario = asli` | Harian dan mingguan |
| 13 | `demand` bilangan bulat positif | Kedua file mingguan |
| 14 | `stock_available` ≥ 1 dan `units_sold` ≤ `stock_available` | `ae_mentah_bersih.csv` |

Contoh uji cepat:

```python
import pandas as pd

d = pd.read_csv('ae_daily.csv', parse_dates=['date'])
assert d.isna().sum().sum() == 0
assert not d.duplicated(['sku', 'date']).any()
assert not d['kategori'].isin(['Milk', 'Juice']).any()
assert (d['demand_skala_bryan'] > 0).all()
assert ((d['sumber'] == 'sintetis') == d['sku'].str.startswith('SYN-')).all()
```

## 8. Glosarium

| Istilah | Arti |
|---|---|
| **AE** | Tim yang menerima dataset ini untuk benchmarking |
| **BYN** | BYN Jaya Perkasa Grosir, distributor minuman gelasan per dus untuk toko Madura dan agen |
| **Dus** | Satuan hitung barang. Semua jumlah permintaan pada skala Bryan dalam dus |
| **SKU** | Kode unik satu produk |
| **Permintaan (`demand`)** | Jumlah dus yang dipesan. Pada data ini diwakili oleh `units_sold` yang telah diolah |
| **Skala Bryan** | Permintaan yang telah dikecilkan ke volume UMKM BYN (target sekitar 500 dus per minggu kondisi normal) |
| **Faktor skala** | Pengali tunggal sekitar 0,0643 yang mengubah skala dataset menjadi skala Bryan |
| **Efek awal bulan** | Kenaikan permintaan 30% pada tanggal 1 sampai 10, berdasarkan wawancara owner. Disuntikkan ke data, bukan ditemukan di data |
| **Lag** | Nilai permintaan pada minggu-minggu sebelumnya sebagai fitur |
| **Rata-rata bergulir (`roll4`)** | Rata-rata permintaan beberapa minggu sebelumnya, geser seiring waktu |
| **Horizon** | Seberapa jauh ke depan permintaan diprediksi (1 atau 2 minggu) |
| **Data sintetis** | Data buatan generator yang meniru pola statistik data asli dengan variasi skenario |
| **Data asli** | Baris yang berasal dari dataset sumber melalui pembersihan dan transformasi (bukan transaksi nyata BYN) |
| **Data leakage** | Informasi dari data latih yang bocor ke data evaluasi sehingga hasil terlihat lebih baik dari kenyataan |
| **Stockout** | Kondisi stok habis (`stock_available` = 0). Baris seperti ini dibuang |
| **Skenario** | Jenis variasi yang sengaja ditambahkan pada SKU sintetis |

## 9. Riwayat perubahan

| Versi | Tanggal | Perubahan |
|---|---|---|
| 1.0.0 | 15 Desember 2026 | Dokumen pertama: empat file, 70.000 baris harian pada konfigurasi default |

Setiap perubahan skema (kolom ditambah, dihapus, atau diubah definisinya) harus menaikkan versi dan dicatat di tabel ini, beserta pembaruan README.
