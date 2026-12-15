# Paket model prediksi stok

FastAPI memuat model dari folder ini saat start. Jika `model.joblib` belum ada atau gagal dimuat, endpoint `POST /api/v1/predict/stock` memakai baseline dari riwayat hingga 28 hari dan `modelLoaded` di health bernilai `false`. Endpoint `POST /api/v1/predict/stock/weekly` mengembalikan HTTP 503 kode `14` saat model mingguan tidak tersedia atau gagal memprediksi.

Isi folder yang diharapkan dari tim DS:

| File | Isi |
| --- | --- |
| `model.joblib` | Estimator scikit-learn yang sudah dilatih, misalnya `LinearRegression` model 1 minggu. Simpan dengan `joblib.dump(model, "model.joblib")`. |
| `metadata.json` | Nama, versi, urutan fitur, dan informasi pelatihan. Contoh ada di bawah. |
| `golden.json` | Opsional, tetapi sangat disarankan. Contoh request dan hasil prediksi dari notebook untuk diuji di CI. |

## metadata.json

Contoh untuk model aktif (`stock_forecast_pooled_huber` v1.0.0, `targetType: "ratio_r4"`):

```json
{
  "modelName": "stock_forecast_pooled_huber",
  "modelVersion": "1.0.0",
  "horizonWeeks": 1,
  "targetType": "ratio_r4",
  "horizonMode": "pooled_two_week",
  "features": ["early_days", "a0_r4", "a1_r4", "a3_r4", "m_1", "m_2", "m_3", "m_4", "m_5", "m_6", "m_7", "m_8", "m_9", "m_10", "m_11", "m_12", "h2"],
  "sklearnVersion": "1.9.1",
  "trainedAt": "2026-12-08",
  "trainingData": "Simulasi 8 SKU dari FMCG_2022_2024.csv",
  "metrics": {"holdoutCoverMaePct": 4.28, "benchmarkUnseenCoverMaePct": 8.39}
}
```

- `features` harus sama persis dengan urutan kolom saat `fit()`. Jika model dilatih dengan DataFrame, FastAPI mencocokkan urutan ini dengan `feature_names_in_` dan menolak model yang berbeda.
- `targetType` opsional (`"additive"` secara default jika tidak diisi, atau `"ratio_r4"` untuk model pooled rasio yang memprediksi `y / r4` lalu mengalikan lagi dengan `r4`).
- `horizonMode` opsional (`"single_horizon"` secara default jika tidak diisi, atau `"pooled_two_week"` yang mewajibkan `"h2"` di `features`).
- `horizonWeeks` adalah jumlah minggu yang diprediksi model dasar.
  - Untuk `horizonMode: "pooled_two_week"`: pada endpoint harian (`POST /api/v1/predict/stock`), layanan memprediksi minggu +1 (`h2=0`) untuk `horizonDays <= 7`, menjumlahkan minggu +1 dan proration minggu +2 (`h2=1`) untuk `8..14` hari, dan mengekstrapolasi rata-rata 2 minggu untuk `15..30` hari. Pada endpoint mingguan dashboard v1 (`POST /api/v1/predict/stock/weekly`), layanan memprediksi minggu +1 (`h2=0`) dan minggu +2 (`h2=1`) secara langsung tanpa memasukkan prediksi minggu +1 sebagai lag; hanya saat `lead_weeks=1` dan `horizonWeeks=2` (membutuhkan minggu +3), layanan menggeser 1 langkah (`[w1, a0, a1, a2]`) dengan `h2=1`. Jalur `pooled_two_week` memakai pembulatan ke bilangan bulat terdekat (`round()`) demi parity dengan notebook/evaluasi pelatihan — berbeda dari baseline dan `single_horizon` yang memakai pembulatan ke atas (`math.ceil`), sehingga SKU slow-moving (~2–3 dus/minggu) dapat dibulatkan menjadi `0` pada `horizonDays: 1`.
  - Untuk `horizonMode: "single_horizon"`: endpoint harian membagi hasil model rata per hari lalu mengalikannya dengan `horizonDays`; endpoint dashboard v1 membutuhkan `horizonWeeks: 1` dan merangkai prediksi per minggu (`math.ceil`). Latih model dengan permintaan pesanan per minggu kalender dan cocokkan perhitungan lag serta fitur kalender dengan [kontrak endpoint mingguan](../../docs/integrasi-ml-ai.md#integrasi-dashboard-v1).
- `sklearnVersion` sebaiknya sama dengan versi di `uv.lock`. Jika berbeda, layanan mencatat peringatan di log.

## Fitur yang dihitung layanan

Layanan menjumlahkan `salesHistory` harian menjadi blok 7 hari yang berakhir pada tanggal riwayat terakhir. Blok terbaru adalah minggu 1. Hari tanpa entri dihitung 0 dus. Model hanya dipakai jika rentang tanggal riwayat (`covers_weeks`) setiap produk mencakup minimal 28 hari kalender; jika satu produk saja kurang dari 28 hari, seluruh request memakai baseline.

> **Keterbatasan titik awal non-Minggu:** Model `stock_forecast_pooled_huber` dilatih pada minggu kalender Senin–Minggu (`W-SUN`), sedangkan endpoint `/api/v1/predict/stock` menerima tanggal riwayat terakhir di hari apa saja dan memotong blok 7 hari mundur dari tanggal tersebut. Riwayat sengaja tidak dipotong ke hari Minggu penuh terakhir karena payload 28 hari yang berakhir Senin–Sabtu akan menyusut di bawah 28 hari dan jatuh ke baseline 6 dari 7 hari. Pada benchmark harian 106 SKU unseen (`ae_daily`, ~9.400 sampel per hari dalam seminggu dengan jendela penuh 28 hari), akurasi lintas semua hari jangkar stabil (`1w` `8,75–8,82%`, `2w` `10,13–10,19%`, `2w-cover` `8,45–8,54%`), dan kasus non-Minggu penuh 28 hari (Kamis `2024-12-12`) ikut diuji lewat `nonSunday` di `golden.json`. Saat pelatihan ulang dengan data transaksi riil BYN, efek hari-dalam-minggu perlu dievaluasi ulang bila distribusi penjualan harian BYN tidak seragam antarhari.

| Nama fitur | Perhitungan |
| --- | --- |
| `lag_1` … `lag_4` | Total dus minggu ke-1 sampai ke-4 sebelum minggu yang diprediksi |
| `roll4` | Rata-rata total dus empat minggu terakhir |
| `week_of_year`, `month`, `quarter`, `year` | Kalender dari hari pertama minggu target (`last + 1` hari) untuk model aditif |
| `early_days` | Jumlah hari dengan tanggal 1–10 pada blok 7 hari minggu target (`last + 7 * horizon` hari) |
| `a0_r4` … `a3_r4` | Rasio `lag_k / roll4` (`0.0` saat `roll4 <= 1e-6`) |
| `m_1` … `m_12` | One-hot bulan dari hari terakhir minggu target (`last + 7 * horizon` hari) |
| `h2` | Indikator horizon (`0.0` untuk minggu +1, `1.0` untuk minggu +2) |

Cocokkan definisi ini dengan notebook sebelum model dipasang. Jika notebook memakai fitur lain atau definisi yang berbeda, kabari AI Engineer supaya perhitungannya ditambahkan di `app/forecast_model.py`.

## golden.json

Jalankan model di notebook dengan satu contoh riwayat, lalu catat hasilnya. CI membandingkan hasil API dengan angka ini.

```json
{
  "request": {
    "horizonDays": 7,
    "products": [
      {
        "productId": "P001",
        "currentStockDus": 50,
        "minStockDus": 10,
        "salesHistory": [{"date": "2026-11-01", "qtyDus": 4}]
      }
    ]
  },
  "predictedDemandDus": {"P001": 17}
}
```

`salesHistory` di contoh ini dipersingkat. Untuk menguji jalur model harian, kirim minimal 14 entri pada tanggal unik dan pastikan rentang dari tanggal pertama hingga terakhir mencakup minimal 28 hari kalender pada setiap produk.

Untuk model dashboard v1, isi `request` (atau daftar kasus di kunci `weekly`) dengan payload [endpoint mingguan](../../docs/integrasi-ml-ai.md#integrasi-dashboard-v1) dan `predictedDemandDus` dengan total hasil notebook per UUID produk. CI memilih endpoint mingguan jika `request` memuat `horizonWeeks`.

File `.joblib` adalah pickle dan bisa menjalankan kode saat dimuat. Hanya pasang file dari anggota tim lewat pull request.
