# Paket model prediksi stok

FastAPI memuat model dari folder ini saat start. Jika `model.joblib` belum ada atau gagal dimuat, endpoint `POST /api/v1/predict/stock` memakai baseline rata-rata 28 hari dan `modelLoaded` di health bernilai `false`.

Isi folder yang diharapkan dari tim DS:

| File | Isi |
| --- | --- |
| `model.joblib` | Estimator scikit-learn yang sudah dilatih, misalnya `LinearRegression` model 1 minggu. Simpan dengan `joblib.dump(model, "model.joblib")`. |
| `metadata.json` | Nama, versi, urutan fitur, dan informasi pelatihan. Contoh ada di bawah. |
| `golden.json` | Opsional, tetapi sangat disarankan. Contoh request dan hasil prediksi dari notebook untuk diuji di CI. |

## metadata.json

```json
{
  "modelName": "stock_forecast_linear",
  "modelVersion": "1.0.0",
  "horizonWeeks": 1,
  "features": ["lag_1", "lag_2", "lag_4", "roll4", "week_of_year"],
  "sklearnVersion": "1.9.1",
  "trainedAt": "2026-12-03",
  "trainingData": "Simulasi dari FMCG_2022_2024.csv, kategori minuman",
  "metrics": {"maeDusPerWeek": 3.86}
}
```

- `features` harus sama persis dengan urutan kolom saat `fit()`. Jika model dilatih dengan DataFrame, FastAPI mencocokkan urutan ini dengan `feature_names_in_` dan menolak model yang berbeda.
- `horizonWeeks` adalah jumlah minggu yang diprediksi model. Endpoint harian membagi hasil model rata per hari lalu mengalikannya dengan `horizonDays`. Endpoint dashboard v2 membutuhkan model dengan `horizonWeeks: 1` dan merangkai prediksi per minggu untuk horizon 2. Latih model dengan permintaan pesanan per minggu kalender dan cocokkan perhitungan lag serta fitur kalender dengan [kontrak endpoint mingguan](../../docs/integrasi-ml-ai.md#integrasi-dashboard-v2).
- `sklearnVersion` sebaiknya sama dengan versi di `uv.lock`. Jika berbeda, layanan mencatat peringatan di log.

## Fitur yang dihitung layanan

Layanan menjumlahkan `salesHistory` harian menjadi blok 7 hari yang berakhir pada tanggal riwayat terakhir. Blok terbaru adalah minggu 1. Hari tanpa entri dihitung 0 dus. Model hanya dipakai jika riwayat setiap produk mencakup minimal 28 hari. Jika tidak, request tersebut memakai baseline.

| Nama fitur | Perhitungan |
| --- | --- |
| `lag_1` … `lag_4` | Total dus minggu ke-1 sampai ke-4 sebelum minggu yang diprediksi |
| `roll4` | Rata-rata total dus empat minggu terakhir |
| `week_of_year` | Nomor minggu ISO dari hari pertama minggu yang diprediksi |
| `month`, `quarter`, `year` | Bulan, kuartal, dan tahun dari hari pertama minggu yang diprediksi |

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

`salesHistory` di contoh ini dipersingkat. Isi minimal 28 entri harian supaya model yang dipakai, bukan baseline.

Untuk model dashboard v2, isi `request` dengan payload [endpoint mingguan](../../docs/integrasi-ml-ai.md#integrasi-dashboard-v2) dan `predictedDemandDus` dengan total hasil notebook per UUID produk. CI memilih endpoint mingguan jika `request` memuat `horizonWeeks`.

File `.joblib` adalah pickle dan bisa menjalankan kode saat dimuat. Hanya pasang file dari anggota tim lewat pull request.
