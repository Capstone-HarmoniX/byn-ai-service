# Kontrak API BYN

[README](../README.md) · [Konfigurasi layanan](operasional.md#konfigurasi) · [Integrasi Next.js](integrasi-ml-ai.md)

## Referensi API

Setelah layanan berjalan, unduh [skema OpenAPI](http://127.0.0.1:8000/openapi.json) untuk mengimpor kontrak ke klien API.

Endpoint POST untuk chat dan prediksi menerima JSON dengan `Content-Type: application/json` dan `X-API-Key`. Gunakan `GET /health` untuk pemeriksaan publik. Status detail `GET /api/v1/health` memerlukan `X-API-Key` di production.

Batas POST adalah 2 MiB (413) dengan waktu unggah 15 detik (408). Nama produk, ID produk chat dan referensi pelanggan maksimal 200 karakter. Jumlah masukan berupa bilangan bulat dari 0 sampai 9.007.199.254.740.991. Saat kuota lokal habis, tunggu sesuai `Retry-After` pada HTTP 429. HTTP 503 juga bisa berarti kapasitas worker sedang penuh. Sertakan `X-Request-ID` dari respons saat melaporkan masalah.

Health, chat, dan prediksi memakai amplop berikut. `data` bernilai `null` saat gagal. Route dashboard memakai Bearer JWT dan format respons tersendiri. Lihat [template dashboard v1](integrasi-ml-ai.md#template-endpoint-dashboard-v1).

```json
{ "responseMessage": "Jawaban berhasil dibuat.", "responseCode": "00", "data": {} }
```

| Endpoint | Fungsi |
| --- | --- |
| `GET /api/v1/health` | Mengembalikan `status`, `modelLoaded`, `llmConfigured`, `ragLoaded`, dan `embeddingProvider` (`local`, `gemini`, atau `null`). Publik hanya di development dan demo. |
| `POST /api/v1/chat` | Menjawab pertanyaan owner dari data yang dikirim. |
| `POST /api/v1/predict/stock` | Memprediksi kebutuhan stok untuk 1 sampai 30 hari. |
| `POST /api/v1/predict/stock/weekly` | Memprediksi kebutuhan 1 atau 2 minggu dari empat minggu kalender. |

Delapan endpoint `GET /api/v1/dashboard/…` memerlukan JWT Supabase. Di demo dan production, UUID akun juga harus ada di `DASHBOARD_USER_IDS`. Setelah autentikasi, otorisasi, dan validasi berhasil, endpoint tersebut mengembalikan HTTP 501 sampai sumber data dashboard terpasang. Endpoint prediksi mingguan sudah tersedia secara terpisah.

### Kode respons layanan AI

Next.js memetakan kode `14` dan `15` menjadi kode aplikasi `19` dengan status HTTP 503 dan 429.

| HTTP | `responseCode` | Kondisi | Berlaku untuk |
| --- | --- | --- | --- |
| 200 | `00` | Berhasil. Jawaban `no_data` dan `out_of_scope` juga memakai kode ini. | Semua |
| 400 | `11` | Field wajib kosong | Chat, prediksi |
| 400 | `12` | Format tidak valid | Chat, prediksi |
| 400 | `13` | Riwayat penjualan kurang dari 14 entri | Prediksi |
| 401 | `16` | `X-API-Key` salah atau tidak ada | Chat, prediksi |
| 415 | `12` | Content-Type bukan JSON | Chat, prediksi |
| 429 | `15` | Kuota LLM habis | Chat |
| 500 | `99` | Kesalahan internal | Semua |
| 503 | `14` | LLM belum dikonfigurasi, gagal, atau timeout | Chat |
| 503 | `14` | Model mingguan tidak tersedia atau inferensi gagal | Prediksi mingguan |

## AI Business Assistant

`POST /api/v1/chat` menerima `sessionId` (UUID), `question` (maksimal 500 karakter), dan `context` dengan minimal satu dari `stock`, `receivables`, atau `salesSummary`. Field di luar kontrak ditolak.

### Contoh pertanyaan tentang bon

```json
{
  "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "question": "Toko mana yang masih bon?",
  "context": {
    "receivables": [
      {"customerRef": "TOKO-001", "totalBonRp": 300000, "oldestBonDate": "2026-11-16"},
      {"customerRef": "TOKO-002", "totalBonRp": 480000, "oldestBonDate": "2026-11-14"}
    ]
  }
}
```

Dua tagihan pada contoh tersebut berjumlah Rp780.000. Berikut contoh responsnya.

```json
{
  "responseMessage": "Jawaban berhasil dibuat.",
  "responseCode": "00",
  "data": {
    "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "answer": "2 toko masih bon dengan total Rp780.000: TOKO-001 Rp300.000 (sejak 16 Nov 2026), TOKO-002 Rp480.000 (sejak 14 Nov 2026).",
    "intent": "pembayaran",
    "answerType": "data",
    "generatedAt": "2026-12-04T06:37:45Z"
  }
}
```

| Field | Nilai |
| --- | --- |
| `intent` | `stok`, `penjualan`, `pembayaran`, `pemesanan`, `keluhan`, atau `lainnya` |
| `answerType` | `data` untuk jawaban dari konteks atau panduan, `no_data` jika data yang dibutuhkan tidak tersedia, atau `out_of_scope` jika di luar cakupan BYN |

Layanan memvalidasi struktur respons LLM dan menyusun jawaban dari fakta yang tersedia di `context`. Jawaban ringkas yang cocok dengan fakta dapat dipertahankan. Jika LLM menolak pertanyaan kondisi umum, layanan dapat merangkum topik yang tersedia. Jawaban akhir `no_data` dan `out_of_scope` memakai kalimat tetap.

### Pesanan dan keluhan

Sebelum LLM dipanggil, [model klasifikasi pertanyaan](../README.md#model-klasifikasi-pertanyaan) memeriksa dua alur berikut.

| `intent` | `answerType` | Arti |
| --- | --- | --- |
| `pemesanan` | `data` | Jawaban dikutip dari panduan, lengkap dengan `Sumber: ...` |
| `pemesanan` | `no_data` | Chatbot tidak bisa membuat atau mengecek pesanan. Pengguna diarahkan ke menu Pesanan |
| `keluhan` | `data` | Telegram mengonfirmasi bahwa keluhan sudah terkirim ke pemilik |
| `keluhan` | `no_data` | Keluhan **belum** terkirim. Pengguna diminta menghubungi pemilik langsung |

Pertanyaan berawalan `Keluhan:` atau `Komplain:` selalu masuk ke alur keluhan. Hindari mengulang request keluhan secara otomatis karena setiap request dapat mengirim satu pesan.

Versi 1.2.0 menambah nilai `pemesanan` dan `keluhan`. Backend Next.js saat ini menyimpan nilai yang belum dikenal sebagai `lainnya`, jadi jawabannya tetap tampil. Untuk menyimpan intent aslinya, tambahkan kedua nilai ke enum `chat_intent` di database, `INTENTS` di `lib/server/services/ai.ts`, dan `lib/server/openapi.ts`.

### Jawaban cadangan saat LLM gagal

Jika rantai LLM yang terkonfigurasi berakhir dengan kode `14` atau `15`, layanan mencoba jalur berikut.

1. Jika ada hasil RAG yang lolos ambang, kutip potongan teratas dan cantumkan `Sumber: ...`. Jalur ini aktif tanpa `CHAT_FALLBACK`.
2. Jika `CHAT_FALLBACK=true` dan pertanyaan data aktual cocok dengan topik stok, penjualan, atau bon, susun jawaban dari `context`. Jika tidak ada kata kunci yang cocok, [model klasifikasi pertanyaan](../README.md#model-klasifikasi-pertanyaan) menentukan topiknya saat keyakinannya mencapai batas. Jika topik cocok tetapi datanya kosong, kembalikan `no_data`.
3. Jika pertanyaan panduan tidak memperoleh rujukan atau kedua jalur tidak dapat menjawab, layanan meneruskan error dari rantai LLM. Konfigurasi LLM yang kosong menghasilkan HTTP 503 kode `14`.

## Prediksi kebutuhan stok

Untuk dashboard v1, backend dapat memakai `POST /api/v1/predict/stock/weekly` dengan riwayat permintaan pesanan per minggu dan horizon 1 atau 2 minggu. Contoh request serta penanganan prediksi kosong ada di [panduan integrasi dashboard v1](integrasi-ml-ai.md#integrasi-dashboard-v1).

`POST /api/v1/predict/stock` menerima `horizonDays` (1 sampai 30) dan hingga 50 produk. Tiap produk membawa `currentStockDus`, `minStockDus` (default 0), dan `salesHistory` berisi 14 hingga 366 entri `{date, qtyDus}` dengan satu entri per tanggal. Tanggal ganda ditolak dengan kode `12`.

### Contoh prediksi tujuh hari

Contoh ini memuat 14 tanggal unik dengan rentang 28 hari kalender.

```json
{
  "horizonDays": 7,
  "products": [
    {
      "productId": "P001",
      "productName": "Air Mineral Gelas 240 ml (dus)",
      "currentStockDus": 50,
      "minStockDus": 10,
      "salesHistory": [
        {"date": "2026-11-01", "qtyDus": 12},
        {"date": "2026-11-03", "qtyDus": 15},
        {"date": "2026-11-05", "qtyDus": 8},
        {"date": "2026-11-07", "qtyDus": 10},
        {"date": "2026-11-09", "qtyDus": 6},
        {"date": "2026-11-11", "qtyDus": 9},
        {"date": "2026-11-13", "qtyDus": 14},
        {"date": "2026-11-15", "qtyDus": 7},
        {"date": "2026-11-17", "qtyDus": 8},
        {"date": "2026-11-19", "qtyDus": 13},
        {"date": "2026-11-21", "qtyDus": 11},
        {"date": "2026-11-23", "qtyDus": 6},
        {"date": "2026-11-25", "qtyDus": 12},
        {"date": "2026-11-28", "qtyDus": 10}
      ]
    }
  ]
}
```

Respons berisi `modelName`, `modelVersion`, `generatedAt`, `horizonDays`, dan `predictions[]` dengan `productId`, `predictedDemandDus`, `recommendedRestockDus`, dan `stockStatus`.

Rumus dari kontrak:

- `recommendedRestockDus = max(0, predictedDemandDus + minStockDus − currentStockDus)`
- `kritis` jika stok di bawah stok minimum, `menipis` jika stok di bawah `predictedDemandDus + minStockDus`, selain itu `aman`.

### Baseline dan model ML

| Kondisi | Yang dipakai | `modelName` |
| --- | --- | --- |
| Belum ada `model.joblib`, file gagal dimuat, atau gagal saat memprediksi | Baseline: rata-rata dus per hari kalender pada riwayat hingga 28 hari terakhir × `horizonDays`, dibulatkan ke atas | `baseline_moving_average` |
| Model termuat dan rentang tanggal riwayat setiap produk mencakup minimal 28 hari kalender | Model dari tim DS dengan fitur mingguan | dari `metadata.json` |
| Semua produk punya 14 hingga 366 entri, tetapi setidaknya satu produk punya rentang kurang dari 28 hari kalender | Baseline untuk seluruh request | `baseline_moving_average` |

`modelLoaded` di health bernilai `true` hanya jika model berhasil dimuat. Kontrak request dan respons tidak berubah saat model diganti, jadi backend Next.js tidak perlu diubah. Format file, fitur, dan tes golden ada di [models/stock_forecast/README.md](../models/stock_forecast/README.md).

Memasang atau memperbarui model:

1. Tim DS mengirim `model.joblib`, `metadata.json`, dan `golden.json` lewat pull request ke `models/stock_forecast/`. Naikkan `modelVersion` setiap kali model dilatih ulang.
2. Samakan versi scikit-learn di `pyproject.toml` dengan `sklearnVersion` di metadata, lalu jalankan `uv lock`.
3. CI menjalankan tes golden dan membandingkan hasil API dengan angka dari notebook. Merge setelah CI lulus.
4. Setelah deploy, cek `/api/v1/health` bernilai `modelLoaded: true`. Log setiap prediksi mencatat model, versi, jumlah produk, horizon, dan durasi, tanpa data toko.

Untuk kembali ke model sebelumnya, revert pull request model lalu deploy ulang. File `.joblib` adalah pickle dan bisa menjalankan kode saat dimuat, jadi hanya terima file dari anggota tim lewat pull request.
