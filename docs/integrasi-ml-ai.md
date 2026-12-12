# Alur kerja dan integrasi ML dan AI

Dokumen ini menjelaskan bagaimana fitur AI BYN tersambung dari layar aplikasi sampai layanan AI, siapa mengerjakan apa, dan cara menguji serta memasang bagian yang masih menunggu. Untuk detail endpoint dan konfigurasi, lihat [README](../README.md).

## 1. Gambaran

Ada dua fitur AI. Keduanya dipanggil dari backend Next.js ([`stock-fs-app`](https://github.com/Capstone-HarmoniX/stock-fs-app)) ke layanan FastAPI di repo ini. Browser tidak pernah memanggil layanan AI, sehingga key LLM tidak sampai ke browser.

| Fitur | Layar | Backend Next.js | Layanan AI (repo ini) |
| --- | --- | --- | --- |
| Prediksi kebutuhan stok | Kartu prediksi di dashboard | `GET /api/v1/predictions/stock` | `POST /api/v1/predict/stock` |
| AI Business Assistant | Layar Asisten | `POST /api/v1/chat` | `POST /api/v1/chat` |

Prinsip yang dipegang:

1. **Layanan AI tidak membaca database.** Backend mengambil data dan mengirimnya pada setiap request.
2. **Data pelanggan tidak dikirim ke LLM.** Toko dikirim sebagai kode (`TOKO-001`) dan backend menggantinya dengan nama toko setelah jawaban kembali.
3. **Kontrak tetap.** Mengganti baseline dengan model ML, atau mengganti provider LLM, tidak mengubah request dan respons.

## 2. Alur prediksi stok

```mermaid
sequenceDiagram
    participant U as Owner
    participant W as Web (layar dashboard)
    participant B as Backend Next.js
    participant DB as Database
    participant A as Layanan AI
    U->>W: Buka dashboard
    W->>B: GET /predictions/stock?horizonDays=7
    B->>DB: Riwayat penjualan harian (180 hari terakhir)
    B->>B: Saring produk dengan riwayat < 14 hari
    B->>A: POST /predict/stock (maks. 50 produk, timeout 15 dtk)
    A->>A: Model ML, atau baseline jika model belum ada
    A-->>B: predictedDemandDus, recommendedRestockDus, stockStatus
    B-->>W: Prediksi + insufficientHistory[]
    W-->>U: Kartu prediksi
```

Tanggung jawab tiap bagian:

| Bagian | Yang dikerjakan |
| --- | --- |
| Backend Next.js | Mengambil riwayat dari database, menyaring produk dengan riwayat kurang dari 14 entri (dikembalikan sebagai `insufficientHistory`), menjadikan stok negatif menjadi 0, membatasi 50 produk, lalu menambahkan nama produk pada hasil. |
| Layanan AI | Memvalidasi request, memilih model atau baseline, menghitung `predictedDemandDus`, lalu menghitung restock dan status stok dengan rumus kontrak. |
| Tim Data Science | Melatih model, mengevaluasi, dan mengirim `model.joblib`, `metadata.json`, dan `golden.json`. |

Rumus yang sama dipakai untuk model dan baseline:

- `recommendedRestockDus = max(0, predictedDemandDus + minStockDus − currentStockDus)`
- `kritis` jika stok di bawah stok minimum, `menipis` jika stok di bawah `predictedDemandDus + minStockDus`, selain itu `aman`.

### Baseline dan model ML

| Kondisi | Yang dipakai | `modelName` |
| --- | --- | --- |
| Belum ada `model.joblib`, file gagal dimuat, atau model gagal saat memprediksi | Baseline: rata-rata dus per hari kalender dalam 28 hari terakhir × `horizonDays`, dibulatkan ke atas | `baseline_moving_average` |
| Model termuat dan riwayat setiap produk minimal 28 hari | Model dari tim DS dengan fitur mingguan | dari `metadata.json` |

Model dilatih per minggu, sedangkan API menerima riwayat harian dan horizon dalam hari. Layanan menjumlahkan riwayat harian menjadi blok 7 hari, membentuk fitur (`lag_1` sampai `lag_4`, `roll4`, dan fitur kalender), memprediksi per minggu, lalu mengubah hasilnya ke `horizonDays`. Hasil prediksi saat ini bersifat demonstrasi, karena model dilatih dengan data simulasi.

### Integrasi dashboard v2

Panggilan antarlayanan ke `POST /api/v1/predict/stock/weekly` memakai `Content-Type: application/json` dan `X-API-Key: <AI_SERVICE_API_KEY>`. Gunakan timeout 15 detik, mengikuti integrasi prediksi yang sudah ada. Route `GET` dashboard tersedia sebagai [template FastAPI](#template-endpoint-dashboard-v2) dan memakai Supabase JWT.

```json
{
  "historyWeekEnd": "2026-12-06",
  "forecastWeekStart": "2026-12-14",
  "horizonWeeks": 2,
  "products": [
    {
      "productId": "cf881e49-93d1-4a7d-a150-4a8f9449a0a1",
      "weeklyDemandDus": [28, 21, 14, 7]
    }
  ]
}
```

- Backend menjumlahkan `order_items.qty_dus` per produk dari pesanan yang belum dibatalkan, berdasarkan `orders.order_date` dan minggu Senin–Minggu di Asia/Jakarta. Kirim empat minggu kalender yang sudah lengkap, dari yang terlama ke yang terbaru, termasuk 0 untuk minggu yang memang tanpa pesanan.
- `historyWeekEnd` adalah Minggu terakhir yang lengkap. `forecastWeekStart` adalah Senin setelahnya atau satu minggu kemudian. `horizonWeeks` menerima 1 atau 2, dengan maksimal 50 UUID produk unik per request.
- Model joblib menerima empat lag mingguan. Untuk model `horizonMode: "single_horizon"`, layanan memprediksi satu minggu lalu memasukkan hasil prediksi sebelumnya sebagai lag untuk minggu berikutnya dan membulatkan total horizon ke atas (`math.ceil`). Untuk model `horizonMode: "pooled_two_week"` (model aktif `stock_forecast_pooled_huber`), minggu +1 (`h2=0`) dan minggu +2 (`h2=1`) diprediksi langsung tanpa memakai hasil prediksi minggu +1 sebagai lag; hanya bila `forecastWeekStart` mulai satu minggu setelah `historyWeekEnd` dengan `horizonWeeks: 2` (membutuhkan minggu +3), layanan menggeser satu langkah dengan `h2=1`, dan hasil dibulatkan ke bilangan bulat terdekat (`round()`) demi parity dengan notebook.

Respons sukses memakai envelope `responseCode: "00"`. `data` memuat `modelName`, `modelVersion`, `forecastWeekStart`, `horizonWeeks`, dan `predictions[]` berisi `productId` dan `predictedDemandDus`.

| Route dashboard | Cara memakai respons |
| --- | --- |
| `GET /api/v1/dashboard/stock/summary` | Gunakan horizon 1 mulai Senin depan. Jumlahkan hasil seluruh produk aktif untuk mengisi `predictedDemandNextWeekDus`. Bagi request menjadi batch bila jumlah produk melebihi 50. Jika hasilnya tidak lengkap atau produk aktif kosong, kirim `null`. |
| `GET /api/v1/dashboard/stock/available-vs-prediction` | Kirim satu produk, dengan horizon 1 atau 2 mulai Senin depan. Gabungkan `predictedDemandDus` dengan `product_stock.stock_dus` dari DB. |

Input mingguan tidak valid menghasilkan HTTP 400. Key yang tidak valid menghasilkan 401. Model tidak tersedia, metadata model dengan horizon selain 1 minggu, atau kegagalan inferensi menghasilkan 503 dengan kode `14`. Saat prediksi gagal atau timeout, backend dapat mengisi `predictedDemandDus: null` dan `predictionStatus: "unavailable"` sambil tetap mengembalikan stok aktual. Model final perlu dilatih dengan permintaan pesanan per minggu kalender dan diuji ulang dari notebook, terutama untuk horizon dua minggu yang memakai prediksi sebelumnya.

### Template endpoint dashboard v2

Kedelapan route `GET` terdaftar di `/docs` dan `/openapi.json` FastAPI. Semua path berikut memakai prefix `/api/v1/dashboard`.

| Path | Query |
| --- | --- |
| `/stock/summary` | Minggu berjalan di Asia/Jakarta |
| `/stock/product-ranking` | `period=week\|month\|quarter\|year`, `sort=asc\|desc`, `limit` opsional (default 5, maksimum 100) |
| `/stock/available-vs-prediction` | `productId` UUID, `horizonWeeks=1\|2` |
| `/stock/monthly-demand-heatmap` | `productId` UUID, `year` |
| `/finance/summary` | Minggu berjalan di Asia/Jakarta |
| `/finance/sales-trend` | `startDate`, `endDate`, `storeType=agen\|toko` |
| `/finance/payment-methods` | `startDate`, `endDate`, `storeType=agen\|toko`, `groupBy=month\|week` (default `month`) |
| `/finance/receivables/aging` | `asOfDate` opsional (default hari ini), `ageBuckets` opsional (default `0-7,8-30,31-60,61+`) |

Isi `SUPABASE_URL` dan `SUPABASE_PUBLISHABLE_KEY` untuk verifikasi `Authorization: Bearer <Supabase JWT>` melalui Supabase Auth. Tanggal query memakai `YYYY-MM-DD` dengan batas akhir inklusif. Rentang `ageBuckets` dimulai dari 0, berurutan tanpa celah atau tumpang tindih, dan diakhiri rentang terbuka seperti `61+`. Usia piutang memakai tanggal `payments.created_at` di Asia/Jakarta.

Template mengembalikan HTTP 501 (`NOT_IMPLEMENTED`) untuk request valid sampai sumber data dipasang. Integrasi data memasang `app.state.dashboard_source_factory`, sebuah callable yang menerima UUID pengguna terverifikasi, memeriksa hak akses dashboard, dan mengembalikan implementasi [`DashboardDataSource`](../app/dashboard_models.py). Handler sudah mengisi metadata tanggal, urutan ranking, serta nilai nol untuk bulan dan kelompok umur yang kosong setelah sumber data merespons. Query dan perhitungan bisnis tetap di sumber data, termasuk keputusan ambang restock, pengecualian transaksi yang dibatalkan, dan panggilan forecasting.

## 3. Alur AI Business Assistant

```mermaid
sequenceDiagram
    participant U as Owner
    participant W as Web (layar Asisten)
    participant B as Backend Next.js
    participant DB as Database
    participant A as Layanan AI
    participant L as LLM
    U->>W: "Toko mana yang masih bon?"
    W->>B: POST /chat {question, sessionId?}
    B->>DB: Ambil data yang relevan (stok / bon / penjualan)
    B->>A: POST /chat {sessionId, question, context} (timeout 30 dtk)
    A->>L: question + context (tanpa sessionId, toko berupa kode)
    L-->>A: intent, answerType, answer
    A-->>B: Jawaban
    B->>B: Ganti TOKO-001 dengan nama toko, simpan ke riwayat
    B-->>W: Jawaban
    W-->>U: Balasan
```

| Bagian | Yang dikerjakan |
| --- | --- |
| Backend Next.js | Memilih data berdasarkan kata kunci pertanyaan (stok, bon, penjualan; semua data jika tidak ada yang cocok), mengirim toko sebagai kode, mengganti kode dengan nama toko, dan menyimpan sesi serta riwayat. |
| Layanan AI | Memvalidasi request, memanggil LLM, memaksa kalimat tetap untuk `no_data` dan `out_of_scope`, dan menjawab dari data jika LLM gagal (opsional). |
| LLM | Mengklasifikasikan intent dan menyusun jawaban hanya dari `context`. |

Aturan jawaban:

| `answerType` | Kapan | Jawaban |
| --- | --- | --- |
| `data` | Data ada di `context` | Jawaban dari LLM |
| `no_data` | Data yang ditanya tidak ada di `context` | "Maaf, data tersebut tidak tersedia di aplikasi." |
| `out_of_scope` | Di luar stok, penjualan, dan pembayaran BYN | "Saya bisa membantu menjawab pertanyaan tentang stok, penjualan, dan pembayaran BYN." |

Untuk pertanyaan prosedural seperti "Apa arti stok minimum?", layanan juga mencari dokumen panduan lewat RAG dan mencantumkan nama file di akhir jawaban. Cara menulis dokumennya ada di [panduan-dokumen-rag.md](panduan-dokumen-rag.md).

## 4. Saat ada yang gagal

Kode error dari layanan AI dipetakan backend sebelum sampai ke layar.

| Kejadian | Dari layanan AI | Diterima layar | Perilaku yang diharapkan di layar |
| --- | --- | --- | --- |
| LLM tidak tersedia atau timeout | 503, kode `14` | Kode `19` | Chat: pesan error tampil sebagai balasan asisten. |
| Kuota LLM habis | 429, kode `15` | Kode `19` | Sama. Dengan `CHAT_FALLBACK=true`, chat tetap menjawab dari data. |
| Riwayat penjualan terlalu pendek | 400, kode `13` | Produk masuk `insufficientHistory` | Kartu prediksi tidak menampilkan produk itu. |
| Layanan AI mati atau URL salah | tidak ada respons | Kode `19` | Kartu prediksi disembunyikan atau menampilkan "Prediksi belum tersedia". |
| Key antar-layanan salah | 401, kode `16` | Kode `19` | Perbaiki `AI_SERVICE_API_KEY` di backend dan layanan AI. |

Layanan AI Render paket gratis tidur saat tidak dipakai. Request pertama setelah tidur bisa melewati timeout backend (15 detik untuk prediksi, 30 detik untuk chat) dan tampil sebagai kode `19`. Buka `/api/v1/health` beberapa menit sebelum demo.

## 5. Menyambungkan semuanya

Daftar periksa dari awal sampai bisa dipakai:

| # | Langkah | Siapa | Cara memastikan |
| --- | --- | --- | --- |
| 1 | Deploy layanan AI ke Render (lihat [README, bagian Deploy](../README.md#deploy)) | AI Engineer | `/api/v1/health` mengembalikan `llmConfigured: true`. |
| 2 | Isi `AI_SERVICE_URL` dan `AI_SERVICE_API_KEY` di Vercel, lalu deploy ulang | Full-Stack | Nilai key sama dengan di Render. |
| 3 | Tanya sesuatu di layar Asisten | Siapa saja | Jawaban muncul, bukan pesan error. |
| 4 | Buka dashboard | Siapa saja | Kartu prediksi tampil, atau `insufficientHistory` terisi. |
| 5 | Pasang model dari DS (bagian 7) | AI Engineer dan DS | `modelLoaded: true` di health. |
| 6 | Pasang dokumen RAG dari DS (bagian 8) | AI Engineer dan DS | Jawaban prosedural memuat `Sumber: ...`. |

## 6. Menguji integrasi dari web

Catat hasil di spreadsheet pengujian tim, dan simpan screenshot sebagai bukti.

| Skenario | Langkah | Hasil yang diharapkan |
| --- | --- | --- |
| A. Stok berubah | Stok Produk A 35 dus. Tanya "Berapa dus stok Produk A?". Catat pengiriman 5 dus. Tanya lagi. | Jawaban pertama 35 dus, jawaban kedua 30 dus. |
| B. Bon lunas | Ada bon TOKO-001 Rp300.000. Tanya "Toko mana yang masih bon?". Tandai lunas. Tanya lagi. | Jawaban pertama menyebut toko itu dan nominalnya, jawaban kedua tidak lagi menyebutnya. |
| C. Di luar data | Tanya "Ceritakan sejarah sepak bola." | Dialihkan ke topik stok, penjualan, dan pembayaran. |
| D. Data tidak ada | Tanya stok produk yang tidak ada. | Pesan data tidak tersedia. |
| E. Prediksi | Buka dashboard dengan produk yang punya riwayat penjualan 14 hari atau lebih. | Kartu prediksi tampil dengan status aman, menipis, atau kritis. |
| F. Riwayat pendek | Buka dashboard dengan produk yang riwayatnya kurang dari 14 hari. | Produk itu tidak muncul di prediksi dan tercatat di `insufficientHistory`. |
| G. LLM gagal | Matikan sementara `LLM_API_KEY` di Render (hanya saat uji). | Dengan `CHAT_FALLBACK=true`, pertanyaan stok dan bon tetap dijawab dari data. |

Hasil uji layanan AI sendiri (tanpa web) ada di [uji-chatbot.md](uji-chatbot.md).

## 7. Memasang model ML

Langkah untuk tim Data Science dan AI Engineer. Format file dan fitur ada di [models/stock_forecast/README.md](../models/stock_forecast/README.md).

1. DS mengekspor `model.joblib`, `metadata.json` (nama, versi, urutan fitur, versi scikit-learn), dan `golden.json` (satu contoh request beserta hasil prediksi dari notebook).
2. DS mengirimnya lewat pull request ke `models/stock_forecast/`.
3. AI Engineer mencocokkan definisi fitur di [`app/forecast_model.py`](../app/forecast_model.py) dengan notebook dan menyamakan versi scikit-learn di `pyproject.toml`.
4. CI menjalankan tes golden. Jika angka API sama dengan notebook, merge.
5. Setelah deploy, pastikan `modelLoaded: true` dan `modelName` di respons sesuai metadata.

Untuk kembali ke model sebelumnya, revert pull request model lalu deploy ulang. Jika file model rusak, layanan otomatis memakai baseline dan mencatat error di log.

## 8. Memasang dokumen RAG

1. DS menulis dokumen sesuai [panduan-dokumen-rag.md](panduan-dokumen-rag.md) dan mengirimnya lewat pull request ke `knowledge/byn/`.
2. AI Engineer membuat indeks di folder baru dan menjalankan pertanyaan uji.
3. Deploy ulang. Image Docker membuat indeks dari `knowledge/byn/` saat build dengan embedding lokal (`intfloat/multilingual-e5-small`), jadi tidak perlu key embedding atau disk persisten.

Untuk menjalankan di laptop, isi `RAG_EMBEDDING_PROVIDER=local` dan `RAG_INDEX_PATH` dengan folder indeks yang dibuat lewat `python -m app.rag.ingest`. Isi `RAG_INDEX_PATH` kosong untuk chat tanpa RAG.

## 9. Batasan yang perlu diketahui

- **Prediksi masih demonstrasi.** Model dilatih dengan data simulasi (FMCG 2022–2024) dan belum divalidasi dengan transaksi BYN. Selama model belum terpasang, prediksi memakai baseline rata-rata.
- **Model LLM gratis.** Kuotanya kecil, waktu respons 3 sampai 29 detik pada uji kami, dan nama modelnya bisa berubah. Uji ulang setelah mengganti model.
- **Pertanyaan umum.** "Gimana kondisinya?" dijawab dengan ringkasan stok, penjualan, dan bon dari context. Jika model menandainya di luar cakupan, layanan yang menyusun ringkasan itu, jadi jawabannya tidak bergantung pada model gratis yang menolak. Model yang mencoba menjawab sendiri masih bisa butuh 16 sampai 37 detik, jadi pasang LLM cadangan atau `CHAT_FALLBACK` agar panggilan tidak melewati batas 30 detik backend.
- **Stok negatif.** Chat menolak `stockDus` negatif dengan kode `12`. Pengiriman melebihi stok ditolak aplikasi, jadi kasus ini jarang terjadi.
- **Teks ke provider.** Teks dokumen RAG dikirim ke provider embedding, dan `question` serta `context` dikirim ke provider LLM. Jangan memasukkan nama supplier, harga, atau data pelanggan.

## 10. Istilah

| Istilah | Arti |
| --- | --- |
| Dus | Satuan stok dan penjualan. |
| Bon | Pembayaran tempo. Menurut kontrak v1.5, bon hanya untuk toko bertipe `agen`. |
| `customerRef` | Kode toko (`TOKO-001`) yang dikirim ke layanan AI sebagai pengganti nama toko. |
| Baseline | Prediksi cadangan dari rata-rata penjualan, dipakai saat model ML belum ada. |
| RAG | Pencarian dokumen panduan untuk membantu menjawab pertanyaan prosedural. |
| `modelLoaded` | Field health yang bernilai `true` jika model ML berhasil dimuat. |
