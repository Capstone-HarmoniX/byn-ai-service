# Alur kerja dan integrasi ML dan AI

Dokumen ini menjelaskan bagaimana fitur AI BYN tersambung dari layar aplikasi sampai layanan AI, pembagian tanggung jawab, dan cara menguji integrasi. Untuk detail endpoint dan konfigurasi, lihat [kontrak API](api.md) dan [konfigurasi](operasional.md#konfigurasi).

## 1. Gambaran

Ada dua fitur AI. Keduanya dipanggil dari backend Next.js ([`stock-fs-app`](https://github.com/Capstone-HarmoniX/stock-fs-app)) ke layanan FastAPI di repo ini. Browser tidak pernah memanggil layanan AI, sehingga key LLM tidak sampai ke browser.

| Fitur | Layar | Backend Next.js | Layanan AI (repo ini) |
| --- | --- | --- | --- |
| Prediksi kebutuhan stok | Kartu prediksi di dashboard | `GET /api/v1/predictions/stock` | `POST /api/v1/predict/stock` |
| AI Business Assistant | Layar Asisten | `POST /api/v1/chat` | `POST /api/v1/chat` |

Untuk kedua alur tersebut, Next.js membaca database dan FastAPI menerima data yang diperlukan per request. Dalam konteks piutang, Next.js mengirim kode toko seperti `TOKO-001` dan mengembalikan namanya setelah jawaban diterima. Rute prediksi mingguan dan template dashboard v1 dijelaskan di [bagian integrasi dashboard v1](#integrasi-dashboard-v1).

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
    B->>B: Saring produk dengan riwayat kurang dari 14 entri
    B->>A: POST /predict/stock (maks. 50 produk, timeout 15 dtk)
    A->>A: Pilih model ML atau baseline dari riwayat satu batch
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
| Belum ada `model.joblib`, file gagal dimuat, atau model gagal saat memprediksi | Baseline: rata-rata dus per hari kalender pada riwayat hingga 28 hari terakhir × `horizonDays`, dibulatkan ke atas | `baseline_moving_average` |
| Model termuat dan rentang tanggal riwayat semua produk mencakup minimal 28 hari kalender | Model dari tim DS dengan fitur mingguan | dari `metadata.json` |
| Tiap produk punya minimal 14 entri, tetapi rentang tanggal salah satu produk kurang dari 28 hari | Baseline untuk seluruh request | `baseline_moving_average` |

Model dilatih per minggu, sedangkan API menerima riwayat harian dan horizon dalam hari. Layanan menjumlahkan riwayat harian menjadi blok 7 hari, membentuk fitur dari empat lag mingguan, rata-rata empat minggu, dan kalender sesuai [metadata model](../models/stock_forecast/metadata.json), memprediksi per minggu, lalu mengubah hasilnya ke `horizonDays`. Hasil prediksi saat ini bersifat demonstrasi, karena model dilatih dengan data simulasi.

### Integrasi dashboard v1

Panggilan antarlayanan ke `POST /api/v1/predict/stock/weekly` memakai `Content-Type: application/json` dan `X-API-Key: <AI_SERVICE_API_KEY>`. Gunakan timeout 15 detik, mengikuti integrasi prediksi yang sudah ada. Route `GET` dashboard tersedia sebagai [template FastAPI](#template-endpoint-dashboard-v1) dan memakai Supabase JWT.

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

### Template endpoint dashboard v1

Kedelapan route `GET` terdaftar di `/docs` dan `/openapi.json` FastAPI. Panduan ini menjelaskan kontrak template dan cara memakai hasil prediksi mingguan. Integrasi harian pada Next.js tetap memakai `/api/v1/predict/stock`. Semua path berikut memakai prefix `/api/v1/dashboard`.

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

Di demo dan production, isi `DASHBOARD_USER_IDS` dengan UUID pengguna Supabase yang diizinkan. Daftar kosong menolak akses dengan HTTP 403 setelah verifikasi akun. Adapter tetap harus membatasi data sesuai hak pengguna dan toko.

Template mengembalikan HTTP 501 (`NOT_IMPLEMENTED`) untuk request valid sampai sumber data dipasang. Integrasi data memasang `app.state.dashboard_source_factory`, sebuah callable yang menerima UUID pengguna terverifikasi, memeriksa hak akses dashboard, dan mengembalikan implementasi [`DashboardDataSource`](../app/dashboard_models.py). Handler sudah mengisi metadata tanggal, urutan ranking, serta nilai nol untuk bulan dan kelompok umur yang kosong setelah sumber data merespons. Query dan perhitungan bisnis tetap di sumber data, termasuk keputusan ambang restock, pengecualian transaksi yang dibatalkan, dan panggilan forecasting.

## 3. Alur AI Business Assistant

```mermaid
sequenceDiagram
    participant W as Web (layar Asisten)
    participant B as Backend Next.js
    participant DB as Database aplikasi
    participant A as FastAPI
    participant R as ChromaDB
    participant L as Provider LLM
    W->>B: POST /api/v1/chat
    B->>DB: Ambil konteks stok, bon, atau penjualan
    B->>A: POST /api/v1/chat dengan sessionId, question, context
    A->>A: Klasifikasi pertanyaan
    opt Pertanyaan panduan atau pesanan dan indeks RAG aktif
        A->>R: Cari dan urutkan potongan panduan
    end
    A->>L: Pertanyaan, konteks, dan potongan panduan yang tersedia
    alt Provider memberi respons dalam skema
        L-->>A: Intent, tipe jawaban, teks, dan referensi jika ada
        A->>A: Validasi hasil terhadap konteks atau referensi panduan
    else Rantai provider gagal
        A->>A: Coba potongan teratas atau fallback dari konteks
    end
    A-->>B: Jawaban atau error
    B->>B: Ganti kode toko dan simpan riwayat jika berhasil
    B-->>W: Hasil
```

[Model klasifikasi pertanyaan](../README.md#model-klasifikasi-pertanyaan) mengenali pertanyaan `panduan` dan `pemesanan` sebelum LLM dipanggil. Pertanyaan pesanan yang tidak terjawab oleh panduan diarahkan ke menu Pesanan.

Next.js memilih data dari kata kunci pertanyaan dan mengambil semua topik jika tak ada yang cocok. Ringkasan penjualan mencakup 30 hari kalender terakhir termasuk hari ini dan maksimal lima produk terlaris. Riwayat percakapan disimpan di Next.js. FastAPI menerima `sessionId`, `question`, dan `context` per request, lalu meneruskan pertanyaan dan konteks tanpa `sessionId` ke provider.

| `answerType` | Kapan | Jawaban |
| --- | --- | --- |
| `data` | Ada data di konteks atau referensi panduan yang cocok | Jawaban dari konteks atau panduan. Referensi panduan mencantumkan `Sumber: ...` |
| `no_data` | Data yang dibutuhkan tidak tersedia | “Maaf, data tersebut tidak tersedia di aplikasi.” Untuk pesanan: “Chatbot belum bisa membuat atau mengecek pesanan. Silakan buka menu Pesanan di aplikasi BYN.” |
| `out_of_scope` | Pertanyaan di luar cakupan BYN | “Saya bisa membantu menjawab pertanyaan tentang stok, penjualan, dan pembayaran BYN.” |

RAG juga mencakup pertanyaan kebijakan seperti “Berapa lama tempo pembayaran bon?”. Jika provider gagal, potongan panduan teratas dapat dipakai tanpa `CHAT_FALLBACK`. Untuk pertanyaan data bisnis, fallback dari konteks memerlukan `CHAT_FALLBACK=true`. Lihat [aturan fallback](api.md#jawaban-cadangan-saat-llm-gagal) dan [panduan dokumen RAG](panduan-dokumen-rag.md).

## 4. Saat ada yang gagal

Kode error dari layanan AI dipetakan backend sebelum sampai ke layar.

| Kejadian | Dari layanan AI | Diterima layar | Perilaku yang diharapkan di layar |
| --- | --- | --- | --- |
| LLM tidak tersedia atau timeout | 503, kode `14` | Kode `19` | Chat: pesan error tampil sebagai balasan asisten. |
| Kuota LLM habis | 429, kode `15` | Kode `19` | Pesan tampil sebagai balasan asisten jika tidak ada jawaban cadangan yang berlaku. |
| Riwayat penjualan terlalu pendek | 400, kode `13` jika payload mencapai FastAPI | `insufficientHistory` | Next.js menyaring produk sebelum memanggil FastAPI. Jika FastAPI tetap mengembalikan `13`, Next.js mengembalikan daftar prediksi kosong. |
| Layanan AI mati atau URL salah | tidak ada respons | Kode `19` | Kartu prediksi disembunyikan atau menampilkan "Prediksi belum tersedia". |
| Key antar-layanan salah | 401, kode `16` | Kode `19` | Perbaiki `AI_SERVICE_API_KEY` di backend dan layanan AI. |

Timeout panggilan Next.js adalah 15 detik untuk prediksi harian dan 30 detik untuk chat. Gunakan `/api/v1/health` dengan `X-API-Key` di production untuk memeriksa kesiapan layanan dari jaringan backend.

## 5. Menyambungkan semuanya

Daftar periksa dari awal sampai bisa dipakai:

| # | Langkah | Siapa | Cara memastikan |
| --- | --- | --- | --- |
| 1 | Deploy layanan AI dengan image Docker (lihat [panduan deploy](operasional.md#deploy)) | AI Engineer | `/api/v1/health` mengembalikan `llmConfigured: true`. |
| 2 | Isi `AI_SERVICE_URL` dan `AI_SERVICE_API_KEY` di lingkungan Next.js, lalu deploy ulang | Full-Stack | Nilai key sama dengan di layanan AI. |
| 3 | Tanya sesuatu di layar Asisten | Siapa saja | Jawaban muncul, bukan pesan error. |
| 4 | Buka dashboard | Siapa saja | Kartu prediksi tampil, atau `insufficientHistory` terisi. |
| 5 | Pasang model dari DS (bagian 7) | AI Engineer dan DS | `modelLoaded: true` di health. |
| 6 | Pasang dokumen RAG dari DS (bagian 8) | AI Engineer dan DS | Jawaban prosedural memuat `Sumber: ...`. |

## 6. Menguji integrasi dari web

Catat hasil di spreadsheet pengujian tim, dan simpan screenshot sebagai bukti.

| Skenario | Langkah | Hasil yang diharapkan |
| --- | --- | --- |
| A. Stok berubah | Stok Produk A 35 dus. Tanya "Berapa dus stok Produk A?". Catat pengiriman 5 dus. Tanya lagi. | Jawaban pertama 35 dus, jawaban kedua 30 dus. |
| B. Bon lunas | Pada data uji, satu toko punya bon Rp300.000. Tanyakan "Toko mana yang masih bon?", tandai lunas, lalu tanya lagi. | Jawaban pertama menyebut toko itu dan nominalnya, jawaban kedua tidak lagi menyebutnya. |
| C. Di luar data | Tanya "Ceritakan sejarah sepak bola." | Dialihkan ke topik stok, penjualan, dan pembayaran. |
| D. Data tidak ada | Tanya stok produk yang tidak ada. | Pesan data tidak tersedia. |
| E. Prediksi | Buka dashboard dengan produk yang punya minimal 14 entri penjualan pada tanggal unik. | Kartu prediksi tampil dengan status aman, menipis, atau kritis. |
| F. Riwayat pendek | Buka dashboard dengan produk yang punya kurang dari 14 entri riwayat. | Produk itu tidak muncul di prediksi dan tercatat di `insufficientHistory`. |
| G. LLM gagal | Di lingkungan uji, simulasikan rantai provider yang terkonfigurasi mengembalikan kode `14` atau `15`. | Dengan `CHAT_FALLBACK=true`, pertanyaan stok dan bon tetap dijawab dari data. |
| H. Panduan RAG | Dengan `ragLoaded: true`, tanyakan “Berapa lama tempo pembayaran bon?”. | Jawaban panduan mencantumkan `Sumber: kebijakan-bisnis.md`. |
| I. Cara isi data | Dengan `ragLoaded: true`, tanyakan “cara isi data barang masuk”. | Muncul langkah-langkah dengan `Sumber: panduan-aplikasi.md`. |
| J. Pesanan | Ketik “saya mau pesan 5 dus teh tarik”. | Pengguna diarahkan ke menu Pesanan. |

Hasil uji layanan AI sendiri ada di [uji-chatbot.md](uji-chatbot.md).

### Status verifikasi untuk demo Asah

| Pengujian | Hasil yang tercatat |
| --- | --- |
| Prediksi stok melalui FastAPI lokal | HTTP 200. Pooled Huber v1.0.0 memprediksi kebutuhan 17 dus dan menyarankan restock 15 dus untuk produk sintetis. [Contoh lengkap](../README.md#contoh-prediksi-stok-dari-awal-sampai-akhir) |
| Prediksi dan chat melalui FastAPI di VPS | HTTP 200 lewat HTTPS pada 15 Desember 2026 dengan data contoh. Prediksi 17 dus dan saran restock 15 dus. Chat dijawab oleh Gemini. |
| Model lokal sebagai LLM cadangan di VPS | Menjawab pertanyaan stok dengan benar dalam 13,8 detik pada 17 Desember 2026, dipanggil lewat layanan. |
| Alur `panduan` dan `pemesanan` | Diuji di FastAPI lokal dengan model Qwen dan indeks panduan asli pada 17 Desember 2026. Belum dicatat di VPS. |
| Prediksi melalui aplikasi BYN yang di-deploy | Belum terverifikasi. Perlu URL deployment dan akses akun demo dengan riwayat penjualan. Uji skenario E dan catat apakah backend meneruskan permintaan ke FastAPI. |
| Chat melalui aplikasi BYN yang di-deploy | Belum terverifikasi. Gunakan sesi demo untuk menanyakan stok produk uji atau kebijakan tempo bon. Catat jawaban dan status permintaan backend ke FastAPI. |

## 7. Memasang model ML

Langkah untuk tim Data Science dan AI Engineer. Format file dan fitur ada di [models/stock_forecast/README.md](../models/stock_forecast/README.md).

1. DS mengekspor `model.joblib`, `metadata.json` (nama, versi, urutan fitur, versi scikit-learn), dan `golden.json` (satu contoh request beserta hasil prediksi dari notebook).
2. DS mengirimnya lewat pull request ke `models/stock_forecast/`.
3. AI Engineer mencocokkan definisi fitur di [`app/forecast_model.py`](../app/forecast_model.py) dengan notebook dan menyamakan versi scikit-learn di `pyproject.toml`.
4. CI menjalankan tes golden. Jika angka API sama dengan notebook, merge.
5. Setelah deploy, pastikan `modelLoaded: true` dan `modelName` di respons sesuai metadata.

Untuk kembali ke model sebelumnya, revert pull request model lalu deploy ulang. Jika file model gagal dimuat, endpoint harian memakai baseline dan endpoint mingguan mengembalikan HTTP 503 kode `14`. Cek log startup untuk detail.

## 8. Memasang dokumen RAG

1. DS menulis dokumen sesuai [panduan-dokumen-rag.md](panduan-dokumen-rag.md) dan mengirimnya lewat pull request ke `knowledge/byn/`.
2. AI Engineer membuat indeks di folder baru dan menjalankan pertanyaan uji.
3. Deploy ulang. Image Docker membuat indeks dari `knowledge/byn/` saat build dengan embedding lokal (`intfloat/multilingual-e5-small`), jadi tidak perlu key embedding atau disk persisten.

Untuk menjalankan di laptop, isi `RAG_EMBEDDING_PROVIDER=local` dan `RAG_INDEX_PATH` dengan folder indeks yang dibuat lewat `python -m app.rag.ingest`. Isi `RAG_INDEX_PATH` kosong untuk chat tanpa RAG.

## 9. Batasan yang perlu diketahui

- Artefak `stock_forecast_pooled_huber` v1.0.0 dilatih pada data simulasi FMCG 2022–2024. Evaluasi pada transaksi BYN belum terdokumentasi.
- `llmConfigured: true` menunjukkan ada konfigurasi provider yang dapat dibaca. Verifikasi kuota, kredensial, dan latensi dengan request chat dari lingkungan integrasi.
- Chat menolak `stockDus` negatif dengan kode `12`. Next.js mengirim `max(0, stockDus)` sebagai `currentStockDus` pada prediksi harian.
- Dengan embedding Gemini, teks untuk indexing dan pertanyaan pencarian dikirim ke Google. Dengan embedding lokal, pembuatan vektor berjalan di layanan AI. Prompt ke provider LLM tetap memuat pertanyaan, konteks bisnis, dan potongan dokumen yang ditemukan.

## 10. Istilah

| Istilah | Arti |
| --- | --- |
| Dus | Satuan stok dan penjualan. |
| Bon | Pembayaran tempo. Menurut kontrak v1.5, bon hanya untuk toko bertipe `agen`. |
| `customerRef` | Kode toko (`TOKO-001`) yang dikirim ke layanan AI sebagai pengganti nama toko. |
| Baseline | Prediksi cadangan dari rata-rata penjualan, dipakai endpoint harian saat model gagal atau rentang riwayat kurang. |
| RAG | Pencarian dokumen panduan untuk membantu menjawab pertanyaan prosedural. |
| `modelLoaded` | Field health yang bernilai `true` jika model ML berhasil dimuat. |
