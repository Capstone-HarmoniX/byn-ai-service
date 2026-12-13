# BYN AI Service

Layanan FastAPI untuk fitur AI aplikasi **BYN Jaya Perkasa Grosir**, distributor minuman gelasan per dus untuk toko Madura dan agen. Layanan ini dipanggil oleh backend Next.js ([`stock-fs-app`](https://github.com/Capstone-HarmoniX/stock-fs-app)) dan tidak pernah dipanggil langsung oleh browser.

Tim A26-CS018, Asah 2026. Kontrak request, respons, dan autentikasi tersedia di OpenAPI.

## Daftar isi

- [Ringkasan dan status](#ringkasan-dan-status)
- [Cara kerja](#cara-kerja)
- [Struktur repo](#struktur-repo)
- [Mulai cepat](#mulai-cepat)
- [Konfigurasi](#konfigurasi)
- [Referensi API](#referensi-api)
- [AI Business Assistant](#ai-business-assistant)
- [Prediksi kebutuhan stok](#prediksi-kebutuhan-stok)
- [RAG untuk dokumen panduan](#rag-untuk-dokumen-panduan)
- [Data pelatihan dan evaluasi model](#data-pelatihan-dan-evaluasi-model)
- [Pengujian dan CI](#pengujian-dan-ci)
- [Deploy](#deploy)
- [Pemecahan masalah](#pemecahan-masalah)
- [Dokumentasi lain](#dokumentasi-lain)

## Ringkasan dan status

| Fitur | Endpoint | Implementasi |
| --- | --- | --- |
| Health check | `GET /api/v1/health` | Melaporkan status model prediksi, konfigurasi LLM, dan indeks RAG. |
| AI Business Assistant | `POST /api/v1/chat` | Menjawab pertanyaan stok, penjualan, dan bon dari konteks Next.js. Pertanyaan panduan dapat memakai RAG. |
| Prediksi stok harian | `POST /api/v1/predict/stock` | Menggunakan `stock_forecast_pooled_huber` v1.0.0 jika model termuat dan riwayat setiap produk mencukupi. Tersedia baseline 28 hari. |
| Prediksi stok mingguan | `POST /api/v1/predict/stock/weekly` | Memprediksi kebutuhan 1–2 minggu dari empat minggu riwayat. Membutuhkan model mingguan yang termuat. |
| Dashboard v2 | `GET /api/v1/dashboard/…` | Delapan route template dengan autentikasi Supabase. Request terautentikasi dan valid mendapat HTTP 501 sampai sumber data dipasang. |

Status ini merujuk pada kode dan artefak di repo. Lihat [catatan pengujian chatbot](docs/uji-chatbot.md) untuk cakupan uji.

## Cara kerja

![Arsitektur BYN AI Service dengan Next.js, FastAPI, database aplikasi, ChromaDB, provider LLM, jawaban cadangan, dan prediksi stok](docs/arsitektur-byn.png)

- Browser memanggil Next.js. Backend Next.js membaca database aplikasi dan mengirim konteks chat atau riwayat penjualan ke FastAPI dengan `X-API-Key`.
- Untuk piutang, Next.js mengirim kode toko seperti `TOKO-001` dan mengembalikan nama toko sebelum menyimpan atau menampilkan jawaban. Prompt ke provider LLM berisi pertanyaan, konteks, dan potongan panduan yang ditemukan. `sessionId` dikecualikan dari prompt.
- Next.js memetakan kode layanan AI `14` dan `15` menjadi kode aplikasi `19`, dengan status HTTP 503 dan 429.

## Struktur repo

```text
app/
├── main.py             # aplikasi FastAPI, health, penanganan error, logging
├── contracts.py        # amplop respons, ContractError, cek X-API-Key
├── chat.py             # POST /api/v1/chat
├── chat_models.py      # model request dan respons chat
├── llm.py              # pemilihan provider, prompt, pemanggilan LLM
├── gemini.py           # klien Gemini
├── fallback.py         # jawaban template saat LLM gagal
├── predict.py          # prediksi harian, baseline, dan prediksi mingguan
├── dashboard.py        # template dashboard v2
├── forecast_model.py   # pemuat model joblib dan fitur mingguan
└── rag/                # chunking, embedding, ChromaDB, reranker, ingest
knowledge/byn/          # dokumen panduan yang diindeks saat build Docker
knowledge/demo/         # dokumen contoh untuk uji lokal
models/stock_forecast/  # tempat model dari tim DS (lihat README di dalamnya)
docs/                   # panduan integrasi, dokumen RAG, dan hasil uji
tests/                  # tes unittest
Dockerfile, render.yaml # deploy
```

## Mulai cepat

Prasyarat: Python 3.11 atau lebih baru dan [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --locked
Copy-Item .env.example .env      # lalu isi nilainya, lihat bagian Konfigurasi
uv run --locked --env-file .env uvicorn app.main:app --reload
```

Jika uv dipasang sebagai paket Python, gunakan `python -m uv` sebagai pengganti `uv`.

| URL lokal | Fungsi |
| --- | --- |
| `http://127.0.0.1:8000/api/v1/health` | Status layanan, model prediksi, dan LLM. |
| `http://127.0.0.1:8000/docs` | Swagger UI. Masukkan `AI_SERVICE_API_KEY` lewat **Authorize**. |
| `http://127.0.0.1:8000/openapi.json` | Skema OpenAPI. |

Konfigurasi minimal untuk mencoba chatbot dengan OpenRouter:

```text
AI_SERVICE_API_KEY=kunci-lokal-bebas
LLM_PROVIDER=openrouter
LLM_MODEL=<model yang mendukung structured_outputs>
LLM_API_KEY=<key OpenRouter>
```

## Konfigurasi

Semua konfigurasi lewat environment variable. `.env` sudah ada di `.gitignore`, jadi jangan commit key.

| Variabel | Wajib | Fungsi |
| --- | --- | --- |
| `AI_SERVICE_API_KEY` | Ya | Key antar-layanan. Backend mengirimnya di header `X-API-Key`. |
| `LLM_PROVIDER` | Tidak | `gemini` (default), `openai`, `anthropic`, `openrouter`, atau `openai-compatible`. |
| `LLM_API_KEY` | Ya untuk chat | Key provider LLM. |
| `LLM_MODEL` | Tergantung | Wajib selain Gemini. Opsional untuk Gemini. |
| `LLM_BASE_URL` | Untuk `openai-compatible` | Misalnya `https://openrouter.ai/api/v1`. Opsional untuk `openai`, `anthropic`, dan `openrouter`. |
| `LLM_FALLBACK_1_*` sampai `LLM_FALLBACK_3_*` | Tidak | LLM tambahan dengan akhiran `PROVIDER`, `API_KEY`, `MODEL`, dan `BASE_URL`. Lihat [Beberapa LLM sekaligus](#beberapa-llm-sekaligus). |
| `LLM_STRATEGY` | Tidak | `fallback` (default) atau `round-robin`. |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Tidak | Nama lama untuk Gemini. Hanya dipakai saat provider `gemini`. |
| `CHAT_FALLBACK` | Tidak | `true` mengaktifkan jawaban cadangan dari konteks bisnis saat rantai LLM gagal. Default nonaktif. Cadangan dari dokumen RAG berlaku terpisah. |
| `RAG_INDEX_PATH` | Tidak | Folder indeks ChromaDB. Kosong berarti chat tanpa RAG. |
| `RAG_EMBEDDING_PROVIDER` | Tidak | `gemini` (default) atau `local`. `local` memakai model Hugging Face `intfloat/multilingual-e5-small` di dalam layanan, tanpa key. Image Docker memakai `local`. |
| `RAG_EMBEDDING_API_KEY` | Untuk RAG Gemini | Key Gemini untuk embedding. Jika kosong, memakai `GEMINI_API_KEY`, atau `LLM_API_KEY` saat provider Gemini. Tidak dipakai oleh `local`. |
| `RAG_SCORE_THRESHOLD` | Tidak | Ambang cosine similarity 0 sampai 1. Default `0.79` untuk `local` dan `0.70` untuk Gemini. |
| `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` | Untuk dashboard v2 | Dipakai untuk memverifikasi Bearer JWT melalui Supabase Auth. |
| `MODEL_DIR` | Tidak | Folder model prediksi. Default `models/stock_forecast/`. |
| `LOG_LEVEL` | Tidak | Default `INFO`. |
| `PORT` | Tidak | Port uvicorn di Docker. Default 8000. |

## Referensi API

Endpoint POST untuk chat dan prediksi menerima JSON dengan `Content-Type: application/json` dan `X-API-Key`. Health check `GET /api/v1/health` dapat dipanggil tanpa key.

Health, chat, dan prediksi memakai amplop berikut. `data` bernilai `null` saat gagal. Route dashboard memakai Bearer JWT dan format respons tersendiri. Lihat [template dashboard v2](docs/integrasi-ml-ai.md#template-endpoint-dashboard-v2).

```json
{ "responseMessage": "Jawaban berhasil dibuat.", "responseCode": "00", "data": {} }
```

| Endpoint | Fungsi |
| --- | --- |
| `GET /api/v1/health` | Mengembalikan `status`, `modelLoaded`, `llmConfigured`, dan `ragLoaded`. Tidak memakai key. |
| `POST /api/v1/chat` | Menjawab pertanyaan owner dari data yang dikirim. |
| `POST /api/v1/predict/stock` | Memprediksi kebutuhan stok untuk 1 sampai 30 hari. |
| `POST /api/v1/predict/stock/weekly` | Memprediksi kebutuhan 1 atau 2 minggu dari empat minggu kalender. |

Kode respons:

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

Contoh request (bisa dicoba di Swagger):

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

Contoh respons saat data bon tersedia:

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
| `intent` | `stok`, `penjualan`, `pembayaran`, atau `lainnya` |
| `answerType` | `data` untuk jawaban dari konteks atau panduan, `no_data` jika data yang dibutuhkan tidak tersedia, atau `out_of_scope` jika di luar cakupan BYN |

Layanan memvalidasi struktur respons LLM dan memeriksa apakah `context` memuat data untuk topik jawaban. Jika LLM menolak pertanyaan kondisi umum, layanan dapat merangkum topik yang tersedia. Jawaban akhir `no_data` dan `out_of_scope` memakai kalimat tetap.

### Memilih provider LLM

| `LLM_PROVIDER` | Konfigurasi |
| --- | --- |
| `gemini` (default) | `LLM_API_KEY`, `LLM_MODEL` opsional. [Google AI Studio](https://ai.google.dev/gemini-api/docs/generate-content/text-generation) |
| `openai` | `LLM_API_KEY` dan `LLM_MODEL`. Alamat `https://api.openai.com/v1` dipakai otomatis. |
| `anthropic` (Claude) | `LLM_API_KEY` dan `LLM_MODEL`, untuk model yang mendukung JSON Schema. Alamat `https://api.anthropic.com/v1` dipakai otomatis. |
| `openrouter` | `LLM_API_KEY` dan `LLM_MODEL`. Alamat `https://openrouter.ai/api/v1` dipakai otomatis. |
| `openai-compatible` | `LLM_API_KEY`, `LLM_MODEL`, dan `LLM_BASE_URL`, untuk provider lain. Provider dan model harus mendukung Chat Completions dengan respons JSON Schema. [Spesifikasi](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) |

### OpenRouter dengan model gratis

OpenRouter memakai format Chat Completions. Buat key di [openrouter.ai/keys](https://openrouter.ai/keys), lalu isi `LLM_PROVIDER=openrouter` dan `LLM_MODEL` dengan model gratis. Konfigurasi lama `LLM_PROVIDER=openai-compatible` dengan `LLM_BASE_URL=https://openrouter.ai/api/v1` tetap berjalan.

Chatbot memakai respons JSON Schema, jadi model harus mendukung `structured_outputs`. Cek daftarnya di `https://openrouter.ai/api/v1/models`: pilih nama berakhiran `:free` dengan `structured_outputs` di `supported_parameters`. Kuota, latensi, dan daftar model gratis bergantung pada provider. [Catatan uji OpenRouter](docs/uji-chatbot.md) mencatat model dan latensi saat pengujian.

### Beberapa LLM sekaligus

Selain LLM utama, Anda bisa menambah sampai tiga LLM lain dari provider apa pun. Isi variabel dengan awalan `LLM_FALLBACK_<n>_` dan akhiran yang sama dengan LLM utama:

```env
# LLM utama: model gratis OpenRouter
LLM_PROVIDER=openrouter
LLM_MODEL=<nama model OpenRouter>
LLM_API_KEY=<key OpenRouter>

# LLM 2: Gemini dengan key Google AI Studio
LLM_FALLBACK_1_PROVIDER=gemini
LLM_FALLBACK_1_API_KEY=<key Gemini>

# LLM 3: OpenAI
LLM_FALLBACK_2_PROVIDER=openai
LLM_FALLBACK_2_MODEL=<nama model OpenAI>
LLM_FALLBACK_2_API_KEY=<key OpenAI>

# LLM 4: Claude
LLM_FALLBACK_3_PROVIDER=anthropic
LLM_FALLBACK_3_MODEL=<nama model Claude>
LLM_FALLBACK_3_API_KEY=<key Anthropic>

# fallback (default) atau round-robin
LLM_STRATEGY=round-robin
```

| `LLM_STRATEGY` | Cara kerja |
| --- | --- |
| `fallback` (default) | Setiap pertanyaan dimulai dari LLM utama. LLM berikutnya hanya dicoba jika LLM sebelumnya gagal. |
| `round-robin` | Pertanyaan pertama dimulai dari LLM 1, pertanyaan kedua dari LLM 2, dan seterusnya bergiliran, sehingga kuota terbagi rata. Jika LLM yang mendapat giliran gagal, LLM lain tetap dicoba sebagai cadangan. |

- LLM dianggap gagal jika kuotanya habis, timeout, error, atau membalas di luar format.
- Seluruh percobaan dibatasi 25 detik karena backend Next.js memutus panggilan chat setelah 30 detik. Setiap LLM sebelum yang terakhir mendapat paling lama 10 detik, dan LLM terakhir mendapat sisa waktunya.
- Giliran round robin dihitung per proses. Jika layanan berjalan dengan beberapa worker, setiap worker punya giliran sendiri.
- Log mencatat LLM yang gagal beserta kodenya, dan LLM yang akhirnya menjawab. Key tidak pernah ditulis ke log.
- Panjang jawaban tidak dikirim di JSON Schema ke provider selain Gemini karena Claude menolaknya. Batas panjang tetap dicek oleh layanan setelah jawaban diterima.
- Untuk provider selain Gemini, layanan meminta `stream: false`, menuliskan schema jawaban di instruksi sistem, dan membuang pembungkus ```` ```json ```` jika ada. Ini agar proxy lokal yang mengabaikan `response_format` tetap bisa dipakai.
- `GEMINI_API_KEY` dan `GEMINI_MODEL` hanya berlaku untuk LLM utama.
- Jika semua LLM gagal, `CHAT_FALLBACK` di bawah tetap berlaku.

### Jawaban cadangan saat LLM gagal

Jika rantai LLM yang terkonfigurasi berakhir dengan kode `14` atau `15`, layanan mencoba jalur berikut.

1. Jika ada hasil RAG yang lolos ambang, kutip potongan teratas dan cantumkan `Sumber: ...`. Jalur ini aktif tanpa `CHAT_FALLBACK`.
2. Jika `CHAT_FALLBACK=true` dan pertanyaan cocok dengan topik stok, penjualan, atau bon, susun jawaban dari `context`. Jika topik cocok tetapi datanya kosong, kembalikan `no_data`.
3. Jika kedua jalur tidak bisa menjawab, teruskan error dari rantai LLM. Konfigurasi LLM yang kosong menghasilkan HTTP 503 kode `14`.

## Prediksi kebutuhan stok

Untuk dashboard v2, backend dapat memakai `POST /api/v1/predict/stock/weekly` dengan riwayat permintaan pesanan per minggu dan horizon 1 atau 2 minggu. Contoh request serta penanganan prediksi kosong ada di [panduan integrasi dashboard v2](docs/integrasi-ml-ai.md#integrasi-dashboard-v2).

`POST /api/v1/predict/stock` menerima `horizonDays` (1 sampai 30) dan hingga 50 produk. Tiap produk membawa `currentStockDus`, `minStockDus` (default 0), dan `salesHistory` berisi minimal 14 entri `{date, qtyDus}` dengan satu entri per tanggal. Tanggal ganda ditolak dengan kode `12`.

Contoh request siap dicoba, dengan 14 entri yang mencakup 28 hari kalender:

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
| Semua produk punya minimal 14 entri, tetapi setidaknya satu produk punya rentang kurang dari 28 hari kalender | Baseline untuk seluruh request | `baseline_moving_average` |

`modelLoaded` di health bernilai `true` hanya jika model berhasil dimuat. Kontrak request dan respons tidak berubah saat model diganti, jadi backend Next.js tidak perlu diubah. Format file, fitur, dan tes golden ada di [models/stock_forecast/README.md](models/stock_forecast/README.md).

Memasang atau memperbarui model:

1. Tim DS mengirim `model.joblib`, `metadata.json`, dan `golden.json` lewat pull request ke `models/stock_forecast/`. Naikkan `modelVersion` setiap kali model dilatih ulang.
2. Samakan versi scikit-learn di `pyproject.toml` dengan `sklearnVersion` di metadata, lalu jalankan `uv lock`.
3. CI menjalankan tes golden dan membandingkan hasil API dengan angka dari notebook. Merge setelah CI lulus.
4. Setelah deploy, cek `/api/v1/health` bernilai `modelLoaded: true`. Log setiap prediksi mencatat model, versi, jumlah produk, horizon, dan durasi, tanpa data toko.

Untuk kembali ke model sebelumnya, revert pull request model lalu deploy ulang. File `.joblib` adalah pickle dan bisa menjalankan kode saat dimuat, jadi hanya terima file dari anggota tim lewat pull request.

## RAG untuk dokumen panduan

RAG menambahkan rujukan dokumen untuk pertanyaan prosedural, misalnya `Apa arti stok minimum?` atau `Bagaimana cara memeriksa bon?`. Pertanyaan tentang data aktual, misalnya `Berapa stok minimum produk ini?`, tetap memakai `context` dari Next.js.

Dokumen Markdown atau TXT dipecah per judul dan disimpan sebagai embedding di ChromaDB. Untuk pertanyaan prosedur atau kebijakan seperti “Berapa lama tempo pembayaran bon?”, layanan mencari hingga 10 kandidat, menyaringnya berdasarkan ambang cosine, lalu mengurutkan maksimal tiga hasil. Pemeringkatan memakai kemiripan cosine. Embedding Gemini juga memberi bobot pada kecocokan kata di isi dokumen. Layanan mencantumkan `Sumber: ...` pada jawaban dengan referensi panduan dan dapat mengutip potongan langsung saat LLM menolak atau memilih referensi yang tidak tersedia.

| Modul | Fungsi |
| --- | --- |
| [`ingest.py`](app/rag/ingest.py) | Membaca dokumen dan membangun indeks |
| [`chunking.py`](app/rag/chunking.py) | Memecah per judul, maksimum 1.200 karakter per potongan, overlap hingga 150 |
| [`embeddings.py`](app/rag/embeddings.py) | Membuat vektor untuk dokumen dan pertanyaan, lewat Gemini atau model lokal |
| [`vectorstore.py`](app/rag/vectorstore.py) | Pencarian cosine similarity di ChromaDB |
| [`reranker.py`](app/rag/reranker.py) | Mengurutkan ulang kandidat secara lokal |

Langkah memakai RAG:

1. Selesaikan konfigurasi LLM dan pilih embedding: `RAG_EMBEDDING_PROVIDER=local` (tanpa key), atau isi `RAG_EMBEDDING_API_KEY` untuk Gemini. Indeks hanya bisa dibuka oleh embedding yang membuatnya.
2. Buat indeks di folder baru. Contoh dengan [dokumen simulasi](knowledge/demo/panduan-simulasi.md). Untuk BYN, gunakan folder dokumen yang sudah disetujui dan pisahkan dari data transaksi atau kredensial.

   ```powershell
   uv run --locked --env-file .env python -m app.rag.ingest --source knowledge/demo --index .rag/chroma-demo
   ```

3. Setel `RAG_INDEX_PATH=.rag/chroma-demo` di `.env`, lalu jalankan ulang FastAPI. Untuk memperbarui dokumen atau mencoba ulang build yang gagal, buat indeks di folder baru. FastAPI hanya membuka indeks yang ditandai selesai.
4. Coba `POST /api/v1/chat` dengan UUID pada `sessionId`, pertanyaan `Apa arti stok minimum?`, dan `"context": {"stock": []}`. Jawabannya seharusnya mencantumkan `Sumber: panduan-simulasi.md`.

Kosongkan `RAG_INDEX_PATH` untuk chat tanpa RAG. Jika embedding gagal atau hasil kurang relevan, chat kembali memakai `context` dari Next.js. Uji `RAG_SCORE_THRESHOLD` pada pertanyaan dan dokumen tim sebelum demo. Dengan Gemini, teks dokumen dan pertanyaan pencarian dikirim ke Google, jadi jangan masukkan data rahasia. Dengan `local`, embedding dihitung di layanan ini. Pertanyaan, konteks dan potongan panduan yang ditemukan tetap dikirim ke penyedia LLM untuk menjawab chat.

### Embedding lokal dari Hugging Face

`RAG_EMBEDDING_PROVIDER=local` menjalankan [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (MIT) versi int8 ONNX dengan ONNX Runtime, tanpa PyTorch dan tanpa key. Model dikunci ke satu revisi agar vektor selalu cocok dengan indeks.

- Saat pertama dipakai, model sekitar 123 MB diunduh ke cache Hugging Face (`HF_HOME`). Image Docker sudah mengunduhnya dan membuat indeks dari `knowledge/byn/` saat build, sehingga RAG langsung aktif di Render.
- Tokenizer memakai SentencePiece. `tokenizer.json` dari repo yang sama menghasilkan token identik, tetapi memakan sekitar 250 MB RAM.
- Memori layanan yang terukur: sekitar 180 MB tanpa RAG dan sekitar 380 MB dengan RAG lokal, dengan puncak 450 MB saat start. Ini masih di bawah batas 512 MB Render free, tetapi sisanya tipis.
- Mencari satu pertanyaan butuh sekitar 15 ms.
- Skor e5 rapat. Pada dokumen BYN, pertanyaan di luar topik masih mendapat skor sampai 0,788, sedangkan kecocokan relevan terendah 0,803. Karena itu ambang default-nya 0,79. Uji ulang jika dokumen bertambah.

Panduan menulis dokumen ada di [docs/panduan-dokumen-rag.md](docs/panduan-dokumen-rag.md). [Gemini Embedding](https://ai.google.dev/gemini-api/docs/embeddings) · [ChromaDB](https://docs.trychroma.com/reference/python/client)

## Data pelatihan dan evaluasi model

Artefak saat ini adalah `stock_forecast_pooled_huber` v1.0.0, dilatih dengan simulasi 8 SKU dari [data FMCG 2022–2024](https://github.com/Abhinav-sai-k/FMCG-Daily-Sales-Data/blob/main/FMCG_2022_2024.csv). Akurasi pada transaksi asli BYN belum terdokumentasi.

| Evaluasi pada data simulasi | MAE 1 minggu (%) | MAE 2 minggu (%) |
| --- | ---: | ---: |
| Walk-forward validation | 5,41 | 5,21 |
| Holdout | 5,23 | 5,18 |
| Benchmark SKU yang tidak digunakan saat pelatihan | 8,65 | 10,07 |

Angka berasal dari [metadata artefak](models/stock_forecast/metadata.json). Lihat [panduan model](models/stock_forecast/README.md) untuk fitur, penyesuaian horizon, dan tes golden.

## Pengujian dan CI

```powershell
uv run --locked ruff check app tests
uv run --locked ruff format --check app tests
uv run --locked python -m unittest discover -s tests -v
```

Coverage di lokal:

```powershell
uv run --locked coverage run -m unittest discover -s tests
uv run --locked coverage report
```

GitHub Actions menjalankan ruff, tes dengan coverage, dan build image Docker pada push dan pull request. Job Docker juga memeriksa `/api/v1/health` pada container yang berjalan. Laporan coverage tampil di ringkasan job dan diunggah ke [Codecov](https://app.codecov.io/gh/Capstone-HarmoniX/byn-ai-service) lewat OIDC, jadi repo tidak menyimpan `CODECOV_TOKEN`. Upload berhasil jika Codecov GitHub App terpasang untuk repo ini. Status Codecov bersifat informasi dan tidak menggagalkan PR.

Tes memakai simulasi provider LLM tanpa API key. Tes embedding lokal memakai model asli bila sudah tersimpan di cache.

### Evaluasi chatbot sebelum deploy

Skrip evaluasi `evaluate_chat.py` dipakai pada perubahan lokal chatbot dan RAG. Jika skrip tersedia di checkout, jalankan `uv run --locked python evaluate_chat.py` dari root repo. Siapkan cache model lokal pada pemakaian pertama. Untuk memastikan evaluasi berjalan offline setelah model tersedia, setel `HF_HUB_OFFLINE=1`. Skrip membuat indeks Chroma sementara dari `knowledge/byn/` dan menulis laporan JSON ke stdout. Kode keluar 1 menandakan regresi dari ambang di bawah.

| Pemeriksaan | Hasil pada perubahan lokal 13 Desember 2026 | Ambang |
| --- | --- | --- |
| Bagian panduan benar di posisi pertama | 24/26 | Minimal 24 |
| Bagian benar dalam tiga hasil teratas | 26/26 | Semua |
| Pertanyaan angka aktual atau di luar topik tanpa hasil panduan | 6/6 | Semua |
| Respons HTTP mengoreksi klaim model yang sengaja salah | 20/20 | Semua |

Sebelum perubahan, posisi pertama benar pada 18/26 kasus dan tiga besar pada 21/26. Dua pertanyaan tentang membaca prediksi stok dan mencatat pelunasan bon masih menempatkan bagian yang diharapkan di posisi kedua. Saat provider gagal, jawaban cadangan memakai hasil pertama. Kumpulan ini dipakai untuk menyetel pencarian. Hasilnya mengukur regresi pada contoh tersebut, bukan akurasi LLM di produksi.

Pada perubahan lokal yang dievaluasi, jawaban angka disusun dari konteks backend. Jawaban ringkas yang cocok persis dengan fakta yang didukung dapat dipertahankan. Untuk panduan dengan referensi, layanan mengutip teks dokumen agar model tidak menambah aturan sendiri. Jawaban bisa lebih panjang dan kurang fleksibel. Verifikasi juga kecocokan produk, periode penjualan dan kelengkapan konteks di aplikasi web.

### Pemeriksaan VPS

1. Jika memakai image Docker bawaan, hapus baris kosong `RAG_INDEX_PATH=` dan `RAG_EMBEDDING_PROVIDER=` dari file env lama agar default image berlaku. Samakan `AI_SERVICE_API_KEY` dengan backend dan arahkan `AI_SERVICE_URL` backend ke alamat dasar layanan.
2. Dari jaringan backend, cek `GET /api/v1/health`. Harapkan `modelLoaded`, `llmConfigured`, dan `ragLoaded` bernilai `true` jika memakai image bawaan dan konfigurasi LLM sudah diisi. Status konfigurasi LLM tidak memeriksa kuota atau validitas key.
3. Dari web, tanyakan stok satu produk dan cocokkan dengan database. Ubah stok lewat transaksi uji dan ulangi pertanyaan. Tanyakan juga “Berapa lama tempo pembayaran bon?” dan periksa sumber `kebijakan-bisnis.md`.
4. Cek log pemuatan model dan indeks serta log kegagalan provider. Pada perubahan lokal yang dievaluasi, `chat mode`, `duration_ms`, dan `rag hits` membantu membedakan jawaban dari konteks dan panduan.

Uji dengan LLM sungguhan dicatat di [docs/uji-chatbot.md](docs/uji-chatbot.md).

## Deploy

[Dockerfile](Dockerfile) menjalankan uvicorn di port `PORT` (default 8000) sebagai pengguna non-root.

```powershell
docker build -t byn-ai-service .
docker run --rm -p 8000:8000 --env-file .env byn-ai-service
```

### Render

1. Di Render pilih **New → Blueprint** dan hubungkan repo ini. [render.yaml](render.yaml) memakai Dockerfile, health check `/api/v1/health`, OpenRouter dengan model gratis, dan `CHAT_FALLBACK=true`.
2. Isi dua nilai rahasia di dashboard: `AI_SERVICE_API_KEY` dan `LLM_API_KEY`. Jangan kirim key lewat chat atau commit.
3. Setelah online, buka `/api/v1/health` dan pastikan `llmConfigured` bernilai `true`.
4. Di lingkungan backend Next.js, isi `AI_SERVICE_URL` dengan URL Render dan `AI_SERVICE_API_KEY` dengan nilai yang sama, lalu deploy ulang.

Paket gratis Render tidur saat tidak dipakai, sehingga request pertama bisa lambat dan melewati timeout backend (15 detik untuk prediksi, 30 detik untuk chat). Buka `/api/v1/health` beberapa menit sebelum demo. Image Docker membuat indeks RAG dari `knowledge/byn/` dengan embedding lokal saat build. Pencarian dokumen berjalan tanpa key embedding atau disk persisten. Dokumen baru di `knowledge/byn/` baru terpakai setelah deploy ulang. Isi `RAG_INDEX_PATH` dengan nilai kosong untuk mematikan RAG. [Render Blueprint](https://render.com/docs/blueprint-spec)

## Pemecahan masalah

| Gejala | Penyebab umum | Solusi |
| --- | --- | --- |
| Chat membalas 503 kode `14` | LLM belum dikonfigurasi, key salah, atau provider timeout | Cek `llmConfigured`, konfigurasi provider, dan error percobaan provider di log. |
| Chat membalas 429 kode `15` | Kuota model gratis habis | Tunggu, ganti model, atau aktifkan `CHAT_FALLBACK=true`. |
| Chat lambat lebih dari 20 detik | Model gratis sibuk | Coba model lain. Batas backend 30 detik. |
| 401 kode `16` | `X-API-Key` tidak sama dengan `AI_SERVICE_API_KEY` | Samakan nilai di layanan ini dan di backend. |
| 400 kode `12` pada chat | Field di luar kontrak, atau `stockDus` negatif | Kirim hanya field kontrak dan nilai bukan negatif. |
| Prediksi 400 kode `13` | Ada produk dengan riwayat kurang dari 14 entri | Backend sebaiknya menyaring produk tersebut sebelum memanggil. |
| `modelLoaded` tetap `false` | `model.joblib` belum ada atau gagal dimuat | Lihat log saat start, lalu cek [panduan paket model](models/stock_forecast/README.md). |
| RAG tidak memberi sumber | `RAG_INDEX_PATH` kosong, indeks belum selesai, atau pertanyaan tidak berpola prosedural | Buat indeks di folder baru dan awali pertanyaan dengan "Apa arti…" atau "Bagaimana cara…". |

## Dokumentasi lain

| Dokumen | Isi |
| --- | --- |
| [docs/integrasi-ml-ai.md](docs/integrasi-ml-ai.md) | Alur kerja dari layar sampai layanan AI, pembagian tanggung jawab, saat ada yang gagal, daftar periksa penyambungan, dan skenario uji dari web |
| [docs/panduan-dokumen-rag.md](docs/panduan-dokumen-rag.md) | Cara menulis dokumen panduan untuk RAG |
| [docs/uji-chatbot.md](docs/uji-chatbot.md) | Catatan uji OpenRouter dan evaluasi regresi lokal |
| [models/stock_forecast/README.md](models/stock_forecast/README.md) | Format paket model prediksi dari tim DS |
