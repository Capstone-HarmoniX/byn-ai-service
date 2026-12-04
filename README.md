# BYN AI Service

Layanan FastAPI untuk integrasi fitur AI BYN Jaya Perkasa Grosir dengan backend aplikasi.

BYN mencatat penjualan, stok, dan bon toko secara manual. AI Business Assistant menjawab pertanyaan pemilik tentang data tersebut berdasarkan konteks yang dikirim backend Next.js. Endpoint prediksi menghitung kebutuhan stok dari riwayat penjualan yang dikirim backend. Keduanya mengikuti bagian 4.1 sampai 4.3 kontrak A26-CS018 v1.2.

## Menjalankan secara lokal

Siapkan Python 3.11 atau lebih baru dan instal uv. Dari folder repo, jalankan:

```powershell
uv sync --locked
uv run --locked uvicorn app.main:app --reload
```

Jika uv dipasang sebagai paket Python, gunakan `python -m uv` sebagai pengganti `uv`.

| URL lokal | Fungsi |
| --- | --- |
| `http://127.0.0.1:8000/api/v1/health` | Status layanan, kesiapan model prediksi, dan konfigurasi LLM. |
| `http://127.0.0.1:8000/docs` | Membuka Swagger UI untuk mencoba API. |
| `http://127.0.0.1:8000/openapi.json` | Membaca skema OpenAPI. |

## AI Business Assistant

Endpoint `POST /api/v1/chat` menerima `sessionId`, `question`, dan konteks stok, penjualan, atau pembayaran dari backend. Payload berikut bisa digunakan di Swagger.

```json
{
  "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "question": "Toko mana yang masih bon?",
  "context": {
    "receivables": [
      {"customerRef": "TOKO-001", "totalBonRp": 300000, "oldestBonDate": "2026-11-16"}
    ]
  }
}
```

Respons memiliki `responseMessage`, `responseCode`, dan `data`. Pada HTTP 200, `data` berisi `sessionId`, `answer`, `intent`, `answerType`, dan `generatedAt` dalam ISO 8601. Jawaban `no_data` dan `out_of_scope` juga memakai kode `00`. Backend menangani penyimpanan sesi serta penggantian `customerRef` menjadi nama toko. Gunakan referensi toko pada konteks dan pertanyaan sebelum dikirim ke layanan AI.

Salin `.env.example` ke `.env`, lalu isi `AI_SERVICE_API_KEY` dan `LLM_API_KEY`. Pilih provider dan model di konfigurasi layanan.

| `LLM_PROVIDER` | Konfigurasi |
| --- | --- |
| `gemini` (default) | `LLM_MODEL` opsional. Instalasi lama dapat tetap memakai `GEMINI_API_KEY` dan `GEMINI_MODEL`. [Google AI Studio](https://ai.google.dev/gemini-api/docs/generate-content/text-generation) |
| `openai-compatible` | Isi `LLM_MODEL` dan `LLM_BASE_URL`, misalnya `https://api.openai.com/v1`. Provider dan model harus mendukung Chat Completions dengan respons JSON Schema. [Spesifikasi Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) |

### OpenRouter dengan model gratis

OpenRouter memakai format Chat Completions, jadi cukup dipilih lewat `openai-compatible`. Buat key di [openrouter.ai/keys](https://openrouter.ai/keys), lalu isi `.env`.

```text
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=nvidia/nemotron-3.5-super-vl:free
LLM_API_KEY=<key OpenRouter>
```

Chatbot memakai respons JSON Schema, sehingga model harus mendukung `structured_outputs`. Daftar model gratis yang mendukungnya bisa dicek lewat `https://openrouter.ai/api/v1/models`, dengan nama berakhiran `:free` dan `structured_outputs` di `supported_parameters`. Model gratis punya kuota kecil, kadang lambat (hasil uji 3 sampai 29 detik), dan nama modelnya bisa berubah. Cek lagi sebelum demo. Hasil uji ada di [docs/uji-chatbot.md](docs/uji-chatbot.md).

### Jawaban cadangan saat LLM gagal

Jika `CHAT_FALLBACK=true` dan LLM yang sudah dikonfigurasi membalas kuota habis (kode `15`) atau tidak tersedia (kode `14`), layanan menjawab langsung dari `context` dengan template, tanpa LLM. Jawaban cadangan mencakup stok per produk, produk di bawah stok minimum, ringkasan penjualan, dan daftar bon beserta totalnya. Setiap jawaban ditutup dengan catatan bahwa jawaban berasal dari data aplikasi. Pertanyaan yang tidak cocok dengan topik itu tetap menghasilkan kode `14` atau `15`. Konfigurasi LLM yang belum diisi dan error lain tidak ditutupi. Tanpa `CHAT_FALLBACK`, perilaku tetap sesuai kontrak.

Jalankan layanan dengan konfigurasi tersebut.

```powershell
uv run --locked --env-file .env uvicorn app.main:app --reload
```

Backend mengirim `Content-Type: application/json` dan `X-API-Key` dengan nilai `AI_SERVICE_API_KEY`. Di Swagger, masukkan key lewat **Authorize**. Provider dipilih di konfigurasi FastAPI, sehingga Full-Stack memakai endpoint dan format request yang sama.

| HTTP | `responseCode` | Kondisi |
| --- | --- | --- |
| 400 | `11` atau `12` | Field wajib kosong atau format request tidak valid |
| 401 | `16` | Key antar-layanan tidak valid |
| 415 | `12` | Content-Type harus JSON |
| 429 | `15` | Kuota LLM habis |
| 500 | `99` | Kesalahan internal layanan |
| 503 | `14` | LLM tidak tersedia atau timeout |

## RAG untuk dokumen panduan

RAG menambahkan referensi dokumen untuk pertanyaan prosedural yang dikenali, misalnya `Apa arti stok minimum?` atau `Bagaimana cara memeriksa bon?`. FastAPI memecah dokumen Markdown atau TXT, menyimpan embedding di ChromaDB lokal, lalu mencari hingga 10 kandidat. Reranker menggabungkan skor cosine dengan kecocokan istilah penting untuk memilih hingga tiga potongan. Sumber ditulis di akhir `data.answer` saat jawaban memakai dokumen. Pertanyaan tentang data aktual, misalnya `Berapa stok minimum produk ini?`, memakai `context` dari Next.js.

Kode ada di `app/rag/`.

- [Ingestion](app/rag/ingest.py) membaca dokumen dan membangun indeks.
- [Chunking](app/rag/chunking.py) memakai batas bagian Markdown, maksimum 1.200 karakter per potongan, dan overlap hingga 150 karakter.
- [Embedding](app/rag/embeddings.py) membuat vektor untuk dokumen dan pertanyaan.
- [Vector store](app/rag/vectorstore.py) mencari kandidat lewat cosine similarity di ChromaDB.
- [Reranker](app/rag/reranker.py) mengurutkan ulang kandidat secara lokal dengan skor kemiripan dan kecocokan kata.

1. Selesaikan konfigurasi LLM di atas. Isi `RAG_EMBEDDING_API_KEY` di `.env` dengan key Gemini untuk embedding. Jika key ini kosong, layanan memakai `GEMINI_API_KEY`, atau `LLM_API_KEY` saat provider generasinya Gemini.
2. Buat indeks dari [dokumen simulasi](knowledge/demo/panduan-simulasi.md) dengan perintah berikut. Dokumen ini hanya contoh. Untuk BYN, gunakan folder dokumen yang sudah disetujui dan pisahkan dari data transaksi atau kredensial.

```powershell
uv run --locked --env-file .env python -m app.rag.ingest --source knowledge/demo --index .rag/chroma-demo
```

3. Setel `RAG_INDEX_PATH=.rag/chroma-demo` di `.env`, lalu jalankan kembali FastAPI. Simpan folder indeks di volume persisten jika menjalankan FastAPI di host yang menghapus file saat restart. Untuk memperbarui dokumen, mencoba ulang build yang gagal, atau mengganti indeks Qdrant dari percobaan sebelumnya, buat indeks Chroma di folder baru. FastAPI hanya membuka indeks yang ditandai selesai oleh perintah ingestion.
4. Coba `POST /api/v1/chat` dengan pertanyaan `Apa arti stok minimum?`, `sessionId` UUID, dan `"context": {"stock": []}`. Jawaban dari dokumen demo seharusnya mencantumkan `Sumber: panduan-simulasi.md`.

Kosongkan `RAG_INDEX_PATH` untuk menjalankan chat tanpa RAG. Jika embedding gagal atau hasil pencarian kurang relevan, chat kembali memakai konteks dari Next.js. `RAG_SCORE_THRESHOLD` mengatur ambang cosine similarity dari 0 sampai 1 dengan nilai awal 0,70. Uji ambang itu pada pertanyaan dan dokumen tim sebelum demo. Teks yang diindeks dan pertanyaan pencarian dikirim ke provider embedding. [Gemini Embedding](https://ai.google.dev/gemini-api/docs/embeddings) · [ChromaDB](https://docs.trychroma.com/reference/python/client)

## Data, preprocessing, dan evaluasi model

Data penjualan BYN belum tersedia untuk pelatihan. Notebook tim memakai [CSV FMCG 2022–2024](https://github.com/Abhinav-sai-k/FMCG-Daily-Sales-Data/blob/main/FMCG_2022_2024.csv), lalu membentuk simulasi sesuai konteks wawancara. Preprocessing mencakup konversi tanggal, membuang nilai negatif, memilih kategori minuman, menyaring kondisi promo dan stok kosong, serta mengagregasi permintaan per SKU per minggu. Fitur pelatihan mencakup kalender, lag, dan rata-rata empat minggu.

Evaluasi ulang memakai model dan fitur dari notebook tim. Faktor skala dihitung dari minggu sebelum 7 Juli 2024. Untuk horizon dua minggu, pelatihan juga memakai jeda satu minggu sebelum periode uji. Masing-masing model diuji pada 200 observasi SKU-minggu dari 14 Juli sampai 29 Desember 2024. MAE dinyatakan dalam dus per SKU per minggu.

| Model | MAE 1 minggu | MAE 2 minggu |
| --- | ---: | ---: |
| Rata-rata historis empat minggu | 6,48 | 6,41 |
| Regresi Linear | 3,86 | 3,80 |
| XGBoost | 3,70 | 3,56 |
| Random Forest | 4,02 | 3,86 |

XGBoost unggul tipis pada data uji ulang. Regresi Linear dipilih tim sebagai model awal MVP karena lebih sederhana, dan selisih MAE pada simulasi kurang dari seperempat dus. Akurasi pada transaksi BYN masih perlu diuji. Pelatihan dan evaluasi memakai [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), dan [XGBoost](https://xgboost.readthedocs.io/). Layanan memakai [FastAPI](https://fastapi.tiangolo.com/) dan [Google Gen AI SDK](https://github.com/googleapis/python-genai).

## Pengujian

```powershell
uv run --locked ruff check app tests
uv run --locked ruff format --check app tests
uv run --locked python -m unittest discover -s tests -v
```

GitHub Actions menjalankan pemeriksaan tersebut dan membangun image Docker pada push dan pull request. Tes di CI dijalankan dengan coverage.py. Laporan coverage tampil di ringkasan job dan diunggah ke [Codecov](https://app.codecov.io/gh/Capstone-HarmoniX/byn-ai-service) dengan OIDC dari GitHub Actions, jadi repo tidak perlu menyimpan `CODECOV_TOKEN`. Upload hanya berhasil jika Codecov GitHub App terpasang untuk repo ini. Status Codecov bersifat informasi dan tidak menggagalkan PR. Untuk melihat coverage di lokal:

```powershell
uv run --locked coverage run -m unittest discover -s tests
uv run --locked coverage report
```

Pengujian RAG membuka ulang indeks ChromaDB lokal dan menjalankan endpoint chat dengan embedding serta respons LLM simulasi. Panggilan langsung memerlukan API key provider.

## Prediksi kebutuhan stok

Endpoint `POST /api/v1/predict/stock` mengikuti bagian 4.2 kontrak. Backend Next.js mengirim `horizonDays` (1–30) dan hingga 50 produk. Setiap produk membawa stok saat ini, stok minimum, dan riwayat penjualan harian dengan satu entri per tanggal. Tanggal yang muncul dua kali ditolak dengan kode `12`. Layanan AI tidak membaca database.

Sementara model dari tim DS belum dipasang, endpoint memakai baseline `baseline_moving_average`. Baseline menghitung rata-rata dus terjual per hari kalender dalam 28 hari terakhir riwayat, dikali `horizonDays`, lalu dibulatkan ke atas. Hari tanpa entri dihitung sebagai nol penjualan. Rumus restock dan status mengikuti usulan kontrak.

- `recommendedRestockDus = max(0, predictedDemandDus + minStockDus − currentStockDus)`
- `kritis` jika stok di bawah stok minimum, `menipis` jika stok di bawah kebutuhan ditambah stok minimum, selain itu `aman`.

| HTTP | `responseCode` | Kondisi |
| --- | --- | --- |
| 400 | `11` atau `12` | Field wajib kosong atau format request tidak valid |
| 400 | `13` | Ada produk dengan riwayat kurang dari 14 entri |
| 401 | `16` | Key antar-layanan tidak valid |
| 415 | `12` | Content-Type harus JSON |
| 500 | `99` | Kesalahan internal layanan |

`modelLoaded` di health bernilai `true` jika model dari tim DS berhasil dimuat dari `models/stock_forecast/`. Selama folder itu belum berisi `model.joblib`, atau file gagal dimuat, endpoint memakai baseline dan `modelName` di respons bernilai `baseline_moving_average`. Model mingguan hanya dipakai jika riwayat setiap produk mencakup minimal 28 hari. Format file, fitur yang dihitung, dan tes golden dijelaskan di [README paket model](models/stock_forecast/README.md). Kontrak request dan respons tidak berubah saat model diganti, sehingga backend Next.js tidak perlu diubah.

Langkah memasang atau memperbarui model:

1. Tim DS mengirim `model.joblib`, `metadata.json`, dan `golden.json` lewat pull request ke `models/stock_forecast/`. Naikkan `modelVersion` setiap kali model dilatih ulang.
2. Samakan versi scikit-learn di `pyproject.toml` dengan `sklearnVersion` di metadata, lalu jalankan `uv lock`.
3. CI menjalankan tes golden dan membandingkan hasil API dengan angka dari notebook. Merge setelah CI lulus.
4. Setelah deploy, cek `/api/v1/health` bernilai `modelLoaded: true`. Log setiap request mencatat model, versi, jumlah produk, horizon, dan durasi, tanpa data toko.

Untuk kembali ke model sebelumnya, revert pull request model tersebut lalu deploy ulang. `MODEL_DIR` di `.env` bisa diisi untuk memakai folder model lain.

## Deploy

[Dockerfile](Dockerfile) menjalankan layanan dengan uvicorn di port `PORT` (default 8000) sebagai pengguna non-root. CI membangun image dan memeriksa `/api/v1/health`.

```powershell
docker build -t byn-ai-service .
docker run --rm -p 8000:8000 --env-file .env byn-ai-service
```

Untuk Render, buat Blueprint dari repo ini. [render.yaml](render.yaml) memakai Dockerfile, health check `/api/v1/health`, OpenRouter dengan model gratis, dan `CHAT_FALLBACK=true`. Saat setup, Render hanya meminta `AI_SERVICE_API_KEY` dan `LLM_API_KEY`. Tempel key langsung di dashboard Render, jangan lewat chat atau commit. Isi `AI_SERVICE_URL` di Vercel dengan URL Render dan `AI_SERVICE_API_KEY` dengan nilai yang sama. Paket gratis Render tidur saat tidak dipakai, jadi buka `/api/v1/health` beberapa menit sebelum demo. Indeks RAG di `.rag/` tidak ikut ke image, jadi biarkan `RAG_INDEX_PATH` kosong kecuali indeks dibangun di disk persisten. [Render Blueprint](https://render.com/docs/blueprint-spec)

Jika hosting belum siap, jalankan uvicorn di laptop dan buka akses dengan `cloudflared tunnel --url http://localhost:8000`, lalu pakai URL yang muncul sebagai `AI_SERVICE_URL`.
