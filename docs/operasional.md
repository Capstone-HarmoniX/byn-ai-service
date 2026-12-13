# Menjalankan dan mengelola BYN AI Service

[Mulai cepat](../README.md#mulai-cepat) · [Konfigurasi](#konfigurasi) · [Indeks RAG](#membuat-indeks-lokal) · [Pengujian](#pengujian-dan-ci) · [Deploy](#deploy) · [Pemecahan masalah](#pemecahan-masalah)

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

Chatbot memakai respons JSON Schema, jadi model harus mendukung `structured_outputs`. Cek daftarnya di `https://openrouter.ai/api/v1/models`: pilih nama berakhiran `:free` dengan `structured_outputs` di `supported_parameters`. Kuota, latensi, dan daftar model gratis bergantung pada provider. [Catatan uji OpenRouter](uji-chatbot.md) mencatat model dan latensi saat pengujian.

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
- Jika semua provider gagal, layanan mengikuti [aturan jawaban cadangan](api.md#jawaban-cadangan-saat-llm-gagal).

## RAG untuk dokumen panduan

RAG menambahkan rujukan dokumen untuk pertanyaan prosedural, misalnya `Apa arti stok minimum?` atau `Bagaimana cara memeriksa bon?`. Pertanyaan tentang data aktual, misalnya `Berapa stok minimum produk ini?`, tetap memakai `context` dari Next.js.

Dokumen Markdown atau TXT dipecah per judul dan disimpan sebagai embedding di ChromaDB. Untuk pertanyaan prosedur atau kebijakan seperti “Berapa lama tempo pembayaran bon?”, layanan mencari hingga 10 kandidat, menyaringnya berdasarkan ambang cosine, lalu mengurutkan maksimal tiga hasil. Pemeringkatan menggabungkan kemiripan cosine dan kecocokan judul FAQ. Embedding Gemini juga memberi bobot pada kecocokan kata di isi dokumen. Layanan mencantumkan `Sumber: ...` pada jawaban dengan referensi panduan dan memakai teks potongan untuk jawaban yang didukung referensi, termasuk saat LLM menolak atau memberi referensi yang tidak valid.

| Modul | Fungsi |
| --- | --- |
| [`ingest.py`](../app/rag/ingest.py) | Membaca dokumen dan membangun indeks |
| [`chunking.py`](../app/rag/chunking.py) | Memecah per judul, maksimum 1.200 karakter per potongan, overlap hingga 150 |
| [`embeddings.py`](../app/rag/embeddings.py) | Membuat vektor untuk dokumen dan pertanyaan, lewat Gemini atau model lokal |
| [`vectorstore.py`](../app/rag/vectorstore.py) | Pencarian cosine similarity di ChromaDB |
| [`reranker.py`](../app/rag/reranker.py) | Mengurutkan ulang kandidat secara lokal |

### Membuat indeks lokal

1. Isi `RAG_EMBEDDING_PROVIDER=local` di `.env`. Pada penggunaan pertama, layanan mengunduh model `intfloat/multilingual-e5-small` ke cache Hugging Face. Untuk embedding Gemini, gunakan `RAG_EMBEDDING_PROVIDER=gemini` dan kunci sesuai [konfigurasi](#konfigurasi).
2. Bangun indeks dari [tujuh panduan BYN](../knowledge/byn/) di direktori baru.

   ```powershell
   uv run --locked --env-file .env python -m app.rag.ingest --source knowledge/byn --index .rag/byn
   ```

3. Isi `RAG_INDEX_PATH=.rag/byn` di `.env` dan mulai ulang FastAPI. Gunakan provider embedding yang sama saat membangun dan membuka indeks. Saat panduan berubah, buat indeks di direktori baru lalu perbarui path.
4. Pada contoh chat, gunakan pertanyaan “Berapa lama tempo pembayaran bon?” dengan `"context": {"stock": []}` dan UUID sesi yang valid. Periksa apakah jawaban menyertakan `Sumber: kebijakan-bisnis.md`.

**Aliran data.** Embedding lokal berjalan di layanan dengan ONNX Runtime dan SentencePiece. Jika memakai embedding Gemini, teks dokumen dan pertanyaan pencarian dikirim ke Google. Pada kedua konfigurasi, provider pembuat jawaban dapat menerima potongan panduan yang ditemukan. Ikuti [panduan penulisan dokumen](panduan-dokumen-rag.md) sebelum menambah materi.

## Pengujian dan CI

```powershell
uv run --locked ruff check app tests evaluate_chat.py
uv run --locked ruff format --check app tests evaluate_chat.py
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

Jalankan [skrip evaluasi](../evaluate_chat.py) dari direktori utama repo. Skrip membangun indeks sementara dan mencetak laporan JSON. Setelah model embedding tersedia di cache, evaluasi bisa berjalan dengan `HF_HUB_OFFLINE=1`.

```powershell
uv run --locked python evaluate_chat.py
```

Lihat [perbandingan konfigurasi dan hasil evaluasi](../README.md#pencarian-panduan).

## Deploy

[Dockerfile](../Dockerfile) menjalankan uvicorn di port `PORT` (default 8000) sebagai pengguna non-root.

```powershell
docker build -t byn-ai-service .
docker run --rm -p 8000:8000 --env-file .env byn-ai-service
```

### Render

1. Di Render pilih **New → Blueprint** dan hubungkan repo ini. [render.yaml](../render.yaml) memakai Dockerfile, health check `/api/v1/health`, OpenRouter dengan model gratis, dan `CHAT_FALLBACK=true`.
2. Isi dua nilai rahasia di dashboard: `AI_SERVICE_API_KEY` dan `LLM_API_KEY`. Jangan kirim key lewat chat atau commit.
3. Setelah online, buka `/api/v1/health` dan pastikan `llmConfigured` bernilai `true`.
4. Di lingkungan backend Next.js, isi `AI_SERVICE_URL` dengan URL Render dan `AI_SERVICE_API_KEY` dengan nilai yang sama, lalu deploy ulang.

Paket gratis Render tidur saat tidak dipakai, sehingga request pertama bisa lambat dan melewati timeout backend (15 detik untuk prediksi, 30 detik untuk chat). Buka `/api/v1/health` beberapa menit sebelum demo. Image Docker membuat indeks RAG dari `knowledge/byn/` dengan embedding lokal saat build. Pencarian dokumen berjalan tanpa key embedding atau disk persisten. Dokumen baru di `knowledge/byn/` baru terpakai setelah deploy ulang. Isi `RAG_INDEX_PATH` dengan nilai kosong untuk mematikan RAG. [Render Blueprint](https://render.com/docs/blueprint-spec)

### Verifikasi dari backend

1. Jika memakai image Docker bawaan, hapus baris kosong `RAG_INDEX_PATH=` dan `RAG_EMBEDDING_PROVIDER=` dari file env lama agar default image berlaku. Samakan `AI_SERVICE_API_KEY` dengan backend dan arahkan `AI_SERVICE_URL` backend ke alamat dasar layanan.
2. Dari jaringan backend, cek `GET /api/v1/health`. Harapkan `modelLoaded`, `llmConfigured`, dan `ragLoaded` bernilai `true` dan `embeddingProvider` bernilai `local` jika memakai image bawaan dan konfigurasi LLM sudah diisi. Status konfigurasi LLM tidak memeriksa kuota atau validitas key.
3. Dari web, tanyakan stok satu produk dan cocokkan dengan database. Ubah stok lewat transaksi uji dan ulangi pertanyaan. Tanyakan juga “Berapa lama tempo pembayaran bon?” dan periksa sumber `kebijakan-bisnis.md`.
4. Cek log pemuatan model dan indeks serta log kegagalan provider. `chat mode`, `duration_ms`, dan `rag hits` membantu membedakan jawaban dari konteks dan panduan.

## Pemecahan masalah

| Gejala | Penyebab umum | Solusi |
| --- | --- | --- |
| Chat membalas 503 kode `14` | LLM belum dikonfigurasi, key salah, atau provider timeout | Cek `llmConfigured`, konfigurasi provider, dan error percobaan provider di log. |
| Chat membalas 429 kode `15` | Kuota model gratis habis | Tunggu, ganti model, atau aktifkan `CHAT_FALLBACK=true`. |
| Chat lambat lebih dari 20 detik | Model gratis sibuk | Coba model lain. Batas backend 30 detik. |
| 401 kode `16` | `X-API-Key` tidak sama dengan `AI_SERVICE_API_KEY` | Samakan nilai di layanan ini dan di backend. |
| 400 kode `12` pada chat | Field di luar kontrak, atau `stockDus` negatif | Kirim hanya field kontrak dan nilai bukan negatif. |
| Prediksi 400 kode `13` | Ada produk dengan riwayat kurang dari 14 entri | Backend sebaiknya menyaring produk tersebut sebelum memanggil. |
| `modelLoaded` tetap `false` | `model.joblib` belum ada atau gagal dimuat | Lihat log saat start, lalu cek [panduan paket model](../models/stock_forecast/README.md). |
| RAG tidak memberi sumber | `RAG_INDEX_PATH` kosong, indeks belum selesai, atau pertanyaan tidak berpola prosedural | Buat indeks di folder baru dan awali pertanyaan dengan "Apa arti…" atau "Bagaimana cara…". |

## Struktur repo

```text
app/
├── main.py             # aplikasi FastAPI, health, penanganan error, logging
├── contracts.py        # amplop respons, ContractError, cek X-API-Key
├── chat.py             # POST /api/v1/chat
├── chat_models.py      # model request dan respons chat
├── llm.py              # pemilihan provider, prompt, pemanggilan LLM
├── gemini.py           # klien Gemini
├── fallback.py         # verifikasi fakta dan jawaban cadangan
├── predict.py          # prediksi harian, baseline, dan prediksi mingguan
├── dashboard.py        # template dashboard v2
├── forecast_model.py   # pemuat model joblib dan fitur mingguan
└── rag/                # chunking, embedding, ChromaDB, reranker, ingest
knowledge/byn/          # dokumen panduan yang diindeks saat build Docker
knowledge/demo/         # dokumen contoh untuk uji lokal
models/stock_forecast/  # tempat model dari tim DS (lihat README di dalamnya)
docs/                   # panduan integrasi, dokumen RAG, dan hasil uji
evaluate_chat.py        # evaluasi pencarian dan jawaban chatbot
tests/                  # tes unittest
Dockerfile, render.yaml # deploy
```
