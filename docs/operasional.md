# Menjalankan dan mengelola BYN AI Service

[Mulai cepat](../README.md#mulai-cepat) · [Konfigurasi](#konfigurasi) · [Indeks RAG](#membuat-indeks-lokal) · [Pengujian](#pengujian-dan-ci) · [Deploy](#deploy) · [Pemecahan masalah](#pemecahan-masalah)

## Konfigurasi

Semua konfigurasi lewat environment variable. `.env` sudah ada di `.gitignore`, jadi jangan commit key.

| Variabel | Wajib | Fungsi |
| --- | --- | --- |
| `APP_ENV` | Untuk deploy | `development` (default dari source), `demo`, atau `production` (default image Docker). Lihat [konfigurasi production](#konfigurasi-production). |
| `ENABLE_DOCS` | Tidak | `true` atau `false` untuk membuka atau menutup Swagger. Kosong berarti mengikuti `APP_ENV`. |
| `AI_SERVICE_API_KEY` | Ya | Key antar-layanan. Backend mengirimnya di header `X-API-Key`. |
| `AI_SERVICE_PREVIOUS_KEY` | Tidak | Key lama yang masih diterima selama rotasi. |
| `ALLOWED_UPSTREAM_HOSTS` | Di production | Hostname LLM dan Supabase yang boleh dihubungi, dipisahkan koma. |
| `API_RPM`, `API_CONCURRENCY` | Tidak | Batas request per menit per IP (default 60, nonaktif di development) dan request bersamaan per worker (default 16). |
| `LLM_PROVIDER` | Tidak | `gemini` (default), `openai`, `anthropic`, `openrouter`, `openai-compatible`, atau `local`. |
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
| `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` | Untuk dashboard v1 | Dipakai untuk memverifikasi Bearer JWT melalui Supabase Auth. |
| `DASHBOARD_USER_IDS` | Untuk dashboard v1 | UUID pengguna Supabase yang boleh membuka dashboard, dipisahkan koma. Kosong berarti menolak semua akun di demo dan production. |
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
| `local` | Tanpa key, model, dan URL. Memakai container `byn-llm` di server yang sama. Lihat [Model lokal sebagai cadangan](#model-lokal-sebagai-cadangan). |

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

### Model lokal sebagai cadangan

Provider `local` memakai [Qwen2.5 0.5B hasil fine-tuning](../training/llm/README.md) di VPS yang sama. Model ini selalu dicoba paling akhir pada kedua strategi.

1. Letakkan `byn-qwen-0.5b-q8.gguf` di `~/byn-model`, lalu jalankan `bash scripts/run_llm.sh`. Skrip memeriksa hash file, menyalakan container `byn-llm`, dan menghubungkannya dengan `byn-ai` lewat jaringan Docker `byn-net`.
2. Tambahkan ke `.env` pada nomor fallback yang masih kosong:

   ```env
   LLM_FALLBACK_2_PROVIDER=local
   ```

3. Jalankan `bash scripts/deploy.sh` agar konfigurasi baru terbaca.

- Key, model, URL, dan `ALLOWED_UPSTREAM_HOSTS` tidak perlu diisi. Alamatnya tetap dan port model tidak dibuka di host.
- Sediakan sekitar 660 MB RAM. Container dibatasi 850 MB.
- Di VPS 2 core, jawaban membutuhkan 7 sampai 21 detik. Jika LLM sebelumnya gagal karena timeout, sisa waktu dari batas 25 detik bisa tidak cukup.
- Model menangani satu pertanyaan pada satu waktu. Pertanyaan lain menunggu giliran.
- Untuk mematikan, hapus `LLM_FALLBACK_2_PROVIDER`, deploy ulang, lalu hentikan container `byn-llm`.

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
uv run --locked ruff check app tests training evaluate_chat.py
uv run --locked ruff format --check app tests training evaluate_chat.py
uv run --locked python -m unittest discover -s tests -v
```

Coverage di lokal:

```powershell
uv run --locked coverage run -m unittest discover -s tests
uv run --locked coverage report
```

GitHub Actions menjalankan ruff, evaluasi offline, tes dengan coverage, dan build image Docker pada push dan pull request. Job Docker juga memeriksa status layanan dan akses Swagger di container demo dan production. Laporan coverage tampil di ringkasan job dan diunggah oleh job terpisah ke [Codecov](https://app.codecov.io/gh/Capstone-HarmoniX/byn-ai-service) lewat OIDC, jadi repo tidak menyimpan `CODECOV_TOKEN`. Upload berhasil jika Codecov GitHub App terpasang untuk repo ini. Status Codecov bersifat informasi dan tidak menggagalkan PR.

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
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -e APP_ENV=demo -e ENABLE_DOCS=true byn-ai-service
```

### Konfigurasi production

| Mode | Swagger, ReDoc dan OpenAPI | Status detail | Model prediksi saat startup |
| --- | --- | --- | --- |
| `development` (default dari source) | Aktif | Publik | Baseline jika model gagal dimuat |
| `demo` (Blueprint Render Asah) | Aktif | Publik | Wajib cocok dengan SHA-256 di repo |
| `production` (default image Docker) | Nonaktif | Wajib `X-API-Key` | Wajib cocok dengan SHA-256 di repo |

1. Tetapkan `APP_ENV=production` secara eksplisit di platform. File `.env.example` memakai development dan dapat menimpa default Docker. Biarkan `ENABLE_DOCS` kosong untuk mengikuti mode, atau isi `false`. Nilai `true` memublikasikan `/docs`, `/redoc`, dan `/openapi.json`. Autentikasi endpoint bisnis tetap berlaku. Lihat [Conditional OpenAPI FastAPI](https://fastapi.tiangolo.com/how-to/conditional-openapi/).
2. Simpan `AI_SERVICE_API_KEY` acak di secret manager backend dan layanan AI. Gunakan minimal 32 karakter dengan setidaknya 8 karakter berbeda. Pisahkan key demo dan production. Untuk rotasi terencana, pasang key lama di `AI_SERVICE_PREVIOUS_KEY` bersamaan dengan key baru, deploy, pindahkan backend, lalu hapus key lama dan deploy ulang. Jika key bocor, cabut segera tanpa masa transisi. Jangan kirim key production ke browser atau memasukkannya di Swagger publik.
3. Isi `ALLOWED_UPSTREAM_HOSTS` dengan hostname persis, dipisahkan koma, tanpa skema atau path. Misalnya `openrouter.ai,generativelanguage.googleapis.com` jika menggunakan keduanya. Sertakan setiap fallback, Gemini untuk embedding eksternal, dan hostname proyek Supabase bila aktif. Gunakan HTTPS port 443. Layanan menolak tujuan aktif di luar daftar saat startup. Batasi juga koneksi keluar di jaringan.
4. Gunakan `RAG_EMBEDDING_PROVIDER=local` dan `RAG_INDEX_PATH=/app/.rag/byn` untuk indeks Docker. Tinjau dokumen sebelum build. LLM tetap menerima konteks bisnis, pertanyaan dan kutipan. Layanan membuang session ID dan ID produk stok serta menyamarkan pola email dan nomor ponsel Indonesia yang dikenali. Gunakan kode toko anonim dan minimalkan data dari backend. Batasi akses ke log dan periksa kebijakan retensi setiap provider.
5. Untuk dashboard, isi `DASHBOARD_USER_IDS` dengan UUID Supabase dipisahkan koma. Daftar kosong menolak semua akun. Terapkan otorisasi per toko di adapter dan database sebelum memakai data nyata. Delapan GET masih mengembalikan 501 bagi akun yang diizinkan sampai adapter tersedia.
6. Periksa asal model DS dan hasil tes golden sebelum memperbarui `MODEL_HASH` dan `METADATA_HASH` di [forecast_model.py](../app/forecast_model.py). Hitung SHA-256 atas file model asli dan metadata dengan akhir baris LF. Pertahankan file model hanya-baca. Perbarui digest base image Docker saat mengadopsi patch baru.
7. Pasang TLS, batas body, kuota per pengguna dan batas biaya LLM di gateway atau backend. `API_RPM=60` memberi kuota per IP per worker dengan isi ulang bertahap. `API_CONCURRENCY=16` membatasi request aktif per worker. IP backend bersama juga berbagi kuota. Hanya percayai proxy yang dikelola. Sesuaikan batas melalui uji beban dan pantau 429 serta 5xx. `/health` tetap tersedia untuk probe dan tidak menguji kredensial maupun kuota provider.

### VPS dengan Docker

Image Docker berjalan sebagai `production` jika `APP_ENV` kosong. Pada mode ini layanan memeriksa konfigurasi saat start dan langsung berhenti jika ada yang kurang, sehingga semua endpoint, termasuk prediksi, tidak bisa dipanggil. Isi `.env` di VPS minimal seperti ini:

```env
APP_ENV=production
# Isi true hanya jika tim butuh Swagger (/docs) di VPS
ENABLE_DOCS=
AI_SERVICE_API_KEY=<hasil openssl rand -hex 32>
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=<model OpenRouter>
LLM_API_KEY=<key OpenRouter>
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_PUBLISHABLE_KEY=<publishable key>
ALLOWED_UPSTREAM_HOSTS=openrouter.ai,<project-ref>.supabase.co
DASHBOARD_USER_IDS=<uuid user owner>
```

Layanan AI tidak membaca database. Jangan salin `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_JWT_SECRET`, atau `DATABASE_URL` dari env Next.js.

```bash
docker build -t byn-ai-service .
docker rm -f byn-ai
docker run -d --name byn-ai --restart unless-stopped -p 127.0.0.1:8000:8000 --env-file .env byn-ai-service
docker logs --tail 20 byn-ai
curl -H "X-API-Key: <key>" http://127.0.0.1:8000/api/v1/health
```

`-p 127.0.0.1:8000:8000` hanya menerima koneksi dari VPS itu sendiri. Gunakan reverse proxy dengan TLS, atau `-p 8000:8000` jika backend memanggil langsung dari luar VPS.

### Deploy otomatis ke VPS

Setelah push ke `main` lolos job `checks` dan `docker`, job `deploy` di [ci.yml](../.github/workflows/ci.yml) menjalankan [deploy.sh](../scripts/deploy.sh) di VPS lewat SSH. Job ini dilewati sampai variabel `VPS_DEPLOY_ENABLED` bernilai `true`.

Skrip mengambil `main` terbaru, membangun image, mengganti container, lalu memeriksa `/health`. Tag `latest` hanya berpindah jika pemeriksaan berhasil. Jika gagal, skrip menjalankan kembali image `latest` dan job ditandai gagal. Layanan terputus sebentar saat container diganti.

Siapkan sekali:

1. Di VPS, pastikan repo berupa clone Git yang bisa menjalankan `git fetch` tanpa password, `.env` ada di folder utama repo, dan pengguna SSH bisa menjalankan `docker`. Ambil `main` terbaru, lalu uji dengan `bash scripts/deploy.sh`.
2. Buat pasangan key SSH khusus deploy. Tambahkan public key ke `~/.ssh/authorized_keys` di VPS dengan perintah yang dibatasi:

   ```text
   restrict,command="bash /path/ke/byn-ai-service/scripts/deploy.sh" ssh-ed25519 AAAA... deploy
   ```

3. Di GitHub, buka **Settings → Secrets and variables → Actions**, lalu isi secret berikut.

   | Secret | Isi |
   | --- | --- |
   | `VPS_HOST` | Alamat VPS |
   | `VPS_USER` | Pengguna SSH |
   | `VPS_PORT` | Port SSH, opsional, default 22 |
   | `VPS_SSH_KEY` | Private key khusus deploy |
   | `VPS_KNOWN_HOSTS` | Hasil `ssh-keyscan -p <port> <host>` setelah fingerprint dicocokkan dengan VPS |

4. Tambahkan variabel repo `VPS_DEPLOY_ENABLED` dengan nilai `true`.

Skrip mempertahankan jaringan Docker dan pemetaan port container yang sedang berjalan. Untuk mengubahnya, jalankan manual sekali, misalnya `PUBLISH=8000:8000 bash scripts/deploy.sh`.

### Render

Untuk demo Asah, gunakan data sintetis dan key khusus demo. Pada layanan yang sudah ada, cek `APP_ENV=demo`, `ENABLE_DOCS=true`, dan health check `/health` di Render, lalu deploy ulang dan buka `/docs`.

1. Di Render pilih **New → Blueprint** dan hubungkan repo ini. [render.yaml](../render.yaml) memakai Dockerfile, health check `/health`, OpenRouter dengan model gratis, dan `CHAT_FALLBACK=true`.
2. Isi dua nilai rahasia di dashboard: `AI_SERVICE_API_KEY` dan `LLM_API_KEY`. Jangan kirim key lewat chat atau commit.
3. Setelah online, buka `/api/v1/health` dan pastikan `llmConfigured` bernilai `true`.
4. Di lingkungan backend Next.js, isi `AI_SERVICE_URL` dengan URL Render dan `AI_SERVICE_API_KEY` dengan nilai yang sama, lalu deploy ulang.

Paket gratis Render tidur saat tidak dipakai, sehingga request pertama bisa lambat dan melewati timeout backend (15 detik untuk prediksi, 30 detik untuk chat). Buka `/api/v1/health` beberapa menit sebelum demo. Image Docker membuat indeks RAG dari `knowledge/byn/` dengan embedding lokal saat build. Pencarian dokumen berjalan tanpa key embedding atau disk persisten. Dokumen baru di `knowledge/byn/` baru terpakai setelah deploy ulang. Isi `RAG_INDEX_PATH` dengan nilai kosong untuk mematikan RAG. [Render Blueprint](https://render.com/docs/blueprint-spec)

### Verifikasi dari backend

1. Jika memakai image Docker bawaan, hapus baris kosong `RAG_INDEX_PATH=` dan `RAG_EMBEDDING_PROVIDER=` dari file env lama agar default image berlaku. Samakan `AI_SERVICE_API_KEY` dengan backend dan arahkan `AI_SERVICE_URL` backend ke alamat dasar layanan.
2. Dari jaringan backend, cek `GET /api/v1/health` dengan `X-API-Key` di production. Harapkan `modelLoaded`, `llmConfigured`, dan `ragLoaded` bernilai `true` dan `embeddingProvider` bernilai `local` jika memakai image bawaan dan konfigurasi LLM sudah diisi. Status konfigurasi LLM tidak memeriksa kuota atau validitas key.
3. Dari web, tanyakan stok satu produk dan cocokkan dengan database. Ubah stok lewat transaksi uji dan ulangi pertanyaan. Tanyakan juga “Berapa lama tempo pembayaran bon?” dan periksa sumber `kebijakan-bisnis.md`.
4. Cek log pemuatan model dan indeks serta log kegagalan provider. `chat mode`, `duration_ms`, dan `rag hits` membantu membedakan jawaban dari konteks dan panduan.

## Pemecahan masalah

| Gejala | Penyebab umum | Solusi |
| --- | --- | --- |
| Container berhenti saat start, semua endpoint tidak bisa dipanggil | Di mode production, `AI_SERVICE_API_KEY` kurang dari 32 karakter atau host upstream belum ada di `ALLOWED_UPSTREAM_HOSTS` | Jalankan `docker logs byn-ai`. Pesan error menyebut key atau hostname yang perlu ditambahkan. Lihat [VPS dengan Docker](#vps-dengan-docker). |
| `/docs` membalas 404 | Mode production mematikan Swagger | Isi `ENABLE_DOCS=true` atau gunakan `APP_ENV=demo`. |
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
├── security.py         # mode, batas request, pemeriksaan konfigurasi
├── gemini.py           # klien Gemini
├── fallback.py         # verifikasi fakta dan jawaban cadangan
├── predict.py          # prediksi harian, baseline, dan prediksi mingguan
├── dashboard.py        # template dashboard v1
├── dashboard_models.py # kontrak data dashboard v1
├── forecast_model.py   # pemuat model joblib dan fitur mingguan
├── intent_model.py     # klasifikasi pertanyaan dan alurnya
├── index_knowledge.py  # perintah lama untuk membuat indeks RAG
└── rag/                # chunking, embedding, ChromaDB, reranker, ingest
knowledge/byn/          # dokumen panduan yang diindeks saat build Docker
knowledge/demo/         # dokumen contoh untuk uji lokal
models/stock_forecast/  # tempat model dari tim DS (lihat README di dalamnya)
models/intent/          # model klasifikasi pertanyaan dan skornya
data/                   # data latih, uji, dan benchmark model prediksi
docs/                   # panduan integrasi, dokumen RAG, dan hasil uji
training/intent/        # data dan skrip pelatihan model klasifikasi
training/llm/           # dataset dan notebook fine-tuning Qwen
scripts/deploy.sh       # deploy ke VPS dengan rollback
scripts/run_llm.sh      # menjalankan model bahasa lokal di VPS
evaluate_chat.py        # evaluasi pencarian dan jawaban chatbot
tests/                  # tes unittest
Dockerfile, render.yaml # deploy
```
