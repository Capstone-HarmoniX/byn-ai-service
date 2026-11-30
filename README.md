# BYN AI Service

Layanan FastAPI untuk integrasi fitur AI BYN Jaya Perkasa Grosir dengan backend aplikasi.

BYN mencatat penjualan, stok, dan bon toko secara manual. AI Business Assistant menjawab pertanyaan pemilik tentang data tersebut berdasarkan konteks yang dikirim backend Next.js, sesuai bagian 4.1 dan 4.3 kontrak A26-CS018 v1.2.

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

GitHub Actions menjalankan tiga pemeriksaan tersebut pada push dan pull request. Pengujian memakai transport LLM simulasi. Panggilan langsung memerlukan API key provider.

## Integrasi prediksi

`modelLoaded` bernilai `false` sampai model prediksi diintegrasikan. Endpoint `POST /api/v1/predict/stock` bergantung pada artefak DS dan kesepakatan tentang horizon serta cakupan riwayat. Notebook memprediksi per minggu dan membutuhkan empat observasi mingguan, sedangkan draf kontrak menyebut horizon 1–30 hari dan minimal 14 entri transaksi.
