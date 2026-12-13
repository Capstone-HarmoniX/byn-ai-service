# BYN AI Service

**Asah 2026 · Tim A26-CS018 · Gen AI**

BYN Jaya Perkasa Grosir menjual minuman per dus kepada toko Madura dan agen. Layanan FastAPI ini membantu pemilik menentukan jumlah pesanan ulang dan memeriksa stok, penjualan, serta bon dari aplikasi BYN.

[Mulai cepat](#mulai-cepat) · [Contoh API](docs/api.md) · [Evaluasi](#evaluasi) · [Integrasi web](docs/integrasi-ml-ai.md) · [Deploy](docs/operasional.md#deploy)

## Cara kerja

![Next.js mengambil data bisnis dan memanggil FastAPI untuk prediksi stok atau chat dengan panduan BYN](docs/arsitektur-byn.png)

| Pertanyaan pemilik | Cara layanan menjawab |
| --- | --- |
| Berapa dus yang perlu dipesan minggu depan? | Model memperkirakan permintaan. Layanan menambahkan stok minimum, mengurangi stok tersedia, dan membatasi saran pemesanan paling rendah nol dus. |
| Toko mana yang masih punya bon? | Asisten menggunakan saldo dan tanggal bon dari Next.js. Backend mengganti kode toko dalam jawaban dengan nama toko. |
| Bagaimana cara mencatat pelunasan? | Sistem RAG mencari panduan BYN di ChromaDB. Asisten mengutip bagian yang relevan dan mencantumkan sumbernya. |

## Mulai cepat

Jalankan dari direktori utama repo dengan Python 3.11+ dan [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Isi `AI_SERVICE_API_KEY` di `.env` untuk mencoba prediksi. Untuk chat dengan Gemini, tambahkan `LLM_PROVIDER=gemini` dan `LLM_API_KEY`. Untuk pencarian panduan, ikuti [cara membuat indeks lokal](docs/operasional.md#membuat-indeks-lokal).

```powershell
uv run --locked --env-file .env uvicorn app.main:app --reload
```

**Demo Asah** memakai `APP_ENV=demo` dan `ENABLE_DOCS=true` di Render. Gunakan key khusus demo dan data sintetis. Untuk deploy dengan data bisnis, ikuti [konfigurasi production](docs/operasional.md#konfigurasi-production).

Buka [status layanan](http://127.0.0.1:8000/api/v1/health), lalu pilih **Authorize** di [Swagger UI](http://127.0.0.1:8000/docs) dan masukkan `AI_SERVICE_API_KEY`. Coba salah satu contoh berikut.

| Endpoint | Contoh permintaan |
| --- | --- |
| `POST /api/v1/chat` | [Memeriksa bon dua toko](docs/api.md#contoh-pertanyaan-tentang-bon) |
| `POST /api/v1/predict/stock` | [Menghitung kebutuhan tujuh hari](docs/api.md#contoh-prediksi-tujuh-hari) |
| `POST /api/v1/predict/stock/weekly` | [Memprediksi permintaan dari empat minggu riwayat](docs/integrasi-ml-ai.md#integrasi-dashboard-v2) |

## Evaluasi

### Prediksi stok

Tim Data Science menyiapkan simulasi delapan SKU dari data FMCG. Saat memproses riwayat harian, layanan memvalidasi tanggal dan kuantitas, menjumlahkan penjualan dalam empat blok tujuh hari, lalu membentuk fitur rasio dan kalender. Hari tanpa entri dihitung nol dus. [Detail fitur dan horizon](models/stock_forecast/README.md)

Dalam [eksperimen awal](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/6a43548667f2dd2083ac04e618ebe03f3c7f2a1c/README.md#data-preprocessing-dan-evaluasi-model), tim membandingkan empat model pada 200 observasi SKU-minggu selama 14 Juli–29 Desember 2024. MAE mengukur rata-rata kesalahan absolut dalam dus per SKU per minggu. Semakin kecil nilainya, semakin dekat prediksi dengan data uji.

| Model | MAE 1 minggu (dus) | MAE 2 minggu (dus) |
| --- | ---: | ---: |
| Rata-rata empat minggu | 6,48 | 6,41 |
| Regresi linear | 3,86 | 3,80 |
| **XGBoost** | **3,70** | **3,56** |
| Random Forest | 4,02 | 3,86 |

XGBoost menghasilkan kesalahan terendah pada kedua horizon. Tim memilih regresi linear untuk MVP awal karena lebih sederhana dan selisih MAE hanya 0,16 dan 0,24 dus.

**Model yang disertakan saat ini** adalah Pooled Huber v1.0.0. [Metadata model](models/stock_forecast/metadata.json) mencatat MAE pada data holdout sebesar 5,23% untuk satu minggu dan 5,18% untuk dua minggu. Angka persentase ini tidak bisa langsung dibandingkan dengan MAE dalam dus di atas. Akurasi pada transaksi asli BYN belum terukur.

### Pencarian panduan

Pada 13 Desember 2026, kedua konfigurasi diuji dengan 26 pertanyaan dan indeks yang sama berisi 41 potongan panduan BYN. Hit@1 dan Hit@3 menunjukkan berapa kali bagian acuan muncul di posisi pertama atau dalam tiga hasil teratas.

| Konfigurasi | Hit@1 | Hit@3 | Kasus negatif tanpa hasil |
| --- | ---: | ---: | ---: |
| Urutan berdasarkan cosine | 21/26 (80,8%) | 26/26 | 6/6 |
| **Cosine dengan bonus judul FAQ** | **24/26 (92,3%)** | **26/26** | **6/6** |

**Cosine dengan bonus judul FAQ** dipilih karena tiga pertanyaan tambahan memperoleh acuan yang tepat di urutan pertama. Saat provider gagal, asisten mengutip hasil pertama. Dua pertanyaan tentang prediksi stok dan pelunasan bon masih menempatkan acuan di posisi kedua.

[Evaluasi lokal](evaluate_chat.py) juga menguji 20 respons HTTP dengan klaim keliru dari provider tiruan. Layanan mengoreksi seluruhnya. Hasil ini mengukur regresi pada contoh yang digunakan untuk menyetel pencarian. [Metode dan hasil pengujian](docs/uji-chatbot.md)

## Dokumentasi

| Kebutuhan | Panduan |
| --- | --- |
| Menghubungkan aplikasi web | [Kontrak dan contoh JSON](docs/api.md) · [Alur Next.js dan FastAPI](docs/integrasi-ml-ai.md) |
| Menjalankan layanan | [Konfigurasi dan provider](docs/operasional.md) · [Pengujian](docs/operasional.md#pengujian-dan-ci) · [Pemecahan masalah](docs/operasional.md#pemecahan-masalah) |
| Memperbarui model dan panduan | [Paket model prediksi](models/stock_forecast/README.md) · [Penulisan dokumen RAG](docs/panduan-dokumen-rag.md) |

<details>
<summary><strong>Cakupan tugas Gen AI Asah 2026 · D3–D9</strong></summary>

| Kriteria Asah | Implementasi dan bukti |
| --- | --- |
| D3 · Masalah UMKM | Prediksi membantu pemilik merencanakan pembelian. Asisten membantu memeriksa stok, penjualan, dan piutang serta memahami prosedur BYN. |
| D4 · Model sesuai data | Tim Data Science menyiapkan model dari simulasi delapan SKU. Layanan AI memuat artefak, membentuk fitur sesuai metadata, dan menguji prediksi terhadap hasil acuan. [Paket model](models/stock_forecast/README.md) |
| D5 · Prapemrosesan | [Fitur mingguan](#prediksi-stok) untuk prediksi dan [pemotongan dokumen serta embedding](docs/operasional.md#rag-untuk-dokumen-panduan) untuk pencarian panduan. |
| D6 · Sumber | [Data, model, API, dan pustaka](#sumber-data-dan-teknologi) yang digunakan dalam eksperimen dan layanan. |
| D7 · Fitur generatif | [Klien Gemini](app/gemini.py) dan [pemilihan provider](app/llm.py) tersedia. [Uji dengan provider langsung](docs/uji-chatbot.md) mencatat OpenRouter. Uji langsung dengan Gemini belum terdokumentasi. |
| D8 · Perbandingan | [Eksperimen model prediksi](#prediksi-stok) dan [perbandingan konfigurasi pencarian](#pencarian-panduan) mencantumkan metrik serta alasan pemilihan. |
| D9 · REST API | [Kontrak integrasi Next.js dan FastAPI](docs/integrasi-ml-ai.md) mencakup endpoint, autentikasi, dan penanganan error. Uji dari backend yang sudah di-deploy masih perlu dibuktikan. |

</details>

## Sumber data dan teknologi

| Komponen | Sumber dan penggunaan |
| --- | --- |
| Data pelatihan | [FMCG Daily Sales 2022–2024](https://github.com/Abhinav-sai-k/FMCG-Daily-Sales-Data/blob/main/FMCG_2022_2024.csv) untuk simulasi permintaan. [Metadata model](models/stock_forecast/metadata.json) mencatat periode pelatihan dan hasil evaluasi. |
| Data bisnis dan panduan | [Backend Next.js](https://github.com/Capstone-HarmoniX/stock-fs-app/blob/main/lib/server/services/ai.ts) memasok konteks per permintaan. [Dokumen tim BYN](knowledge/byn/) menjelaskan prosedur dan kebijakan. [Data demo](knowledge/demo/) dipakai untuk simulasi. |
| Eksperimen dan prediksi | [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/) dan [XGBoost](https://xgboost.readthedocs.io/) untuk eksperimen. [joblib](https://joblib.readthedocs.io/) memuat estimator scikit-learn. |
| Generasi jawaban | [Google Gen AI SDK](https://github.com/googleapis/python-genai) untuk Gemini dan [OpenRouter](https://openrouter.ai/docs) untuk akses model melalui Chat Completions. [Konfigurasi provider](docs/operasional.md#memilih-provider-llm) memuat opsi lainnya. |
| Pencarian dokumen | [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small), [ONNX Runtime](https://onnxruntime.ai/), [SentencePiece](https://github.com/google/sentencepiece), [Gemini Embedding](https://ai.google.dev/gemini-api/docs/embeddings) dan [ChromaDB](https://docs.trychroma.com/). |
| REST API | [FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/), [Uvicorn](https://www.uvicorn.org/) dan [HTTPX](https://www.python-httpx.org/). [Dependensi](pyproject.toml) dan [versi terkunci](uv.lock) tersedia di repo. |
