# Arsitektur layanan AI

Dokumen ini menjelaskan susunan `byn-ai-service`: bagian-bagiannya, alur request, keputusan desain, dan risikonya. Susunannya mengikuti [model C4](https://c4model.com/) dari gambaran luas ke rinci. Arsitektur aplikasi web ada di [`stock-fs-app`](https://github.com/Capstone-HarmoniX/stock-fs-app).

## 1. Konteks sistem

```mermaid
flowchart LR
    U["Owner dan staf"] --> W["Aplikasi web BYN<br/>stock-fs-app"]
    W -->|"data per request"| A["Layanan AI BYN<br/>repo ini"]
    A -->|"pertanyaan dan konteks"| L["LLM luar<br/>Gemini, OpenRouter"]
```

Layanan ini tidak mengakses database bisnis dan tidak menyimpan riwayat chat. Semua data bisnis dikirim aplikasi web pada setiap request.

## 2. Kontainer

![Browser memanggil Next.js, lalu Next.js memanggil FastAPI di VPS. FastAPI memakai model prediksi, klasifikasi, ChromaDB, dan LLM berurutan: Gemini, OpenRouter, lalu Qwen lokal](arsitektur-byn.png)

Garis putus-putus menunjukkan urutan cadangan. Setiap LLM tetap dipanggil oleh FastAPI, bukan oleh LLM sebelumnya.

| Kontainer | Isi | Berjalan di |
| --- | --- | --- |
| `byn-ai` | FastAPI, model prediksi, model klasifikasi, embedding E5, dan indeks ChromaDB | Docker di VPS |
| `byn-llm` | Qwen2.5 0.5B dengan llama.cpp, tanpa port publik | Docker di VPS yang sama, jaringan `byn-net` |

Model prediksi, klasifikasi, dan ChromaDB berjalan di dalam proses FastAPI, bukan sebagai server terpisah.

## 3. Komponen di dalam `byn-ai`

```mermaid
flowchart TD
    S["security.py<br/>batas request"] --> C["chat.py"]
    S --> P["predict.py"]
    P --> M["forecast_model.py<br/>Pooled Huber"]
    C --> I["intent_model.py<br/>klasifikasi"]
    C --> R["rag/<br/>pencarian panduan"]
    C --> L["llm.py<br/>urutan provider"]
    C --> F["fallback.py<br/>verifikasi dan cadangan"]
    L --> G["gemini.py"]
```

## 4. Alur chat

```mermaid
sequenceDiagram
    participant W as Next.js
    participant A as FastAPI
    participant R as ChromaDB
    participant L as Rantai LLM
    W->>A: POST /api/v1/chat + X-API-Key
    A->>A: Klasifikasi pertanyaan
    opt Pertanyaan panduan atau pemesanan
        A->>R: Cari bagian panduan
    end
    A->>L: Pertanyaan, konteks, dan panduan
    alt Salah satu LLM berhasil
        L-->>A: Jawaban JSON
        A->>A: Periksa dan susun ulang dari data
    else Semua LLM gagal
        A->>A: Jawab dari panduan, atau dari data jika CHAT_FALLBACK aktif
    end
    A-->>W: answer, intent, answerType
```

Jika jawaban cadangan juga tidak tersedia, layanan membalas error `14` atau `15`. Alur prediksi ada di [dokumen integrasi](integrasi-ml-ai.md#2-alur-prediksi-stok).

## 5. Keandalan dan keamanan

| Hal | Penerapan |
| --- | --- |
| Batas waktu LLM | Total 25 detik, paling lama 10 detik untuk setiap LLM selain yang terakhir. Next.js menunggu 30 detik. |
| Model prediksi gagal | Prediksi harian memakai baseline rata-rata. |
| Autentikasi | Header `X-API-Key`. Mode production mewajibkan key minimal 32 karakter. |
| Batas request | Bawaan 60 request per menit per IP di luar mode development dan 16 request bersamaan, dihitung per worker. Body paling besar 2 MB. |
| Data pribadi | Nama toko diganti kode oleh Next.js. Email dan nomor telepon disamarkan sebelum dikirim ke LLM. |
| Angka dalam jawaban | Disusun ulang dari data aplikasi, bukan diambil dari teks LLM. |

## 6. Keputusan desain

| Keputusan | Alasan | Konsekuensi |
| --- | --- | --- |
| Layanan AI dipisah dari aplikasi web | Model memakai pustaka Python dan dapat di-deploy sendiri | Ada kontrak API yang harus dijaga di dua repo |
| Tidak mengakses database bisnis | Aturan akses data tetap di satu tempat | Chatbot hanya tahu data yang dikirim web |
| Gemini sebagai LLM utama | Median respons 1,7 detik | Bergantung pada kuota dan layanan luar |
| Qwen lokal sebagai cadangan terakhir | Tidak bergantung pada layanan luar | Butuh 7 sampai 21 detik di VPS 2 core |
| Pooled Huber untuk prediksi | Akurasi merata dan bias kecil. [Perbandingan](model-recommendation.md) | Baru diuji dengan data simulasi |
| ChromaDB di dalam proses | Panduan sedikit dan jarang berubah | Indeks dibuat ulang saat build Docker |

## 7. Risiko yang diketahui

- **Qwen bisa kehabisan waktu.** Jika LLM luar gagal karena lambat, sisa dari batas 25 detik bisa tidak cukup.
- **Satu VPS.** `byn-ai` dan `byn-llm` berhenti bersamaan jika VPS mati. Dashboard web tetap berjalan tanpa prediksi.
- **Intent baru belum dikenal web.** Aplikasi web masih mencatat `pemesanan` dan `panduan` sebagai `lainnya`. Jawabannya tetap tampil.

Batasan produk lainnya ada di [README](../README.md#batasan-saat-ini).
