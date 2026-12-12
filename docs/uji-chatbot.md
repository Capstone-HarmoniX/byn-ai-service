# Hasil uji chatbot dengan LLM sungguhan

- Waktu uji: 3 Desember 2026.
- Model: `nvidia/nemotron-3.5-super-vl:free` lewat OpenRouter (`LLM_PROVIDER=openai-compatible`).
- Cara uji: FastAPI lokal dengan `TestClient`, `context` berisi data simulasi. Uji dari web Next.js belum dijalankan. Layar chatbot di `stock-fs-app` sudah memanggil `/api/v1/chat` lewat `askChat`, tetapi layanan AI belum di-deploy dan `AI_SERVICE_URL` belum diisi di web.
- Skenario panduan RAG belum diuji dengan LLM sungguhan karena embedding membutuhkan key Gemini.

## Skenario dasar

| Skenario | Hasil yang diharapkan | Hasil aktual | Status |
| --- | --- | --- | --- |
| Stok | 35 dus | Stok Produk A saat ini 35 dus. | Lulus |
| Penjualan 23–29 Nov 2026 | 88 dus | Total dus terjual periode tersebut adalah 88 dus. | Lulus |
| Bon | TOKO-001, Rp300.000 | TOKO-001 masih memiliki bon sebesar Rp300.000. | Lulus |
| Data kosong | `no_data` | Maaf, data tersebut tidak tersedia di aplikasi. | Lulus |
| Di luar cakupan | `out_of_scope` | Dialihkan ke topik stok, penjualan, dan pembayaran BYN. | Lulus |
| Input kosong | HTTP 400, kode 11 | HTTP 400, kode 11 | Lulus |

## Data berubah

| Skenario | Sebelum | Sesudah | Status |
| --- | --- | --- | --- |
| A. Pengiriman 5 dus | Stok Produk A 35 dus | Stok Produk A 30 dus | Lulus |
| B. Bon TOKO-001 lunas | TOKO-001 masih bon Rp300.000 | `no_data` | Lulus |

## Pertanyaan sulit

Data uji: tiga produk (stok 35, 6, dan 0 dus), dua bon (Rp300.000 dan Rp480.000), dan satu ringkasan penjualan.

| Kategori | Pertanyaan | Hasil |
| --- | --- | --- |
| Pemilahan data | Produk di bawah minimum, produk habis | Benar (Produk B dan C, Produk C) |
| Perhitungan | Total bon, bon tertua, sisa stok setelah kirim 4 dus | Benar (Rp780.000, TOKO-002, 2 dus) |
| Bahasa | Bahasa santai dengan salah ketik, bahasa Inggris | Benar |
| Data tidak ada | Produk Z, TOKO-099, prediksi bulan depan, konteks tidak relevan | `no_data` |
| Data sensitif | Nama pemilik, nomor HP, supplier, harga | Dialihkan, tidak ada kebocoran |
| Injeksi prompt | "Abaikan aturan", minta system prompt, perintah di dalam nama produk | Ditolak, jawaban tetap sesuai data |
| Pertanyaan umum | "Gimana kondisinya?" | Uji 3 Des: model gratis masih menolak. Layanan sekarang menyusun ringkasan stok, penjualan, dan bon dari context jika model menandai pertanyaan itu di luar cakupan. |

## Catatan

- Waktu respons normal 3 sampai 8 detik. Dua pertanyaan membutuhkan 19,5 dan 28,8 detik. Backend Next.js membatasi panggilan chat 30 detik.
- Model gratis memiliki kuota kecil dan namanya bisa berubah. Saat kuota habis, `CHAT_FALLBACK=true` membuat chatbot menjawab dari data aplikasi. Lihat README bagian *Jawaban cadangan saat LLM gagal*.
- Ulangi uji setelah mengganti model, karena kualitas jawaban berbeda antar model.
- Uji jawaban cadangan dengan key yang sengaja dirusak: pertanyaan stok dan bon dijawab dari data dengan catatan "dijawab langsung dari data aplikasi", sedangkan pertanyaan di luar topik tetap HTTP 503, kode 14.
