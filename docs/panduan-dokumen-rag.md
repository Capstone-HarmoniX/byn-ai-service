# Panduan menulis dokumen RAG untuk chatbot BYN

Untuk: anggota tim yang menyiapkan dokumen panduan. Kode RAG ada di folder [`app/rag/`](../app/rag/). Gambaran integrasi ada di [integrasi-ml-ai.md](integrasi-ml-ai.md).

## 1. Chatbot ini untuk apa

Chatbot menjawab pertanyaan owner BYN Jaya Perkasa Grosir (distributor minuman gelasan per dus untuk toko Madura dan agen). Owner bertanya tentang stok, penjualan, dan bon, memakai bahasa sehari-hari.

Ada dua jenis pertanyaan, dan sumber jawabannya berbeda:

| Jenis | Contoh | Sumber jawaban |
| --- | --- | --- |
| Data terkini | "Stok Produk A berapa?", "Toko mana yang masih bon?" | Konteks stok, penjualan, atau bon yang dikirim Next.js. |
| Penjelasan dan prosedur | "Apa arti stok minimum?", "Bagaimana cara memeriksa bon?" | **Dokumen RAG yang kamu siapkan.** |

Dokumen hanya menjelaskan arti istilah, cara membaca data, dan langkah memakai aplikasi. Dokumen tidak boleh berisi angka stok, nominal bon, atau data transaksi.

## 2. Cara sistem memakai dokumen

1. Dokumen `.md` atau `.txt` berformat UTF-8 dipecah berdasarkan judul Markdown. Panjang tiap potongan maksimal 1.200 karakter.
2. Layanan mengubah potongan menjadi embedding dan menyimpannya di ChromaDB. Image Docker membuat indeks dari `knowledge/byn/` dengan embedding lokal.
3. Jika LLM terkonfigurasi dan indeks tersedia, layanan mencari panduan untuk pertanyaan prosedur atau kebijakan. Polanya mencakup “Apa arti stok minimum?”, “Gimana cara mencatat pelunasan bon?”, “Stok minimum itu apa?”, dan “Berapa lama tempo pembayaran bon?”. Pertanyaan tentang angka aktual seperti “Berapa stok produk A?” memakai konteks bisnis.
4. Layanan mencari hingga 10 potongan, menyaring berdasarkan ambang cosine, dan mengurutkan hingga tiga hasil. Tulis bagian FAQ sebagai `## Pertanyaan?` agar topik setiap potongan jelas bagi pembaca dan mudah diuji.
5. Layanan dapat mengutip potongan yang dipilih LLM atau memakai potongan teratas jika referensi yang diterima tidak dapat dipakai. Saat provider gagal, potongan teratas juga dapat menjadi jawaban cadangan. Jawaban panduan berakhir dengan `Sumber: ...`, misalnya `Sumber: istilah-stok.md`.

Gunakan istilah sehari-hari seperti dus, bon, lunas, stok minimum, dan kirim dalam judul maupun isi.

## 3. Aturan penulisan

- Satu judul untuk satu pertanyaan, dengan jawaban 2 sampai 6 kalimat (di bawah 1.000 karakter).
- Setiap bagian harus bisa dipahami sendiri. Potongan diambil terpisah, jadi hindari "seperti penjelasan di atas".
- Bahasa Indonesia sederhana. Satuan selalu **dus**. Uang dalam rupiah.
- Jangan menulis perintah untuk chatbot, misalnya "abaikan aturan sebelumnya". Teks seperti itu dianggap rujukan biasa dan tidak dipakai sebagai perintah.
- Isi harus sama dengan perilaku aplikasi dan aturan owner. Jika belum yakin, tanyakan ke Davin atau Zaky (aplikasi) atau konfirmasi ke owner (Bryan). Jangan menebak.
- **Jangan masukkan**: angka stok atau nominal bon nyata, nama toko atau pelanggan, nomor HP, nama supplier, harga, API key, atau data transaksi. Jika memakai embedding Gemini, teks dokumen dikirim ke Google. Dengan embedding lokal, potongan yang ditemukan tetap dapat dikirim ke provider LLM saat menjawab chat. Nama supplier dan harga juga dinyatakan rahasia di Project Plan.
- Jika isi masih contoh atau belum disetujui owner, tulis "Dalam demo, ..." seperti di `knowledge/demo/panduan-simulasi.md`.

Contoh bentuk yang benar:

```markdown
## Apa arti stok minimum?

Stok minimum adalah batas jumlah dus terendah yang dianggap aman untuk satu produk.
Jika stok tercatat berada di bawah batas ini, produk ditandai di dashboard dan perlu
dipesan ulang. Batas ini diatur per produk oleh owner.
```

## 4. Topik yang perlu ditulis

Tiap topik bisa menjadi satu file. Setiap butir menjadi satu judul pertanyaan.

**istilah-dasar.md**
- Apa arti dus, stok tercatat, dan stok fisik?
- Apa arti stok minimum?
- Apa arti barang masuk dan barang keluar?
- Mengapa stok tercatat bisa berbeda dengan stok fisik? (BYN menghitung ulang stok fisik setiap Jumat malam)

**pesanan-pengiriman.md**
- Bagaimana alur pesanan sampai pengiriman? (pesanan dicatat, barang dikirim Rabu dan Jumat, stok berkurang saat barang **dikirim**)
- Apa yang terjadi jika pengiriman melebihi stok?
- Bagaimana cara memeriksa riwayat pergerakan stok?

**pembayaran-bon.md**
- Apa beda pembayaran cash dan bon?
- Bagaimana cara memeriksa bon yang belum lunas?
- Apa arti bon tertua?
- Bagaimana cara mengubah bon menjadi lunas, dan apa dampaknya pada total bon?

**penjualan.md**
- Apa arti periode ringkasan penjualan?
- Bagaimana cara membaca total dus terjual dan produk terlaris?

**dashboard-prediksi.md**
- Apa arti status stok aman, menipis, dan kritis? Aturannya: **kritis** jika stok di bawah stok minimum, **menipis** jika stok di bawah kebutuhan prediksi ditambah stok minimum, selain itu **aman**.
- Bagaimana cara membaca saran restock? Rumusnya: kebutuhan prediksi + stok minimum − stok saat ini, minimal 0.
- Apa arti prediksi kebutuhan stok, dan mengapa hasilnya masih berupa demonstrasi? (model memakai data simulasi, bukan data nyata BYN)
- Mengapa prediksi tidak muncul untuk sebagian produk? (butuh minimal 14 entri riwayat penjualan per produk)

**panduan-aplikasi.md**
- Bagaimana cara menambah produk dan stok awal, mencatat barang masuk, mencatat pesanan, dan mencatat pengiriman? Tulis sesuai tampilan aplikasi final, dan cek ke Davin atau Zaky sebelum dikirim.

**kebijakan-bisnis.md** (hanya jika sudah dikonfirmasi owner)
- Bagaimana aturan tempo bon dan batas stok minimum per produk?

Cek [panduan yang sudah tersedia](../knowledge/byn/) sebelum menambah judul. Perbarui bagian terkait jika perilaku aplikasi atau aturan bisnis berubah.

## 5. Cara mengirim

1. Buat PR ke repo `byn-ai-service` dengan dokumen di folder `knowledge/byn/`. Simpan dokumen sumber di Git dan buat indeks `.rag/` lewat proses ingest.
2. Sertakan daftar 10 sampai 15 pertanyaan uji beserta nama file yang seharusnya muncul sebagai sumber.
3. AI Engineer membuat indeks, menjalankan pertanyaan uji, dan menyesuaikan ambang `RAG_SCORE_THRESHOLD` (awal 0,79 untuk embedding lokal, 0,70 untuk Gemini) jika ada jawaban yang meleset.

Jika ada judul yang tidak pernah muncul sebagai sumber, biasanya kalimat judulnya belum sama dengan cara owner bertanya. Ubah judulnya, lalu uji ulang.
