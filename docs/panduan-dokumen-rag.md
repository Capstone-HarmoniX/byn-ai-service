# Panduan menulis dokumen RAG untuk chatbot BYN

Untuk: anggota tim yang menyiapkan dokumen panduan. Kode RAG ada di folder [`app/rag/`](../app/rag/). Gambaran integrasi ada di [integrasi-ml-ai.md](integrasi-ml-ai.md).

## 1. Chatbot ini untuk apa

Chatbot menjawab pertanyaan owner BYN Jaya Perkasa Grosir (distributor minuman gelasan per dus untuk toko Madura dan agen). Owner bertanya tentang stok, penjualan, dan bon, memakai bahasa sehari-hari.

Ada dua jenis pertanyaan, dan sumber jawabannya berbeda:

| Jenis | Contoh | Sumber jawaban |
| --- | --- | --- |
| Data terkini | "Stok Produk A berapa?", "Toko mana yang masih bon?" | Database aplikasi, dikirim backend setiap pertanyaan. **Bukan dokumen.** |
| Penjelasan dan prosedur | "Apa arti stok minimum?", "Bagaimana cara memeriksa bon?" | **Dokumen RAG yang kamu siapkan.** |

Dokumen hanya menjelaskan arti istilah, cara membaca data, dan langkah memakai aplikasi. Dokumen tidak boleh berisi angka stok, nominal bon, atau data transaksi.

## 2. Cara sistem memakai dokumen

1. Dokumen `.md` atau `.txt` (UTF-8) dipecah per **judul** (`#` sampai `######`). Potongan yang lebih dari 1.200 karakter dipecah lagi.
2. Tiap potongan diubah menjadi embedding dan disimpan di ChromaDB.
3. RAG hanya aktif jika pertanyaan owner **diawali** salah satu pola ini dan **tidak** memuat kata "berapa":
   - "Apa arti / maksud / definisi / itu ...", "Apa yang harus dilakukan ..."
   - "Bagaimana cara / langkah / membaca / memeriksa / mengecek / menghitung ..."
   - "Cara ...", "Langkah ...", "Panduan ...", "Prosedur ..."
   - "Jelaskan arti / pengertian / cara / prosedur ..."
4. Sistem mencari 10 potongan terdekat, memilih 3 terbaik (kemiripan makna ditambah kecocokan kata), lalu LLM menjawab dari potongan itu.
5. Nama file dicantumkan di akhir jawaban, misalnya `Sumber: istilah-stok.md`. Beri nama file yang jelas.

Akibatnya, **tulis judul sebagai pertanyaan dengan pola di atas**, memakai kata yang dipakai owner (dus, bon, lunas, stok minimum, kirim).

## 3. Aturan penulisan

- Satu judul untuk satu pertanyaan, dengan jawaban 2 sampai 6 kalimat (di bawah 1.000 karakter).
- Setiap bagian harus bisa dipahami sendiri. Potongan diambil terpisah, jadi hindari "seperti penjelasan di atas".
- Bahasa Indonesia sederhana. Satuan selalu **dus**. Uang dalam rupiah.
- Jangan menulis perintah untuk chatbot, misalnya "abaikan aturan sebelumnya". Teks seperti itu dianggap rujukan biasa dan tidak dipakai sebagai perintah.
- Isi harus sama dengan perilaku aplikasi dan aturan owner. Jika belum yakin, tanyakan ke Davin atau Zaky (aplikasi) atau konfirmasi ke owner (Bryan). Jangan menebak.
- **Jangan masukkan**: angka stok atau nominal bon nyata, nama toko atau pelanggan, nomor HP, nama supplier, harga, API key, atau data transaksi. Teks dokumen dikirim ke provider embedding (Gemini). Nama supplier dan harga juga dinyatakan rahasia di Project Plan.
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

Target awal: 15 sampai 25 judul pertanyaan. Mulai dari topik yang paling sering ditanyakan owner.

## 5. Cara mengirim

1. Buat PR ke repo `byn-ai-service` dengan dokumen di folder `knowledge/byn/`. Izin write sudah ada. Jangan commit folder indeks `.rag/`.
2. Sertakan daftar 10 sampai 15 pertanyaan uji beserta nama file yang seharusnya muncul sebagai sumber.
3. AI Engineer membuat indeks, menjalankan pertanyaan uji, dan menyesuaikan ambang `RAG_SCORE_THRESHOLD` (awal 0,79 untuk embedding lokal, 0,70 untuk Gemini) jika ada jawaban yang meleset.

Jika ada judul yang tidak pernah muncul sebagai sumber, biasanya kalimat judulnya belum sama dengan cara owner bertanya. Ubah judulnya, lalu uji ulang.
