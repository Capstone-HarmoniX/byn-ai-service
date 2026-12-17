# Model klasifikasi pertanyaan

| File | Isi |
| --- | --- |
| `data/train.csv` | 668 pertanyaan untuk melatih dan memilih model |
| `data/test.csv` | 115 pertanyaan uji, 17 sampai 20 per kelas |
| `data/test_audit.csv` | 65 pertanyaan: 45 ditulis untuk versi 1.1.0 dan 20 tentang pesanan dan panduan |
| `data/test_alur.csv` | 50 pertanyaan bergaya bebas untuk menguji alur |
| `data/test_mirip.csv` | 36 pertanyaan di luar usaha yang memakai istilah mirip BYN |
| `train.py` | Pelatihan, perbandingan, dan pengukuran |
| [`models/intent/`](../../models/intent) | Model jadi dan seluruh skornya |
| [`app/intent_model.py`](../../app/intent_model.py) | Pemakaian model di layanan |

## Cara kerja

1. Pertanyaan diubah menjadi angka dengan TF-IDF, yaitu bobot kata dan potongan huruf yang khas. Potongan huruf membantu mengenali singkatan dan salah ketik.
2. Logistic Regression menghitung peluang untuk tiap kelas dan memilih yang terbesar.
3. Chatbot bertindak hanya jika peluangnya mencapai batas. Batas dihitung dari validasi silang pada data latih.

| Pemakaian | Batas | Hasil validasi silang |
| --- | ---: | --- |
| Alur `pemesanan` | 0,40 | 112 dari 123 benar |
| Alur `panduan` | 0,40 | 80 dari 99 benar, 6 merugikan |
| Memilih data saat semua LLM gagal | 0,75 | Dihitung dari pertanyaan tanpa kata kunci |

Pada alur `panduan`, kesalahan disebut merugikan jika pertanyaan angka stok, penjualan, atau pembayaran masuk ke pencarian panduan. Pertanyaan `pemesanan` dan `lainnya` yang masuk ke sini tidak dihitung merugikan, karena LLM tetap bisa menjawab dari panduan atau menolaknya.

## Melatih ulang

```bash
uv run python -m training.intent.train
```

Setelah itu, periksa skornya, lalu salin hash `model.joblib` yang tercetak ke `MODEL_HASH` di `app/intent_model.py`. Layanan menolak file model yang hash-nya berbeda.

## Data

Semua pertanyaan ditulis dengan bantuan AI dan perlu diperiksa tim. Kalimat latih yang mirip dengan data uji (minimal 85%) dibuang saat data pesanan dan panduan ditambahkan. Sebelumnya, delapan kalimat latih dibuang karena terlalu mirip dengan data uji. Data uji tidak dipakai untuk melatih atau memilih model. Pertanyaan `lainnya` pada data uji berasal dari [evaluasi chatbot](../../evaluate_chat.py).

Kumpulkan pertanyaan asli pemilik toko untuk mengukur skor yang sebenarnya. Simpan sebagai CSV dengan kolom `intent,text` yang sama.

## Riwayat

| Versi | Data latih | F1 `test.csv` | F1 `test_audit.csv` |
| --- | ---: | ---: | ---: |
| 1.0.0 | 279 | 0,886 | Tidak diukur |
| 1.1.0 | 337 | 0,937 | **0,913** |
| 1.2.0, enam intent | 668 | 0,863 | 0,832 |

Skor antarversi tidak bisa dibandingkan langsung karena jumlah kelas dan data ujinya berubah.

Audit versi 1.0.0 menemukan pertanyaan umum berawalan "siapa" dikenali sebagai pembayaran dan "top 10 barang" sebagai stok. Versi 1.1.0 menambah contoh untuk pola tersebut. `test_audit.csv` ditulis setelah temuan itu, tetapi sebelum pelatihan ulang.

Versi 1.2.0 menambah `pemesanan` dan `panduan`. Rancangan awalnya memakai `keluhan`, lalu diganti karena pengguna aplikasi adalah pemilik dan staf, bukan pembeli. Mereka lebih sering bertanya cara mengisi data. Sebagian pertanyaan lama pindah ke kelas `panduan`, dan beberapa baris data uji diubah setelah kesalahan awal terlihat. Skor versi ini karena itu bisa sedikit terlalu tinggi.

## Alur pada data uji versi 1.2.0

| Alur | Seharusnya masuk | Dimasukkan | Benar |
| --- | ---: | ---: | ---: |
| `pemesanan` | 45 | 40 | 35 |
| `panduan` | 45 | 50 | 34 |

Angka ini menggabungkan keempat file uji. Dari 16 pertanyaan lain yang masuk ke `panduan`, 10 berasal dari `test_mirip.csv` dan tidak ada yang merugikan.

## Contoh kesalahan versi 1.2.0

| Pertanyaan | Seharusnya | Ditebak | Keyakinan |
| --- | --- | --- | ---: |
| Apa itu bon cabe? | lainnya | panduan | 0,97 |
| Apa itu pesanan takeaway? | lainnya | pemesanan | 0,95 |
| utang toko maksimal berapa minggu | panduan | pembayaran | 0,95 |
| cara cancel pesanan blibli | lainnya | pemesanan | 0,92 |
| habis barang dikirim apa yang harus diklik | pemesanan | stok | 0,87 |

Daftar lengkap tercetak saat `train.py` dijalankan. Pertanyaan luar usaha yang masuk ke alur `panduan` atau `pemesanan` masih dapat ditolak oleh LLM.
