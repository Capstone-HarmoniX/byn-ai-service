# Model klasifikasi pertanyaan

| File | Isi |
| --- | --- |
| `data/train.csv` | 727 pertanyaan untuk melatih dan memilih model |
| `data/test.csv` | 120 pertanyaan uji, 20 per kelas |
| `data/test_audit.csv` | 65 pertanyaan: 45 ditulis untuk versi 1.1.0 dan 20 tentang pesanan dan keluhan |
| `data/test_alur.csv` | 50 pertanyaan yang ditulis sebelum pelatihan akhir versi 1.2.0 |
| `data/test_mirip.csv` | 36 pertanyaan di luar usaha yang memakai istilah mirip BYN |
| `train.py` | Pelatihan, perbandingan, dan pengukuran |
| [`models/intent/`](../../models/intent) | Model jadi dan seluruh skornya |
| [`app/intent_model.py`](../../app/intent_model.py) | Pemakaian model di layanan |

## Cara kerja

1. Pertanyaan diubah menjadi angka dengan TF-IDF, yaitu bobot kata dan potongan huruf yang khas. Potongan huruf membantu mengenali singkatan dan salah ketik.
2. Logistic Regression menghitung peluang untuk tiap kelas dan memilih yang terbesar.
3. Chatbot bertindak hanya jika peluangnya mencapai batas. Batas dihitung dari validasi silang pada data latih.

| Pemakaian | Batas | Target ketepatan | Hasil validasi silang |
| --- | ---: | ---: | --- |
| Alur `pemesanan` | 0,60 | 90% | 96 dari 106 benar |
| Alur `keluhan` | 0,75 | 95% | 76 dari 78 benar |
| Memilih data saat semua LLM gagal | 0,65 | 95% | Dihitung dari pertanyaan tanpa kata kunci |

## Melatih ulang

```bash
uv run python -m training.intent.train
```

Setelah itu, periksa skornya, lalu salin hash `model.joblib` yang tercetak ke `MODEL_HASH` di `app/intent_model.py`. Layanan menolak file model yang hash-nya berbeda.

## Data

Semua pertanyaan ditulis dengan bantuan AI dan perlu diperiksa tim. Kalimat latih yang mirip dengan data uji (minimal 85%) dibuang saat data pesanan dan keluhan ditambahkan. Sebelumnya, delapan kalimat latih dibuang karena terlalu mirip dengan data uji. Data uji tidak dipakai untuk melatih atau memilih model. Pertanyaan `lainnya` pada data uji berasal dari [evaluasi chatbot](../../evaluate_chat.py).

Kumpulkan pertanyaan asli pemilik toko untuk mengukur skor yang sebenarnya. Simpan sebagai CSV dengan kolom `intent,text` yang sama.

## Riwayat

| Versi | Data latih | F1 `test.csv` | F1 `test_audit.csv` |
| --- | ---: | ---: | ---: |
| 1.0.0 | 279 | 0,886 | Tidak diukur |
| 1.1.0 | 337 | 0,937 | **0,913** |
| 1.2.0, enam intent | 727 | 0,899 | 0,908 |

Skor antarversi tidak bisa dibandingkan langsung karena jumlah kelas dan data ujinya berubah.

Audit versi 1.0.0 menemukan pertanyaan umum berawalan "siapa" dikenali sebagai pembayaran dan "top 10 barang" sebagai stok. Versi 1.1.0 menambah contoh untuk pola tersebut. `test_audit.csv` ditulis setelah temuan itu, tetapi sebelum pelatihan ulang.

Versi 1.2.0 menambah `pemesanan` dan `keluhan`. Percobaan pertamanya sering keliru membedakan keluhan barang BYN dengan keluhan umum seperti "hp saya rusak", sehingga contoh untuk pola itu ditambah.

## Alur pada data uji versi 1.2.0

| Alur | Seharusnya masuk | Dimasukkan | Benar |
| --- | ---: | ---: | ---: |
| `pemesanan` | 45 | 31 | 27 |
| `keluhan` | 45 | 20 | 20 |

Angka ini menggabungkan keempat file uji. Keluhan sengaja dibuat ketat karena setiap keluhan mengirim pesan ke pemilik. Akibatnya, 25 keluhan tidak langsung diteruskan.

## Contoh kesalahan versi 1.2.0

| Pertanyaan | Seharusnya | Ditebak | Keyakinan |
| --- | --- | --- | ---: |
| habis barang dikirim apa yang harus diklik | pemesanan | stok | 0,90 |
| Apa itu bon cabe? | lainnya | pembayaran | 0,88 |
| cara cancel pesanan blibli | lainnya | pemesanan | 0,85 |
| udah transfer kok masih muncul utang | keluhan | pembayaran | 0,82 |
| nyesel pesen di sini, lelet | keluhan | lainnya | 0,82 |
| orderan dari senin ga nongol-nongol | keluhan | pemesanan | 0,70 |

Daftar lengkap tercetak saat `train.py` dijalankan. Pertanyaan luar usaha yang masuk ke alur `pemesanan` masih dapat ditolak oleh LLM.
