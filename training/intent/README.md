# Model klasifikasi pertanyaan

| File | Isi |
| --- | --- |
| `data/train.csv` | 279 pertanyaan untuk melatih dan memilih model |
| `data/test.csv` | 80 pertanyaan untuk skor akhir, 20 per kelas |
| `data/test_mirip.csv` | 24 pertanyaan di luar usaha yang memakai istilah mirip BYN |
| `train.py` | Pelatihan, perbandingan, dan pengukuran |
| [`models/intent/`](../../models/intent) | Model jadi dan seluruh skornya |
| [`app/intent_model.py`](../../app/intent_model.py) | Pemakaian model di layanan |

## Cara kerja

1. Pertanyaan diubah menjadi angka dengan TF-IDF, yaitu bobot kata dan potongan huruf yang khas. Potongan huruf membantu mengenali singkatan dan salah ketik.
2. Logistic Regression menghitung peluang untuk tiap kelas dan memilih yang terbesar.
3. Chatbot memakai hasilnya hanya jika kelasnya bukan `lainnya` dan peluangnya minimal 0,70. Pada validasi silang, prediksi usaha di atas batas ini minimal 95% benar.

## Melatih ulang

```bash
uv run python -m training.intent.train
```

Setelah itu, periksa skornya, lalu salin hash `model.joblib` yang tercetak ke `MODEL_HASH` di `app/intent_model.py`. Layanan menolak file model yang hash-nya berbeda.

## Data

Semua pertanyaan ditulis dengan bantuan AI dan perlu diperiksa tim. Enam kalimat latih dibuang karena terlalu mirip dengan data uji. Data uji dibuat lebih dulu dan tidak dipakai untuk memilih model. Pertanyaan `lainnya` pada data uji berasal dari [evaluasi chatbot](../../evaluate_chat.py).

Kumpulkan pertanyaan asli pemilik toko untuk mengukur skor yang sebenarnya. Simpan sebagai CSV dengan kolom `intent,text` yang sama.

## Kesalahan pada data uji

Sembilan dari 80 pertanyaan salah kelas.

| Pertanyaan | Seharusnya | Ditebak | Keyakinan |
| --- | --- | --- | ---: |
| top 5 produk dong | penjualan | stok | 0,73 |
| Apa itu bon cabe? | lainnya | pembayaran | 0,78 |
| Berapa lama tempo kehamilan? | lainnya | pembayaran | 0,62 |
| Siapa yang menang Piala Dunia 2022? | lainnya | pembayaran | 0,59 |
| Barang yang jarang keluar apa aja | penjualan | stok | 0,56 |
| Apa itu piutang negara? | lainnya | pembayaran | 0,55 |
| air mineral sama teh gelas larisan mana | penjualan | stok | 0,53 |
| Produk mana yang kurang diminati? | penjualan | stok | 0,50 |
| hasil dagang seminggu terakhir | penjualan | stok | 0,36 |

Dua kesalahan teratas melewati batas 0,70. "Apa itu bon cabe?" tetap tidak sampai ke model ini di chatbot karena pertanyaan "apa itu" ditangani pencarian panduan.
