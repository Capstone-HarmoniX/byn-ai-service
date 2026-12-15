# Model klasifikasi pertanyaan

| File | Isi |
| --- | --- |
| `data/train.csv` | 337 pertanyaan untuk melatih dan memilih model |
| `data/test.csv` | 80 pertanyaan uji, 20 per kelas |
| `data/test_audit.csv` | 45 pertanyaan yang ditulis setelah versi 1.0.0 untuk menguji versi 1.1.0 |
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

Semua pertanyaan ditulis dengan bantuan AI dan perlu diperiksa tim. Delapan kalimat latih dibuang karena terlalu mirip dengan data uji. Data uji tidak dipakai untuk melatih atau memilih model. Pertanyaan `lainnya` pada data uji berasal dari [evaluasi chatbot](../../evaluate_chat.py).

Kumpulkan pertanyaan asli pemilik toko untuk mengukur skor yang sebenarnya. Simpan sebagai CSV dengan kolom `intent,text` yang sama.

## Riwayat

| Versi | Data latih | F1 `test.csv` | F1 `test_audit.csv` |
| --- | ---: | ---: | ---: |
| 1.0.0 | 279 | 0,886 | Tidak diukur |
| 1.1.0 | 337 | 0,937 | **0,913** |

Audit versi 1.0.0 menemukan pertanyaan umum berawalan "siapa" dikenali sebagai pembayaran dan "top 10 barang" sebagai stok. Versi 1.1.0 menambah contoh untuk pola tersebut. `test_audit.csv` ditulis setelah temuan itu, tetapi sebelum pelatihan ulang.

## Kesalahan versi 1.1.0

Sembilan dari 125 pertanyaan pada `test.csv` dan `test_audit.csv` salah kelas.

| Pertanyaan | Seharusnya | Ditebak | Keyakinan |
| --- | --- | --- | ---: |
| Apa itu bon cabe? | lainnya | pembayaran | 0,85 |
| siapa yang nemuin telepon | lainnya | pembayaran | 0,68 |
| Berapa lama tempo kehamilan? | lainnya | pembayaran | 0,65 |
| Apa itu piutang negara? | lainnya | pembayaran | 0,61 |
| air mineral sama teh gelas larisan mana | penjualan | stok | 0,53 |
| minuman buat diet apa | lainnya | stok | 0,50 |
| kemarin ada berapa dus yang kebeli | penjualan | stok | 0,47 |
| yang nyicil tinggal siapa | pembayaran | lainnya | 0,43 |
| hasil dagang seminggu terakhir | penjualan | stok | 0,30 |

Hanya "Apa itu bon cabe?" yang melewati batas 0,70. Pertanyaan itu tidak sampai ke model ini di chatbot karena pertanyaan "apa itu" ditangani pencarian panduan.
