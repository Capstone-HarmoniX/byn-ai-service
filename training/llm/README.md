# Fine-tuning model chatbot lokal

**Status: model 0.5B sudah dilatih, tetapi belum dipakai di layanan.** Chatbot masih memakai Gemini.

Tujuannya adalah model yang cukup kecil untuk VPS dengan 2 core dan RAM 2 GB. Model dasarnya Qwen2.5 0.5B Instruct (Apache 2.0).

| File | Isi |
| --- | --- |
| [`finetune_qwen_byn.ipynb`](finetune_qwen_byn.ipynb) | Notebook Colab: uji model asli, latih LoRA, uji ulang, ekspor GGUF |
| [`data/dataset.json`](data/dataset.json) | Data siap pakai: 792 latih, 87 validasi, 232 uji |
| [`build_dataset.py`](build_dataset.py) | Pembuat dataset |
| [`data/guide_questions.csv`](data/guide_questions.csv) | Pertanyaan panduan dan judul bagian yang benar |
| [`data/lookalike_questions.csv`](data/lookalike_questions.csv) | Pertanyaan di luar usaha yang memakai istilah mirip BYN |

## Yang dilatih

Layanan menyusun ulang angka stok, penjualan, dan bon dari data aplikasi, dan mengganti jawaban panduan dengan teks dokumennya. Jadi model dilatih untuk memilih:

- **intent:** stok, penjualan, pembayaran, atau lainnya
- **jenis jawaban:** data ada, data tidak ada, atau di luar usaha
- **panduan:** nomor potongan dokumen yang menjawab pertanyaan

Prompt dan hasil pencarian panduan diambil dari kode layanan. Buat ulang dataset jika prompt di `app/llm.py` atau dokumen di `knowledge/byn/` berubah:

```bash
uv run --locked python -m training.llm.build_dataset
```

## Melatih

1. Buka notebook di Google Colab dan pilih T4 GPU.
2. Jalankan sel dari atas ke bawah, lalu unggah `data/dataset.json` saat diminta.
3. Ambil hasilnya dari folder `byn-qwen` di Google Drive.

## Hasil

Model dilatih pada 16 Desember 2026 di RTX 3050 6 GB dan diuji dengan 232 pertanyaan.

| Skor | Model asli | Sebelum penyetelan | **Setelah penyetelan** |
| --- | ---: | ---: | ---: |
| Format JSON benar | 0,866 | 1,000 | **1,000** |
| F1 makro intent | 0,271 | 0,909 | **0,971** |
| Pertanyaan di luar usaha ditolak | 0,000 | 0,932 | **0,983** |
| Pertanyaan usaha tidak ditolak | 0,838 | 0,908 | **0,983** |
| Panduan yang dipilih benar | 0,000 | 0,731 | **0,962** |
| Tahu data ada atau tidak | 0,517 | 0,967 | **0,983** |
| Jumlah pertanyaan yang masih salah | | 28 | **8** |

### Penyetelan hyperparameter

Pengaturan dipilih dari 87 pertanyaan validasi. Data uji hanya dipakai untuk pemenangnya. Semua percobaan memakai tiga putaran.

| Learning rate | Rank LoRA | Benar di validasi | Loss validasi |
| ---: | ---: | ---: | ---: |
| 0,0001 | 16 | 79/87 | 0,0204 |
| 0,0002 | 16 | 83/87 | 0,0178 |
| 0,0003 | 16 | 83/87 | **0,0143** |
| **0,0002** | **32** | **85/87** | 0,0158 |

### Perbaikan data

Pada latihan pertama, skor "tahu data ada atau tidak" hanya 0,533 karena contohnya memakai delapan nama produk. Data kemudian ditambah dengan ratusan variasi nama. Perbaikan ini dibuat setelah melihat hasil uji, jadi skor di atas bisa sedikit terlalu optimistis.

### Kecepatan tanpa GPU

File GGUF Q8 (531 MB) dijalankan dengan `llama-server` di laptop, dibatasi dua core CPU.

| Ukuran | Hasil |
| --- | ---: |
| Jawaban benar, 232 pertanyaan uji | 223 |
| Waktu menjawab dari data aplikasi, nilai tengah | 4,5 detik |
| Waktu menjawab dari panduan, nilai tengah | 7,6 detik |
| Lebih dari 10 detik | 2 dari 90 |
| RAM tertinggi dengan `--cache-ram 0 --ctx-checkpoints 0` | 672 MB |

Waktu dan RAM diukur dengan 90 pertanyaan. Tanpa dua opsi itu, RAM naik sampai 1.057 MB. Kecepatan di VPS belum diukur.

## Batasan

- Pertanyaan dan angka bersifat sintetis dan ditulis dengan bantuan AI. Skor pada pertanyaan pemilik toko bisa berbeda.
- Pertanyaan uji tidak ada di data latih, dan pertanyaan latih yang terlalu mirip (minimal 85%) dibuang. Untuk kelompok panduan, dokumennya sama dan hanya kalimat pertanyaannya yang baru.
- Label "data tidak ada" untuk pertanyaan umum dibuat dengan aturan kata. Di data uji, jenis jawaban hanya dinilai pada pertanyaan yang menyebut produk atau toko, pertanyaan panduan, dan penolakan.
- Notebook menguji model tanpa pembatas format. Ollama dapat memaksa format JSON, sehingga `json_valid` di layanan bisa lebih tinggi.
