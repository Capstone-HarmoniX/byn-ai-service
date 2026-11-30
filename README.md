# BYN AI Service

Layanan FastAPI untuk BYN Jaya Perkasa Grosir.

## Menjalankan secara lokal

Siapkan Python 3.11 atau lebih baru dan instal uv.

```powershell
uv sync --locked
uv run --locked uvicorn app.main:app --reload
```

Buka `http://127.0.0.1:8000/health` untuk mengecek layanan, atau `http://127.0.0.1:8000/docs` untuk membuka Swagger.
