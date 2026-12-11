import argparse
from contextlib import closing
from pathlib import Path

import chromadb
import httpx
import httpx2
from chromadb.errors import ChromaError
from google.genai import errors

from .chunking import RagDocument, split_document
from .embeddings import TextEmbedder, read_embedder
from .vectorstore import INDEX_READY_MARKER

BATCH_SIZE = 16


def load_documents(folder: Path) -> list[RagDocument]:
    documents = []
    for path in sorted(folder.glob("**/*")):
        if (
            path.suffix.lower() not in {".md", ".txt"}
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        body = path.read_text(encoding="utf-8-sig")
        source = path.relative_to(folder).as_posix()
        documents.extend(RagDocument(source, chunk) for chunk in split_document(body))
    return documents


def build_index(source: Path, index: Path, embedder: TextEmbedder) -> int:
    if index.exists():
        raise ValueError("Pilih folder output indeks baru.")
    documents = load_documents(source)
    if not documents:
        raise ValueError("Folder sumber perlu memuat dokumen .md atau .txt.")
    index.mkdir(parents=True)
    with closing(chromadb.PersistentClient(path=str(index.resolve()))) as client:
        collection = client.create_collection(
            embedder.collection,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(documents), BATCH_SIZE):
            batch = documents[start : start + BATCH_SIZE]
            vectors = embedder.embed([doc.text for doc in batch], "RETRIEVAL_DOCUMENT")
            collection.upsert(
                ids=[str(start + offset) for offset in range(len(batch))],
                documents=[doc.text for doc in batch],
                embeddings=vectors,
                metadatas=[{"source": doc.source} for doc in batch],
            )
    (index / INDEX_READY_MARKER).touch(exist_ok=False)
    return len(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Indeks dokumen rujukan chatbot BYN")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    embedder = read_embedder()
    if not embedder:
        parser.exit(
            1,
            "Isi RAG_EMBEDDING_PROVIDER=local, atau RAG_EMBEDDING_API_KEY untuk Gemini.\n",
        )
    try:
        count = build_index(args.source, args.index, embedder)
    except (
        errors.APIError,
        httpx.RequestError,
        httpx2.RequestError,
        TimeoutError,
    ) as error:
        parser.exit(
            1,
            f"Permintaan embedding gagal ({type(error).__name__}). Periksa konfigurasi provider.\n",
        )
    except (ChromaError, OSError, RuntimeError, ValueError) as error:
        parser.exit(
            1,
            f"Indeks gagal dibuat ({type(error).__name__}). Periksa folder sumber dan output.\n",
        )
    print(f"Indeks selesai. {count} potongan dokumen ditulis ke {args.index}.")


if __name__ == "__main__":
    main()
