"""Build the local vector index from a PDF.

Run from the project root:

    python -m app.ingest
    python -m app.ingest --pdf data/documents/annual_report.pdf --qdrant-path data/qdrant
    python -m app.ingest --vector-db chroma            # ChromaDB at data/chromadb

The backend is ``--vector-db`` or ``$VECTOR_DB`` (``qdrant`` by default, or ``chroma``). The collection
is rebuilt from scratch on every run. Chunking uses the same defaults as ``HybridRetriever`` so vector
and BM25 results refer to identical chunks and can be fused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.rag.chunker import chunk_pages
from app.rag.loader import load_pdf


DEFAULT_PDF_PATH = "data/documents/annual_report.pdf"
DEFAULT_QDRANT_PATH = "data/qdrant"


def ingest(pdf_path, qdrant_path=None, embedding_model=None, vector_store=None, backend=None):
    """
    Load, chunk, embed and store a PDF. Returns the number of stored vectors.

    ``qdrant_path`` is the index folder of the selected backend (kept under its pre-5.1 name);
    ``None`` uses the backend's default. ``embedding_model`` and ``vector_store`` can be injected
    (e.g. in tests); otherwise the production models are created here.
    """

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = load_pdf(pdf_path)
    if not pages:
        raise ValueError(f"No extractable text found in {pdf_path}")

    chunks = chunk_pages(pages)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks from {pdf_path.name}")

    if embedding_model is None:
        from app.rag.embeddings import EmbeddingModel

        embedding_model = EmbeddingModel()

    owns_store = vector_store is None
    if owns_store:
        from app.rag.vector_store import create_vector_store

        vector_store = create_vector_store(backend, qdrant_path)

    try:
        embeddings = embedding_model.embed_documents(
            [chunk["text"] for chunk in chunks]
        )

        vector_store.reset_collection()
        vector_store.add_documents(chunks, embeddings)

        count = vector_store.count_documents()
        where = getattr(vector_store, "path", None) or qdrant_path
        print(f"Index ready: {count} vectors in {where}")
        return count
    finally:
        if owns_store:
            vector_store.close()


def main(argv=None):
    from app.rag.vector_store import BACKENDS

    parser = argparse.ArgumentParser(description="Index a PDF into the local vector store.")
    parser.add_argument("--pdf", default=DEFAULT_PDF_PATH, help=f"PDF to index (default: {DEFAULT_PDF_PATH})")
    parser.add_argument("--vector-db", choices=BACKENDS, default=None,
                        help="Vector database (default: $VECTOR_DB, else qdrant)")
    parser.add_argument(
        "--index-path", "--qdrant-path",
        dest="index_path",
        default=None,
        help="Index folder (default: data/qdrant for Qdrant, data/chromadb for ChromaDB)",
    )
    args = parser.parse_args(argv)

    extra = {"backend": args.vector_db} if args.vector_db else {}  # else $VECTOR_DB / qdrant
    ingest(args.pdf, args.index_path, **extra)


if __name__ == "__main__":
    main()
