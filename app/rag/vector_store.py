"""Vector store interface with Qdrant and ChromaDB adapters (Phase 5.1).

Every part of InsightRAG that stores or searches chunk embeddings goes through ``BaseVectorStore``:

* ``QdrantVectorStore`` – the original embedded Qdrant store (``data/qdrant``). ``VectorStore`` is kept as
  an alias, so existing code and indexes keep working unchanged.
* ``ChromaVectorStore`` – ChromaDB ``PersistentClient`` (``data/chromadb``), cosine distance.

``create_vector_store()`` picks the backend from ``VECTOR_DB`` (``qdrant`` – the default – or ``chroma``).

Both adapters store the same thing for every chunk: an integer chunk id (sequential, the chunk's
position in the index), the 384-dimensional BGE embedding, and the payload ``{"text", "source",
"page"}``. ``search`` returns the same dict shape for both, with ``score`` a cosine *similarity*
(higher is better): Qdrant returns it directly; ChromaDB returns a cosine *distance*, converted with
``similarity = 1 - distance``.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION_NAME = "insightrag_documents"
VECTOR_SIZE = 384

BACKENDS = ("qdrant", "chroma")
DEFAULT_BACKEND = "qdrant"
DEFAULT_PATHS = {"qdrant": "data/qdrant", "chroma": "data/chromadb"}
PATH_ENV = {"qdrant": "INSIGHTRAG_QDRANT_PATH", "chroma": "INSIGHTRAG_CHROMA_PATH"}
BACKEND_LABELS = {"qdrant": "Qdrant", "chroma": "ChromaDB"}
_ALIASES = {"qdrant": "qdrant", "chroma": "chroma", "chromadb": "chroma"}

# ChromaDB metadata values must be scalars. Other payload values are stored as JSON strings and their
# keys listed under this metadata key, so they are decoded back to the original value on read.
JSON_KEYS_FIELD = "_insightrag_json_keys"
CHROMA_HNSW = {"space": "cosine", "ef_construction": 200, "ef_search": 200}


class VectorBackendError(ValueError):
    """Unknown or unusable vector database configuration."""


def resolve_backend(name: str | None = None) -> str:
    """``name`` or ``$VECTOR_DB`` (default ``qdrant``), normalised to ``"qdrant"`` / ``"chroma"``."""

    raw = name if name is not None else os.environ.get("VECTOR_DB", "")
    value = (raw or "").strip().lower() or DEFAULT_BACKEND
    if value not in _ALIASES:
        raise VectorBackendError(f"Unknown vector database '{raw}'. Set VECTOR_DB to 'qdrant' or 'chroma'.")
    return _ALIASES[value]


def default_path(backend: str | None = None) -> str:
    """Storage folder for a backend: ``$INSIGHTRAG_QDRANT_PATH`` / ``$INSIGHTRAG_CHROMA_PATH`` or the default."""

    backend = resolve_backend(backend)
    return (os.environ.get(PATH_ENV[backend]) or "").strip() or DEFAULT_PATHS[backend]


def create_vector_store(backend: str | None = None, path: str | os.PathLike | None = None) -> "BaseVectorStore":
    backend = resolve_backend(backend)
    path = str(path) if path is not None else default_path(backend)
    if backend == "chroma":
        return ChromaVectorStore(path=path)
    return QdrantVectorStore(path=path)


def _hit(point_id, payload: Mapping, score: float) -> dict:
    payload = dict(payload or {})
    text = payload.pop("text", "")
    return {"id": point_id, "text": text, "source": payload.get("source"), "page": payload.get("page"),
            "score": float(score), "metadata": payload}


class BaseVectorStore(ABC):
    """Operations InsightRAG needs from a vector database (one collection: ``COLLECTION_NAME``)."""

    backend: str = ""
    path: str = ""

    @property
    def label(self) -> str:
        return BACKEND_LABELS.get(self.backend, self.backend)

    @abstractmethod
    def collection_exists(self) -> bool: ...

    @abstractmethod
    def create_collection(self) -> None:
        """Create the (cosine, 384-d) collection if it does not exist."""

    @abstractmethod
    def delete_collection(self) -> None: ...

    def reset_collection(self) -> None:
        """Drop the collection (if present) and create it empty.

        Point ids are sequential chunk indexes, so re-indexing into an existing collection could leave
        stale points behind when the chunk count shrinks.
        """

        if self.collection_exists():
            self.delete_collection()
            print(f"Deleted existing collection: {COLLECTION_NAME}")
        self.create_collection()

    @abstractmethod
    def upsert(self, ids: Sequence[int | str], vectors: Sequence[Sequence[float]], payloads: Sequence[Mapping]) -> None:
        """Insert or replace points (``payload`` holds ``text`` plus metadata)."""

    def add_documents(self, chunks: Sequence[Mapping], embeddings, start_id: int = 0) -> list[int]:
        """Store chunks with ids ``start_id, start_id + 1, ...``; returns the ids."""

        ids = list(range(start_id, start_id + len(chunks)))
        vectors = [e.tolist() if hasattr(e, "tolist") else list(e) for e in embeddings]
        payloads = [{"text": c["text"], "source": c["source"], "page": c["page"]} for c in chunks]
        if len(vectors) != len(payloads):
            raise ValueError(f"{len(payloads)} chunks but {len(vectors)} embeddings.")
        self.upsert(ids, vectors, payloads)
        print(f"Inserted {len(ids)} vectors into {self.label}.")
        return ids

    @abstractmethod
    def delete(self, ids: Sequence[int | str]) -> None: ...

    @abstractmethod
    def search(self, query_vector: Sequence[float], top_k: int = 5) -> list[dict]:
        """Nearest chunks: ``[{"id", "text", "source", "page", "score" (cosine similarity), "metadata"}]``."""

    @abstractmethod
    def count_documents(self, source: str | None = None) -> int:
        """Vectors in the collection (only those of ``source`` if given); 0 if it does not exist."""

    @abstractmethod
    def iter_points(self, batch_size: int = 256, with_vectors: bool = False) -> Iterator[tuple]:
        """Every point as ``(id, vector | None, payload)``."""

    def ids(self) -> list[int | str]:
        return [point_id for point_id, _, _ in self.iter_points(with_vectors=False)]

    def next_id(self) -> int:
        """First free integer id (largest integer id + 1), used to append a document."""

        numeric = [i for i in self.ids() if isinstance(i, int)]
        return max(numeric) + 1 if numeric else 0

    @abstractmethod
    def close(self) -> None: ...


# ---------------------------------------------------------------------------------------------- Qdrant
class QdrantVectorStore(BaseVectorStore):
    backend = "qdrant"

    def __init__(self, path: str = DEFAULT_PATHS["qdrant"]):
        self.path = str(path)
        self.client = QdrantClient(path=self.path)

    def collection_exists(self) -> bool:
        return COLLECTION_NAME in [c.name for c in self.client.get_collections().collections]

    def create_collection(self) -> None:
        if not self.collection_exists():
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )
            print(f"Created collection: {COLLECTION_NAME}")
        else:
            print(f"Collection already exists: {COLLECTION_NAME}")

    def delete_collection(self) -> None:
        # qdrant-client's local mode removes the collection folder with rmtree(ignore_errors=True) while the
        # collection's SQLite file is still open. On Windows that removal fails silently and a collection
        # created again under the same name reloads the old points. Close the file first (best effort).
        local = getattr(self.client, "_client", None)
        collection = getattr(local, "collections", {}).get(COLLECTION_NAME) if local is not None else None
        if collection is not None and hasattr(collection, "close"):
            try:
                collection.close()
            except Exception:
                pass
        self.client.delete_collection(collection_name=COLLECTION_NAME)

    def reset_collection(self) -> None:
        super().reset_collection()
        if self.total():  # safety net if old points survived the delete (see delete_collection)
            from qdrant_client.models import Filter, FilterSelector

            self.client.delete(collection_name=COLLECTION_NAME, points_selector=FilterSelector(filter=Filter()))

    def upsert(self, ids, vectors, payloads) -> None:
        points =[PointStruct(id=i, vector=list(v), payload=dict(p)) for i, v, p in zip(ids, vectors, payloads)]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def add_documents(self, chunks, embeddings, start_id: int = 0) -> list[int]:
        # Same request as before Phase 5.1: one upsert of PointStructs with the embedding's list.
        points = [
            PointStruct(id=start_id + index, vector=embedding.tolist(),
                        payload={"text": chunk["text"], "source": chunk["source"], "page": chunk["page"]})
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Inserted {len(points)} vectors into Qdrant.")
        return [p.id for p in points]

    def delete(self, ids) -> None:
        from qdrant_client.models import PointIdsList

        if ids:
            self.client.delete(collection_name=COLLECTION_NAME, points_selector=PointIdsList(points=list(ids)))

    def search(self, query_vector, top_k: int = 5) -> list[dict]:
        points = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=list(query_vector),
            limit=top_k,
            with_payload=True,
        ).points
        return [_hit(p.id, p.payload, p.score) for p in points]  # Qdrant cosine score = similarity

    def count_documents(self, source: str | None = None) -> int:
        if source is None:
            # Kept identical to the pre-5.1 request (an existing collection is assumed, as before).
            return self.client.count(collection_name=COLLECTION_NAME, exact=True).count
        if not self.collection_exists():
            return 0
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        flt = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
        return self.client.count(collection_name=COLLECTION_NAME, count_filter=flt, exact=True).count

    def total(self) -> int:
        return self.count_documents() if self.collection_exists() else 0

    def iter_points(self, batch_size: int = 256, with_vectors: bool = False):
        if not self.collection_exists():
            return
        offset = None
        while True:
            points, offset = self.client.scroll(collection_name=COLLECTION_NAME, limit=batch_size, offset=offset,
                                                with_payload=True, with_vectors=with_vectors)
            for p in points:
                yield p.id, (list(p.vector) if with_vectors else None), dict(p.payload or {})
            if offset is None:
                break

    def vector_config(self) -> tuple[int, str]:
        params = self.client.get_collection(COLLECTION_NAME).config.params.vectors
        return params.size, str(getattr(params.distance, "value", params.distance))

    def close(self) -> None:
        self.client.close()


VectorStore = QdrantVectorStore  # pre-5.1 name


# ---------------------------------------------------------------------------------------------- ChromaDB
def encode_metadata(payload: Mapping) -> tuple[str, dict]:
    """Split a payload into Chroma ``(document, metadata)`` without losing information.

    ``text`` becomes the document. str / int / float / bool values are stored as they are; anything
    else (None, lists, dicts, out-of-range ints, non-string keys' values) is stored as a JSON string and
    its key recorded in ``JSON_KEYS_FIELD`` so ``decode_metadata`` restores the original value.
    """

    payload = dict(payload)
    document = payload.pop("text", "")
    if not isinstance(document, str):
        payload["text"] = document  # keep a non-string "text" as JSON metadata
        document = ""
    metadata, encoded = {}, []
    for key, value in payload.items():
        key = str(key)
        if isinstance(value, bool) or isinstance(value, str) or isinstance(value, float) or (
                isinstance(value, int) and -2 ** 63 <= value < 2 ** 63):
            metadata[key] = value
        else:
            metadata[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            encoded.append(key)
    if encoded:
        metadata[JSON_KEYS_FIELD] = json.dumps(sorted(encoded))
    return document, metadata


def decode_metadata(document: str | None, metadata: Mapping | None) -> dict:
    """Inverse of ``encode_metadata``: the original payload, ``text`` included."""

    metadata = dict(metadata or {})
    encoded = json.loads(metadata.pop(JSON_KEYS_FIELD, "[]") or "[]")
    payload = {}
    for key, value in metadata.items():
        payload[key] = json.loads(value) if key in encoded else value
    if "text" not in payload:
        payload = {"text": document or "", **payload}
    return payload


def _chroma_id(point_id) -> str:
    return str(point_id)


def _point_id(chroma_id: str):
    return int(chroma_id) if chroma_id.lstrip("-").isdigit() else chroma_id


class ChromaVectorStore(BaseVectorStore):
    backend = "chroma"

    def __init__(self, path: str = DEFAULT_PATHS["chroma"]):
        import chromadb
        from chromadb.config import Settings

        self.path = str(path)
        self.client = chromadb.PersistentClient(path=self.path, settings=Settings(anonymized_telemetry=False))
        self._collection = None

    # Collections are created without an embedding function: InsightRAG always supplies BGE vectors.
    def _get(self):
        if self._collection is None and self.collection_exists():
            self._collection = self.client.get_collection(COLLECTION_NAME, embedding_function=None)
        return self._collection

    def collection_exists(self) -> bool:
        names = [getattr(c, "name", c) for c in self.client.list_collections()]
        return COLLECTION_NAME in names

    def create_collection(self) -> None:
        if not self.collection_exists():
            self._collection = self.client.create_collection(
                COLLECTION_NAME, configuration={"hnsw": dict(CHROMA_HNSW)}, embedding_function=None,
                metadata={"vector_size": VECTOR_SIZE, "embedding_model": "BAAI/bge-small-en-v1.5"})
            print(f"Created collection: {COLLECTION_NAME}")
        else:
            print(f"Collection already exists: {COLLECTION_NAME}")

    def delete_collection(self) -> None:
        self.client.delete_collection(COLLECTION_NAME)
        self._collection = None

    def upsert(self, ids, vectors, payloads) -> None:
        collection = self._get()
        if collection is None:
            raise RuntimeError(f"Collection {COLLECTION_NAME} does not exist; call create_collection() first.")
        for vector in vectors:
            if len(vector) != VECTOR_SIZE:
                raise ValueError(f"Expected {VECTOR_SIZE}-dimensional vectors, got {len(vector)}.")
        batch = max(1, min(self.client.get_max_batch_size(), 1000))
        for start in range(0, len(ids), batch):
            part = slice(start, start + batch)
            encoded = [encode_metadata(p) for p in payloads[part]]
            collection.upsert(ids=[_chroma_id(i) for i in ids[part]], embeddings=[list(v) for v in vectors[part]],
                              documents=[d for d, _ in encoded], metadatas=[m or None for _, m in encoded])

    def delete(self, ids) -> None:
        collection = self._get()
        if collection is not None and ids:
            collection.delete(ids=[_chroma_id(i) for i in ids])

    def search(self, query_vector, top_k: int = 5) -> list[dict]:
        collection = self._get()
        if collection is None or top_k < 1:
            return []
        result = collection.query(query_embeddings=[list(query_vector)], n_results=top_k,
                                  include=["documents", "metadatas", "distances"])
        hits = []
        for cid, doc, meta, distance in zip(result["ids"][0], result["documents"][0], result["metadatas"][0],
                                            result["distances"][0]):
            hits.append(_hit(_point_id(cid), decode_metadata(doc, meta), 1.0 - float(distance)))  # cosine distance -> similarity
        return hits

    def count_documents(self, source: str | None = None) -> int:
        collection = self._get()
        if collection is None:
            return 0
        if source is None:
            return collection.count()
        return len(collection.get(where={"source": source}, include=[])["ids"])

    def total(self) -> int:
        return self.count_documents()

    def iter_points(self, batch_size: int = 256, with_vectors: bool = False):
        collection = self._get()
        if collection is None:
            return
        include = ["documents", "metadatas"] + (["embeddings"] if with_vectors else [])
        offset = 0
        while True:
            page = collection.get(limit=batch_size, offset=offset, include=include)
            if not page["ids"]:
                break
            vectors = page.get("embeddings") if with_vectors else None
            for n, cid in enumerate(page["ids"]):
                vector = [float(x) for x in vectors[n]] if with_vectors else None
                yield _point_id(cid), vector, decode_metadata(page["documents"][n], page["metadatas"][n])
            offset += len(page["ids"])

    def vector_config(self) -> tuple[int, str]:
        collection = self._get()
        config = collection.configuration if collection is not None else {}
        return VECTOR_SIZE, (config.get("hnsw") or {}).get("space", "unknown")

    def close(self) -> None:
        # ChromaDB has no client.close(); drop references and the shared system cache so the SQLite and
        # HNSW files are released (needed on Windows before the folder can be removed or reopened).
        self._collection = None
        self.client = None
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        import gc

        gc.collect()


__all__ = [
    "BACKENDS", "BACKEND_LABELS", "COLLECTION_NAME", "DEFAULT_BACKEND", "DEFAULT_PATHS", "VECTOR_SIZE",
    "BaseVectorStore", "ChromaVectorStore", "Distance", "QdrantVectorStore", "VectorBackendError", "VectorStore",
    "create_vector_store", "decode_metadata", "default_path", "encode_metadata", "resolve_backend",
]
