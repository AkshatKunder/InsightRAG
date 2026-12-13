"""Phase 5.1: the same vector-store contract for Qdrant and ChromaDB, backend selection and migration.

Every store here lives in a pytest ``tmp_path`` folder (embedded Qdrant / Chroma ``PersistentClient``) with
synthetic 384-d vectors, so these tests need no models and never touch ``data/qdrant`` or ``data/chromadb``.
The ``integration`` tests at the end load the real BGE model (run with ``python -m pytest -m integration``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from app.rag import vector_store as vs

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ["qdrant", "chroma"]


def _vectors(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, vs.VECTOR_SIZE)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _chunks(n: int, source: str = "a.pdf") -> list[dict]:
    return [{"text": f"chunk {i} of {source}", "source": source, "page": i + 1} for i in range(n)]


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    s = vs.create_vector_store(request.param, tmp_path / request.param)
    yield s
    s.close()


def _migration_module():
    spec = importlib.util.spec_from_file_location("migrate_qdrant_to_chroma", ROOT / "scripts" / "migrate_qdrant_to_chroma.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------ backend selection
def test_backend_defaults_to_qdrant(monkeypatch):
    monkeypatch.delenv("VECTOR_DB", raising=False)
    assert vs.resolve_backend() == "qdrant"
    monkeypatch.setenv("VECTOR_DB", "  ")
    assert vs.resolve_backend() == "qdrant"


@pytest.mark.parametrize("value, expected", [("qdrant", "qdrant"), ("chroma", "chroma"), ("ChromaDB", "chroma"), ("QDRANT", "qdrant")])
def test_backend_from_env(monkeypatch, value, expected):
    monkeypatch.setenv("VECTOR_DB", value)
    assert vs.resolve_backend() == expected


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "pinecone")
    with pytest.raises(vs.VectorBackendError, match="qdrant' or 'chroma"):
        vs.resolve_backend()
    with pytest.raises(vs.VectorBackendError):
        vs.create_vector_store("faiss")


def test_default_paths_and_path_env(monkeypatch):
    monkeypatch.delenv("INSIGHTRAG_CHROMA_PATH", raising=False)
    monkeypatch.delenv("INSIGHTRAG_QDRANT_PATH", raising=False)
    assert vs.default_path("chroma") == "data/chromadb"
    assert vs.default_path("qdrant") == "data/qdrant"
    monkeypatch.setenv("INSIGHTRAG_CHROMA_PATH", "elsewhere/chroma")
    assert vs.default_path("chroma") == "elsewhere/chroma"


def test_factory_returns_selected_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("VECTOR_DB", "chroma")
    s = vs.create_vector_store(path=tmp_path / "c")
    try:
        assert isinstance(s, vs.ChromaVectorStore) and isinstance(s, vs.BaseVectorStore) and s.label == "ChromaDB"
    finally:
        s.close()
    q = vs.create_vector_store("qdrant", tmp_path / "q")
    try:
        assert isinstance(q, vs.QdrantVectorStore) and q.label == "Qdrant"
        assert vs.VectorStore is vs.QdrantVectorStore  # pre-5.1 name still works
    finally:
        q.close()


# ------------------------------------------------------------------------------ shared contract
def test_empty_store(store):
    assert not store.collection_exists()
    assert store.count_documents("a.pdf") == 0
    assert store.ids() == [] and store.next_id() == 0
    store.create_collection()
    assert store.collection_exists() and store.count_documents() == 0
    assert store.search(_vectors(1)[0].tolist(), top_k=5) == []


def test_add_count_and_ids(store):
    store.create_collection()
    ids = store.add_documents(_chunks(3, "a.pdf"), _vectors(3))
    assert ids == [0, 1, 2]
    ids = store.add_documents(_chunks(2, "b.pdf"), _vectors(2, seed=1), start_id=store.next_id())
    assert ids == [3, 4]
    assert store.count_documents() == 5
    assert store.count_documents("a.pdf") == 3 and store.count_documents("b.pdf") == 2
    assert store.count_documents("missing.pdf") == 0
    assert sorted(store.ids()) == [0, 1, 2, 3, 4] and store.next_id() == 5


def test_search_returns_payload_and_cosine_similarity(store):
    vectors = _vectors(6)
    chunks = _chunks(6)
    store.create_collection()
    store.add_documents(chunks, vectors)
    query = vectors[2] * 0.9 + vectors[4] * 0.1
    hits = store.search(query.tolist(), top_k=3)
    assert [h["id"] for h in hits][0] == 2
    expected = (vectors @ (query / np.linalg.norm(query)))
    for hit in hits:
        assert set(hit) == {"id", "text", "source", "page", "score", "metadata"}
        assert hit["text"] == chunks[hit["id"]]["text"] and hit["page"] == chunks[hit["id"]]["page"]
        assert hit["metadata"] == {"source": "a.pdf", "page": hit["id"] + 1}
        assert hit["score"] == pytest.approx(float(expected[hit["id"]]), abs=1e-5)  # similarity, not distance
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert len(store.search(query.tolist(), top_k=50)) == 6  # top_k larger than the collection


def test_scores_are_comparable_between_backends(tmp_path):
    vectors, chunks = _vectors(40, seed=3), _chunks(40)
    query = _vectors(1, seed=9)[0].tolist()
    results = {}
    for backend in BACKENDS:
        s = vs.create_vector_store(backend, tmp_path / backend)
        try:
            s.create_collection()
            s.add_documents(chunks, vectors)
            results[backend] = s.search(query, top_k=10)
        finally:
            s.close()
    assert [h["id"] for h in results["qdrant"]] == [h["id"] for h in results["chroma"]]
    for a, b in zip(results["qdrant"], results["chroma"]):
        assert a["score"] == pytest.approx(b["score"], abs=1e-5)


def test_upsert_same_id_replaces_instead_of_duplicating(store):
    store.create_collection()
    store.add_documents(_chunks(2), _vectors(2))
    store.add_documents([{"text": "replaced", "source": "a.pdf", "page": 1}], _vectors(1, seed=5), start_id=0)
    assert store.count_documents() == 2
    payload = {pid: p for pid, _, p in store.iter_points()}[0]
    assert payload == {"text": "replaced", "source": "a.pdf", "page": 1}


def test_delete_and_reset(store):
    store.create_collection()
    store.add_documents(_chunks(4), _vectors(4))
    store.delete([1, 3])
    assert sorted(store.ids()) == [0, 2] and store.count_documents() == 2
    store.delete([])  # no-op
    store.reset_collection()
    assert store.collection_exists() and store.count_documents() == 0


def test_iter_points_round_trips_vectors(store):
    vectors = _vectors(300, seed=4)  # more than one batch
    store.create_collection()
    store.add_documents(_chunks(300), vectors)
    points = {pid: (vec, payload) for pid, vec, payload in store.iter_points(batch_size=128, with_vectors=True)}
    assert sorted(points) == list(range(300))
    assert max(np.abs(np.array(points[i][0]) - vectors[i]).max() for i in range(300)) < 1e-6
    assert points[7][1] == {"text": "chunk 7 of a.pdf", "source": "a.pdf", "page": 8}


def test_persists_after_reopen(tmp_path):
    for backend in BACKENDS:
        s = vs.create_vector_store(backend, tmp_path / backend)
        s.create_collection()
        s.add_documents(_chunks(3), _vectors(3))
        s.close()
        reopened = vs.create_vector_store(backend, tmp_path / backend)
        try:
            assert reopened.count_documents() == 3 and reopened.count_documents("a.pdf") == 3
        finally:
            reopened.close()


def test_chroma_collection_uses_cosine_without_embedding_function(tmp_path):
    s = vs.ChromaVectorStore(path=str(tmp_path / "c"))
    try:
        s.create_collection()
        assert s.vector_config() == (vs.VECTOR_SIZE, "cosine")
        with pytest.raises(ValueError, match="384"):
            s.upsert([0], [[0.1, 0.2]], [{"text": "x"}])
    finally:
        s.close()


# ------------------------------------------------------------------------------ Chroma metadata encoding
def test_metadata_encoding_round_trip_for_incompatible_types():
    payload = {"text": "chunk", "source": "a.pdf", "page": 3, "ratio": 0.5, "flag": True, "none": None,
               "sections": ["Europe", "Mining"], "scope": {"segment": "Europe", "years": [2024, 2025]},
               "mixed": [1, "two", None], "empty": [], "big": 2 ** 70, "tuple": (1, 2)}
    document, metadata = vs.encode_metadata(payload)
    assert document == "chunk"
    for value in metadata.values():
        assert isinstance(value, (str, int, float, bool))
    restored = vs.decode_metadata(document, metadata)
    payload["tuple"] = [1, 2]  # JSON has no tuples
    assert restored == payload


def test_metadata_with_only_scalars_is_stored_natively():
    document, metadata = vs.encode_metadata({"text": "t", "source": "a.pdf", "page": 1})
    assert metadata == {"source": "a.pdf", "page": 1} and vs.JSON_KEYS_FIELD not in metadata


def test_chroma_stores_and_returns_rich_payloads(tmp_path):
    s = vs.ChromaVectorStore(path=str(tmp_path / "c"))
    payload = {"text": "rich", "source": "a.pdf", "page": 2, "sections": ["Europe"], "scope": {"k": None}}
    try:
        s.create_collection()
        s.upsert([0], [_vectors(1)[0].tolist()], [payload])
        assert next(s.iter_points())[2] == payload
        hit = s.search(_vectors(1)[0].tolist(), top_k=1)[0]
        assert hit["text"] == "rich" and hit["metadata"]["sections"] == ["Europe"] and hit["metadata"]["scope"] == {"k": None}
    finally:
        s.close()


# ------------------------------------------------------------------------------ retriever over both backends
@pytest.mark.parametrize("backend", BACKENDS)
def test_retriever_uses_injected_store(tmp_path, backend):
    from app.rag.retriever import Retriever

    vectors = _vectors(5)

    class Embed:
        def embed_query(self, text):
            return vectors[int(text)]

    s = vs.create_vector_store(backend, tmp_path / backend)
    try:
        s.create_collection()
        s.add_documents(_chunks(5), vectors)
        results = Retriever(vector_store=s, embedding_model=Embed()).search("3", top_k=2)
        assert results[0] == {"text": "chunk 3 of a.pdf", "source": "a.pdf", "page": 4, "score": pytest.approx(1.0, abs=1e-5)}
        assert set(results[1]) == {"text", "source", "page", "score"}
    finally:
        s.close()


# ------------------------------------------------------------------------------ migration
def _qdrant_with(tmp_path, payloads, vectors):
    q = vs.QdrantVectorStore(path=str(tmp_path / "qdrant"))
    q.create_collection()
    q.upsert(list(range(len(payloads))), [v.tolist() for v in vectors], payloads)
    q.close()
    return tmp_path / "qdrant"


def test_migration_copies_ids_vectors_text_and_metadata(tmp_path):
    migrate = _migration_module()
    vectors = _vectors(30, seed=11)
    payloads = [{"text": f"t{i}", "source": "r.pdf", "page": i} for i in range(30)]
    payloads[4].update(sections=["Europe", "NAFTA"], scope={"segment": "Europe"}, note=None)  # Chroma-incompatible
    qpath = _qdrant_with(tmp_path, payloads, vectors)

    result = migrate.migrate(qpath, tmp_path / "chroma", sample_queries=10, log=lambda *_: None)
    assert result["ok"], result["problems"]
    assert result["copied"] == 30 and result["identical_top10"] == 10 and result["max_vector_difference"] < 1e-6

    c = vs.ChromaVectorStore(path=str(tmp_path / "chroma"))
    try:
        points = {pid: (vec, p) for pid, vec, p in c.iter_points(with_vectors=True)}
        assert sorted(points) == list(range(30))
        assert points[4][1] == payloads[4]
        assert np.abs(np.array(points[9][0]) - vectors[9]).max() < 1e-6
    finally:
        c.close()
    q = vs.QdrantVectorStore(path=str(qpath))
    try:
        assert q.count_documents() == 30, "the source index is left as it was"
    finally:
        q.close()


def test_migration_refuses_non_empty_target_without_overwrite(tmp_path):
    migrate = _migration_module()
    qpath = _qdrant_with(tmp_path, [{"text": "a", "source": "r.pdf", "page": 1}], _vectors(1))
    assert migrate.migrate(qpath, tmp_path / "chroma", log=lambda *_: None)["ok"]
    with pytest.raises(migrate.MigrationError, match="--overwrite"):
        migrate.migrate(qpath, tmp_path / "chroma", log=lambda *_: None)
    again = migrate.migrate(qpath, tmp_path / "chroma", overwrite=True, log=lambda *_: None)
    assert again["ok"] and again["target_points"] == 1  # re-running never duplicates points


def test_migration_rejects_missing_source_and_same_folder(tmp_path):
    migrate = _migration_module()
    with pytest.raises(migrate.MigrationError, match="not found"):
        migrate.migrate(tmp_path / "nope", tmp_path / "chroma", log=lambda *_: None)
    qpath = _qdrant_with(tmp_path, [{"text": "a", "source": "r.pdf", "page": 1}], _vectors(1))
    with pytest.raises(migrate.MigrationError, match="must differ"):
        migrate.migrate(qpath, qpath, log=lambda *_: None)
    empty = tmp_path / "empty_q"
    vs.QdrantVectorStore(path=str(empty)).close()
    with pytest.raises(migrate.MigrationError, match="does not exist"):
        migrate.migrate(empty, tmp_path / "chroma2", log=lambda *_: None)


def test_migration_cli_exit_codes(tmp_path, capsys):
    migrate = _migration_module()
    qpath = _qdrant_with(tmp_path, [{"text": "a", "source": "r.pdf", "page": 1}], _vectors(1))
    args = ["--qdrant-path", str(qpath), "--chroma-path", str(tmp_path / "chroma")]
    assert migrate.main(args) == 0
    assert migrate.main(args) == 2 and "--overwrite" in capsys.readouterr().out
    assert migrate.main(args + ["--overwrite"]) == 0


# ------------------------------------------------------------------------------ ingest CLI
def test_ingest_cli_passes_backend(monkeypatch):
    from app import ingest

    seen = {}
    monkeypatch.setattr(ingest, "ingest", lambda pdf, path, **kw: seen.update(pdf=pdf, path=path, **kw))
    ingest.main(["--pdf", "a.pdf", "--vector-db", "chroma", "--index-path", "c"])
    assert seen == {"pdf": "a.pdf", "path": "c", "backend": "chroma"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_ingest_builds_index_on_each_backend(tmp_path, monkeypatch, backend):
    from app import ingest

    pages = [{"source": "r.pdf", "page": 1, "text": " ".join(f"w{i}" for i in range(500))},
             {"source": "r.pdf", "page": 2, "text": "short page"}]
    monkeypatch.setattr(ingest, "load_pdf", lambda path: pages)
    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"%PDF-placeholder")

    class Embed:
        def embed_documents(self, texts):
            return _vectors(len(texts))

    assert ingest.ingest(pdf, tmp_path / backend, embedding_model=Embed(), backend=backend) == 3
    assert ingest.ingest(pdf, tmp_path / backend, embedding_model=Embed(), backend=backend) == 3  # rebuilt, not doubled
    s = vs.create_vector_store(backend, tmp_path / backend)
    try:
        assert sorted(s.ids()) == [0, 1, 2]
    finally:
        s.close()


# ------------------------------------------------------------------------------ integration (real BGE model)
@pytest.mark.integration
def test_real_embeddings_give_same_ranking_on_both_backends(tmp_path):
    from app.rag.chunker import chunk_pages
    from app.rag.embeddings import EmbeddingModel

    pages = [{"source": "s.pdf", "page": i + 1, "text": text} for i, text in enumerate([
        "Steel shipments in Europe fell in 2025 because of weak demand.",
        "Mining segment iron ore production increased to 30 million tonnes.",
        "The board of directors approved a dividend of 0.55 dollars per share.",
        "Health and safety: the lost time injury frequency rate improved.",
        "Net debt at year end was 7.5 billion dollars.",
    ])]
    chunks = chunk_pages(pages)
    model = EmbeddingModel()
    embeddings = model.embed_documents([c["text"] for c in chunks])
    query = model.embed_query("How much iron ore was produced?").tolist()
    rankings = {}
    for backend in BACKENDS:
        s = vs.create_vector_store(backend, tmp_path / backend)
        try:
            s.create_collection()
            s.add_documents(chunks, embeddings)
            rankings[backend] = s.search(query, top_k=5)
        finally:
            s.close()
    assert rankings["qdrant"][0]["page"] == 2
    assert [h["id"] for h in rankings["qdrant"]] == [h["id"] for h in rankings["chroma"]]
    for a, b in zip(rankings["qdrant"], rankings["chroma"]):
        assert a["score"] == pytest.approx(b["score"], abs=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reindexing_fewer_chunks_leaves_no_stale_points(tmp_path, backend):
    """Regression: on Windows, qdrant-client's local delete_collection could leave the old points behind."""

    s = vs.create_vector_store(backend, tmp_path / backend)
    try:
        s.reset_collection()
        s.add_documents(_chunks(5), _vectors(5))
        s.reset_collection()
        s.add_documents(_chunks(2), _vectors(2))
        assert sorted(s.ids()) == [0, 1] and s.count_documents() == 2
    finally:
        s.close()
    reopened = vs.create_vector_store(backend, tmp_path / backend)
    try:
        assert reopened.count_documents() == 2
    finally:
        reopened.close()
