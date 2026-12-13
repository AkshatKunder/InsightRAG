"""Copy the Qdrant document index into ChromaDB without re-embedding (Phase 5.1).

    python scripts/migrate_qdrant_to_chroma.py
    python scripts/migrate_qdrant_to_chroma.py --qdrant-path data/qdrant --chroma-path data/chromadb --overwrite

Every point is copied as it is: the same id (as a string, Chroma ids are strings), the same stored
384-dimensional vector, the chunk text (as the Chroma document) and all other payload fields (as Chroma
metadata). Payload values ChromaDB cannot store natively (None, lists, dicts, very large integers) are
JSON-encoded and decoded back on read (``app.rag.vector_store.encode_metadata``), so nothing is lost.

Safety:
* the Qdrant folder is only read; nothing in it is changed or deleted;
* the source collection must be 384-dimensional with cosine distance;
* a ChromaDB collection that already holds points is not touched unless ``--overwrite`` is given;
* afterwards every point is verified (ids, payload, vectors) and a sample of nearest-neighbour searches
  is compared between both stores. The exit code is 1 if anything differs.

Close the web app and ``python -m app.main`` first: embedded Qdrant can be opened by one process only.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.vector_store import (  # noqa: E402
    COLLECTION_NAME,
    DEFAULT_PATHS,
    VECTOR_SIZE,
    ChromaVectorStore,
    QdrantVectorStore,
)

VECTOR_TOLERANCE = 1e-6  # both stores keep float32 values
SCORE_TOLERANCE = 1e-4


class MigrationError(RuntimeError):
    pass


def _same_vector(a, b) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else math.inf


def migrate(qdrant_path: str | Path, chroma_path: str | Path, overwrite: bool = False, batch_size: int = 256,
            sample_queries: int = 25, log=print) -> dict:
    """Copy and verify; returns a summary dict. Raises ``MigrationError`` before writing if unsafe."""

    qdrant_path, chroma_path = Path(qdrant_path), Path(chroma_path)
    if not qdrant_path.exists():
        raise MigrationError(f"Qdrant folder not found: {qdrant_path}")
    if qdrant_path.resolve() == chroma_path.resolve():
        raise MigrationError("The ChromaDB folder must differ from the Qdrant folder.")

    source = QdrantVectorStore(path=str(qdrant_path))
    target = None
    try:
        if not source.collection_exists():
            raise MigrationError(f"Qdrant collection '{COLLECTION_NAME}' does not exist in {qdrant_path}.")
        size, distance = source.vector_config()
        if size != VECTOR_SIZE or distance.lower() != "cosine":
            raise MigrationError(f"Source collection is {size}-d / {distance}; expected {VECTOR_SIZE}-d / cosine.")
        source_count = source.total()
        log(f"Source: Qdrant {qdrant_path} -> {source_count} points ({size}-d, {distance}).")

        target = ChromaVectorStore(path=str(chroma_path))
        existing = target.total()
        if existing and not overwrite:
            raise MigrationError(f"ChromaDB at {chroma_path} already holds {existing} points. Re-run with --overwrite "
                                 "to replace them (the Qdrant index is never modified).")
        target.reset_collection()

        started = time.perf_counter()
        copied, batch = 0, ([], [], [])
        for point_id, vector, payload in source.iter_points(batch_size=batch_size, with_vectors=True):
            if vector is None or len(vector) != VECTOR_SIZE:
                raise MigrationError(f"Point {point_id} has no {VECTOR_SIZE}-d vector.")
            for part, value in zip(batch, (point_id, vector, payload)):
                part.append(value)
            if len(batch[0]) >= batch_size:
                target.upsert(*batch)
                copied += len(batch[0])
                batch = ([], [], [])
        if batch[0]:
            target.upsert(*batch)
            copied += len(batch[0])
        copy_s = time.perf_counter() - started
        log(f"Copied {copied} points in {copy_s:.1f}s (no embeddings regenerated).")

        verification = verify(source, target, sample_queries=sample_queries)
        verification["copy_seconds"] = round(copy_s, 2)
        verification["copied"] = copied
        for line in verification["report"]:
            log(line)
        return verification
    finally:
        source.close()
        if target is not None:
            target.close()


def verify(source, target, sample_queries: int = 25) -> dict:
    """Point-by-point comparison plus nearest-neighbour searches with stored vectors as queries."""

    src = {pid: (vec, payload) for pid, vec, payload in source.iter_points(with_vectors=True)}
    dst = {pid: (vec, payload) for pid, vec, payload in target.iter_points(with_vectors=True)}
    problems = []
    if set(src) != set(dst):
        missing, extra = set(src) - set(dst), set(dst) - set(src)
        problems.append(f"id mismatch: {len(missing)} missing in ChromaDB, {len(extra)} extra")
    payload_diffs = [pid for pid in src if pid in dst and src[pid][1] != dst[pid][1]]
    if payload_diffs:
        problems.append(f"{len(payload_diffs)} payloads differ (e.g. id {payload_diffs[0]})")
    max_vector_diff = max((_same_vector(src[pid][0], dst[pid][0]) for pid in src if pid in dst), default=0.0)
    if max_vector_diff > VECTOR_TOLERANCE:
        problems.append(f"vectors differ by up to {max_vector_diff:.2e}")
    for name, store in (("Qdrant", source), ("ChromaDB", target)):
        if store.count_documents() != len(src):
            problems.append(f"{name} count {store.count_documents()} != {len(src)}")

    ids = sorted(src, key=str)
    step = max(1, len(ids) // max(1, sample_queries))
    sample = ids[::step][:sample_queries]
    same_top10, max_score_diff = 0, 0.0
    for pid in sample:
        a = source.search(src[pid][0], top_k=10)
        b = target.search(src[pid][0], top_k=10)
        if [h["id"] for h in a] == [h["id"] for h in b]:
            same_top10 += 1
        scores_b = {h["id"]: h["score"] for h in b}
        for h in a:
            if h["id"] in scores_b:
                max_score_diff = max(max_score_diff, abs(h["score"] - scores_b[h["id"]]))
    if sample and same_top10 < len(sample):
        problems.append(f"top-10 order differs for {len(sample) - same_top10} of {len(sample)} sample queries")
    if max_score_diff > SCORE_TOLERANCE:
        problems.append(f"similarity scores differ by up to {max_score_diff:.2e}")

    report = [
        f"Verified {len(dst)} / {len(src)} points: payloads identical for {len(src) - len(payload_diffs)}, "
        f"max vector difference {max_vector_diff:.1e}.",
        f"Nearest-neighbour check: identical top-10 ids for {same_top10}/{len(sample)} sample queries, "
        f"max similarity difference {max_score_diff:.1e}.",
        "Verification passed." if not problems else "Verification FAILED: " + "; ".join(problems),
    ]
    return {"source_points": len(src), "target_points": len(dst), "payload_differences": len(payload_diffs),
            "max_vector_difference": max_vector_diff, "sample_queries": len(sample), "identical_top10": same_top10,
            "max_score_difference": max_score_diff, "problems": problems, "ok": not problems, "report": report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--qdrant-path", default=DEFAULT_PATHS["qdrant"], help="Source Qdrant folder (read only)")
    parser.add_argument("--chroma-path", default=DEFAULT_PATHS["chroma"], help="Target ChromaDB folder")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing, non-empty ChromaDB collection")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-queries", type=int, default=25, help="Nearest-neighbour checks after copying")
    args = parser.parse_args(argv)
    try:
        result = migrate(args.qdrant_path, args.chroma_path, overwrite=args.overwrite, batch_size=args.batch_size,
                         sample_queries=args.sample_queries)
    except MigrationError as error:
        print(f"Migration not done: {error}")
        return 2
    except Exception as error:
        if "already accessed by another instance" in str(error):
            print("Migration not done: the Qdrant folder is open in another process (the web app or "
                  "`python -m app.main`). Close it and run the migration again.")
            return 2
        raise
    if result["ok"]:
        print(f"Done. Use ChromaDB with: VECTOR_DB=chroma (index at {args.chroma_path}).")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
