# Phase 5.1 — ChromaDB integration report

**Status: complete.** InsightRAG now has a common vector store interface with two interchangeable local backends: **Qdrant (default)** and **ChromaDB**. You choose one with `VECTOR_DB=qdrant|chroma`. Every measurement below was taken on this machine in December 2026. Nothing is estimated or copied from earlier phases. The raw result files are in `data/evaluation/phase5_1/` (answer checkpoints, graded summaries and logs) and `data/evaluation/phase5_1/measurements/` (retrieval, latency, indexing, end-to-end and repeat-run JSON).

**Recommendation: keep Qdrant as the default.** On this corpus the two backends give the same retrieval rankings, the same answer-benchmark grades and the same end-to-end behaviour. Qdrant opens about 8× faster and uses about 3× less disk. ChromaDB is a supported, tested alternative that you switch on with a single environment variable after a verified migration.

---

## 1. What was implemented

| Area | Change |
|---|---|
| Interface | `BaseVectorStore` (ABC) in `app/rag/vector_store.py`. It covers create, reset, delete-collection, upsert, `add_documents`, delete by id, search, count (total or per source), `iter_points`, `ids`, `next_id` and `close`. Search hits have the same shape on both backends: `{id, text, source, page, score, metadata}`. |
| Qdrant adapter | `QdrantVectorStore`, which keeps the original behaviour (`VectorStore` remains an alias). Same payload `{text, source, page}`, same integer ids, cosine distance, 384-d vectors. |
| ChromaDB adapter | `ChromaVectorStore`, using a `chromadb.PersistentClient` at `data/chromadb/`. The collection is created with `hnsw: {space: cosine, ef_construction: 200, ef_search: 200}` and no embedding function, because InsightRAG supplies the BGE vectors itself. Similarity is `1 − cosine distance`, so scores sit on the same scale as Qdrant's. Writes are batched. Metadata that Chroma cannot store natively (None, lists, dicts, large ints, tuples) is JSON-encoded and listed under `_insightrag_json_keys`, so a round trip is lossless. |
| Selection | `resolve_backend()` / `create_vector_store()`. `VECTOR_DB` accepts `qdrant` (default), `chroma` or `chromadb`; any other value is rejected with a clear message. Paths come from `INSIGHTRAG_QDRANT_PATH` / `INSIGHTRAG_CHROMA_PATH`. |
| Unchanged | BGE `bge-small-en-v1.5` (384-d), chunking, chunk ids, text and metadata, BM25, weighted RRF (0.6/0.4, k=60), cross-encoder rerank, citation validation, abstention, SQL validation and hybrid routing. Only the storage layer changed. |
| CLI | `python -m app.ingest --vector-db {qdrant,chroma} --index-path …`, `python -m app.assistant --vector-db …`, and `app/main.py` prints the active backend. |
| Streamlit service | `AppConfig.vector_db`, `vector_path` and `vector_label`. The health panel shows "Vector index (Qdrant/ChromaDB)". On an empty ChromaDB index the status points to the migration script. An invalid `VECTOR_DB` value is shown as an error in the app instead of a crash. |
| Migration | `scripts/migrate_qdrant_to_chroma.py` (see §3). |
| Answer evaluation | `scripts/evaluate_answers_backend.py`: a resumable runner that checkpoints every question (see §6). |
| Dependencies and docs | `requirements.txt` adds `chromadb>=1.0`; `.gitignore` adds `data/chromadb/`; the README gains a "Vector database (Qdrant or ChromaDB)" section, environment rows and troubleshooting entries. |

### Bugs found and fixed during Phase 5.1

1. **Qdrant stale points after reset or rebuild (pre-existing, Windows).** In Qdrant's embedded mode, `delete_collection` removes the folder with `rmtree(ignore_errors=True)` while the collection's SQLite file is still open. On Windows the delete fails silently, and recreating the collection reloads the old points. Re-indexing fewer chunks therefore left stale vectors behind.
   - **Fix:** `QdrantVectorStore.delete_collection` closes the local collection before deleting it. `reset_collection` also verifies the new collection is empty and, if it is not, clears every point.
   - **Tests:** `test_reindexing_fewer_chunks_leaves_no_stale_points[qdrant|chroma]`.
   - **End-to-end check:** after rebuilding, ids are exactly 0..782 on both backends (§5).
2. **"Rebuild document index" could empty the index if interrupted (found during browser testing).** `DocumentLibrary.rebuild_index` reset the collection *before* re-embedding the library, which takes minutes. Stopping the app mid-rebuild therefore left an empty index.
   - **Fix:** all chunks are now embedded first, and the collection is reset and written only after that. `app/ingest.py` already worked this way.
   - **Test:** `test_failed_rebuild_keeps_previous_index[qdrant|chroma]`. Both suites were rerun after this change (§7).

---

## 2. Changed and added files

Modified: `app/rag/vector_store.py`, `app/rag/retriever.py`, `app/ingest.py`, `app/main.py`, `app/assistant.py`, `app/streamlit_app.py`, `app/ui/config.py`, `app/ui/service.py`, `app/ui/documents.py`, `app/ui/library.py`, `app/test_retriever.py`, `app/test_vector_store.py`, `app/ui/test_ui.py`, `requirements.txt`, `README.md`, `.gitignore`.

Added:
- `app/test_vector_backends.py`
- `scripts/migrate_qdrant_to_chroma.py`
- `scripts/evaluate_answers_backend.py`
- `app/evaluation/` — the answer/retrieval graders and their tests, restored from commit `087bf78^` (see §7.2), plus the new `test_answer_checkpoints.py`
- `data/evaluation/phase5_1/` — results
- this report

Data:
- `data/chromadb/` was created by the migration.
- `data/qdrant/` is **unchanged**: its file SHA-256 hashes match before and after all Phase 5.1 work.
- The benchmark datasets (`benchmark_v1.json`, `benchmark_v2.json`, `structured_benchmark_v1.json`) were not modified.

---

## 3. Migration verification (Qdrant → ChromaDB)

Command: `python scripts/migrate_qdrant_to_chroma.py`.
- Copy time: 2.2 s.
- The script refuses to touch a non-empty target unless you pass `--overwrite`.
- Exit codes: 0 = verified, 1 = verification failed, 2 = refused or Qdrant folder locked.

| Check | Result |
|---|---|
| Point count | 781 / 781 |
| Ids | Identical sets, integers 0–780 |
| Payloads (`text`, `source`, `page`) | 781 / 781 identical |
| Vectors | 384-d and unit-norm. 607 / 781 are bit-identical float32; the rest differ by at most 2.98e-08 (float rounding in Chroma's storage). |
| Re-chunking check | A fresh `chunk_pages` run over the PDF maps every id to the same text, source and page (781 / 781). |
| Collection config | cosine, ef_search 200 |
| Sample queries | 25 / 25 benchmark questions return an identical top-10 order; maximum similarity difference 6e-7. |
| Source safety | `data/qdrant` file hashes unchanged |

---

## 4. Retrieval, latency, indexing and storage (measured earlier in Phase 5.1)

### 4.1 Retrieval quality — identical on both backends

The same benchmark files, embedding model and settings were used for both. Recall uses fact-group recall; MRR uses page-level distinct units (the historical evaluator). The 22 answerable questions were scored.

| Benchmark | Strategy | R@1 | R@3 | R@5 | R@10 | MRR | Qdrant = ChromaDB |
|---|---|---|---|---|---|---|---|
| v2 | vector only | 0.3182 | 0.6136 | 0.7500 | 0.9318 | 0.5596 | yes |
| v2 | hybrid + rerank (production) | 0.4545 | 0.9318 | 0.9773 | 0.9773 | 0.7083 | yes |
| v1 | vector only | 0.3182 | 0.6136 | 0.7045 | 0.8409 | 0.5476 | yes |
| v1 | hybrid + rerank (production) | 0.4545 | 0.8864 | 0.9318 | 0.9773 | 0.6906 | yes |

Additional figures:
- v2 vector-only R@20 / R@50: 0.9545 / 0.9545.
- Page recall @1/3/5/10, v2 hybrid + rerank: 0.3333 / 0.5985 / 0.6591 / 0.7273.
- Page recall @1/3/5/10, v2 vector-only: 0.2955 / 0.4621 / 0.5000 / 0.5985.
- Vector top-50 id lists are identical in order for 25 / 25 questions.
- Hybrid-reranked page lists are identical for 22 / 22 answerable questions.

On a 781-vector collection, ChromaDB's approximate HNSW search (ef_search 200) returned exactly what Qdrant's exact local search returned.

### 4.2 Latency (25 queries × 20 repeats, CPU, same process conditions)

| Measure | Qdrant | ChromaDB |
|---|---|---|
| Open store | **0.211 s** | 1.749 s |
| First search (cold) | **6.3 ms** | 179 ms |
| Store search top-5, mean / p95 | 4.02 / 4.50 ms | **3.33 / 4.15 ms** |
| Store search top-50, mean / p95 | **4.91 / 5.50 ms** | 5.31 / 6.35 ms |
| Count chunks of one source, mean (p50) | 15.8 (15.6) ms | 15.6 (9.5) ms |
| Vector retrieval incl. query embedding, mean | 132 ms | 123 ms |
| Hybrid retrieval top-20, mean | 107 ms | 129 ms |
| Hybrid + cross-encoder rerank, mean | 5413 ms | 5925 ms |

Steady-state search costs a few milliseconds on either backend. End-to-end latency is dominated by query embedding, reranking and generation, so backend differences of a few milliseconds are not noticeable. ChromaDB's main cost is opening: about 1.5 s more at app start, plus a slower first query.

### 4.3 Indexing (781 chunks from 291 pages) and storage

| Measure | Qdrant | ChromaDB |
|---|---|---|
| PDF load + chunking (shared) | 39.8 s | 39.8 s |
| BGE embedding (shared) | 334.2 s | 334.2 s |
| Write 781 vectors, mean of 3 | 6.44 s | **2.63 s** |
| Append 100 vectors, mean of 3 | **0.96 s** | 1.03 s |
| End-to-end index build | ≈ 380 s | ≈ 377 s |
| On disk, benchmark run | **5.73 MB** | 19.73 MB |
| On disk, `data/qdrant` vs `data/chromadb` now | **5.07 MB** | 16.32 MB |

Embedding accounts for about 88% of indexing time. Backend write speed hardly matters at this size.

---

## 5. End-to-end checks (service layer, both backends)

Script: the Streamlit service API (`InsightRAGService`), run against scratch copies of the documents, the SQLite database and each index, so the real data was never touched. The last step of each run used Ollama `llama3.2:3b`.

| Step | Qdrant | ChromaDB |
|---|---|---|
| Health (Ollama, model, vector index 781 chunks, 3 tables) | PASS | PASS |
| Warm-up (document pipeline built) | PASS (41.8 s) | PASS (25.2 s) |
| Document question: "total sales in 2025" → $61,352 million, SUPPORTED, pp. 95/101/203 | PASS | PASS |
| SQL question: revenue by region (validated join; Europe 22,914,750 · North America 27,715,000 · South America 19,447,300) | PASS | PASS |
| Hybrid question: Europe 2025 sales, SQL 28,793 and document $28,793 million (pp. 172, 95) | PASS | PASS |
| PDF upload + incremental indexing (`orion_supplier_report.pdf`, 2 chunks) | PASS (4.4 s) | PASS (2.8 s) |
| Index status after upload = 783 | PASS | PASS |
| Duplicate refused: same bytes under a new name | PASS | PASS |
| Duplicate refused: existing file name | PASS | PASS |
| No file written for refused uploads | PASS | PASS |
| Multi-document retrieval: new PDF cited, "4250 tonnes" | PASS | PASS |
| Original document still answered after upload | PASS | PASS |
| Rebuild index (re-embeds library) → 783 vectors | PASS | PASS |
| Ids after rebuild are exactly 0..782 (no stale points) | PASS | PASS |
| Multi-document retrieval after rebuild | PASS | PASS |
| **Total** | **15 / 15** | **15 / 15** |

The two rebuild times (Qdrant 401 s vs ChromaDB 54 s) are **not** a backend comparison. The Qdrant rebuild ran while a browser-test rebuild was embedding on the same CPU, whereas the ChromaDB run had the machine to itself. In both cases the time is almost entirely BGE embedding (§4.3).

### Browser smoke test (Streamlit UI, both backends)

Each app ran on its own scratch copy (`VECTOR_DB=chroma` on port 8512, `VECTOR_DB=qdrant` on port 8511) and was driven through the real UI:

| UI check | Qdrant | ChromaDB |
|---|---|---|
| Settings panel shows the backend ("Vector index (Qdrant)" / "Vector index (ChromaDB)") and "Document search Ready" | ✔ | ✔ |
| Upload `vega_fleet_report.pdf` → "Added …: 2 pages, 2 chunks indexed" | ✔ | ✔ |
| Same content uploaded as `vega_copy.pdf` → refused ("has the same content as …"), library stays at 2 documents | ✔ | ✔ |
| Question about the new PDF → "1875 containers", SUPPORTED, cites `vega_fleet_report.pdf` pp. 1–2 (identical answer and sources on both) | ✔ | ✔ |
| SQL question → Europe sales 29,952 → 28,793, −1,159 (−3.87%), scope check shown | ✔ | ✔ |
| Rebuild document index → "Index rebuilt: 783 vectors", both documents still indexed | ✔ | ✔ |
| Hybrid question after the rebuild → SQL 28,793 + document $28,793 million (pp. 95, 172), SUPPORTED | ✔ | ✔ |

The first Qdrant UI rebuild was cut off when its preview server was stopped mid-embedding, which is how bug 2 in §1 was found. After the fix, the UI rebuild was run again and completed.

---

## 6. Answer benchmark (benchmark v2, 25 questions, identical settings)

Settings, the same for both backends and recorded in each checkpoint's fingerprint (the fingerprints are identical apart from backend and index path):
- benchmark `benchmark_v2.json` (SHA-256 recorded);
- PDF `annual_report.pdf`;
- `llama3.2:3b` with temperature 0 and seed 42;
- hybrid BM25 + vector (RRF 0.6/0.4, k=60), cross-encoder rerank, 5 context chunks;
- citation validation on.

The runs were sequential (Qdrant, then ChromaDB) with nothing else using Ollama. Every answer was appended to `answers_<backend>.jsonl` and flushed to disk as soon as it was produced. Grading uses the restored historical grader (`app/evaluation`) and the unchanged grading logic.

| Metric | Qdrant | ChromaDB |
|---|---|---|
| Answer accuracy (correct, 22 answerable) | **0.9545** (21 / 22) | **0.9545** (21 / 22) |
| Correct or partially correct | 1.0 | 1.0 |
| Mean completeness | 0.9394 | 0.9394 |
| Citation precision, micro / macro | 0.4286 / 0.4470 | 0.4286 / 0.4470 |
| Citation fact recall | 1.0 | 1.0 |
| Numeric facts supported by a citation | 0.8636 | 0.8636 |
| Context fact recall (5 chunks) | 1.0 | 1.0 |
| Supported-claim rate (system validator) | 0.7838 | 0.7838 |
| Answers with numbers not found in citations | 2 | 2 |
| **Numerical correctness**: 24 numeric facts, value found / unit ok / period ok / entity ok / fully matched | 1.0 / 0.9583 / 0.9565 / 1.0 / **0.9167** | 1.0 / 0.9583 / 0.9565 / 1.0 / **0.9167** |
| **Abstention** (3 unanswerable): correct abstention / false-answer rate / invented numbers | 1.0 / 0.0 / 0 | 1.0 / 0.0 / 0 |
| False abstention on answerable questions | 0.0 | 0.0 |
| Errors | 0 | 0 |
| Wall-clock, 25 questions (after warm-up) | 79.8 s (3.2 s/q) | 156.8 s (6.3 s/q) |

**Questions graded differently between backends: none.** The `metrics`, `numerical` and `abstention` sections of the two summaries are identical.

### Investigation of the differences

- **Retrieved context:** identical text and order for **25 / 25** questions, which matches §4.1.
- **Answer text:** word-for-word identical for **22 / 25**. The three that differ (Q001, Q014, Q020) differ only in wording:
  - Q001: "steel production and mining" vs "integrated steel and mining";
  - Q014: "capital expenditures … $4.3 billion" vs "total capital expenditures … $4.3 billion";
  - Q020: "43,878 full-time equivalent employees" vs "approximately 43,878 full-time equivalent ("FTE") employees".
  Every number is the same. In Q014 the third citation differs (p. 273 vs p. 16) because citations are selected to match the answer sentence. Grades are unaffected.
- **Cause:** run-to-run variation in Ollama generation, not the backend. Those three questions were asked twice more **on Qdrant only**, with the same process and settings (`measurements/repeat_variance_qdrant.json`). The first repeat reproduced the Qdrant wording exactly, and the second reproduced the ChromaDB wording exactly, for all three questions. With identical prompts, temperature 0 and a fixed seed still did not make `llama3.2:3b` byte-deterministic across calls on this machine.
- **Wall-clock difference:** generation dominates per-question time. Measured retrieval latency differs by about 0.5 s per question at most (rerank, §4.2), so the 3.1 s/question gap mainly reflects Ollama and machine state during a single run each. Treat it as an observation, not a backend property. No settings were tuned to the benchmark.

### Running or resuming the answer benchmarks yourself

Run these from a PowerShell prompt in the project folder. Close the Streamlit app first: embedded Qdrant allows only one process to open `data/qdrant`.

```powershell
cd C:\Users\aksha\Desktop\InsightRAG
```
```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
```
```powershell
.venv\Scripts\python.exe scripts\evaluate_answers_backend.py --backend qdrant
```
```powershell
.venv\Scripts\python.exe scripts\evaluate_answers_backend.py --backend chroma
```
```powershell
.venv\Scripts\python.exe scripts\evaluate_answers_backend.py --status
```
```powershell
.venv\Scripts\python.exe scripts\evaluate_answers_backend.py --compare
```

- **Resuming:** run the same `--backend` command again. Questions already in `data/evaluation/phase5_1/answers_<backend>.jsonl` are skipped, and grading runs automatically once all 25 are present. A torn last line, for example after a power cut, is dropped and that question is re-asked.
- **Safety:** if the benchmark file, its questions, the backend, the index, the model or the generation and retrieval settings have changed, the runner refuses to resume. Add `--restart` to start over; the old checkpoint is kept as `answers_<backend>.jsonl.bak-<time>`.
- **Other flags:** `--limit N` answers at most N pending questions and then stops. `--grade-only` re-grades a complete checkpoint without loading any models.
- **Why the offline variables:** they make the cached models load without contacting the Hugging Face Hub. In this session, the first attempt hung for more than 10 minutes on a stalled Hub connection before answering anything. Both of the current checkpoints are complete (25 / 25), so running the commands above only re-grades the existing checkpoints. Add `--restart` to produce a fresh run.

---

## 7. Tests

### 7.1 Results (after the Qdrant stale-point fix and the rebuild fix)

| Suite | Command | Result |
|---|---|---|
| Unit | `.venv\Scripts\python.exe -m pytest -q` | **506 passed**, 3 deselected (the integration tests) |
| Integration | `.venv\Scripts\python.exe -m pytest -q -m integration` | **3 passed** (real BGE embeddings, real BGE ranking on both backends, Qdrant round trip) |

The Phase 5.1 tests include:
- `app/test_vector_backends.py`, with 26 test functions (37 collected cases), covering:
  - backend selection and path handling;
  - a contract test run on **both** backends: empty store, add/count/ids, cosine scores, cross-backend score equality, upsert replace, delete/reset, `iter_points` round trip, persistence after reopening;
  - Chroma cosine config and metadata encode/decode;
  - the retriever with an injected store;
  - migration (copy, refusal without `--overwrite`, error cases, CLI exit codes);
  - ingest on each backend;
  - a real-embedding ranking-equality test;
  - the stale-point regression test.
- Six tests in `app/ui/test_ui.py`: library, append-failure cleanup, config, service on ChromaDB, and the two rebuild-safety tests.
- Seven checkpoint tests in `app/evaluation/test_answer_checkpoints.py`: resume after interruption, limit without grading, refusal on changed settings plus the restart backup, backend mismatch, torn line, status/compare/grade-only, and benchmark-change detection.

### 7.2 The 506 → 377 test-count discrepancy, and the review of the 170 removed tests

| Point | Tests |
|---|---|
| Before Phase 5 (commit `087bf78^`) | 484 |
| + Phase 5 UI tests | 506 |
| − Cleanup ("App only"): 13 test files under `app/evaluation/` plus `app/test_benchmark_dataset.py` | −170 → 336 |
| + Phase 5.1 (first pass) | 377 |
| + restored grader tests (120; one CLI test excluded) + 7 checkpoint tests + 2 rebuild tests | **506 now** |

**Review result:** none of the 170 removed tests imported production code (`app.rag`, `app.structured`, `app.ui` or the CLIs). They covered only evaluation and report tooling that the cleanup had removed: chart-mapping verification, phase report builders, retrieval-comparison CLIs, benchmark validation, structured evaluation, validator audits and the related scripts. **No production functionality lost test coverage.** The answer and retrieval graders and their tests were restored because the Phase 5.1 answer benchmark needs them. The one test of the removed `scripts/evaluate_answers.py` CLI was dropped, since that script no longer exists. `test_benchmark_dataset.py` and `validate_benchmark.py` were not restored because they only validate the benchmark files, which were not changed.

---

## 8. Commands

### Migrate the existing Qdrant index to ChromaDB

Close any running InsightRAG app first.

```powershell
.venv\Scripts\python.exe scripts\migrate_qdrant_to_chroma.py
```
To replace an existing ChromaDB index:
```powershell
.venv\Scripts\python.exe scripts\migrate_qdrant_to_chroma.py --overwrite
```
To use non-default locations:
```powershell
.venv\Scripts\python.exe scripts\migrate_qdrant_to_chroma.py --qdrant-path data\qdrant --chroma-path data\chromadb
```

### Switch backends

Run with ChromaDB (current PowerShell session only):
```powershell
$env:VECTOR_DB = "chroma"; .venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Back to Qdrant (the default):
```powershell
Remove-Item Env:VECTOR_DB; .venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Index a PDF directly into a chosen backend:
```powershell
.venv\Scripts\python.exe -m app.ingest --pdf data\documents\annual_report.pdf --vector-db chroma
```
Ask questions from the command line on a chosen backend:
```powershell
.venv\Scripts\python.exe -m app.assistant --vector-db chroma
```

Each backend keeps its own index (`data/qdrant` and `data/chromadb`). Documents added in the app while using one backend are not added to the other. After switching, use **Rebuild document index** in the app's Settings panel, or re-run the migration, to bring the other index up to date.

---

## 9. Limitations

- **ChromaDB has no `close()`.** The adapter releases the client by clearing Chroma's shared system cache. That cache is process-wide, so it also closes any other Chroma client in the same process. InsightRAG opens one store per process, so this does not affect it today.
- **ChromaDB opens slower and uses more disk:** about 1.7 s to open vs 0.2 s, a 179 ms first query, and about 3.2–3.4× the disk.
- **HNSW is approximate.** On 781 vectors it matched Qdrant exactly, but on much larger corpora its recall may fall slightly below Qdrant's exact local search unless `ef_search` is raised.
- **Embedded Qdrant locks its folder.** Only one process can open `data/qdrant` at a time, so close the app before running the CLI tools, migration or benchmarks.
- **Generation is not fully deterministic.** With temperature 0 and seed 42, Ollama still varied the wording of 3 / 25 answers between calls (§6). This does not change grades on this benchmark, but single-run answer comparisons should be read with that in mind.
- **Single-document benchmark.** The benchmarks use one 291-page report (781 chunks). Backend equivalence on much larger, multi-document indexes was tested only functionally (e2e and browser), not by benchmark.
- **One run per backend.** The answer benchmark was run once per backend, and the wall-clock difference in §6 comes from those single runs.
- **Restored evaluator.** The graders in `app/evaluation` are the historical Phase 2–4 code restored unchanged (apart from removing one obsolete CLI test), so metric definitions match earlier reports.

## 10. Decision

**Qdrant stays the default; ChromaDB is an interchangeable alternative.**

The evidence:
- identical retrieval (all Recall@K, MRR and page-level rankings);
- identical answer-benchmark grades;
- 15 / 15 end-to-end steps and the full browser smoke test passing on both backends;
- a lossless, verified migration.

Nothing measured favours ChromaDB enough to change the default. Qdrant opens faster, has a faster first query, uses less disk and is what existing installations already use. ChromaDB is a better fit only if you specifically want its ecosystem or tooling.
