"""Resumable answer evaluation of the document pipeline on one vector backend (Phase 5.1).

    python scripts/evaluate_answers_backend.py --backend qdrant
    python scripts/evaluate_answers_backend.py --backend chroma
    python scripts/evaluate_answers_backend.py --status                 # progress of both backends
    python scripts/evaluate_answers_backend.py --compare                # table once both are complete
    python scripts/evaluate_answers_backend.py --backend chroma --grade-only

Every benchmark question (benchmark v2, 25 questions) is answered by the production pipeline
(``app.rag.pipeline.build_pipeline``: hybrid top 20 of 50 -> rerank top 5 -> generate -> citations ->
validation, deterministic generation: temperature 0, seed 42) with ``VECTOR_DB`` set to the backend.
Each finished question is appended to ``<output-dir>/answers_<backend>.jsonl`` and flushed to disk at
once, so an interrupted run loses at most the question in progress. Running the same command again
resumes after the last completed question.

Before resuming, the checkpoint's header is compared with the current run (benchmark file hash and
question ids, backend, index folder and vector count, model, generation options, pipeline settings).
If anything differs the script stops; ``--restart`` keeps the old file as ``*.jsonl.bak-<time>`` and
starts again. Grading uses the unchanged Phase 2/3 graders (``app.evaluation``), no LLM judge.

Close the web app before running on Qdrant (embedded Qdrant is opened by one process only). Run the two
backends one after the other, not in parallel, so both see the same Ollama load and settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.answer_evaluator import aggregate_runs, evaluate_run  # noqa: E402
from app.evaluation.numerical_evaluator import abstention_summary, numerical_run_summary  # noqa: E402
from app.evaluation.retrieval_evaluator import load_benchmark  # noqa: E402

BACKENDS = ("qdrant", "chroma")
DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "evaluation" / "benchmark_v2.json"
DEFAULT_PDF = PROJECT_ROOT / "data" / "documents" / "annual_report.pdf"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "phase5_1"
OPTIONS = {"temperature": 0, "seed": 42}
FORMAT_VERSION = 1


class CheckpointError(RuntimeError):
    pass


def checkpoint_path(output_dir: Path, backend: str) -> Path:
    return Path(output_dir) / f"answers_{backend}.jsonl"


def summary_path(output_dir: Path, backend: str) -> Path:
    return Path(output_dir) / f"answers_{backend}_summary.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_checkpoint(path: Path) -> tuple[dict | None, list[dict]]:
    """Header and completed records. A torn last line (crash while writing) is dropped from the file."""

    if not path.exists():
        return None, []
    header, records, good_bytes = None, [], 0
    with open(path, "rb") as handle:
        for raw in handle:
            try:
                entry = json.loads(raw.decode("utf-8"))
                if not raw.endswith(b"\n"):
                    raise ValueError("incomplete line")
            except (ValueError, UnicodeDecodeError):
                break  # everything after the last complete line is discarded
            good_bytes += len(raw)
            if entry.get("type") == "header":
                header = entry
            elif entry.get("type") == "record":
                records.append(entry)
    if good_bytes != path.stat().st_size:
        with open(path, "r+b") as handle:
            handle.truncate(good_bytes)
    if records and header is None:
        raise CheckpointError(f"{path} has records but no header.")
    return header, records


def append_line(path: Path, entry: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def fingerprint_differences(saved: dict, current: dict) -> list[str]:
    keys = sorted(set(saved) | set(current))
    return [f"{k}: checkpoint={saved.get(k)!r} now={current.get(k)!r}" for k in keys if saved.get(k) != current.get(k)]


def build_fingerprint(benchmark_path: Path, benchmark: dict, backend: str, store, settings: dict) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "benchmark_file": Path(benchmark_path).name,
        "benchmark_sha256": file_sha256(benchmark_path),
        "question_ids": [q["id"] for q in benchmark["questions"]],
        "backend": backend,
        "index_path": str(Path(store.path).resolve()),
        "index_vectors": store.count_documents(),
        "generation": settings.get("generation"),
        "pipeline": settings.get("pipeline"),
    }


def run_pending(benchmark: dict, answer_question, path: Path, pending: list[dict], log=print) -> None:
    from app.evaluation.answer_pipeline import PipelineComponents, run_question

    unused = lambda *a, **k: None  # noqa: E731  (answer_question replaces the step callables)
    components = PipelineComponents(retrieve=unused, rerank=unused, generate=unused, select_citations=unused,
                                    validate=unused, answer_question=answer_question)
    total = len(benchmark["questions"])
    done = total - len(pending)
    for question in pending:
        done += 1
        log(f"[{done}/{total}] {question['id']}: {question['question'][:80]}")
        record = run_question(question["question"], components)
        append_line(path, {"type": "record", "id": question["id"], "question": question["question"],
                           "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record})
        log(f"    {record.get('timings', {}).get('total_s', '?')}s, status="
            f"{(record.get('validation') or {}).get('overall_status')}, error={record.get('error')}")


def grade(benchmark: dict, records: list[dict]) -> dict:
    """The Phase 2/3 grading on one run of completed records (as ``run_benchmark`` would return them)."""

    by_id = {r["id"]: r for r in records}
    run = {"run": 1, "questions": [by_id[q["id"]] for q in benchmark["questions"] if q["id"] in by_id]}
    graded = evaluate_run(benchmark, run)
    return {"run_result": graded, "aggregate": aggregate_runs([graded]), "numerical": numerical_run_summary(graded),
            "abstention": abstention_summary([graded])}


def evaluate(backend: str, benchmark_path: Path = DEFAULT_BENCHMARK, pdf: Path = DEFAULT_PDF,
             output_dir: Path = DEFAULT_OUTPUT, restart: bool = False, limit: int | None = None,
             pipeline_factory=None, log=print) -> dict:
    """Answer the pending questions, then grade once every question has a record."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = load_benchmark(benchmark_path)
    path = checkpoint_path(output_dir, backend)

    os.environ["VECTOR_DB"] = backend  # read by create_vector_store() inside build_pipeline
    if pipeline_factory is None:
        from app.rag.pipeline import build_pipeline

        pipeline_factory = lambda: build_pipeline(str(pdf), generation_options=dict(OPTIONS))  # noqa: E731
    rag = pipeline_factory()
    store = rag.retriever.vector_retriever.vector_store
    try:
        if getattr(store, "backend", backend) != backend:
            raise CheckpointError(f"Pipeline opened {store.backend}, expected {backend}.")
        current = build_fingerprint(benchmark_path, benchmark, backend, store, rag.settings())
        header, records = read_checkpoint(path)
        if header is not None:
            differences = fingerprint_differences(header["fingerprint"], current)
            if differences and not restart:
                raise CheckpointError("The checkpoint was made with different settings and cannot be resumed:\n  "
                                      + "\n  ".join(differences) + "\nUse --restart to start over (the old file is kept).")
        if restart and path.exists():
            backup = path.with_name(path.name + ".bak-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
            path.rename(backup)
            log(f"Previous checkpoint kept as {backup.name}")
            header, records = None, []
        if header is None:
            append_line(path, {"type": "header", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "fingerprint": current})
        done_ids = {r["id"] for r in records}
        pending = [q for q in benchmark["questions"] if q["id"] not in done_ids]
        log(f"{backend}: {len(done_ids)}/{len(benchmark['questions'])} questions already done; {len(pending)} to run.")
        if limit is not None:
            pending = pending[:limit]
        started = time.perf_counter()
        run_pending(benchmark, rag.answer, path, pending, log)
        log(f"Ran {len(pending)} question(s) in {time.perf_counter() - started:.0f}s.")
    finally:
        store.close()
    return grade_checkpoint(backend, benchmark_path, output_dir, log)


def grade_checkpoint(backend: str, benchmark_path: Path = DEFAULT_BENCHMARK, output_dir: Path = DEFAULT_OUTPUT,
                     log=print) -> dict:
    benchmark = load_benchmark(benchmark_path)
    header, records = read_checkpoint(checkpoint_path(output_dir, backend))
    if header is None:
        raise CheckpointError(f"No checkpoint for {backend} in {output_dir}.")
    if header["fingerprint"]["benchmark_sha256"] != file_sha256(benchmark_path):
        raise CheckpointError("The benchmark file changed since the checkpoint was written.")
    done = {r["id"] for r in records}
    missing = [q["id"] for q in benchmark["questions"] if q["id"] not in done]
    status = {"backend": backend, "completed": len(done), "total": len(benchmark["questions"]), "missing": missing,
              "complete": not missing}
    if missing:
        log(f"{backend}: {len(done)}/{status['total']} done; not graded yet (missing {', '.join(missing)}).")
        return status
    graded = grade(benchmark, records)
    timings = [r.get("timings", {}).get("total_s") for r in records if r.get("timings", {}).get("total_s")]
    summary = {**status, "fingerprint": header["fingerprint"], "graded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "seconds_total": round(sum(timings), 1), "seconds_per_question": round(sum(timings) / len(timings), 1) if timings else None,
               "metrics": graded["run_result"]["metrics"], "numerical": graded["numerical"], "abstention": graded["abstention"],
               "per_question": [{"id": r["id"], "category": r["category"], "label": r["label"], "completeness": r["completeness"]}
                                for r in graded["run_result"]["answerable"]],
               "unanswerable": [{"id": r["id"], "abstained": r["abstained"], "false_answer": r["false_answer"]}
                                for r in graded["run_result"]["unanswerable"]]}
    summary_path(output_dir, backend).write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    m = summary["metrics"]
    log(f"{backend}: graded. answer accuracy {m['answerable']['answer_accuracy']}, citation precision "
        f"{m['answerable']['citation_precision_micro']}, correct abstention {m['unanswerable']['correct_abstention_rate']}")
    return summary


COMPARE_ROWS = [
    ("Answer accuracy (correct)", ("answerable", "answer_accuracy")),
    ("Correct or partially correct", ("answerable", "correct_or_partial_rate")),
    ("Mean completeness", ("answerable", "mean_completeness")),
    ("False abstention rate", ("answerable", "false_abstention_rate")),
    ("Citation precision (micro)", ("answerable", "citation_precision_micro")),
    ("Citation precision (macro)", ("answerable", "citation_precision_macro")),
    ("Citation fact recall", ("answerable", "citation_fact_recall")),
    ("Numeric facts supported by a citation", ("answerable", "matched_numeric_fact_citation_support")),
    ("Context fact recall (5 chunks)", ("answerable", "context_fact_recall")),
    ("Supported claim rate (system validator)", ("answerable", "supported_claim_rate")),
    ("Answers with numbers not in citations", ("answerable", "answers_with_numbers_not_in_citations")),
    ("Correct abstention (unanswerable)", ("unanswerable", "correct_abstention_rate")),
    ("False answer rate (unanswerable)", ("unanswerable", "false_answer_rate")),
    ("Errors", ("answerable", "error_rate")),
]


def compare(output_dir: Path = DEFAULT_OUTPUT) -> str:
    summaries = {}
    for backend in BACKENDS:
        path = summary_path(output_dir, backend)
        if not path.exists():
            return f"{backend}: no graded summary yet (run the benchmark to completion first)."
        summaries[backend] = json.loads(path.read_text(encoding="utf-8"))
    lines = ["| Metric | Qdrant | ChromaDB |", "|---|---|---|"]
    for label, (section, key) in COMPARE_ROWS:
        lines.append(f"| {label} | " + " | ".join(str(summaries[b]["metrics"][section].get(key)) for b in BACKENDS) + " |")
    labels = {b: {q["id"]: q["label"] for q in summaries[b]["per_question"]} for b in BACKENDS}
    different = [i for i in labels["qdrant"] if labels["qdrant"][i] != labels["chroma"].get(i)]
    lines.append("")
    lines.append(f"Questions graded differently: {', '.join(different) if different else 'none'}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--restart", action="store_true", help="Start over; the old checkpoint is kept as a .bak file")
    parser.add_argument("--limit", type=int, help="Answer at most this many pending questions, then stop")
    parser.add_argument("--grade-only", action="store_true", help="Grade the checkpoint without loading models")
    parser.add_argument("--status", action="store_true", help="Show checkpoint progress for both backends")
    parser.add_argument("--compare", action="store_true", help="Compare the graded summaries of both backends")
    args = parser.parse_args(argv)
    try:
        if args.status:
            for backend in BACKENDS:
                header, records = read_checkpoint(checkpoint_path(args.output_dir, backend))
                total = len(header["fingerprint"]["question_ids"]) if header else len(load_benchmark(args.benchmark)["questions"])
                print(f"{backend}: {len(records)}/{total} questions done"
                      + (f" (last: {records[-1]['id']} at {records[-1].get('finished_at')})" if records else ""))
            return 0
        if args.compare:
            print(compare(args.output_dir))
            return 0
        if not args.backend:
            parser.error("--backend is required")
        if args.grade_only:
            grade_checkpoint(args.backend, args.benchmark, args.output_dir)
        else:
            evaluate(args.backend, args.benchmark, args.pdf, args.output_dir, restart=args.restart, limit=args.limit)
    except CheckpointError as error:
        print(f"Stopped: {error}")
        return 2
    except Exception as error:
        if "already accessed by another instance" in str(error):
            print("Stopped: data/qdrant is open in another process (the web app or app.main). Close it and run again.")
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
