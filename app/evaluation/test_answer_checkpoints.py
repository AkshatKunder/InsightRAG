"""Resumable answer evaluation (scripts/evaluate_answers_backend.py) with a fake pipeline: no models, Ollama or index."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data" / "evaluation" / "benchmark_v2.json"


def _module():
    spec = importlib.util.spec_from_file_location("evaluate_answers_backend", ROOT / "scripts" / "evaluate_answers_backend.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeStore:
    def __init__(self, backend, vectors=781, path="fake-index"):
        self.backend, self.path, self.vectors, self.closed = backend, path, vectors, False

    def count_documents(self, source=None):
        return self.vectors

    def close(self):
        self.closed = True


class FakeRAG:
    def __init__(self, backend, vectors=781, fail_on=None):
        self.store = FakeStore(backend, vectors)
        self.retriever = type("R", (), {})()
        self.retriever.vector_retriever = type("V", (), {"vector_store": self.store})()
        self.asked, self.fail_on = [], fail_on

    def settings(self):
        return {"pipeline": {"retrieve_top_k": 20}, "generation": {"model": "llama3.2:3b", "options": {"temperature": 0, "seed": 42}}}

    def answer(self, question):
        if self.fail_on and self.fail_on in question:
            raise KeyboardInterrupt  # simulates the process being stopped mid-question
        self.asked.append(question)
        chunk = {"source": "annual_report.pdf", "page": 3, "text": "ArcelorMittal is a steel and mining company."}
        return {"answer": "I could not find this information in the provided document.", "context": [chunk],
                "citations": [], "validation": {"overall_status": "ABSTAINED", "reason": "test", "claims": []}}


def _questions():
    return json.loads(BENCHMARK.read_text(encoding="utf-8"))["questions"]


def test_interrupted_run_resumes_without_repeating_questions(tmp_path):
    m = _module()
    questions = _questions()
    first = FakeRAG("chroma", fail_on=questions[3]["question"])
    with pytest.raises(KeyboardInterrupt):
        m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, pipeline_factory=lambda: first, log=lambda *_: None)
    header, records = m.read_checkpoint(m.checkpoint_path(tmp_path, "chroma"))
    assert header["fingerprint"]["backend"] == "chroma" and [r["id"] for r in records] == [q["id"] for q in questions[:3]]
    assert first.store.closed, "the store is closed even when the run stops"

    second = FakeRAG("chroma")
    summary = m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, pipeline_factory=lambda: second, log=lambda *_: None)
    assert second.asked == [q["question"] for q in questions[3:]], "completed questions are not asked again"
    assert summary["complete"] and summary["completed"] == len(questions)
    saved = json.loads(m.summary_path(tmp_path, "chroma").read_text(encoding="utf-8"))
    assert saved["metrics"]["unanswerable"]["correct_abstention_rate"] == 1.0
    assert saved["metrics"]["answerable"]["false_abstention_rate"] == 1.0  # the fake abstains on everything


def test_limit_stops_early_and_does_not_grade(tmp_path):
    m = _module()
    status = m.evaluate("qdrant", BENCHMARK, output_dir=tmp_path, limit=2, pipeline_factory=lambda: FakeRAG("qdrant"),
                        log=lambda *_: None)
    assert status["completed"] == 2 and not status["complete"]
    assert not m.summary_path(tmp_path, "qdrant").exists(), "a partial run is never graded as if complete"


def test_changed_settings_refuse_to_resume_and_restart_keeps_old_file(tmp_path):
    m = _module()
    m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, limit=1, pipeline_factory=lambda: FakeRAG("chroma"), log=lambda *_: None)
    with pytest.raises(m.CheckpointError, match="index_vectors"):
        m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, limit=1, pipeline_factory=lambda: FakeRAG("chroma", vectors=783),
                   log=lambda *_: None)
    m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, limit=1, restart=True,
               pipeline_factory=lambda: FakeRAG("chroma", vectors=783), log=lambda *_: None)
    assert len(list(tmp_path.glob("answers_chroma.jsonl.bak-*"))) == 1
    header, records = m.read_checkpoint(m.checkpoint_path(tmp_path, "chroma"))
    assert header["fingerprint"]["index_vectors"] == 783 and len(records) == 1


def test_backend_mismatch_is_refused(tmp_path):
    m = _module()
    with pytest.raises(m.CheckpointError, match="expected chroma"):
        m.evaluate("chroma", BENCHMARK, output_dir=tmp_path, pipeline_factory=lambda: FakeRAG("qdrant"), log=lambda *_: None)


def test_torn_last_line_is_dropped(tmp_path):
    m = _module()
    m.evaluate("qdrant", BENCHMARK, output_dir=tmp_path, limit=2, pipeline_factory=lambda: FakeRAG("qdrant"), log=lambda *_: None)
    path = m.checkpoint_path(tmp_path, "qdrant")
    with open(path, "ab") as handle:
        handle.write(b'{"type": "record", "id": "Q0')  # process killed while writing
    header, records = m.read_checkpoint(path)
    assert len(records) == 2 and path.read_bytes().endswith(b"\n")


def test_grade_only_and_status_and_compare(tmp_path, capsys):
    m = _module()
    for backend in m.BACKENDS:
        m.evaluate(backend, BENCHMARK, output_dir=tmp_path, pipeline_factory=lambda b=backend: FakeRAG(b), log=lambda *_: None)
    assert m.main(["--status", "--output-dir", str(tmp_path)]) == 0
    assert "qdrant: 25/25" in capsys.readouterr().out
    assert m.main(["--backend", "qdrant", "--grade-only", "--output-dir", str(tmp_path)]) == 0
    table = m.compare(tmp_path)
    assert "| Answer accuracy (correct) |" in table and "graded differently: none" in table


def test_benchmark_change_is_detected_when_grading(tmp_path):
    m = _module()
    m.evaluate("qdrant", BENCHMARK, output_dir=tmp_path, limit=1, pipeline_factory=lambda: FakeRAG("qdrant"), log=lambda *_: None)
    other = tmp_path / "bench.json"
    other.write_text(BENCHMARK.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(m.CheckpointError, match="benchmark file changed"):
        m.grade_checkpoint("qdrant", other, tmp_path, log=lambda *_: None)
