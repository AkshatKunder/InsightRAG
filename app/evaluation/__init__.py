"""Benchmark evaluation for InsightRAG (restored in Phase 5.1 for the backend answer comparison).

``retrieval_metrics`` / ``retrieval_evaluator`` score retrieval; ``answer_checks`` / ``answer_evaluator`` /
``numerical_evaluator`` grade answers, citations, numbers and abstention deterministically (no LLM judge);
``answer_pipeline`` runs the production pipeline per question. ``scripts/evaluate_answers_backend.py`` uses
them with per-question checkpoints. None of these modules loads models, a vector store or Ollama itself.
"""
