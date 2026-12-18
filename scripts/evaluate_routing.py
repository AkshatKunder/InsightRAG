"""Routing benchmark: rules only vs rules + LLM fallback vs LLM only (Phase 5.2).

    python scripts/evaluate_routing.py                 # all three strategies, writes data/evaluation/routing/
    python scripts/evaluate_routing.py --rules-only    # no model calls

A prediction is correct when it is one of the question's ``acceptable_routes``
(``expected_route`` is also reported as a strict score). The model is asked once
per question with the production prompt (temperature 0, seed 42); "rules + LLM
fallback" uses that answer only for the questions where the rules fell through
to their default, exactly as the app does, and "LLM only" uses it for every
question (an unusable reply counts as the default route, ``document``).

The document vocabulary and document profiles are read from the existing vector
index payloads (no re-embedding); the schema comes from the SQLite database.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.structured.engine import document_vocabulary  # noqa: E402
from app.structured.ingestion import DEFAULT_DB  # noqa: E402
from app.structured.llm_router import ROUTES, LLMRouter, document_profiles, needs_fallback  # noqa: E402
from app.structured.router import classify  # noqa: E402
from app.structured.schema import discover  # noqa: E402

DEFAULT_BENCHMARK = ROOT / "data/evaluation/routing_benchmark_v1.json"
DEFAULT_OUTPUT = ROOT / "data/evaluation/routing"
OPTIONS = {"temperature": 0, "seed": 42}
STRATEGIES = ("rules", "rules_llm_fallback", "llm_only")
LABELS = {"rules": "Rules only (current default)", "rules_llm_fallback": "Rules + LLM fallback",
          "llm_only": "LLM only (reference)"}


def load_chunks(backend: str | None = None, path: str | None = None) -> list[dict]:
    from app.rag.vector_store import create_vector_store

    store = create_vector_store(backend, path)
    try:
        return [{"text": p.get("text", ""), "source": p.get("source"), "page": p.get("page")}
                for _, _, p in store.iter_points(with_vectors=False)]
    finally:
        store.close()


def score(rows: list[dict], key: str) -> dict:
    n = len(rows)
    correct = sum(r[key] in r["acceptable_routes"] for r in rows)
    strict = sum(r[key] == r["expected_route"] for r in rows)
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 4) if n else None,
            "strict_accuracy": round(strict / n, 4) if n else None}


def confusion(rows: list[dict], key: str) -> dict:
    table = {e: {p: 0 for p in ROUTES} for e in ROUTES}
    for r in rows:
        table[r["expected_route"]][r[key]] += 1
    return table


def evaluate(benchmark_path: Path = DEFAULT_BENCHMARK, db_path: Path = DEFAULT_DB, chunks: list[dict] | None = None,
             complete=None, use_llm: bool = True, log=print) -> dict:
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    schema = discover(db_path)
    chunks = load_chunks() if chunks is None else chunks
    vocab = document_vocabulary(chunks)
    profiles = document_profiles(chunks)
    if use_llm and complete is None:
        from app.rag.generator import complete as ollama_complete

        complete = lambda prompt: ollama_complete(prompt, dict(OPTIONS))[0]  # noqa: E731
    router = LLMRouter(complete, profiles) if use_llm else None

    rows = []
    for i, q in enumerate(benchmark["questions"], 1):
        started = time.perf_counter()
        rules = classify(q["question"], schema, vocab)
        rules_ms = (time.perf_counter() - started) * 1000
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "expected_route": q["expected_route"], "acceptable_routes": q["acceptable_routes"],
               "rules": rules["route"], "rules_signals": {k: v for k, v in rules["signals"].items() if v},
               "rules_ms": round(rules_ms, 3), "fallback_needed": needs_fallback(rules)}
        if router is not None:
            decision = router.decide(q["question"], schema)
            row["llm"] = decision["route"] or "document"
            row["llm_raw"] = decision["raw"]
            row["llm_reason"] = decision["reason"]
            row["llm_error"] = decision["error"]
            row["llm_seconds"] = decision["seconds"]
            row["llm_only"] = row["llm"]
            row["rules_llm_fallback"] = (decision["route"] or rules["route"]) if row["fallback_needed"] else rules["route"]
        log(f"[{i}/{len(benchmark['questions'])}] {q['id']} expected={q['expected_route']:8} rules={row['rules']:8}"
            + (f" fallback={row['rules_llm_fallback']:8} llm={row['llm_only']:8}" if router else "")
            + f"  {q['question'][:70]}")
        rows.append(row)

    strategies = [s for s in STRATEGIES if s == "rules" or router is not None]
    results = {
        "benchmark": {"name": benchmark["name"], "version": benchmark["version"], "file": str(Path(benchmark_path).name),
                      "questions": len(rows)},
        "settings": {"model_options": OPTIONS if router else None, "tables": [t.name for t in schema.tables],
                     "documents": [{k: p[k] for k in ("source", "pages")} for p in profiles],
                     "fallback_rule": "LLM consulted only when the rules return their default (document, no report reference)"},
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall": {s: score(rows, s) for s in strategies},
        "by_category": {c: {s: score([r for r in rows if r["category"] == c], s) for s in strategies}
                        for c in dict.fromkeys(r["category"] for r in rows)},
        "confusion": {s: confusion(rows, s) for s in strategies},
        "llm_calls": {"rules_llm_fallback": sum(r["fallback_needed"] for r in rows),
                      "llm_only": len(rows) if router else 0},
        "latency": {"rules_ms_mean": round(statistics.mean(r["rules_ms"] for r in rows), 3)},
        "changes_vs_rules": {},
        "questions": rows,
    }
    if router is not None:
        seconds = [r["llm_seconds"] for r in rows]
        results["latency"].update({"llm_call_s_mean": round(statistics.mean(seconds), 3),
                                   "llm_call_s_p95": round(sorted(seconds)[max(0, int(0.95 * len(seconds)) - 1)], 3),
                                   "llm_call_s_max": round(max(seconds), 3)})
        results["llm_unusable_replies"] = sum(1 for r in rows if r["llm_error"])
        for s in ("rules_llm_fallback", "llm_only"):
            fixed = [r["id"] for r in rows if r["rules"] not in r["acceptable_routes"] and r[s] in r["acceptable_routes"]]
            broken = [r["id"] for r in rows if r["rules"] in r["acceptable_routes"] and r[s] not in r["acceptable_routes"]]
            results["changes_vs_rules"][s] = {"fixed": fixed, "broken": broken}
    return results


def to_markdown(results: dict) -> str:
    strategies = list(results["overall"])
    lines = [f"# Routing benchmark results ({results['benchmark']['name']}, {results['benchmark']['questions']} questions)", "",
             f"Run at {results['run_at']}. A route is correct when it can answer the question (`acceptable_routes`); "
             "strict accuracy requires the single `expected_route`.", "",
             "| Strategy | Accuracy | Strict accuracy | LLM calls |", "|---|---|---|---|"]
    for s in strategies:
        o = results["overall"][s]
        lines.append(f"| {LABELS[s]} | {o['accuracy']:.2%} ({o['correct']}/{o['n']}) | {o['strict_accuracy']:.2%} | "
                     f"{results['llm_calls'].get(s, 0)} |")
    lines += ["", "## By category", "", "| Category | n | " + " | ".join(LABELS[s] for s in strategies) + " |",
              "|---|---|" + "---|" * len(strategies)]
    for cat, scores in results["by_category"].items():
        n = scores["rules"]["n"]
        lines.append(f"| {cat} | {n} | " + " | ".join(f"{scores[s]['correct']}/{n}" for s in strategies) + " |")
    lines += ["", "## Latency", ""] + [f"- {k}: {v}" for k, v in results["latency"].items()]
    if results.get("changes_vs_rules"):
        lines += ["", "## Changes compared with the rules", ""]
        for s, change in results["changes_vs_rules"].items():
            lines.append(f"- {LABELS[s]}: fixed {change['fixed'] or 'none'}; broke {change['broken'] or 'none'}")
        lines.append(f"- Unusable model replies: {results.get('llm_unusable_replies', 0)}")
    lines += ["", "## Misrouted questions", "", "| Id | Category | Expected | " + " | ".join(LABELS[s] for s in strategies)
              + " | Question |", "|---|---|---|" + "---|" * len(strategies) + "---|"]
    for r in results["questions"]:
        if any(r[s] not in r["acceptable_routes"] for s in strategies):
            cells = [(r[s] if r[s] in r["acceptable_routes"] else f"**{r[s]}** ✗") for s in strategies]
            lines.append(f"| {r['id']} | {r['category']} | {'/'.join(r['acceptable_routes'])} | " + " | ".join(cells)
                         + f" | {r['question']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rules-only", action="store_true", help="Evaluate the rules without calling the model")
    args = parser.parse_args(argv)
    if not args.rules_only:
        try:
            import ollama

            ollama.list()
        except Exception as error:  # noqa: BLE001
            print(f"Ollama is not reachable ({type(error).__name__}). Start Ollama, or use --rules-only.")
            return 2
    results = evaluate(args.benchmark, args.db, use_llm=not args.rules_only)
    unusable = results.get("llm_unusable_replies", 0)
    if unusable:
        errors = sorted({r["llm_error"].split(":")[0] for r in results["questions"] if r.get("llm_error")})
        print(f"\nWARNING: {unusable} of {len(results['questions'])} model replies were unusable ({', '.join(errors)}); "
              "the LLM figures are not a valid measurement.")
        if unusable == len(results["questions"]):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "routing_results_INVALID.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
            print("No model reply was usable; nothing reported (raw run kept as routing_results_INVALID.json).")
            return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_rules_only" if args.rules_only else ""
    (args.output_dir / f"routing_results{suffix}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (args.output_dir / f"routing_results{suffix}.md").write_text(to_markdown(results), encoding="utf-8")
    print()
    for s, o in results["overall"].items():
        print(f"{LABELS[s]:32} accuracy {o['accuracy']:.2%} ({o['correct']}/{o['n']})  strict {o['strict_accuracy']:.2%}")
    print(f"\nWritten to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
