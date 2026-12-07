"""Graphitti benchmark harness.

Measures, on a fixed cached corpus (run crawl_corpus.py first):
  extract  - extraction throughput (words/s) and graph hygiene (pronoun nodes)
  routing  - heuristic intent accuracy on benchmarks/routing_eval.json
  retrieval- answer hit@5 / MRR per strategy + routed end-to-end, on qa_eval.json
  latency  - /query path latency: orchestrator rebuilt per query vs cached

Runs against any checkout of the code via --code-root, so the same harness
measures the original code (baseline) and the current code:

    python benchmarks/run_benchmarks.py --code-root . --out results_new.json --full-extract
    python benchmarks/run_benchmarks.py --code-root <baseline> --out results_old.json \
        --triples benchmarks/.cache/triples.json

No LLM key is needed. Without GROQ_API_KEY the pipeline uses its offline paths
(heuristic routing, extractive answers), so every number is deterministic.
Retrieval and latency use the in-memory graph store, so no Neo4j data is touched.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"  # overridden by --cache-dir
PRONOUNS = {"he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs"}
SAMPLE_WORDS_PER_PAGE = 600


def pct(values, p):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def load_pages():
    return json.loads((CACHE / "pages.json").read_text(encoding="utf-8"))


def graph_stats(triples):
    ents = {t["subject"] for t in triples} | {t["object"] for t in triples}
    pron_ents = {e for e in ents if e.lower() in PRONOUNS}
    pron_triples = sum(1 for t in triples if t["subject"].lower() in PRONOUNS or t["object"].lower() in PRONOUNS)
    return {"triples": len(triples), "entities": len(ents), "pronoun_entities": len(pron_ents),
            "triples_touching_pronoun_entities": pron_triples,
            "pct_triples_with_pronoun_entity": round(100 * pron_triples / max(len(triples), 1), 2)}


def bench_extract(pages, full: bool):
    from graphitti.extraction.triple_extractor import extract_triples_from_pages
    from graphitti.extraction.nlp_pipeline import ensure_nltk_data
    ensure_nltk_data()
    out = {}

    sample = [{**p, "text": " ".join(p["text"].split()[:SAMPLE_WORDS_PER_PAGE])} for p in pages]
    words = sum(len(p["text"].split()) for p in sample)
    extract_triples_from_pages([{**sample[0], "text": "Warm up. Apple is a company."}])
    t0 = time.perf_counter()
    triples = extract_triples_from_pages(sample)
    dt = time.perf_counter() - t0
    out["sample"] = {"words": words, "seconds": round(dt, 2), "words_per_s": round(words / dt, 1),
                     **graph_stats(triples)}
    print(f"[extract/sample] {words} words in {dt:.1f}s -> {words / dt:.0f} words/s")

    if full:
        words = sum(len(p["text"].split()) for p in pages)
        t0 = time.perf_counter()
        triples = extract_triples_from_pages(pages)
        dt = time.perf_counter() - t0
        out["full"] = {"pages": len(pages), "words": words, "seconds": round(dt, 2),
                       "words_per_s": round(words / dt, 1), **graph_stats(triples)}
        (CACHE / "triples.json").write_text(json.dumps(triples, ensure_ascii=False), encoding="utf-8")
        print(f"[extract/full] {words} words in {dt:.1f}s, {len(triples)} triples")
    return out


def bench_routing():
    import graphitti.routing.query_router as qr
    data = json.loads((HERE / "routing_eval.json").read_text(encoding="utf-8"))
    floor = 0.55
    correct, reachable, per_intent = 0, set(), {}
    confusion = []
    for row in data:
        r = qr._heuristic_classify(row["query"])
        ok = r["intent"] == row["intent"]
        correct += ok
        stats = per_intent.setdefault(row["intent"], [0, 0])
        stats[0] += ok
        stats[1] += 1
        strategy = qr.STRATEGY_MAP[r["intent"]] if r["confidence"] >= floor else "hybrid_fusion"
        reachable.add(strategy)
        if not ok:
            confusion.append({"query": row["query"], "gold": row["intent"], "pred": r["intent"]})
    acc = correct / len(data)
    print(f"[routing] heuristic accuracy {acc:.1%} ({correct}/{len(data)}), strategies reachable: {sorted(reachable)}")
    return {"n": len(data), "accuracy": round(acc, 4),
            "per_intent_accuracy": {k: round(v[0] / v[1], 3) for k, v in per_intent.items()},
            "strategies_reachable": sorted(reachable), "errors": confusion}


def _build(pages, triples):
    from graphitti.graph.store import InMemoryGraphStore
    from graphitti.orchestration.orchestrator import Orchestrator
    from graphitti.retrieval.text_index import TextChunkStore
    from graphitti.routing.query_router import QueryRouter, RoutingLogger

    text = TextChunkStore()
    text.add_pages(pages)
    graph = InMemoryGraphStore()
    graph.load_triples(triples)
    log_path = os.path.join(tempfile.mkdtemp(), "routing_log.jsonl")
    router = QueryRouter(logger=RoutingLogger(log_path))
    return text, graph, router, Orchestrator


def _hit_rank(evidence, answers):
    for i, e in enumerate(evidence):
        text = (e.get("text") or "").lower()
        if any(a.lower() in text for a in answers):
            return i + 1
    return None


def bench_retrieval(pages, triples):
    text, graph, router, Orchestrator = _build(pages, triples)
    orch = Orchestrator(text, graph, router=router)
    qa = json.loads((HERE / "qa_eval.json").read_text(encoding="utf-8"))

    results = {}
    for name, strategy in orch.strategies.items():
        ranks = []
        for row in qa:
            ids = strategy.retrieve(row["q"], 5)
            try:
                evidence = orch._resolve_evidence(ids, row["q"])
            except TypeError:  # baseline signature has no query argument
                evidence = orch._resolve_evidence(ids)
            ranks.append(_hit_rank(evidence, row["a"]))
        hits = [r for r in ranks if r]
        results[name] = {"hit_at_5": round(len(hits) / len(qa), 4),
                         "mrr": round(sum(1 / r for r in hits) / len(qa), 4)}
        print(f"[retrieval] {name:16} hit@5={results[name]['hit_at_5']:.1%} MRR={results[name]['mrr']:.3f}")

    ranks, retries, reasons, strategies = [], [], {}, {}
    for row in qa:
        res = orch.answer(row["q"])
        ranks.append(_hit_rank(res.get("evidence") or [], row["a"]))
        retries.append(res.get("retries") or 0)
        reasons[res.get("terminated_reason")] = reasons.get(res.get("terminated_reason"), 0) + 1
        strategies[res.get("strategy_used")] = strategies.get(res.get("strategy_used"), 0) + 1
    hits = [r for r in ranks if r]
    results["routed_end_to_end"] = {
        "hit_at_5": round(len(hits) / len(qa), 4), "mrr": round(sum(1 / r for r in hits) / len(qa), 4),
        "avg_retries": round(statistics.mean(retries), 3),
        "queries_with_retry": sum(1 for r in retries if r),
        "terminated_reasons": reasons, "final_strategies": strategies,
    }
    print(f"[retrieval] routed end-to-end hit@5={results['routed_end_to_end']['hit_at_5']:.1%} "
          f"avg_retries={results['routed_end_to_end']['avg_retries']}")
    return {"n_questions": len(qa), "graph": graph_stats(triples), "chunks": len(text), "strategies": results}


def bench_latency(pages, triples, repeats: int):
    text, graph, router, Orchestrator = _build(pages, triples)
    qa = [row["q"] for row in json.loads((HERE / "qa_eval.json").read_text(encoding="utf-8"))]

    build_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        Orchestrator(text, graph, router=router)
        build_times.append((time.perf_counter() - t0) * 1000)

    per_query_build, cached = [], []
    orch = Orchestrator(text, graph, router=router)
    for _ in range(repeats):
        for q in qa:
            t0 = time.perf_counter()
            Orchestrator(text, graph, router=router).answer(q)  # old /query behaviour
            per_query_build.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            orch.answer(q)  # new /query behaviour
            cached.append((time.perf_counter() - t0) * 1000)

    def summary(xs):
        return {"p50_ms": round(pct(xs, 50), 1), "p95_ms": round(pct(xs, 95), 1), "mean_ms": round(statistics.mean(xs), 1)}

    out = {"n_samples": len(cached), "orchestrator_build_ms": round(statistics.median(build_times), 1),
           "rebuild_per_query": summary(per_query_build), "cached_orchestrator": summary(cached)}
    print(f"[latency] build={out['orchestrator_build_ms']}ms  per-query-build p50={out['rebuild_per_query']['p50_ms']}ms "
          f"cached p50={out['cached_orchestrator']['p50_ms']}ms p95={out['cached_orchestrator']['p95_ms']}ms")
    return out


def main():
    global CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", default=str(HERE.parent))
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-extract", action="store_true", help="extract the full corpus and cache triples.json")
    ap.add_argument("--triples", help="use these triples for retrieval/latency instead of extracting")
    ap.add_argument("--sections", default="extract,routing,retrieval,latency")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cache-dir", default=str(CACHE), help="where pages.json / triples.json live")
    args = ap.parse_args()
    CACHE = Path(args.cache_dir)

    sys.path.insert(0, str(Path(args.code_root).resolve()))
    os.environ["GROQ_API_KEY"] = ""  # deterministic offline mode
    import logging
    logging.disable(logging.INFO)

    corpus = load_pages()
    pages = corpus["pages"]
    sections = set(args.sections.split(","))
    results = {"code_root": str(Path(args.code_root).resolve()),
               "corpus": {"pages": len(pages), "words": sum(len(p["text"].split()) for p in pages),
                          "crawl_timings": corpus.get("crawl_timings")}}

    if "extract" in sections:
        results["extract"] = bench_extract(pages, args.full_extract)
    if "routing" in sections:
        results["routing"] = bench_routing()

    if sections & {"retrieval", "latency"}:
        triples_path = Path(args.triples) if args.triples else CACHE / "triples.json"
        triples = json.loads(triples_path.read_text(encoding="utf-8"))
        if "retrieval" in sections:
            results["retrieval"] = bench_retrieval(pages, triples)
        if "latency" in sections:
            results["latency"] = bench_latency(pages, triples, args.repeats)

    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
