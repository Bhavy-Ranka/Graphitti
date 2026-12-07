# Benchmarks

The scripts here measure Graphitti on a fixed corpus. The same harness runs
against any checkout (`--code-root`), so the original and current code are
measured the same way.

## Reproduce

```bash
# 1. crawl the fixed corpus (5 Wikipedia articles, ~62.6k words) with a given crawler
python benchmarks/crawl_corpus.py --code-root . --cache-dir benchmarks/.cache/after

# 2. run everything (extraction, routing, retrieval, latency)
python benchmarks/run_benchmarks.py --code-root . --cache-dir benchmarks/.cache/after \
    --out benchmarks/results/after.json --full-extract --repeats 5
```

To get the baseline numbers, check out `747ca14` into a separate worktree, add the
one deleted config line (`ROUTING_LOG_PATH`) so it can import, and run the same
two commands with `--code-root <that worktree>`.

## Method

| Area | What is measured | How |
|---|---|---|
| Extraction | throughput (words/s), triples, entities, pronoun nodes | the project's own `extract_triples_from_pages` |
| Routing | intent accuracy of the offline (heuristic) classifier | `routing_eval.json`: 40 queries, labelled from the intent definitions in `routing/chains.py` before any results were seen |
| Retrieval | answer hit@5 and MRR per strategy, plus the full routed pipeline | `qa_eval.json`: 34 factual questions. A hit means a gold answer string appears in one of the top-5 evidence items |
| Latency | `/query` path time | `Orchestrator.answer` timed over 34 questions × 5 repeats |

All runs are **offline**: no `GROQ_API_KEY`, so routing is heuristic and the
answer is extractive. That keeps every number deterministic and reproducible.
Retrieval and latency use the in-memory graph store, so no Neo4j data is touched.

## Results (Dec 2026, Windows laptop, Python 3.13)

| Metric | Before | After |
|---|---|---|
| API starts | ❌ `ImportError` | ✅ |
| Extraction throughput | 35.4 words/s | **~3,590 words/s** (median of 3 full-corpus runs) — **~100×** |
| Time to extract the 62.6k-word corpus | ~29.5 min (extrapolated from the measured rate) | **17.3 s** (measured) |
| Entity nodes for the same corpus | 3,916 | 3,361 (−14% duplicate or fragment nodes) |
| Heuristic routing accuracy (40 queries) | 47.5% | **65.0%** |
| BM25 answer hit@5 | 67.7% | **94.1%** |
| Dense (TF-IDF) answer hit@5 | 73.5% | **88.2%** |
| Graph traversal answer hit@5 | 2.9% | 14.7% |
| Hybrid fusion hit@5 / MRR | 41.2% / 0.135 | **88.2% / 0.792** |
| **Routed end-to-end hit@5 / MRR** | 23.5% / 0.071 | **88.2% / 0.792** |
| `/query` latency p50 / p95 (offline, excludes LLM time) | 99.6 / 145.8 ms | **15.0 / 22.9 ms** (~6.6× p50) |

"Before" is commit `747ca14` with only the import fix, run on text from its
own crawler. To give the original pipeline a full-corpus graph in reasonable
time, its triples were produced with the NE chunker cached. On a 3,000-word
sample that change was checked to give byte-identical output to the original.

## Caveats

- **Small, self-built evaluation sets.** 34 QA and 40 routing queries, written
  by us. Use them to compare versions, not as absolute quality figures.
- **Graph-only retrieval is still weak** (≈12–15% hit@5). The rule-based NLTK
  extractor produces noisy entities on real prose. That is why
  `STRATEGY_MAP` sends entity questions to hybrid (text + graph). Better
  extraction (e.g. spaCy NER/dependency parsing or LLM extraction) is the next lever.
- **LLM-mode latency is not measured** here because no key was available.
  Running classify and rephrase in parallel should save about one LLM
  round-trip per query, but that is not benchmarked yet.
