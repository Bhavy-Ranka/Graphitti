# Graphitti

Graph-native web intelligence: crawl → chunk + extract triples (local NLTK
NLP pipeline, no LLM calls) → consistency check → Neo4j knowledge graph →
LangChain query routing → multi-strategy retrieval (dense / BM25 / graph /
hybrid RRF) → LangGraph multi-agent orchestration → cited answer →
Streamlit dashboard.

<img width="1693" height="1129" alt="Screenshot from 2026-07-21 14-36-12" src="https://github.com/user-attachments/assets/aeb3dca1-c12b-4dc6-a6b2-42783135ce4b" />
<img width="1599" height="1006" alt="image" src="https://github.com/user-attachments/assets/9a0a73af-65ce-43ac-931f-b5b4d9314a92" />
<img width="1693" height="1129" alt="Screenshot from 2026-07-21 14-38-12" src="https://github.com/user-attachments/assets/8286d838-76f5-432d-ad86-99759504443d" />
<img width="1693" height="1129" alt="Screenshot from 2026-07-21 15-12-18" src="https://github.com/user-attachments/assets/7b33a11c-063d-4bbc-8d4d-d4b3fd203504" />

## Project Structure

```text
graphitti/
├── config.py                # Centralized environment settings (.env)
├── crawling/
│   └── crawler.py           # Playwright BFS web crawler
├── extraction/
│   ├── chunking.py          # Sentence-boundary semantic chunking
│   ├── schemas.py           # Pydantic schemas for extracted triples
│   ├── nlp_pipeline.py      # Local NLTK extraction pipeline (POS, NER, SVO)
│   ├── triple_extractor.py  # Local NLTK triple extraction pipeline
│   ├── direction.py         # Subject/Object direction normalization
│   └── entity_resolution.py # Entity alias resolution & merging
├── graph/
│   ├── store.py             # Neo4j & In-Memory GraphStore implementations
│   ├── loader.py            # Neo4j UNWIND/MERGE batch loader with rollback
│   └── consistency.py       # Graph conflict detection & contested edge tagging
├── retrieval/
│   ├── text_index.py        # Addressable chunk index for raw page text
│   ├── bm25.py              # Sparse BM25 retrieval strategy
│   ├── dense.py             # Vector search (Sentence-Transformers / TF-IDF)
│   ├── graph_retrieval.py   # Multi-hop & entity-centric graph traversal
│   └── base.py              # HybridFusionStrategy (RRF) & retrieval registry
├── routing/
│   ├── schemas.py           # Intent classification & query decomposition schemas
│   ├── chains.py            # LCEL chains for classification and rephrasing
│   └── query_router.py      # Main router with heuristic fallback support
├── orchestration/
│   ├── orchestrator.py      # LangGraph state machine (Routing → Retrieval → Synthesis)
│   └── synthesis_chain.py   # Final answer generation chain with provenance
├── api/
│   ├── app.py               # FastAPI REST endpoints
│   └── static/graph.html    # Interactive graph visualizer (vis-network)
└── streamlit_app.py         # Streamlit interactive UI dashboard
```

## One graph at a time

`POST /ingest` defaults to `reset=true`: each crawl replaces the existing
Neo4j graph and text index, so ingesting a new URL never merges into the
previous one. The new graph is loaded first and the old one is deleted only
after that load succeeds. If the load fails, the previous graph stays.
Crawled pages are saved to `data/` so the in-memory text index is rebuilt
when the API restarts. The query pipeline (indexes plus the compiled
LangGraph) is built once per ingest and reused by every `/query`.

## Retrieval strategies

- `sparse_bm25`: BM25Okapi over chunk text (`retrieval/bm25.py`)
- `dense_vector`: sentence-transformers if installed, otherwise TF-IDF + cosine
  (`retrieval/dense.py`)
- `graph_traversal`: match query entities on whole words, then a multi-hop BFS
  (`GRAPH_MAX_HOPS`, default 2)
- `graph_1hop`: the same traversal limited to 1 hop
- `entity_centric`: the 1-hop neighbourhood of the best-matching entity
- `hybrid_fusion`: reciprocal-rank fusion of dense + BM25 + graph traversal,
  one list per kind of signal

`routing/query_router.py` maps each intent to a strategy (`STRATEGY_MAP`).
Entity-style questions go to `hybrid_fusion`, keyword lookups to BM25, and
open-ended questions to dense retrieval. Any classification below the 0.55
confidence floor falls back to `hybrid_fusion`. The map is based on measured
results: see [benchmarks/README.md](benchmarks/README.md).

## Extraction pipeline

Triple extraction is powered exclusively by a **local NLTK pipeline** — POS tagging, named-entity recognition, a shallow
NP/VP/PP grammar, and rule-based SVO / passive-voice / prepositional-phrase
triple extraction, with lightweight pronoun resolution and heuristic
confidence scoring. It runs entirely on your machine: no external LLM extraction calls, no
per-request API latency, no rate limits, and zero API costs for extraction. The first run downloads a few small NLTK corpora automatically (cached
afterwards).

## Running it

```bash
git clone https://github.com/Bhavy-Ranka/Graphitti.git
pip install -r requirements.txt --break-system-packages   # or a venv, drop the flag
playwright install chromium

# 1. Backend API 
uvicorn graphitti.api.app:app --reload

# 2. Streamlit dashboard, in a second terminal
streamlit run graphitti/streamlit_app.py
```

Open the Streamlit URL it prints, paste a URL in the sidebar, click
**Crawl & Ingest**, then use the **Knowledge Graph** tab to see that
entity's graph and the **Ask a Question** tab to query it.

## Tests and benchmarks

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # offline regression tests (a Neo4j test runs only if Neo4j is up; read-only)
```

The benchmark harness and its results are in [benchmarks/README.md](benchmarks/README.md).

## Results

Measured on a fixed corpus of 5 Wikipedia articles (~62.6k words), with 34 factual
questions and 40 routing queries (Dec 2026, Windows laptop, Groq `openai/gpt-oss-120b`).

| Metric | Result |
|---|---|
| Answer accuracy, end to end (LLM routing + cited synthesis) | **88.2%** (30/34) |
| Evidence hit@5 (gold answer in the top-5 retrieved items) | **94.1%** |
| LLM intent-routing accuracy | **80.0%** (32/40) |
| End-to-end answer latency, p50 / p95 | **3.1 s / 4.7 s** |
| Routing latency, parallel classify + rephrase (p50) | **1.9 s** (3.1 s when run one after another) |
| Retrieval latency, excluding LLM time, p50 / p95 | **15 / 23 ms** |
| Extraction throughput | **~3,600 words/s** (whole corpus in ~17 s) |
| Regression tests | **24** |

The evaluation sets are small and self-written, so treat these numbers as a
regression signal, not as absolute quality figures.
