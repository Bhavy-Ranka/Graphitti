from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from graphitti.config import DATA_DIR, MAX_DEPTH, MAX_PAGES
from graphitti.crawling.crawler import crawl_sync
from graphitti.extraction.triple_extractor import extract_triples_from_pages
from graphitti.graph.consistency import mark_contested
from graphitti.graph.loader import GraphLoader
from graphitti.graph.store import get_graph_store
from graphitti.orchestration.orchestrator import Orchestrator
from graphitti.retrieval.text_index import TextChunkStore
from graphitti.routing.query_router import QueryRouter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="Graphitti", description="Graph-native web intelligence")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).parent / "static"
_PAGES_FILE = DATA_DIR / "ingested_pages.json"

# Ingest and reset change the graph and the text index together, so they run one
# at a time. Queries don't take the lock: they read _state["orchestrator"], which
# is replaced in a single assignment after the new graph and index are ready.
_write_lock = threading.Lock()

_state = {
    "text_store": TextChunkStore(),
    "pages": [],
    "graph_store": get_graph_store(),
    "router": QueryRouter(),
    "orchestrator": None,
    "spin_up_seconds": None,
    "last_ingest_url": None,
}


def _persist_pages(pages: list[dict]) -> None:
    """Save the crawled pages so the text index can be rebuilt after a restart."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _PAGES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_PAGES_FILE)


def _install(text_store: TextChunkStore, pages: list[dict]) -> None:
    """Build the query pipeline once and publish it for all later queries."""
    _state["graph_store"].invalidate()
    orchestrator = Orchestrator(text_store, _state["graph_store"], router=_state["router"])
    _state.update(text_store=text_store, pages=pages, orchestrator=orchestrator)


def _restore_on_startup() -> None:
    # Neo4j keeps the graph across restarts, but the text index lives in memory.
    # Without this step, BM25 and dense retrieval returned nothing after a restart.
    pages: list[dict] = []
    if _PAGES_FILE.exists():
        try:
            pages = json.loads(_PAGES_FILE.read_text(encoding="utf-8"))
        except Exception:
            log.exception("Could not read persisted pages; starting with an empty text index")
            pages = []
    store = TextChunkStore()
    store.add_pages(pages)
    _install(store, pages)
    if pages:
        _state["last_ingest_url"] = pages[0]["url"]
        log.info(f"Restored text index: {len(pages)} pages, {len(store)} chunks")


_restore_on_startup()


class IngestRequest(BaseModel):
    url: str
    # Same limits as the Streamlit inputs. Without them, a single request could ask
    # for an unbounded crawl.
    depth: int = Field(default=MAX_DEPTH, ge=0, le=5)
    pages: int = Field(default=MAX_PAGES, ge=1, le=100)
    reset: bool = True


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    if not req.url.lower().startswith(("http://", "https://")):
        raise HTTPException(400, "url must start with http:// or https://")
    t0 = time.time()

    # The slow work (crawl, extraction, chunking) runs outside the lock. Queries
    # keep using the previous graph until the new one is ready.
    pages = crawl_sync(req.url, max_depth=req.depth, max_pages=req.pages)
    if not pages:
        raise HTTPException(400, "crawl returned no pages")
    t_crawl = time.time()

    triples = extract_triples_from_pages(pages)
    triples, conflicts = mark_contested(triples)
    t_extract = time.time()

    with _write_lock:
        all_pages = pages if req.reset else _state["pages"] + pages
        text_store = TextChunkStore()
        text_store.add_pages(all_pages)

        loader = GraphLoader(driver=_state["graph_store"].driver)
        if req.reset:
            batch_id = loader.replace_graph(triples)
        else:
            batch_id = loader.load_triples(triples)

        _persist_pages(all_pages)
        _install(text_store, all_pages)

    elapsed = time.time() - t0
    _state["spin_up_seconds"] = elapsed
    _state["last_ingest_url"] = req.url
    return {
        "pages_crawled": len(pages),
        "chunks_indexed": len(text_store),
        "triples_extracted": len(triples),
        "contested_claim_groups": len(conflicts),
        "batch_id": batch_id,
        "reset": req.reset,
        "spin_up_seconds": round(elapsed, 2),
        "timings_s": {
            "crawl": round(t_crawl - t0, 2),
            "extract": round(t_extract - t_crawl, 2),
            "load_and_index": round(time.time() - t_extract, 2),
        },
        "source_url": req.url,
    }


@app.post("/reset")
def reset():
    with _write_lock:
        GraphLoader(driver=_state["graph_store"].driver).clear_all()
        _persist_pages([])
        _install(TextChunkStore(), [])
    _state["last_ingest_url"] = None
    return {"status": "cleared"}


@app.post("/query")
def query(req: QueryRequest):
    result = _state["orchestrator"].answer(req.query)
    routing = result.get("routing")
    return {
        "query": result.get("query"),
        "answer": result.get("answer"),
        "intent": routing["intent"] if routing else None,
        "intent_confidence": routing["intent_confidence"] if routing else None,
        "rephrased_query": routing["rephrased_query"] if routing else None,
        "strategy_used": result.get("strategy_used"),
        "retries": result.get("retries"),
        "faithfulness": result.get("faithfulness"),
        "terminated_reason": result.get("terminated_reason"),
        "contested_warnings": result.get("contested_warnings"),
        "evidence": result.get("evidence"),
        "trace": result.get("trace"),
    }


@app.get("/graph")
def graph():
    gs = _state["graph_store"]
    with gs.driver.session() as session:
        nodes = [dict(r) for r in session.run("MATCH (e:Entity) RETURN e.name AS id, e.type AS type")]
        edges = [dict(r) for r in session.run(
            "MATCH (s:Entity)-[r:REL]->(o:Entity) "
            "RETURN s.name AS source, o.name AS target, r.predicate AS predicate, r.contested AS contested"
        )]
        if not _state["last_ingest_url"]:
            src_row = session.run(
                "MATCH ()-[r:REL]->() WHERE r.source_url IS NOT NULL AND r.source_url <> '' "
                "RETURN r.source_url AS url LIMIT 1"
            ).single()
            if src_row:
                _state["last_ingest_url"] = src_row["url"]
    return {"nodes": nodes, "edges": edges, "source_url": _state["last_ingest_url"]}


@app.get("/graph/view", response_class=HTMLResponse)
def graph_view():
    return (_STATIC_DIR / "graph.html").read_text(encoding="utf-8")
