"""Regression tests for bugs fixed in the December 2026 review.

These run offline: no LLM key, no crawling. The Neo4j test runs only if a
local Neo4j is reachable, and it only reads.
"""
import pytest

import graphitti.orchestration.synthesis_chain as synthesis_chain
import graphitti.routing.query_router as query_router
from graphitti.crawling.crawler import _clean_url
from graphitti.extraction.nlp_pipeline import extract_triples_from_chunk
from graphitti.graph.store import InMemoryGraphStore, _fuzzy_match
from graphitti.orchestration.orchestrator import Orchestrator
from graphitti.retrieval.bm25 import _tokenize
from graphitti.retrieval.text_index import TextChunkStore
from graphitti.routing.query_router import QueryRouter, RoutingLogger, _heuristic_classify


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.setattr(query_router, "GROQ_API_KEY", "")
    monkeypatch.setattr(synthesis_chain, "GROQ_API_KEY", "")


# Import crash

def test_api_module_imports():
    # A config constant that query_router imports had been deleted, so the API failed on import.
    from graphitti.config import ROUTING_LOG_PATH
    assert ROUTING_LOG_PATH


# Extraction

def _triples(text):
    return [(t["subject"], t["predicate"], t["object"], t["confidence"]) for t in extract_triples_from_chunk(text)]


def test_unresolved_pronoun_is_not_an_entity():
    names = {s for s, _, o, _ in _triples("He founded Apple in 1976.")} | \
            {o for s, _, o, _ in _triples("He founded Apple in 1976.")}
    assert "He" not in names


def test_pronoun_hidden_behind_function_word_is_not_an_entity():
    # "that it" / "which he" only becomes a bare pronoun after name cleanup.
    # Found by the live ingest test, which produced nodes "it" and "he".
    for text in ["Rivals said that it set prices from competitors.", "The board stood on firmer ground in which he led."]:
        names = {s.lower() for s, *_ in _triples(text)} | {o.lower() for _, _, o, _ in _triples(text)}
        assert not names & {"it", "he"}


def test_month_may_is_not_a_hedge():
    born = [t for t in _triples("Jobs was born in May 1955.") if t[1] == "born_in"]
    assert born and born[0][3] >= 0.65  # it used to lose 0.25 as a "hedge"


def test_modal_may_is_still_a_hedge():
    hedged = _triples("Apple may acquire Beats.")
    assert hedged and all(c <= 0.55 for *_, c in hedged)


def test_role_words_match_whole_words_only():
    preds = {p for _, p, _, _ in _triples("Smith is the authority of the region.")}
    assert "author" not in preds


def test_pronoun_resolves_across_chunks():
    from graphitti.extraction.nlp_pipeline import new_entity_memory
    memory = new_entity_memory()
    extract_triples_from_chunk("Steve Jobs founded Apple.", memory)
    second = extract_triples_from_chunk("He was born in San Francisco.", memory)
    assert any(t["subject"] == "Steve Jobs" for t in second)


def test_alias_resolution_drops_self_loops():
    from graphitti.extraction.entity_resolution import resolve_entity_aliases
    out = resolve_entity_aliases([
        {"subject": "Kapoor", "subject_type": "Person", "predicate": "starred", "object": "Shraddha Kapoor", "object_type": "Person"},
        {"subject": "Shraddha Kapoor", "subject_type": "Person", "predicate": "born_in", "object": "Mumbai", "object_type": "Location"},
    ])
    assert all(t["subject"] != t["object"] for t in out) and len(out) == 1


# Retrieval

def test_fuzzy_match_ignores_pronoun_substrings():
    pool = ["He", "It", "Tim Cook", "Apple Inc", "Steve Jobs", "Apple"]
    seeds = _fuzzy_match(pool, "Who is the CEO of Apple?", 3)
    assert "He" not in seeds and "It" not in seeds
    assert seeds[0] in ("Apple", "Apple Inc")


def test_fuzzy_match_prefers_full_name():
    assert _fuzzy_match(["Steve", "Steve Jobs", "Jobs Act"], "When was Steve Jobs born?", 1) == ["Steve Jobs"]


def test_bm25_tokenizer_strips_punctuation():
    assert _tokenize("Who founded Apple?") == ["who", "founded", "apple"]


def test_in_memory_bfs_includes_seeds_once():
    g = InMemoryGraphStore()
    g.load_triples([
        {"subject": "A", "predicate": "p", "object": "B"},
        {"subject": "B", "predicate": "p", "object": "C"},
        {"subject": "C", "predicate": "p", "object": "A"},
    ])
    res = g.bfs(["A", "B"], max_hops=2)
    names = [r["entity"] for r in res]
    assert names[:2] == ["A", "B"] and len(names) == len(set(names))


# Routing

@pytest.mark.parametrize("query,intent", [
    ("Who founded Apple?", "single_fact_lookup"),
    ("Tell me about Tesla", "entity_centric"),
    ("iPhone", "keyword_exact"),
])
def test_heuristic_router_reaches_every_strategy(query, intent):
    r = _heuristic_classify(query)
    assert r["intent"] == intent and r["confidence"] >= 0.55


# Orchestration

def _orchestrator(tmp_path):
    text = TextChunkStore()
    text.add_pages([{"url": "u", "title": "t",
                     "text": "Apple Inc. is a technology company. Tim Cook is the CEO of Apple."}])
    graph = InMemoryGraphStore()
    graph.load_triples([{"subject": "Apple", "predicate": "ceo", "object": "Tim Cook", "confidence": 0.75}])
    return Orchestrator(text, graph, router=QueryRouter(logger=RoutingLogger(str(tmp_path / "log.jsonl"))))


def test_no_identical_retry_when_already_on_hybrid(tmp_path):
    # A vague query falls back to hybrid_fusion. If its faithfulness is low,
    # a retry would run the exact same pipeline again.
    result = _orchestrator(tmp_path).answer("something completely unrelated xyz")
    assert result["strategy_used"] == "hybrid_fusion"
    assert result["retries"] == 0


def test_orchestrator_builds_and_answers_with_empty_index(tmp_path):
    # The API builds the pipeline at startup and after /reset, both with an
    # empty index. The TF-IDF fit used to raise "empty vocabulary" there.
    orch = Orchestrator(TextChunkStore(), InMemoryGraphStore(),
                        router=QueryRouter(logger=RoutingLogger(str(tmp_path / "log.jsonl"))))
    assert "No relevant information" in orch.answer("Who is the CEO of Apple?")["answer"]


def test_orchestrator_answers_from_graph(tmp_path):
    result = _orchestrator(tmp_path).answer("Who is the CEO of Apple?")
    assert "Tim Cook" in result["answer"]


# Crawler

@pytest.mark.parametrize("href", [
    "/w/index.php?title=Apple_Inc.&action=edit&section=1",
    "/w/index.php?title=Apple_Inc.&oldid=123",
    "/wiki/Special:Random",
])
def test_crawler_skips_non_article_links(href):
    assert _clean_url("https://en.wikipedia.org/wiki/Apple_Inc.", href) is None


def test_crawler_keeps_article_links():
    assert _clean_url("https://en.wikipedia.org/wiki/Apple_Inc.", "/wiki/Tim_Cook#Early_life") == \
        "https://en.wikipedia.org/wiki/Tim_Cook"


# Neo4j loader rollback (driver mocked)

class _FakeSession:
    def __init__(self, calls, fail_on):
        self.calls, self.fail_on = calls, fail_on

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, *a, **k):
        pass

    def execute_write(self, fn):
        self.calls.append(fn)
        if len(self.calls) == self.fail_on:
            raise RuntimeError("neo4j went away")


class _FakeDriver:
    def __init__(self, fail_on):
        self.calls, self.fail_on = [], fail_on

    def session(self):
        return _FakeSession(self.calls, self.fail_on)


def test_loader_rolls_back_partial_batch(monkeypatch):
    from graphitti.graph.loader import GraphLoader
    deleted = []
    monkeypatch.setattr(GraphLoader, "delete_batch", lambda self, bid, drop_orphans=True: deleted.append(bid))
    loader = GraphLoader(driver=_FakeDriver(fail_on=2))
    triples = [{"subject": f"s{i}", "object": "o", "predicate": "p"} for i in range(5)]
    with pytest.raises(RuntimeError):
        loader.load_triples(triples, batch_size=2)
    assert deleted and deleted[0] == triples[0]["batch_id"]


# Neo4j BFS (only if a local Neo4j is reachable; read-only)

def test_neo4j_bfs_seeds_first_and_unique():
    from graphitti.graph.store import Neo4jGraphStore
    try:
        store = Neo4jGraphStore()
        store.driver.verify_connectivity()
        names = store._entity_names()
    except Exception:
        pytest.skip("Neo4j not reachable")
    if len(names) < 2:
        pytest.skip("Neo4j graph is empty")
    seeds = names[:2]
    res = store.bfs(seeds, max_hops=2)
    got = [r["entity"] for r in res]
    assert got[:2] == seeds
    assert len(got) == len(set(got))
    store.close()
