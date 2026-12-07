from __future__ import annotations

import difflib
import re
from abc import ABC, abstractmethod
from functools import lru_cache

import networkx as nx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from graphitti.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


class GraphStore(ABC):
    @abstractmethod
    def match_entities(self, query: str, top_k: int = 3) -> list[str]:
        pass

    @abstractmethod
    def neighbors(self, entity_name: str) -> list[dict]:
        pass

    @abstractmethod
    def bfs(self, seed_entities: list[str], max_hops: int = 2) -> list[dict]:
        pass

    @abstractmethod
    def contested_edges(self) -> list[dict]:
        pass

    def invalidate(self) -> None:
        """Clear any cached state after the graph changes. A no-op by default."""


_WORD_RE = re.compile(r"\w+")
_MATCH_STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | {"s"}


@lru_cache(maxsize=200_000)
def _content_tokens(text: str) -> tuple[str, ...]:
    """Lower-cased word tokens with punctuation and stopwords removed."""
    return tuple(t for t in _WORD_RE.findall(text.lower()) if t not in _MATCH_STOPWORDS)


def _fuzzy_match(name_pool: list[str], query: str, top_k: int,
                 degree: dict[str, int] | None = None) -> list[str]:
    """Rank entity names by how well they match the query, best first.

    The old version used a raw substring test (`name in query`), so an entity
    "He" matched "Who is t*he* CEO…", and the order of matches was arbitrary.
    Now matching is on whole content words (stopwords ignored):
      * the entity's full name appears in the query: best, longer names first
      * otherwise: the share of the entity's words that appear in the query
    When scores tie, the better-connected node wins (`degree`). Of several
    surface forms that match equally, the hub ("Apple" with 100+ edges) is
    the useful seed, not a one-edge variant.
    difflib is kept only as a fallback for typos.
    """
    degree = degree or {}
    q_tokens = _content_tokens(query)
    if not q_tokens:
        return []
    q_set = set(q_tokens)
    q_padded = f" {' '.join(q_tokens)} "

    scored: list[tuple[float, str]] = []
    for name in name_pool:
        n_tokens = _content_tokens(name)
        if not n_tokens:  # pronouns, "the", punctuation-only names
            continue
        if f" {' '.join(n_tokens)} " in q_padded:
            score = 2.0 + len(n_tokens)
        else:
            overlap = sum(1 for t in n_tokens if t in q_set)
            if overlap == 0:
                continue
            score = overlap / len(n_tokens)
            if score < 0.5:
                continue
        scored.append((score, name))

    if scored:
        scored.sort(key=lambda x: (-x[0], -degree.get(x[1], 0), len(x[1])))
        return [name for _, name in scored[:top_k]]

    candidates: list[str] = []
    for tok in [" ".join(q_tokens), *q_tokens]:
        for m in difflib.get_close_matches(tok, name_pool, n=top_k, cutoff=0.75):
            if m not in candidates:
                candidates.append(m)
        if len(candidates) >= top_k:
            break
    return candidates[:top_k]


class InMemoryGraphStore(GraphStore):

    def __init__(self):
        self.g = nx.MultiDiGraph()

    def clear(self):
        self.g = nx.MultiDiGraph()

    def load_triples(self, triples: list[dict], batch_id: str | None = None):
        for t in triples:
            s, o = t["subject"], t["object"]
            self.g.add_node(s, type=t.get("subject_type", "Other"))
            self.g.add_node(o, type=t.get("object_type", "Other"))
            self.g.add_edge(
                s, o,
                predicate=t["predicate"],
                confidence=t.get("confidence", 0.5),
                source_url=t.get("source_url", ""),
                source_title=t.get("source_title", ""),
                batch_id=batch_id or t.get("batch_id", ""),
                contested=t.get("contested", False),
            )

    def match_entities(self, query: str, top_k: int = 3) -> list[str]:
        return _fuzzy_match(list(self.g.nodes), query, top_k, degree=dict(self.g.degree()))

    def neighbors(self, entity_name: str) -> list[dict]:
        out = []
        if entity_name not in self.g:
            return out
        for _, nbr, data in self.g.out_edges(entity_name, data=True):
            out.append({"neighbor": nbr, "predicate": data["predicate"], "direction": "out",
                        "confidence": data["confidence"], "source_url": data["source_url"]})
        for nbr, _, data in self.g.in_edges(entity_name, data=True):
            out.append({"neighbor": nbr, "predicate": data["predicate"], "direction": "in",
                        "confidence": data["confidence"], "source_url": data["source_url"]})
        out.sort(key=lambda n: n["confidence"] or 0.0, reverse=True)
        return out

    def bfs(self, seed_entities: list[str], max_hops: int = 2) -> list[dict]:
        visited: dict[str, int] = {}
        frontier = [e for e in seed_entities if e in self.g]
        for e in frontier:
            visited[e] = 0
        hop = 0
        while frontier and hop < max_hops:
            hop += 1
            next_frontier = []
            for node in frontier:
                for _, nbr in list(self.g.out_edges(node)) + [(b, a) for a, b in self.g.in_edges(node)]:
                    if nbr not in visited:
                        visited[nbr] = hop
                        next_frontier.append(nbr)
            frontier = next_frontier
        return [{"entity": e, "hops": h} for e, h in sorted(visited.items(), key=lambda x: x[1])]

    def contested_edges(self) -> list[dict]:
        out = []
        for u, v, data in self.g.edges(data=True):
            if data.get("contested"):
                out.append({"subject": u, "object": v, **data})
        return out

    def all_entities(self) -> list[str]:
        return list(self.g.nodes)

    def export_for_viz(self) -> dict:
        nodes = [{"id": n, "type": d.get("type", "Other")} for n, d in self.g.nodes(data=True)]
        edges = [{"source": u, "target": v, "predicate": d["predicate"], "contested": d.get("contested", False)}
                  for u, v, d in self.g.edges(data=True)]
        return {"nodes": nodes, "edges": edges}


class Neo4jGraphStore(GraphStore):

    def __init__(self, driver=None):
        if driver is None:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.driver = driver
        self._names_cache: dict[str, int] | None = None  # name -> degree

    def close(self):
        self.driver.close()

    def invalidate(self) -> None:
        """Drop cached entity names. Call this after the graph changes (ingest or reset)."""
        self._names_cache = None

    def _entity_degrees(self) -> dict[str, int]:
        # Matching needs every entity name. Fetch them once per graph version
        # instead of on every call (hybrid fusion made 3 such calls per query).
        if self._names_cache is None:
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (e:Entity) RETURN e.name AS name, size([(e)-[:REL]-() | 1]) AS degree")
                self._names_cache = {r["name"]: r["degree"] for r in result}
        return self._names_cache

    def _entity_names(self) -> list[str]:
        return list(self._entity_degrees())

    def match_entities(self, query: str, top_k: int = 3) -> list[str]:
        degrees = self._entity_degrees()
        return _fuzzy_match(list(degrees), query, top_k, degree=degrees)

    def neighbors(self, entity_name: str) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {name: $name})-[r:REL]-(n:Entity)
                RETURN n.name AS neighbor, r.predicate AS predicate,
                       CASE WHEN startNode(r) = e THEN 'out' ELSE 'in' END AS direction,
                       r.confidence AS confidence, r.source_url AS source_url
                ORDER BY r.confidence DESC
                """,
                name=entity_name,
            )
            return [dict(r) for r in result]

    def bfs(self, seed_entities: list[str], max_hops: int = 2) -> list[dict]:
        """Match InMemoryGraphStore.bfs: seeds come first at hops=0, and each entity
        appears once with its minimum hop count over all seeds.

        Before: `*1..k` dropped the seeds, and `DISTINCT entity, hops` over
        several seeds returned the same entity more than once.
        """
        max_hops = int(max_hops)
        with self.driver.session() as session:
            present = [r["name"] for r in session.run(
                "UNWIND $seeds AS seed MATCH (s:Entity {name: seed}) RETURN s.name AS name",
                seeds=seed_entities,
            )]
            if not present or max_hops < 1:
                return [{"entity": e, "hops": 0} for e in present]
            result = session.run(
                f"""
                UNWIND $seeds AS seed
                MATCH (s:Entity {{name: seed}})
                MATCH p = (s)-[:REL*1..{max_hops}]-(n:Entity)
                WHERE NOT n.name IN $seeds
                RETURN n.name AS entity, min(length(p)) AS hops
                ORDER BY hops
                """,
                seeds=present,
            )
            reached = [dict(r) for r in result]
        return [{"entity": e, "hops": 0} for e in present] + reached

    def contested_edges(self) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (s:Entity)-[r:REL {contested: true}]->(o:Entity)
                RETURN s.name AS subject, o.name AS object, r.predicate AS predicate,
                       r.confidence AS confidence, r.source_url AS source_url
                """
            )
            return [dict(r) for r in result]


def get_graph_store() -> GraphStore:
    return Neo4jGraphStore()
