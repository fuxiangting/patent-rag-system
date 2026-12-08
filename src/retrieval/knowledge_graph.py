"""Patent knowledge graph: bilingual entity linking + 1-hop query expansion.

Schema is retrieval-oriented, not ontology-oriented:
  nodes: id, zh/en names, aliases, type, IPC, frequency, linked patents
  edges: source, target, relation, weight

Linking: longest alias match + context/IPC disambiguation.
Expansion: 1-hop neighbors, weighted by relation, frequency-truncated, added to
the original query instead of replacing it.  Edges are traversed in both
directions because "fusion protein composed_of TGFBR2-ECD" is useful when the
query mentions TGFBR2-ECD.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_EXPANSION_WEIGHTS = {
    "alias": 1.0,
    "hypernym": 0.8,
    "hyponym": 0.6,
    "composed_of": 0.7,
    "prepared_by": 0.7,
    "binds": 0.7,
    "target": 0.6,
    "variant_of": 0.7,
    "property_of": 0.5,
    "treated_by": 0.6,
    "used_for": 0.7,
    "used_by": 0.7,
    # Patent layer.  The edge weight already carries the classification
    # strength, so these multipliers are neutral.
    "mentions": 1.0,
    "same_ipc_group": 1.0,
    "same_ipc_subclass": 1.0,
    "same_domain": 1.0,
    "shared_terms": 1.0,
}


@dataclass
class KGNode:
    id: str
    names: Dict[str, List[str]]
    aliases: List[str]
    type: str = ""
    ipc: List[str] = field(default_factory=list)
    frequency: int = 0
    patents: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def primary_zh(self) -> str:
        return (self.names.get("zh") or self.aliases or [self.id])[0]

    @property
    def primary_en(self) -> str:
        return (self.names.get("en") or self.aliases or [self.id])[0]


@dataclass
class KGEdge:
    source: str
    target: str
    type: str
    weight: float


@dataclass
class LinkedEntity:
    node_id: str
    matched: str
    confidence: float
    start: int
    end: int
    node_type: str = ""
    ipc: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "matched": self.matched,
            "confidence": round(self.confidence, 3),
            "start": self.start,
            "end": self.end,
            "type": self.node_type,
            "ipc": self.ipc,
        }


@dataclass
class ExpandedTerm:
    text: str
    weight: float
    source_node: str
    target_node: str
    relation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "weight": round(self.weight, 3),
            "source_node": self.source_node,
            "target_node": self.target_node,
            "relation": self.relation,
        }


@dataclass
class GraphExpansion:
    linked: List[LinkedEntity] = field(default_factory=list)
    terms: List[ExpandedTerm] = field(default_factory=list)
    patent_boosts: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "linked": [x.to_dict() for x in self.linked],
            "terms": [x.to_dict() for x in self.terms],
            "patent_boosts": {k: round(v, 3) for k, v in self.patent_boosts.items()},
        }

    @property
    def expanded_query(self) -> str:
        return " ".join(dict.fromkeys(t.text for t in self.terms))


class PatentKnowledgeGraph:
    def __init__(
        self,
        path: str = "data/patent_graph.json",
        expansion_weights: Optional[Dict[str, float]] = None,
        max_expansions_per_node: int = 5,
    ):
        self.path = Path(path)
        self.expansion_weights = {**DEFAULT_EXPANSION_WEIGHTS, **(expansion_weights or {})}
        self.max_expansions_per_node = max_expansions_per_node
        self.nodes: Dict[str, KGNode] = {}
        self.edges: List[KGEdge] = []
        self.adjacency: Dict[str, List[Tuple[str, KGEdge, bool]]] = {}
        self.alias_map: Dict[str, Set[str]] = {}
        self._load()

    def _add_edge(self, raw: Dict[str, Any]) -> None:
        source, target = raw.get("source"), raw.get("target")
        if source not in self.nodes or target not in self.nodes:
            return
        edge = KGEdge(source, target, raw.get("type", ""), float(raw.get("weight", 0.5)))
        self.edges.append(edge)
        self.adjacency.setdefault(edge.source, []).append((edge.target, edge, True))
        self.adjacency.setdefault(edge.target, []).append((edge.source, edge, False))

    def _load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        for raw in data.get("nodes", []):
            node = KGNode(
                id=raw["id"],
                names=raw.get("names", {}),
                aliases=list(dict.fromkeys(raw.get("aliases", []))),
                type=raw.get("type", ""),
                ipc=raw.get("ipc", []),
                frequency=int(raw.get("frequency", 0)),
                patents=raw.get("patents", []),
                metadata=raw.get("metadata", {}),
            )
            self.nodes[node.id] = node
            for alias in set(node.aliases + node.names.get("zh", []) + node.names.get("en", [])):
                if alias:
                    self.alias_map.setdefault(alias.casefold(), set()).add(node.id)

        # New patent layer.  For backward compatibility with the old term-only
        # JSON, synthesize patent nodes from the term→patent lists.
        patent_nodes = data.get("patents", [])
        if not patent_nodes:
            seen: Dict[str, List[str]] = {}
            for node in list(self.nodes.values()):
                for pid in node.patents:
                    seen.setdefault(pid, []).append(node.id)
            patent_nodes = [
                {
                    "id": pid,
                    "type": "patent",
                    "names": {"zh": [pid], "en": [pid]},
                    "aliases": [pid],
                    "ipc": [],
                    "frequency": 0,
                    "metadata": {"title": pid},
                }
                for pid in sorted(seen)
            ]
        for raw in patent_nodes:
            node = KGNode(
                id=raw["id"],
                names=raw.get("names", {}),
                aliases=list(dict.fromkeys(raw.get("aliases", [raw["id"]]))),
                type="patent",
                ipc=raw.get("ipc", []),
                frequency=int(raw.get("frequency", 0)),
                patents=[],
                metadata=raw.get("metadata", {}),
            )
            self.nodes.setdefault(node.id, node)
            # Patent titles are not aliases: matching a long title in a query
            # would create spurious links.  Only the patent number is indexed.
            for alias in node.aliases:
                if alias:
                    self.alias_map.setdefault(alias.casefold(), set()).add(node.id)

        for raw in data.get("edges", []):
            self._add_edge(raw)
        for raw in data.get("patent_term_edges", []):
            self._add_edge(raw)
        for raw in data.get("patent_edges", []):
            self._add_edge(raw)

        patent_count = sum(1 for node in self.nodes.values() if node.type == "patent")
        logger.info(
            "Knowledge graph loaded: %d nodes (%d patents), %d edges",
            len(self.nodes),
            patent_count,
            len(self.edges),
        )

    # ------------------------------------------------------------------ link
    def _context_score(self, node: KGNode, query: str) -> float:
        """Small disambiguation bonus for domain/IPC context."""
        score = 0.0
        low = query.casefold()
        if node.type and node.type.casefold() in low:
            score += 0.2
        for ipc in node.ipc:
            if ipc.casefold() in low:
                score += 0.3
        domain_keywords = {
            "biomed": ["蛋白", "抗体", "肿瘤", "细胞", "基因", "protein", "antibody", "cancer", "cell"],
            "new_energy": ["电池", "正极", "锂", "battery", "cathode", "lithium"],
            "computer": ["图", "排序", "搜索", "ranking", "search", "graph"],
        }
        for words in domain_keywords.values():
            if any(w in low for w in words) and any(w in " ".join(node.names.get("zh", []) + node.names.get("en", [])).casefold() for w in words):
                score += 0.1
        return score

    def _alias_pattern(self, alias: str) -> re.Pattern:
        if re.search(r"[一-鿿]", alias):
            return re.compile(re.escape(alias), re.I)
        # Word boundaries for Latin terms to avoid PD-1 matching PD-10.
        return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", re.I)

    def link(self, query: str) -> List[LinkedEntity]:
        """Longest-match entity linking with overlap suppression."""
        if not query:
            return []
        aliases = sorted(self.alias_map, key=len, reverse=True)
        occupied: List[Tuple[int, int]] = []
        linked: List[LinkedEntity] = []
        for alias in aliases:
            pattern = self._alias_pattern(alias)
            for match in pattern.finditer(query):
                start, end = match.start(), match.end()
                if any(not (end <= a or start >= b) for a, b in occupied):
                    continue
                candidates = [self.nodes[nid] for nid in self.alias_map[alias] if nid in self.nodes]
                if not candidates:
                    continue
                node = max(candidates, key=lambda n: (self._context_score(n, query), n.frequency))
                # Prefer a node whose name is exactly the matched alias.
                exact = [
                    n for n in candidates
                    if alias in {x.casefold() for x in n.names.get("zh", []) + n.names.get("en", [])}
                ]
                if exact:
                    node = max(exact, key=lambda n: n.frequency)
                confidence = 0.98 if alias in {x.casefold() for x in node.names.get("zh", []) + node.names.get("en", [])} else 0.9
                linked.append(
                    LinkedEntity(
                        node_id=node.id,
                        matched=query[start:end],
                        confidence=confidence,
                        start=start,
                        end=end,
                        node_type=node.type,
                        ipc=node.ipc,
                    )
                )
                occupied.append((start, end))
                break
        return linked

    # --------------------------------------------------------------- expand
    def expand(self, query: str, linked: Optional[List[LinkedEntity]] = None) -> GraphExpansion:
        """1-hop weighted expansion with frequency truncation and patent boost."""
        linked = linked if linked is not None else self.link(query)
        expansion = GraphExpansion(linked=linked)
        query_low = query.casefold()
        for entity in linked:
            node = self.nodes.get(entity.node_id)
            if not node:
                continue
            # A linked patent is itself the strongest patent signal.
            if node.type == "patent":
                expansion.patent_boosts[node.id] = max(
                    expansion.patent_boosts.get(node.id, 0.0), 1.0
                )
            # A linked term directly mentions these patents.
            for patent_id in node.patents:
                expansion.patent_boosts[patent_id] = max(
                    expansion.patent_boosts.get(patent_id, 0.0), 1.0
                )
            neighbors = self.adjacency.get(node.id, [])
            scored: List[Tuple[float, KGNode, KGEdge, bool]] = []
            for neighbor_id, edge, outgoing in neighbors:
                target = self.nodes.get(neighbor_id)
                if not target:
                    continue
                relation_weight = self.expansion_weights.get(edge.type, edge.weight)
                weight = edge.weight * relation_weight
                # Frequency normalization keeps very generic nodes from dominating.
                weight *= 0.75 + 0.25 * min(1.0, math.log1p(target.frequency) / math.log1p(240))
                scored.append((weight, target, edge, outgoing))
            scored.sort(key=lambda x: -x[0])
            for weight, target, edge, outgoing in scored[: self.max_expansions_per_node]:
                if target.type == "patent":
                    # Patent–patent classification edges contribute a weaker
                    # boost than a direct term→patent mention.
                    expansion.patent_boosts[target.id] = max(
                        expansion.patent_boosts.get(target.id, 0.0), weight
                    )
                    # One additional classification hop with decay: a term
                    # linked to patent A can surface A's same-IPC/shared-term
                    # siblings, but never dominates A itself.
                    sibling_edges = [
                        (nid, e) for nid, e, _ in self.adjacency.get(target.id, [])
                        if nid in self.nodes and self.nodes[nid].type == "patent"
                    ]
                    sibling_edges.sort(key=lambda item: -item[1].weight)
                    for sibling_id, sibling_edge in sibling_edges[: self.max_expansions_per_node]:
                        boost = weight * 0.5 * sibling_edge.weight
                        expansion.patent_boosts[sibling_id] = max(
                            expansion.patent_boosts.get(sibling_id, 0.0), boost
                        )
                    continue
                texts = [target.primary_zh, target.primary_en, *target.aliases[:2]]
                for text in dict.fromkeys(t for t in texts if t):
                    if text.casefold() in query_low:
                        continue
                    expansion.terms.append(
                        ExpandedTerm(
                            text=text,
                            weight=weight,
                            source_node=node.id,
                            target_node=target.id,
                            relation=edge.type,
                        )
                    )
                for patent_id in target.patents:
                    expansion.patent_boosts[patent_id] = max(
                        expansion.patent_boosts.get(patent_id, 0.0), weight * 0.6
                    )
        # Deduplicate expansion terms by text, keep the highest weight.
        best: Dict[str, ExpandedTerm] = {}
        for term in expansion.terms:
            old = best.get(term.text)
            if old is None or term.weight > old.weight:
                best[term.text] = term
        expansion.terms = sorted(best.values(), key=lambda x: -x.weight)
        return expansion

    # -------------------------------------------------------------- inspect
    def summary(self) -> Dict[str, Any]:
        by_type: Dict[str, int] = {}
        for node in self.nodes.values():
            by_type[node.type] = by_type.get(node.type, 0) + 1
        by_relation: Dict[str, int] = {}
        for edge in self.edges:
            by_relation[edge.type] = by_relation.get(edge.type, 0) + 1
        patent_count = sum(1 for n in self.nodes.values() if n.type == "patent")
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "by_type": by_type,
            "by_relation": by_relation,
            "layers": {
                "patents": patent_count,
                "terms": len(self.nodes) - patent_count,
                "patent_edges": sum(1 for e in self.edges if e.type.startswith("same_") or e.type == "shared_terms"),
                "mentions_edges": sum(1 for e in self.edges if e.type == "mentions"),
            },
            "sample_nodes": [
                {"id": n.id, "zh": n.primary_zh, "en": n.primary_en, "type": n.type}
                for n in list(self.nodes.values())[:10]
            ],
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the graph for the UI visualization."""
        patent_count = sum(1 for n in self.nodes.values() if n.type == "patent")
        return {
            "layers": {
                "patents": patent_count,
                "terms": len(self.nodes) - patent_count,
                "nodes": len(self.nodes),
                "edges": len(self.edges),
            },
            "nodes": [
                {
                    "id": n.id,
                    # Patent nodes are labeled by patent number; the title is
                    # kept in label_en/metadata for the detail panel.
                    "label": n.id if n.type == "patent" else n.primary_zh,
                    "label_en": (n.metadata.get("title") if n.type == "patent" else n.primary_en) or n.primary_en,
                    "type": n.type,
                    "ipc": n.ipc,
                    "frequency": n.frequency,
                    "patents": n.patents,
                    "metadata": n.metadata,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {"source": e.source, "target": e.target, "type": e.type, "weight": e.weight}
                for e in self.edges
            ],
        }
