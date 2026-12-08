"""Build a three-layer patent knowledge graph.

Layers:
  patent nodes  -- one node per patent id, with title/IPC/domain/language
  term nodes    -- the existing bilingual terminology graph
  patent-term   -- "mentions" edges derived from the curated term→patent map
  patent-patent -- "same_ipc_group" / "same_ipc_subclass" / "same_domain" /
                   "shared_terms" edges, capped to the strongest neighbors

The term layer remains exactly the existing ``data/patent_graph.json`` nodes
and edges, so the previous retrieval behavior is preserved.  The new patent
layer is additive.

Usage:
    python scripts/build_patent_graph.py
    python scripts/build_patent_graph.py --output data/patent_graph.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.patent_index import (  # noqa: E402
    load_multimodal_patents,
    load_sample_patents,
)


def split_ipc(value: str) -> List[str]:
    return [p.strip().upper() for p in re.split(r"[;,，；\s]+", value or "") if p.strip()]


def ipc_group(code: str) -> str:
    """Full main group, e.g. H01M4/58 -> H01M4/58."""
    return code.strip().upper()


def ipc_subclass(code: str) -> str:
    """IPC subclass, e.g. H01M4/58 -> H01M."""
    match = re.match(r"([A-H]\d{2}[A-Z])", code.strip().upper())
    return match.group(1) if match else code.strip().upper()


def term_sets(nodes: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    sets: Dict[str, Set[str]] = defaultdict(set)
    for node in nodes:
        for pid in node.get("patents", []):
            sets[pid].add(node["id"])
    return sets


def build_patent_nodes(patents: Dict[str, Any], chunk_counts: Counter) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for pid, meta in sorted(patents.items()):
        nodes.append(
            {
                "id": pid,
                "type": "patent",
                "names": {"zh": [meta.title], "en": [meta.title]},
                "aliases": [pid],
                "ipc": split_ipc(meta.ipc),
                "frequency": int(chunk_counts.get(pid, 0)),
                "patents": [],
                "metadata": {
                    "title": meta.title,
                    "domain": meta.domain,
                    "language": meta.language,
                    "applicant": meta.applicant,
                    "publication_date": meta.publication_date,
                    "source": meta.source,
                },
            }
        )
    return nodes


def build_patent_term_edges(term_nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    for node in term_nodes:
        for pid in node.get("patents", []):
            edges.append(
                {
                    "source": pid,
                    "target": node["id"],
                    "type": "mentions",
                    "weight": 1.0,
                }
            )
    return edges


def build_patent_edges(
    patent_nodes: List[Dict[str, Any]],
    shared_terms: Dict[str, Set[str]],
    max_neighbors: int = 5,
) -> List[Dict[str, Any]]:
    """Connect each patent to its strongest classification/semantic neighbors."""
    by_id = {node["id"]: node for node in patent_nodes}
    candidate_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}

    ids = sorted(by_id)
    for i, left_id in enumerate(ids):
        left = by_id[left_id]
        left_groups = {ipc_group(x) for x in left.get("ipc", [])}
        left_subclasses = {ipc_subclass(x) for x in left.get("ipc", [])}
        left_terms = shared_terms.get(left_id, set())
        for right_id in ids[i + 1 :]:
            right = by_id[right_id]
            right_groups = {ipc_group(x) for x in right.get("ipc", [])}
            right_subclasses = {ipc_subclass(x) for x in right.get("ipc", [])}
            right_terms = shared_terms.get(right_id, set())

            reasons: List[str] = []
            weight = 0.0
            edge_type = ""

            if left_groups & right_groups:
                weight = 1.0
                edge_type = "same_ipc_group"
                reasons.append("same_ipc_group")
            elif left_subclasses & right_subclasses:
                weight = 0.75
                edge_type = "same_ipc_subclass"
                reasons.append("same_ipc_subclass")

            union = left_terms | right_terms
            jaccard = len(left_terms & right_terms) / len(union) if union else 0.0
            if jaccard >= 0.2:
                term_weight = 0.5 + 0.5 * jaccard
                if term_weight > weight:
                    weight = term_weight
                    edge_type = "shared_terms"
                reasons.append("shared_terms")

            left_domain = (left.get("metadata") or {}).get("domain")
            right_domain = (right.get("metadata") or {}).get("domain")
            if weight == 0.0 and left_domain and left_domain == right_domain:
                weight = 0.3
                edge_type = "same_domain"
                reasons.append("same_domain")

            if weight <= 0:
                continue
            candidate_edges[(left_id, right_id)] = {
                "source": left_id,
                "target": right_id,
                "type": edge_type,
                "weight": round(weight, 3),
                "reasons": reasons,
            }

    # Cap to the strongest neighbors per patent so the graph stays navigable.
    ranked: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for edge in candidate_edges.values():
        ranked[edge["source"]].append(edge)
        ranked[edge["target"]].append(edge)
    kept: Set[Tuple[str, str]] = set()
    for edges in ranked.values():
        for edge in sorted(edges, key=lambda e: -e["weight"])[:max_neighbors]:
            key = tuple(sorted((edge["source"], edge["target"])))
            kept.add(key)
    return [candidate_edges[key] for key in sorted(kept)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="data/patent_graph.json")
    parser.add_argument("--output", default="data/patent_graph.json")
    parser.add_argument("--max-neighbors", type=int, default=5)
    args = parser.parse_args()

    graph_path = ROOT / args.graph
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    term_nodes = data.get("nodes", [])
    term_edges = data.get("edges", [])

    sample_patents, sample_chunks = load_sample_patents(str(ROOT / "data" / "sample_patents"))
    ocr_patents, ocr_chunks = load_multimodal_patents(str(ROOT / "data" / "multimodal"))
    patents = {**sample_patents, **ocr_patents}
    chunk_counts = Counter(chunk.patent_id for chunk in [*sample_chunks, *ocr_chunks])

    patent_nodes = build_patent_nodes(patents, chunk_counts)
    patent_term_edges = build_patent_term_edges(term_nodes)
    shared_terms = term_sets(term_nodes)
    patent_edges = build_patent_edges(patent_nodes, shared_terms, max_neighbors=args.max_neighbors)

    payload = {
        "version": 2,
        "description": (
            "Three-layer patent graph: patent nodes + patent-patent classification edges "
            "+ patent-term mentions + bilingual term edges."
        ),
        "layers": {
            "patents": len(patent_nodes),
            "terms": len(term_nodes),
            "patent_edges": len(patent_edges),
            "patent_term_edges": len(patent_term_edges),
            "term_edges": len(term_edges),
        },
        "nodes": term_nodes,              # keep the existing term layer unchanged
        "edges": term_edges,              # term-term edges
        "patents": patent_nodes,          # new patent layer
        "patent_edges": patent_edges,     # patent-patent edges
        "patent_term_edges": patent_term_edges,
    }
    out = ROOT / args.output
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote {out}: patents={len(patent_nodes)} terms={len(term_nodes)} "
        f"patent_edges={len(patent_edges)} patent_term_edges={len(patent_term_edges)} "
        f"term_edges={len(term_edges)}"
    )
    # Show a small sample so the classification edges are auditable.
    for edge in patent_edges[:8]:
        print(f"  {edge['source']} --{edge['type']}({edge['weight']})--> {edge['target']}")


if __name__ == "__main__":
    main()
