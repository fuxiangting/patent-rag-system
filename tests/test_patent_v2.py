"""Tests for the v2 patent retrieval stack.

Covers FAISS IVF_FLAT, knowledge-graph linking/expansion, four-dimensional
groundedness, the service end-to-end paths (Chinese OCR + English PageRank),
cache behavior and the FastAPI demo endpoints.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from src.core.patent_service import PatentRAGService  # noqa: E402
from src.retrieval.faiss_ivf import FaissIVFStore  # noqa: E402
from src.retrieval.groundedness import GroundednessChecker  # noqa: E402
from src.retrieval.knowledge_graph import PatentKnowledgeGraph  # noqa: E402


@pytest.fixture(scope="session")
def service() -> PatentRAGService:
    return PatentRAGService(str(ROOT / "config" / "demo.yaml"))


def _normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_faiss_ivf_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vectors = _normalize(rng.normal(size=(24, 16)).astype(np.float32))
    ids = [f"chunk-{i}" for i in range(len(vectors))]
    store = FaissIVFStore(dim=16, nlist=4, nprobe=2)
    store.build(vectors, ids)

    hits = store.search(vectors[3], top_k=3)
    assert hits and hits[0][0] == "chunk-3"
    assert store.stats()["index_type"] == "IVF_FLAT"

    store.save(str(tmp_path / "ivf"))
    loaded = FaissIVFStore(dim=16)
    assert loaded.load(str(tmp_path / "ivf")) is True
    assert loaded.search(vectors[3], top_k=1)[0][0] == "chunk-3"


def test_knowledge_graph_link_and_expand() -> None:
    graph = PatentKnowledgeGraph(str(ROOT / "data" / "patent_graph.json"))
    linked = graph.link("碳酸锂 制备 磷酸铁锂")
    node_ids = {entity.node_id for entity in linked}
    assert {"lithium_carbonate", "lfp"}.issubset(node_ids)

    expansion = graph.expand("碳酸锂 制备 磷酸铁锂", linked)
    expanded = {term.text for term in expansion.terms}
    assert "LiFePO4" in expanded or "正极材料" in expanded
    assert expansion.patent_boosts  # linked patents get a ranking boost


def test_patent_layer_links_patent_numbers_and_classification() -> None:
    graph = PatentKnowledgeGraph(str(ROOT / "data" / "patent_graph.json"))
    linked = graph.link("CN115648723A")
    assert linked and linked[0].node_id == "CN115648723A"
    assert linked[0].node_type == "patent"

    expansion = graph.expand("CN115648723A", linked)
    assert expansion.patent_boosts["CN115648723A"] == 1.0
    # A same-IPC-group sibling (both LiFePO4 patents) should receive a boost.
    assert expansion.patent_boosts.get("CN202310000001A", 0) > 0
    assert any(term.relation == "mentions" for term in expansion.terms)

    data = graph.to_dict()
    assert data["layers"]["patents"] == 20
    assert data["layers"]["terms"] == 28
    patent_node = next(node for node in data["nodes"] if node["id"] == "CN115648723A")
    assert patent_node["type"] == "patent"
    assert patent_node["metadata"]["title"]


def test_groundedness_detects_unsupported_claims() -> None:
    checker = GroundednessChecker()
    citations = [
        {
            "id": "C1",
            "patent_id": "CN115648723A",
            "snippet": "所述磷酸铁锂正极材料的化学式为LiFePO4，通过碳包覆改性提高电子导电性。",
        }
    ]
    good = checker.check("所述磷酸铁锂正极材料的化学式为LiFePO4，通过碳包覆改性提高电子导电性。[C1]", citations)
    assert good.quality_score >= 0.99

    bad = checker.check("该材料在900℃下循环5000次，容量保持率为123%。[C9]", citations)
    assert bad.numeric_consistency < 1.0
    assert bad.citation_consistency == 0.0
    assert bad.has_issues


def test_service_answers_tgfbr2_degradation(service: PatentRAGService) -> None:
    result = service.search(
        "TGFBR2-ECD 突变体如何降低融合蛋白降解？",
        top_k=5,
        use_cache=False,
        enable_rerank=False,
    )
    assert "TGFBR2-ECD" in result["answer"]
    assert "不易产生降解" in result["answer"]
    assert result["citations"][0]["patent_id"] == "CN116390940A"
    assert result["citations"][0]["page"] == 12
    assert result["groundedness"]["quality_score"] >= 0.99


def test_service_answers_pagerank_abstract(service: PatentRAGService) -> None:
    result = service.search(
        "PageRank node ranking linked database",
        top_k=5,
        use_cache=False,
        enable_rerank=False,
    )
    assert "importance ranks" in result["answer"]
    assert result["citations"][0]["patent_id"] == "US6285999B1"
    assert result["citations"][0]["page"] == 1


def test_service_cache_hit(service: PatentRAGService) -> None:
    query = "碳酸锂 制备 磷酸铁锂"
    service.search(query, top_k=5, use_cache=True, enable_rerank=False)
    second = service.search(query, top_k=5, use_cache=True, enable_rerank=False)
    assert second["cache"]["hit"] is True
    assert second["cache"]["level"] in {"l1", "l2", "l3"}


def test_demo_api(service: PatentRAGService) -> None:
    from fastapi.testclient import TestClient

    from src.api import demo_server

    # Reuse the session service: loading a second FastEmbed/BGE pair in the
    # same process can exhaust ONNX Runtime memory in CI.
    demo_server._service = service
    demo_server._service_error = None
    client = TestClient(demo_server.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True

    response = client.post(
        "/api/search",
        json={"query": "TGFBR2-ECD 突变体 降解", "top_k": 3, "enable_rerank": False},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"]
    assert payload["groundedness"]["quality_score"] > 0

    graph = client.get("/api/graph")
    assert graph.status_code == 200
    assert len(graph.json()["nodes"]) >= 20
