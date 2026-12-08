"""Patent RAG service (v2 demo): analysis -> retrieval -> answer -> groundedness.

The service is intentionally synchronous; FastAPI runs it in a worker thread.
It wires the real OCR corpus, BM25 + FAISS IVF_FLAT, bilingual graph expansion,
RRF, CrossEncoder reranking, multi-level cache and four-dimensional check.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.cache.multi_level_cache import CacheConfig, MultiLevelCache
from src.retrieval.embedding import EmbeddingOptions
from src.retrieval.groundedness import GroundednessChecker
from src.retrieval.knowledge_graph import PatentKnowledgeGraph
from src.retrieval.patent_index import PatentIndex
from src.retrieval.rerank import RerankerOptions

logger = logging.getLogger(__name__)

COMPLEX_KEYWORDS = [
    "对比", "比较", "差异", "优劣", "分析", "趋势", "侵权", "风险", "布局",
    "竞品", "竞争对手", "空白", "机会", "突破", "为什么", "如何", "怎么",
    "compare", "versus", "vs", "why", "how", "risk", "infringement",
]
MULTI_ENTITY_WORDS = ["和", "与", "及", "、", "或者", "还是", "以及", " and ", " or "]
INTENT_PATTERNS = {
    "infringement_check": ["侵权", "风险", "自由实施", "freedom to operate", "infringement"],
    "competitor_analysis": ["竞品", "竞争对手", "对比", "comparison", "competitor"],
    "gap_discovery": ["空白", "机会", "创新点", "gap", "opportunity"],
    "technology_research": ["技术", "方案", "原理", "最新", "进展", "technology", "research"],
}


class PatentRAGService:
    def __init__(
        self,
        config_path: str = "config/demo.yaml",
        *,
        force_fallback: bool = False,
    ):
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.force_fallback = force_fallback
        paths = self.config.get("paths", {})
        graph_cfg = self.config.get("graph", {})
        self.graph = PatentKnowledgeGraph(
            path=paths.get("graph_path", "data/patent_graph.json"),
            max_expansions_per_node=int(graph_cfg.get("max_expansions_per_node", 5)),
        )
        emb = self.config.get("embedding", {})
        rer = self.config.get("reranker", {})
        ret = self.config.get("retrieval", {})
        self.index = PatentIndex(
            embedding=EmbeddingOptions(
                provider=emb.get("provider", "auto"),
                model=emb.get("model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
                cache_dir=emb.get("cache_dir", "data/models/fastembed"),
                dim=int(emb.get("dim", 384)),
            ),
            reranker=RerankerOptions(
                provider=rer.get("provider", "auto"),
                model=rer.get("model", "BAAI/bge-reranker-base"),
                cache_dir=rer.get("cache_dir", "data/models/fastembed"),
            ),
            graph=self.graph,
            nlist=int(ret.get("nlist", 8)),
            nprobe=int(ret.get("nprobe", 4)),
            index_path=paths.get("index_path", "data/indexes/demo"),
            candidate_k=int(ret.get("candidate_k", 40)),
            rerank_k=int(ret.get("rerank_k", 30)),
            rrf_k=int(ret.get("rrf_k", 60)),
            dense_weight=float(ret.get("dense_weight", 1.0)),
            sparse_weight=float(ret.get("sparse_weight", 1.0)),
            graph_weight=float(ret.get("graph_weight", 0.7)),
            force_fallback=force_fallback,
        )
        self.index.build(paths.get("sample_dir", "data/sample_patents"), paths.get("multimodal_dir", "data/multimodal"))
        cache_cfg = self.config.get("cache", {})
        self.cache = MultiLevelCache(
            CacheConfig(
                enabled=bool(cache_cfg.get("enabled", True)),
                l1_enabled=bool(cache_cfg.get("l1_enabled", True)),
                l1_max_size=int(cache_cfg.get("l1_max_size", 256)),
                l1_ttl=int(cache_cfg.get("l1_ttl", 300)),
                l2_enabled=bool(cache_cfg.get("l2_enabled", False)),
                l3_enabled=bool(cache_cfg.get("l3_enabled", True)),
                l3_cache_dir=cache_cfg.get("l3_cache_dir", "./data/cache"),
                l3_ttl=int(cache_cfg.get("l3_ttl", 86400)),
                l3_max_size_mb=int(cache_cfg.get("l3_max_size_mb", 200)),
            )
        )
        self.checker = GroundednessChecker()
        logger.info("PatentRAGService ready: %s", self.index.stats())

    # --------------------------------------------------------------- analysis
    def analyze(self, query: str) -> Dict[str, Any]:
        linked = self.graph.link(query)
        expansion = self.graph.expand(query, linked)
        cjk = len(re.findall(r"[一-鿿]", query))
        latin = len(re.findall(r"[A-Za-z]", query))
        language = "zh" if cjk > latin else "en" if latin > cjk else "mixed"
        intent = "general"
        low = query.casefold()
        for name, words in INTENT_PATTERNS.items():
            if any(w in low for w in words):
                intent = name
                break
        score = 0.0
        reasons: List[str] = []
        if len(query) > 30:
            score += 1
            reasons.append("long query")
        if len(linked) >= 2:
            score += 1
            reasons.append(f"{len(linked)} linked entities")
        if any(w in low for w in COMPLEX_KEYWORDS):
            score += 1
            reasons.append("comparison/why/how intent")
        if any(w in low for w in MULTI_ENTITY_WORDS):
            score += 0.5
            reasons.append("multi-entity wording")
        if re.search(r"20\d{2}|近[一二三]年|最新|recent", query):
            score += 0.5
            reasons.append("time constraint")
        if score <= 0.5:
            complexity = "simple"
        elif score <= 2.0:
            complexity = "medium"
        else:
            complexity = "complex"
        ipc = sorted({ipc for entity in linked for ipc in self.graph.nodes[entity.node_id].ipc})
        return {
            "query": query,
            "language": language,
            "intent": intent,
            "complexity": complexity,
            "score": round(score, 2),
            "reasons": reasons,
            "entities": [e.to_dict() for e in linked],
            "expansion": expansion.to_dict(),
            "predicted_ipc": ipc[:5],
        }

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        domain: Optional[str] = None,
        language: Optional[str] = None,
        ipc: Optional[str] = None,
        enable_graph: bool = True,
        enable_rerank: bool = True,
        use_cache: bool = True,
        route_override: Optional[str] = None,
        ablation: Optional[str] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        analysis = self.analyze(query)
        route = route_override or analysis["complexity"]
        # Ablation switches are used by scripts/evaluate_patent_rag.py.
        use_dense, use_sparse, use_graph, use_rerank = True, True, enable_graph, enable_rerank
        if ablation == "bm25":
            use_dense, use_graph, use_rerank = False, False, False
        elif ablation == "dense":
            use_sparse, use_graph, use_rerank = False, False, False
        elif ablation == "hybrid":
            use_graph, use_rerank = False, False
        elif ablation == "graph":
            use_rerank = False
        elif ablation == "full":
            pass
        elif route == "simple" and not ablation:
            # Cheap path: keyword recall + cache, no graph/CE/dense.
            use_dense, use_graph, use_rerank = False, False, False
        if not enable_graph:
            use_graph = False
        if not enable_rerank:
            use_rerank = False

        cache_key = None
        if use_cache and not ablation:
            cache_key = MultiLevelCache.generate_cache_key(
                query,
                domain=domain,
                filters={"language": language, "ipc": ipc},
                top_k=top_k,
                graph=use_graph,
                rerank=use_rerank,
                route=route,
            )
            cached, level = self.cache.get(cache_key)
            if cached:
                cached = dict(cached)
                cached["cache"] = {"hit": True, "level": level}
                cached["timings"] = {**cached.get("timings", {}), "total_ms": round((time.perf_counter() - started) * 1000, 2)}
                return cached

        result = self.index.search(
            query,
            top_k=top_k,
            domain=domain,
            language=language,
            ipc=ipc,
            use_dense=use_dense,
            use_sparse=use_sparse,
            use_graph=use_graph,
            use_rerank=use_rerank,
        )
        expansion = result["expansion"]
        answer = self.index.answer(query, result["hits"], expansion)
        groundedness = self.checker.check(
            answer["answer"],
            answer["citations"],
            evidence_texts=[h.chunk.content for h in result["hits"][:10]],
        )
        patents: List[Dict[str, Any]] = []
        seen = set()
        for hit in result["hits"]:
            if hit.patent.patent_id in seen:
                continue
            seen.add(hit.patent.patent_id)
            patents.append(
                {
                    **hit.patent.to_dict(),
                    "best_score": round(hit.scores.get("ce") or hit.scores.get("rrf", 0), 4),
                    "best_chunk": hit.chunk.chunk_id,
                    "best_page": hit.chunk.page,
                    "best_modality": hit.chunk.modality,
                    "image": hit.chunk.image,
                }
            )
        payload = {
            "query": query,
            "route": {
                "complexity": route,
                "reasons": analysis["reasons"],
                "mode": {"dense": use_dense, "bm25": use_sparse, "graph": use_graph, "rerank": use_rerank},
            },
            "analysis": analysis,
            "answer": answer["answer"],
            "citations": answer["citations"],
            "groundedness": groundedness.to_dict(),
            "hits": [h.to_dict() for h in result["hits"]],
            "patents": patents,
            "retrieval": {
                "funnel": result["funnel"],
                "timings": result["timings"],
                "mode": result["mode"],
                "embedder": {"name": self.index.embedder.name, "provider": self.index.embedder.provider, "dim": self.index.embedder.dim},
                "reranker": {"name": self.index.reranker.name, "provider": self.index.reranker.provider},
                "vector_store": self.index.vector_store.stats(),
                "bm25": bool(self.index.bm25),
            },
            "graph": expansion.to_dict(),
            "cache": {"hit": False, "level": "miss"},
            "corpus": self.index.stats(),
        }
        payload["timings"] = result["timings"]
        if cache_key and use_cache and not ablation:
            self.cache.set(cache_key, payload)
        return payload

    # ------------------------------------------------------------------ misc
    def stats(self) -> Dict[str, Any]:
        return {
            "index": self.index.stats(),
            "graph": self.graph.summary(),
            "cache": self.cache.get_stats(),
            "domains": self.config.get("domains", {}),
        }

    def graph_data(self) -> Dict[str, Any]:
        return self.graph.to_dict()

    def patent_detail(self, patent_id: str) -> Optional[Dict[str, Any]]:
        return self.index.patent_detail(patent_id)

    def eval_results(self) -> Optional[Dict[str, Any]]:
        path = Path("data/eval_results.json")
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
