"""Patent retrieval index: BM25 + dense IVF_FLAT + graph expansion + RRF + CE.

This is the v2 retrieval layer used by the demo.  It keeps the project's
differentiators: patent-structure chunks, bilingual corpus, graph entity
linking/1-hop expansion, rank fusion, CrossEncoder reranking and page/modal
evidence metadata.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.retrieval.embedding import BaseEmbedder, EmbeddingOptions, build_embedder
from src.retrieval.faiss_ivf import FaissIVFStore
from src.retrieval.knowledge_graph import GraphExpansion, PatentKnowledgeGraph
from src.retrieval.rerank import BaseReranker, LexicalReranker, RerankerOptions, build_reranker

logger = logging.getLogger(__name__)

CJK_RE = re.compile(r"[一-鿿]")
CHEM_RE = re.compile(r"\b(?:Li[A-Z][a-z]?\d*O\d*|Li\d*[A-Z]\d*[A-Z]\d*O\d+|C\d+H\d+[A-Za-z0-9]*|SEQ\s*ID\s*NO\s*[:：]?\s*\d+)\b", re.I)
IPC_RE = re.compile(r"\b[A-H]\d{2}[A-Z]\s*\d+/\d+\b")
STOPWORDS = set("的 了 在 是 和 与 或 等 及 及 对 为 中 一种 一个 方法 专利 技术 本 发明 所述 其 该 用于 以及 通过 进行 可以 包括 包含".split())

SECTION_LABELS = {
    "abstract": "摘要",
    "claims": "权利要求",
    "claim": "权利要求",
    "technical_field": "技术领域",
    "background": "背景技术",
    "invention_content": "发明内容",
    "detailed_description": "具体实施方式",
    "description": "说明书",
    "drawings": "附图说明",
    "front_page": "扉页",
}


@dataclass
class PatentMeta:
    patent_id: str
    title: str
    language: str = "zh"
    domain: str = "general"
    ipc: str = ""
    applicant: str = ""
    publication_date: str = ""
    source: str = "sample"
    abstract: str = ""
    modalities: List[str] = field(default_factory=list)
    page_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PatentChunk:
    chunk_id: str
    patent_id: str
    title: str
    content: str
    section: str = "description"
    page: int = 0
    modality: str = "text"
    image: str = ""
    figures: List[str] = field(default_factory=list)
    bbox: List[float] = field(default_factory=list)
    ocr_confidence: float = 0.0
    language: str = "zh"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalHit:
    chunk: PatentChunk
    patent: PatentMeta
    scores: Dict[str, float] = field(default_factory=dict)
    ranks: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "patent": self.patent.to_dict(),
            "scores": {k: round(v, 5) for k, v in self.scores.items()},
            "ranks": self.ranks,
        }


class DomainTokenizer:
    """BM25 tokenizer with jieba + a patent domain dictionary + formula/IPC tokens."""

    def __init__(self, dict_path: str = "data/domain_dict.txt"):
        self.terms: List[str] = []
        path = Path(dict_path)
        if path.exists():
            self.terms = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            import jieba

            self.jieba = jieba
            for term in self.terms:
                jieba.add_word(term)
            self.available = True
        except Exception:
            self.jieba = None
            self.available = False

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        text = str(text)
        tokens: List[str] = []
        tokens.extend(m.group(0).casefold() for m in CHEM_RE.finditer(text))
        tokens.extend(m.group(0).casefold() for m in IPC_RE.finditer(text))
        if self.available:
            try:
                words = self.jieba.lcut(text, cut_all=False, HMM=False)
            except TypeError:
                words = self.jieba.lcut(text)
        else:
            words = re.findall(r"[A-Za-z0-9_]+|[一-鿿]{2,}", text)
        for word in words:
            word = word.strip()
            if not word or word in STOPWORDS:
                continue
            if re.fullmatch(r"[\W_]+", word):
                continue
            tokens.append(word.casefold() if re.search(r"[A-Za-z]", word) else word)
        # ASCII technical terms and numbers that jieba may merge into a sentence.
        tokens.extend(m.group(0).casefold() for m in re.finditer(r"[A-Za-z][A-Za-z0-9_\-]{1,}", text))
        tokens.extend(m.group(0) for m in re.finditer(r"\d+(?:\.\d+)?", text))
        return tokens


def infer_domain(ipc: str, title: str, text: str = "") -> str:
    haystack = f"{ipc} {title} {text[:500]}".casefold()
    if any(k in haystack for k in ["h01m", "h02s", "battery", "电池", "锂", "光伏"]):
        return "new_energy"
    if any(k in haystack for k in ["c07k", "a61k", "a61p", "c12n", "protein", "蛋白", "抗体", "基因", "细胞"]):
        return "biomed"
    if any(k in haystack for k in ["g06f", "ranking", "search", "排序", "搜索", "数据库"]):
        return "computer"
    if any(k in haystack for k in ["c01b", "h01l", "material", "材料", "石墨烯", "钙钛矿"]):
        return "new_material"
    return "general"


def _split_description(text: str, max_chars: int = 520) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    parts = re.split(r"(?<=[。！？\.\n])", text)
    chunks: List[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) <= max_chars:
            current += part
        else:
            if current.strip():
                chunks.append(current.strip())
            current = part
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def load_sample_patents(path: str = "data/sample_patents") -> Tuple[Dict[str, PatentMeta], List[PatentChunk]]:
    """Load the repo's Chinese sample patents as structured chunks."""
    patents: Dict[str, PatentMeta] = {}
    chunks: List[PatentChunk] = []
    for file in sorted(Path(path).glob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        for rec in records:
            pid = str(rec.get("id") or rec.get("patent_id") or "").strip()
            if not pid:
                continue
            title = str(rec.get("title") or rec.get("patent_title") or pid)
            abstract = str(rec.get("abstract") or "")
            ipc = str(rec.get("ipc_class") or rec.get("ipc_main") or rec.get("ipc") or "")
            applicant = str(rec.get("applicant") or "")
            date = str(rec.get("publication_date") or rec.get("filing_date") or rec.get("date") or "")
            description = str(rec.get("description") or rec.get("content") or "")
            claims = rec.get("claims") or []
            domain = str(rec.get("domain") or infer_domain(ipc, title, abstract + " " + description))
            meta = PatentMeta(
                patent_id=pid,
                title=title,
                language="zh",
                domain=domain,
                ipc=ipc,
                applicant=applicant,
                publication_date=date,
                source="sample",
                abstract=abstract,
            )
            patents[pid] = meta
            seq = 0

            def add(content: str, section: str, **extra: Any) -> None:
                nonlocal seq
                content = (content or "").strip()
                if not content:
                    return
                seq += 1
                chunks.append(
                    PatentChunk(
                        chunk_id=f"{pid}-c{seq}",
                        patent_id=pid,
                        title=title,
                        content=content,
                        section=section,
                        modality="text",
                        language="zh",
                        metadata={"domain": domain, "ipc": ipc, "applicant": applicant, "source": "sample", **extra},
                    )
                )

            add(abstract, "abstract")
            if isinstance(claims, list):
                for i, claim in enumerate(claims, 1):
                    add(f"权利要求 {i}: {claim}", "claim", claim_number=i)
            elif isinstance(claims, str) and claims.strip():
                for i, claim in enumerate(re.split(r"(?=\n?\d+[.．、])", claims), 1):
                    add(f"权利要求 {i}: {claim.strip()}", "claim", claim_number=i)
            for part in _split_description(description):
                add(part, "description")
    return patents, chunks


def load_multimodal_patents(path: str = "data/multimodal") -> Tuple[Dict[str, PatentMeta], List[PatentChunk]]:
    """Load OCR/multimodal patent JSONs produced by build_multimodal_case.py."""
    patents: Dict[str, PatentMeta] = {}
    chunks: List[PatentChunk] = []
    for file in sorted(Path(path).glob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        raw_meta = data.get("patent", {})
        pid = raw_meta.get("patent_id") or file.stem
        meta = PatentMeta(
            patent_id=pid,
            title=raw_meta.get("title", pid),
            language=raw_meta.get("language", "zh"),
            domain=raw_meta.get("domain", infer_domain(raw_meta.get("ipc", ""), raw_meta.get("title", ""))),
            ipc=raw_meta.get("ipc", ""),
            applicant=raw_meta.get("applicant", ""),
            publication_date=raw_meta.get("publication_date", ""),
            source="ocr",
            page_count=len(data.get("pages", [])),
            modalities=sorted({c.get("modality", "text") for c in data.get("chunks", [])}),
        )
        patents[pid] = meta
        for i, raw in enumerate(data.get("chunks", []), 1):
            content = str(raw.get("content") or "").strip()
            modality = raw.get("modality", "text")
            page = int(raw.get("page", 0))
            if not content:
                content = f"{meta.title} 第{page}页 {modality} 证据（OCR 置信度 {raw.get('ocr_confidence', 0):.2f}）"
            chunks.append(
                PatentChunk(
                    chunk_id=str(raw.get("chunk_id") or f"{pid}-p{page}-c{i}"),
                    patent_id=pid,
                    title=meta.title,
                    content=content,
                    section=str(raw.get("section", "description")),
                    page=page,
                    modality=str(modality),
                    image=str(raw.get("image", "")),
                    figures=list(raw.get("figures", [])),
                    bbox=list(raw.get("bbox", [])),
                    ocr_confidence=float(raw.get("ocr_confidence", 0.0)),
                    language=str(raw.get("language", meta.language)),
                    metadata={
                        **raw.get("metadata", {}),
                        "domain": meta.domain,
                        "ipc": meta.ipc,
                        "applicant": meta.applicant,
                        "source": "ocr",
                    },
                )
            )
    return patents, chunks


class PatentIndex:
    """In-memory corpus + BM25 + FAISS IVF + graph/RRF/CE retrieval."""

    def __init__(
        self,
        *,
        embedding: EmbeddingOptions,
        reranker: RerankerOptions,
        graph: PatentKnowledgeGraph,
        nlist: int = 8,
        nprobe: int = 4,
        index_path: str = "data/indexes/demo",
        candidate_k: int = 40,
        rerank_k: int = 30,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        graph_weight: float = 0.7,
        force_fallback: bool = False,
    ):
        self.embedder = build_embedder(embedding, force_fallback=force_fallback)
        self.reranker = build_reranker(reranker, force_fallback=force_fallback)
        self.graph = graph
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.graph_weight = graph_weight
        self.index_path = index_path
        self.vector_store = FaissIVFStore(self.embedder.dim, nlist, nprobe, index_path)
        self.tokenizer = DomainTokenizer()
        self.patents: Dict[str, PatentMeta] = {}
        self.chunks: List[PatentChunk] = []
        self.chunk_ids: List[str] = []
        self.chunk_index: Dict[str, int] = {}
        self.patent_chunk_indices: Dict[str, List[int]] = {}
        self.bm25 = None
        self.bm25_class = None

    # ------------------------------------------------------------------ build
    def build(self, sample_dir: str = "data/sample_patents", multimodal_dir: str = "data/multimodal") -> None:
        sample_patents, sample_chunks = load_sample_patents(sample_dir)
        multimodal_patents, multimodal_chunks = load_multimodal_patents(multimodal_dir)
        self.patents = {**sample_patents, **multimodal_patents}
        assert self.patents, "no patents loaded"
        # Chunk ids must be unique; OCR ids are already unique.
        seen: Set[str] = set()
        self.chunks = []
        for chunk in sample_chunks + multimodal_chunks:
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            chunk.metadata.setdefault("patent_title", chunk.title)
            chunk.metadata.setdefault("language", chunk.language)
            self.chunks.append(chunk)
        self.chunk_ids = [c.chunk_id for c in self.chunks]
        self.chunk_index = {cid: i for i, cid in enumerate(self.chunk_ids)}
        for i, chunk in enumerate(self.chunks):
            self.patent_chunk_indices.setdefault(chunk.patent_id, []).append(i)

        texts = [self._chunk_text(c) for c in self.chunks]
        vectors = self.embedder.embed(texts)
        self.vector_store.build(vectors, self.chunk_ids)
        try:
            self.vector_store.save(self.index_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to persist FAISS index: %s", exc)

        try:
            from rank_bm25 import BM25Okapi

            self.bm25_class = BM25Okapi
            corpus = [self.tokenizer.tokenize(text) for text in texts]
            self.bm25 = BM25Okapi(corpus, k1=1.5, b=0.75)
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 unavailable: %s", exc)
            self.bm25 = None
        logger.info(
            "PatentIndex built: patents=%d chunks=%d embedder=%s dim=%d reranker=%s",
            len(self.patents), len(self.chunks), self.embedder.name, self.embedder.dim, self.reranker.name,
        )

    @staticmethod
    def _chunk_text(chunk: PatentChunk) -> str:
        # Title + section label help short OCR/figure chunks remain findable.
        label = SECTION_LABELS.get(chunk.section, chunk.section)
        return f"{chunk.title}\n{label} 第{chunk.page}页\n{chunk.content}"

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        domain: Optional[str] = None,
        language: Optional[str] = None,
        ipc: Optional[str] = None,
        patent_ids: Optional[List[str]] = None,
        use_dense: bool = True,
        use_sparse: bool = True,
        use_graph: bool = True,
        use_rerank: bool = True,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        timings: Dict[str, float] = {}
        allowed = self._allowed_indices(domain, language, ipc, patent_ids)

        expansion = self.graph.expand(query) if use_graph else GraphExpansion()
        t0 = time.perf_counter()
        dense_ranked: List[Tuple[int, float]] = []
        sparse_ranked: List[Tuple[int, float]] = []
        graph_ranked: List[Tuple[int, float]] = []

        if use_dense:
            query_vec = self.embedder.embed_query(query)
            dense_hits = self.vector_store.search(query_vec, len(self.chunks))
            dense_ranked = [
                (self.chunk_index[cid], score)
                for cid, score in dense_hits
                if cid in self.chunk_index and self.chunk_index[cid] in allowed
            ][: self.candidate_k]
        timings["dense_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if use_sparse and self.bm25 is not None:
            t0 = time.perf_counter()
            scores = self.bm25.get_scores(self.tokenizer.tokenize(query))
            order = np.argsort(scores)[::-1]
            sparse_ranked = [
                (int(i), float(scores[i]))
                for i in order
                if int(i) in allowed and float(scores[i]) > 0
            ][: self.candidate_k]
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if use_graph and (expansion.terms or expansion.patent_boosts):
            t0 = time.perf_counter()
            graph_ranked = self._graph_candidates(query, expansion, allowed)
            timings["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # RRF fuses ranks, not raw scores: BM25 and cosine are not comparable.
        t0 = time.perf_counter()
        rrf_scores: Dict[int, float] = {}
        ranks: Dict[int, Dict[str, int]] = {}
        lists = [
            ("dense", dense_ranked, self.dense_weight),
            ("bm25", sparse_ranked, self.sparse_weight),
            ("graph", graph_ranked, self.graph_weight),
        ]
        for name, ranked, weight in lists:
            for rank, (idx, _) in enumerate(ranked, 1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + weight / (self.rrf_k + rank)
                ranks.setdefault(idx, {})[name] = rank
        fused = sorted(rrf_scores.items(), key=lambda x: -x[1])[: self.rerank_k]
        timings["rrf_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # CrossEncoder rerank over the fused candidate set.
        rerank_scores: Dict[int, float] = {}
        if use_rerank and fused:
            t0 = time.perf_counter()
            docs = [self.chunks[idx].content or self.chunks[idx].title for idx, _ in fused]
            scores = self.reranker.rerank(query, docs)
            rerank_scores = {idx: float(score) for (idx, _), score in zip(fused, scores)}
            fused.sort(key=lambda x: (-rerank_scores.get(x[0], -999), -x[1]))
            timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        hits: List[RetrievalHit] = []
        for idx, rrf_score in fused[:top_k]:
            chunk = self.chunks[idx]
            patent = self.patents.get(chunk.patent_id)
            if patent is None:
                continue
            scores = {
                "rrf": rrf_score,
                "dense": self._score_for(idx, dense_ranked),
                "bm25": self._score_for(idx, sparse_ranked),
                "graph": self._score_for(idx, graph_ranked),
                "graph_boost": expansion.patent_boosts.get(chunk.patent_id, 0.0),
                "ce": rerank_scores.get(idx, 0.0),
            }
            hits.append(RetrievalHit(chunk=chunk, patent=patent, scores=scores, ranks=ranks.get(idx, {})))
        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 2)

        return {
            "hits": hits,
            "expansion": expansion,
            "timings": timings,
            "funnel": {
                "allowed_chunks": len(allowed),
                "dense_candidates": len(dense_ranked),
                "bm25_candidates": len(sparse_ranked),
                "graph_candidates": len(graph_ranked),
                "fused_candidates": len(fused),
                "returned": len(hits),
            },
            "mode": {
                "dense": use_dense,
                "sparse": use_sparse,
                "graph": use_graph,
                "rerank": use_rerank,
            },
        }

    def _score_for(self, idx: int, ranked: List[Tuple[int, float]]) -> float:
        for i, score in ranked:
            if i == idx:
                return float(score)
        return 0.0

    def _graph_candidates(
        self,
        query: str,
        expansion: GraphExpansion,
        allowed: Set[int],
    ) -> List[Tuple[int, float]]:
        """Graph BM25 over expanded terms + patent boosts for linked neighbors."""
        results: Dict[int, float] = {}
        if expansion.terms and self.bm25 is not None:
            graph_query = query + " " + " ".join(t.text for t in expansion.terms[:20])
            scores = self.bm25.get_scores(self.tokenizer.tokenize(graph_query))
            for i in np.argsort(scores)[::-1]:
                i = int(i)
                if i in allowed and float(scores[i]) > 0:
                    results[i] = float(scores[i])
                if len(results) >= self.candidate_k:
                    break
        # Boost chunks whose patent is linked by the graph even if text differs.
        for patent_id, boost in expansion.patent_boosts.items():
            for i in self.patent_chunk_indices.get(patent_id, [])[:3]:
                if i in allowed:
                    results[i] = max(results.get(i, 0.0), boost)
        ranked = sorted(results.items(), key=lambda x: -x[1])
        return ranked[: self.candidate_k]

    def _allowed_indices(
        self,
        domain: Optional[str],
        language: Optional[str],
        ipc: Optional[str],
        patent_ids: Optional[List[str]],
    ) -> Set[int]:
        allowed: Set[int] = set()
        ids = set(patent_ids or [])
        for i, chunk in enumerate(self.chunks):
            meta = self.patents.get(chunk.patent_id)
            if meta is None:
                continue
            if domain and meta.domain != domain:
                continue
            if language and meta.language != language:
                continue
            if ipc and not meta.ipc.upper().startswith(ipc.upper()):
                continue
            if ids and chunk.patent_id not in ids:
                continue
            allowed.add(i)
        return allowed

    # --------------------------------------------------------------- outputs
    def answer(self, query: str, hits: List[RetrievalHit], expansion: GraphExpansion) -> Dict[str, Any]:
        """Build a strictly extractive, cited answer (no unsupported claims)."""
        if not hits:
            return {"answer": "未在专利库中检索到相关证据。", "citations": [], "confidence": 0.0}
        citations: List[Dict[str, Any]] = []
        lines: List[str] = ["根据检索到的专利证据："]
        seen_patents: Set[str] = set()
        selected: List[Tuple[PatentMeta, PatentChunk, RetrievalHit]] = []
        for hit in hits:
            if hit.patent.patent_id in seen_patents:
                continue
            seen_patents.add(hit.patent.patent_id)
            chunk = self._choose_answer_chunk(query, hit.patent.patent_id, hit.chunk)
            selected.append((hit.patent, chunk, hit))
            if len(selected) >= 3:
                break
        for n, (patent, chunk, hit) in enumerate(selected, 1):
            sentences = self._best_sentences(query, chunk.content, limit=2)
            evidence = " ".join(sentences) if sentences else chunk.content[:220]
            cite_id = f"C{len(citations) + 1}"
            citations.append(
                {
                    "id": cite_id,
                    "chunk_id": chunk.chunk_id,
                    "patent_id": patent.patent_id,
                    "title": patent.title,
                    "section": SECTION_LABELS.get(chunk.section, chunk.section),
                    "page": chunk.page,
                    "modality": chunk.modality,
                    "image": chunk.image,
                    "ocr_confidence": chunk.ocr_confidence,
                    "snippet": evidence,
                    "score": round(hit.scores.get("ce") or hit.scores.get("rrf", 0), 4),
                }
            )
            section = SECTION_LABELS.get(chunk.section, chunk.section)
            location = f"第{chunk.page}页，" if chunk.page else ""
            lines.append(
                f"{n}. **{patent.title}**（{patent.patent_id}）：{evidence} "
                f"[{cite_id}]（{section}，{location}{chunk.modality}）"
            )
        if expansion.terms:
            terms = "、".join(t.text for t in expansion.terms[:8])
            lines.append(f"图谱扩展：{terms}。扩展只用于放大召回，原 query 仍是主检索词。")
        if any(chunk.modality != "text" for _, chunk, _ in selected):
            lines.append("说明：带 figure/table/OCR 标签的证据来自扫描件，OCR 可能存在识别误差，引用页码供人工核对。")
        return {
            "answer": "\n".join(lines),
            "citations": citations,
            "confidence": round(sum(h.scores.get("ce") or h.scores.get("rrf", 0) for _, _, h in selected) / max(1, len(selected)), 4),
        }

    def _choose_answer_chunk(self, query: str, patent_id: str, fallback: PatentChunk) -> PatentChunk:
        """Prefer abstract/claims and query-overlapping chunks for the answer."""
        indices = self.patent_chunk_indices.get(patent_id, [])
        if not indices:
            return fallback
        q_tokens = set(re.findall(r"[A-Za-z0-9_]+|[一-鿿]", query.casefold()))
        noise = re.compile(
            r"(et al\.|U\.S\. Patent|References Cited|Primary Examiner|Assistant Examiner|"
            r"Attorney|Provisional application|Filed:|Int\. CI|OTHER PUBLICATIONS|cited by|"
            r"pp\.\s*\d|vol\.\s*\d|Patent No\.|Drawing Sheets|CROSS-REFERENCES|"
            r"STATEMENT REGARDING|grant number|Ser\. No\.)",
            re.I,
        )
        section_bonus = {
            "abstract": 0.10, "claims": 0.08, "claim": 0.08, "front_page": 0.05,
            "description": 0.12, "detailed_description": 0.12, "invention_content": 0.10,
        }
        entity_terms: List[str] = []
        for entity in self.graph.link(query):
            node = self.graph.nodes.get(entity.node_id)
            if node:
                entity_terms.extend(node.aliases + node.names.get("zh", []) + node.names.get("en", []))
        entity_terms = list(dict.fromkeys(t.casefold() for t in entity_terms if t))
        property_terms: List[str] = []
        for entity in self.graph.link(query):
            node = self.graph.nodes.get(entity.node_id)
            if node and node.type == "property":
                property_terms.extend(node.aliases + node.names.get("zh", []) + node.names.get("en", []))
        property_terms = list(dict.fromkeys(t.casefold() for t in property_terms if t))
        mitigation = re.compile(r"(不易|降低|减少|避免|抑制|缓解|改善|提高|通过|从而|因此|reduce|lower|avoid|prevent|improve)", re.I)
        solution_signal = re.compile(r"(本发明|本申请|所述突变体|该突变体|the present invention|the invention)", re.I)
        prior_art_problem = re.compile(r"(易发生|容易发生|易断裂|容易断裂|不利于|缺陷|问题|挑战|严重影响|极大影响|prior art|conventional)", re.I)
        best = fallback
        best_score = -1.0
        for i in indices[:80]:
            chunk = self.chunks[i]
            content = chunk.content or ""
            if len(content) < 30:
                continue
            low = content.casefold()
            p_tokens = set(re.findall(r"[A-Za-z0-9_]+|[一-鿿]", low))
            overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
            score = overlap + section_bonus.get(chunk.section, 0.0)
            is_abstract = "abstract" in low or "摘要" in content
            if is_abstract:
                # The abstract is the most direct, self-contained evidence;
                # its chunk often also contains front-page metadata, so give
                # it enough weight to survive the metadata/noise penalties.
                score += 0.35
            prose = len(re.findall(r"[。！？\.\!\?]", content))
            if len(content) > 300 and prose >= 2:
                score += 0.12
            meta_hits = len(re.findall(r"\(\d{2}\)|申请人|发明人|地址|专利权人|代理机构|邮编|申请日|公布日|申请号", content))
            # Front-page metadata sharing a chunk with the abstract is fine:
            # the answer sentences are extracted from the abstract itself.
            score -= min(0.6, meta_hits * (0.04 if is_abstract else 0.12))
            entity_hits = sum(1 for term in entity_terms if term in low)
            score += min(0.6, entity_hits * 0.08)
            has_property = bool(property_terms) and any(term in low for term in property_terms)
            if has_property and mitigation.search(content):
                # A solution/property sentence is worth much more than a
                # chunk that merely mentions the query terms.
                score += 0.9
                if solution_signal.search(content):
                    score += 0.35
                if prior_art_problem.search(content) and not solution_signal.search(content):
                    score -= 0.2
            sentences = [p.strip() for p in re.split(r"(?<=[。！？\.\!\?])\s*|\n+", content) if len(p.strip()) >= 20]
            if sentences:
                score += max(0.0, max(self._sentence_score(query, p, entity_terms, property_terms) for p in sentences)) * 0.5
            if chunk.modality != "text":
                score -= 0.25
            if noise.search(content) and not is_abstract:
                score -= 0.45
            if chunk.modality == "text":
                score += 0.05
            if score > best_score:
                best_score = score
                best = chunk
        return best

    @staticmethod
    def _sentence_score(
        query: str,
        part: str,
        entity_terms: List[str],
        property_terms: Optional[List[str]] = None,
    ) -> float:
        q_tokens = set(re.findall(r"[A-Za-z0-9_]+|[一-鿿]", query.casefold()))
        p_tokens = set(re.findall(r"[A-Za-z0-9_]+|[一-鿿]", part.casefold()))
        low = part.casefold()
        overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
        entity_hits = sum(1 for term in entity_terms if term in low)
        score = overlap + min(0.5, entity_hits * 0.08)
        if len(part) >= 40:
            score += 0.1
        if part[:1].isupper() or CJK_RE.match(part[:1]):
            score += 0.05
        if re.search(r"(Mono|LMW|Fragment|FIG\.|Table|Sheet|comprises the Steps|pp\.|vol\.)", part, re.I):
            score -= 0.4
        if part.count(",") >= 4:
            score -= 0.2
        mitigation = re.search(
            r"(不易|降低|减少|避免|抑制|缓解|改善|提高|通过|从而|因此|"
            r"reduce|lower|avoid|prevent|improve|stable)",
            part,
            re.I,
        )
        if mitigation:
            score += 0.15
        asks_solution = re.search(
            r"(如何|怎么|降低|减少|避免|防止|改善|提高|缓解|抑制|稳定|"
            r"how|reduce|lower|avoid|prevent|improve|mitigat)",
            query,
            re.I,
        )
        if asks_solution:
            has_property = bool(property_terms) and any(t in low for t in property_terms)
            if has_property and mitigation:
                score += 0.55
            if re.search(r"(本发明|本申请|所述突变体|该突变体|the present invention|the invention)", low) and (
                has_property or mitigation
            ):
                score += 0.2
            if re.search(
                r"(易发生|容易发生|易断裂|容易断裂|不利于|缺陷|问题|挑战|"
                r"严重影响|极大影响|prior art|conventional)",
                low,
            ) and not re.search(r"(不易|不容易|not easily)", low):
                score -= 0.35
            if re.search(r"(WO\s*20\d{2}|参见例如|et al\.|pp\.|vol\.)", part, re.I):
                score -= 0.3
        if re.search(r"\b(the|of|to|and|based on the)$", part.strip(), re.I):
            score -= 0.25
        if part[:1].isalpha() and part[:1].islower():
            score -= 0.3
        # Prefer complete sentences; a chunk-boundary fragment usually has
        # no terminal punctuation.
        if not re.search(r"[。！？\.\!\?]\s*$", part.strip()):
            score -= 0.2
        return score

    def _best_sentences(self, query: str, text: str, limit: int = 2) -> List[str]:
        # "(57) ABSTRACT" / "(57)摘要" prefixes otherwise make the whole
        # abstract sentence look like front-page metadata and get filtered.
        text = re.sub(r"\(\d{2}\)\s*(?:ABSTRACT|摘要)\s*", "", text or "", flags=re.I)
        text = re.sub(r"^\s*(?:ABSTRACT|摘要)\s+", "", text, flags=re.I)
        parts = [p.strip() for p in re.split(r"(?<=[。！？\.\!\?])\s*|\n+", text) if len(p.strip()) >= 12]
        if not parts:
            return []
        noise = re.compile(
            r"(et al\.|U\.S\. Patent|References Cited|Primary Examiner|Assistant Examiner|"
            r"Attorney|Provisional application|Filed:|Int\. CI|OTHER PUBLICATIONS|"
            r"cited by|pp\.\s*\d|vol\.\s*\d|Patent No\.|Drawing Sheets|"
            r"CROSS-REFERENCES|STATEMENT REGARDING|grant number|Ser\. No\.|filed Jan|filed on)",
            re.I,
        )
        clean_parts: List[str] = []
        metadata = re.compile(
            r"(^\(\d{2}\)|申请人|发明人|地址|专利权人|代理机构|代理人|邮编|申请日|公布日|申请号|优先权)",
            re.I,
        )
        for part in parts:
            if noise.search(part) or metadata.search(part):
                continue
            if part.startswith("(") or part.startswith("（"):
                continue  # leftover front-page label / table fragment
            if part.count(",") >= 4 and len(re.findall(r"\b(19|20)\d{2}\b", part)) >= 1:
                continue
            if part.count("*") >= 2:
                continue
            letters = re.findall(r"[A-Za-z]", part)
            if (
                not CJK_RE.search(part)
                and len(part) < 160
                and letters
                and sum(c.isupper() for c in letters) / len(letters) > 0.72
                and len(part.split()) <= 12
            ):
                continue  # all-caps heading, not a sentence
            if part[:1].isalpha() and part[:1].islower():
                continue  # OCR chunk fragment starting mid-sentence
            if re.match(r"^\d{1,3}[一-鿿]", part):
                continue  # OCR line-number spill ("20制的下游基因的表达")
            if not re.search(r"[。！？\.\!\?]\s*$", part) and len(part) < 80:
                continue  # heading / table cell / chunk fragment
            clean_parts.append(part)
        if not clean_parts:
            clean_parts = parts
        entity_terms: List[str] = []
        property_terms: List[str] = []
        for entity in self.graph.link(query):
            node = self.graph.nodes.get(entity.node_id)
            if node:
                entity_terms.extend(node.aliases + node.names.get("zh", []) + node.names.get("en", []))
                if node.type == "property":
                    property_terms.extend(node.aliases + node.names.get("zh", []) + node.names.get("en", []))
        entity_terms = list(dict.fromkeys(t.casefold() for t in entity_terms if t))
        property_terms = list(dict.fromkeys(t.casefold() for t in property_terms if t))
        scored = [
            (self._sentence_score(query, part, entity_terms, property_terms), part)
            for part in clean_parts
        ]
        scored.sort(key=lambda x: -x[0])
        picked: List[str] = []
        for _, part in scored:
            if any(part in p or p in part for p in picked):
                continue
            picked.append(part)
            if len(picked) >= limit:
                break
        return picked

    def patent_detail(self, patent_id: str) -> Optional[Dict[str, Any]]:
        meta = self.patents.get(patent_id)
        if not meta:
            return None
        chunks = [self.chunks[i].to_dict() for i in self.patent_chunk_indices.get(patent_id, [])]
        return {"patent": meta.to_dict(), "chunks": chunks}

    def stats(self) -> Dict[str, Any]:
        modalities: Dict[str, int] = {}
        domains: Dict[str, int] = {}
        languages: Dict[str, int] = {}
        for c in self.chunks:
            modalities[c.modality] = modalities.get(c.modality, 0) + 1
            meta = self.patents.get(c.patent_id)
            if meta:
                domains[meta.domain] = domains.get(meta.domain, 0) + 1
                languages[meta.language] = languages.get(meta.language, 0) + 1
        return {
            "patents": len(self.patents),
            "chunks": len(self.chunks),
            "modalities": modalities,
            "domains": domains,
            "languages": languages,
            "embedder": {"name": self.embedder.name, "dim": self.embedder.dim, "provider": self.embedder.provider},
            "reranker": {"name": self.reranker.name, "provider": self.reranker.provider},
            "vector_store": self.vector_store.stats(),
            "bm25": bool(self.bm25),
            "graph": self.graph.summary(),
        }
