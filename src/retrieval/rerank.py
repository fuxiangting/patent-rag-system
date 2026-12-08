"""CrossEncoder reranking with a deterministic lexical fallback.

Production uses a BGE CrossEncoder (query+document joint scoring).  The demo
loads ``BAAI/bge-reranker-base`` via FastEmbed ONNX; if the model is not
available, a lexical reranker keeps the pipeline working (clearly labelled in
the response).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")


class BaseReranker:
    name: str
    provider: str = "unknown"
    available: bool = False

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    provider = "fastembed"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        cache_dir: str = "data/models/fastembed",
    ):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
        # Probe once so failures are visible at startup, not per query.
        list(self._model.rerank("probe", ["probe document"]))
        self.available = True
        logger.info("Loaded CrossEncoder %s", model_name)

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        return [float(x) for x in self._model.rerank(query, documents)]


class LexicalReranker(BaseReranker):
    """Query-term overlap + phrase bonus; deterministic fallback."""

    provider = "lexical"
    available = True

    def __init__(self):
        self.name = "lexical-overlap"

    @staticmethod
    def _tokens(text: str) -> List[str]:
        text = text.casefold()
        tokens = _WORD_RE.findall(text)
        cjk = [t for t in tokens if len(t) == 1 and "一" <= t <= "鿿"]
        bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
        return tokens + bigrams

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        q_tokens = set(self._tokens(query))
        if not q_tokens:
            return [0.0 for _ in documents]
        q_phrase = query.casefold().strip()
        scores: List[float] = []
        for doc in documents:
            d_tokens = set(self._tokens(doc))
            if not d_tokens:
                scores.append(0.0)
                continue
            overlap = len(q_tokens & d_tokens) / len(q_tokens)
            phrase = 0.2 if q_phrase and q_phrase in doc.casefold() else 0.0
            scores.append(overlap + phrase)
        return scores


@dataclass
class RerankerOptions:
    provider: str = "auto"  # auto | fastembed | lexical
    model: str = "BAAI/bge-reranker-base"
    cache_dir: str = "data/models/fastembed"


def build_reranker(options: RerankerOptions, *, force_fallback: bool = False) -> BaseReranker:
    if force_fallback or options.provider == "lexical":
        return LexicalReranker()
    try:
        return CrossEncoderReranker(options.model, options.cache_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("CrossEncoder unavailable (%s); using lexical fallback", exc)
        return LexicalReranker()
