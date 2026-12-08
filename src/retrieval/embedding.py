"""Embedding providers for the patent retrieval demo.

Primary: FastEmbed multilingual MiniLM (384 dims), a real ONNX embedding model.
Fallback: deterministic hashing embedding so tests/offline runs never depend on
a model download.  The rest of the pipeline (FAISS, RRF, graph, rerank) is
identical in both cases; only the vector quality differs.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[一-鿿]")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class BaseEmbedder:
    name: str
    dim: int
    provider: str = "unknown"

    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashingEmbedder(BaseEmbedder):
    """Deterministic signed feature hashing over CJK chars/bigrams and words."""

    provider = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _tokens(self, text: str) -> List[str]:
        text = text.lower()
        tokens = TOKEN_RE.findall(text)
        cjk = [t for t in tokens if len(t) == 1 and "一" <= t <= "鿿"]
        bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
        return tokens + bigrams

    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self._tokens(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                out[row, idx] += sign
        return _normalize(out)


class FastEmbedTextEmbedding(BaseEmbedder):
    """FastEmbed ONNX text embedding (multilingual MiniLM by default)."""

    provider = "fastembed"

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir: str = "data/models/fastembed",
        dim: int = 384,
    ):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.cache_dir = cache_dir
        self.dim = dim
        self.name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        # Probe the real dimension; some models differ from the config hint.
        probe = list(self._model.embed(["dimension probe"]))[0]
        self.dim = int(len(probe))
        logger.info("Loaded FastEmbed model %s (dim=%d)", model_name, self.dim)

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        return _normalize(vectors)


@dataclass
class EmbeddingOptions:
    provider: str = "auto"  # auto | fastembed | hash
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cache_dir: str = "data/models/fastembed"
    dim: int = 384


def build_embedder(options: EmbeddingOptions, *, force_fallback: bool = False) -> BaseEmbedder:
    """Build the primary embedder, falling back to hashing on any failure."""
    if force_fallback or options.provider == "hash":
        return HashingEmbedder(options.dim)
    try:
        return FastEmbedTextEmbedding(options.model, options.cache_dir, options.dim)
    except Exception as exc:  # noqa: BLE001
        logger.warning("FastEmbed unavailable (%s); using hashing fallback", exc)
        return HashingEmbedder(options.dim)
