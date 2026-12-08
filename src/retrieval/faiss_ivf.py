"""Local FAISS IVF_FLAT store.

The interview document describes Milvus IVF_FLAT in production.  This module
implements the same algorithm locally with FAISS so the demo is reproducible:
K-means cluster training + exact vectors inside the probed clusters, with
nlist/nprobe exposed as the recall/latency knobs.  A Milvus adapter can be
swapped in behind the same ``search`` contract.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss
except Exception:  # pragma: no cover
    faiss = None


class FaissIVFStore:
    """IVF_FLAT index with string ids and cosine similarity (normalized IP)."""

    def __init__(self, dim: int, nlist: int = 8, nprobe: int = 4, path: Optional[str] = None):
        if faiss is None:
            raise RuntimeError("faiss is not installed")
        self.dim = dim
        self.nlist = max(1, int(nlist))
        self.nprobe = max(1, int(nprobe))
        self.path = Path(path) if path else None
        self.index = None
        self.ids: List[str] = []

    def build(self, vectors: np.ndarray, ids: List[str]) -> None:
        """Train and add vectors (rows must be L2-normalized)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(vectors) == 0:
            raise ValueError("cannot build an empty index")
        self.ids = list(ids)
        # IVF needs nlist clusters; for tiny demo corpora clamp nlist to n//2.
        nlist = max(1, min(self.nlist, max(1, len(vectors) // 2)))
        self.nlist = nlist
        quantizer = faiss.IndexFlatIP(self.dim)
        self.index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
        self.index.train(vectors)
        self.index.add(vectors)
        self.index.nprobe = max(1, min(self.nprobe, nlist))
        logger.info("FAISS IVF_FLAT built: n=%d nlist=%d nprobe=%d", len(vectors), nlist, self.index.nprobe)

    def search(self, query: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.index is None or not self.ids:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(1, -1)
        scores, indices = self.index.search(query, min(top_k, len(self.ids)))
        hits: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.ids):
                hits.append((self.ids[int(idx)], float(score)))
        return hits

    def stats(self) -> Dict[str, Any]:
        return {
            "index_type": "IVF_FLAT",
            "dim": self.dim,
            "nlist": self.nlist,
            "nprobe": int(self.index.nprobe) if self.index is not None else self.nprobe,
            "ntotal": int(self.index.ntotal) if self.index is not None else 0,
        }

    def save(self, path: Optional[str] = None) -> None:
        """Persist the FAISS index and id mapping."""
        target = Path(path or self.path or "data/indexes/demo")
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        (target / "ids.json").write_text(json.dumps(self.ids, ensure_ascii=False), encoding="utf-8")
        (target / "meta.json").write_text(
            json.dumps(self.stats(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, path: Optional[str] = None) -> bool:
        """Load a persisted index; returns True on success."""
        target = Path(path or self.path or "data/indexes/demo")
        index_file = target / "index.faiss"
        ids_file = target / "ids.json"
        if not index_file.exists() or not ids_file.exists():
            return False
        self.index = faiss.read_index(str(index_file))
        self.ids = json.loads(ids_file.read_text(encoding="utf-8"))
        self.dim = int(self.index.d)
        meta_file = target / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.nlist = int(meta.get("nlist", self.nlist))
            self.nprobe = int(meta.get("nprobe", self.nprobe))
        return True
