"""FastAPI server for the v2 patent RAG demo UI.

Endpoints:
  GET  /                     static UI
  GET  /api/health           readiness + corpus summary
  GET  /api/stats            index / graph / cache / domain stats
  GET  /api/graph            knowledge graph for visualization
  GET  /api/patent/{id}      patent chunks (with page images)
  GET  /api/eval             ablation results from data/eval_results.json
  POST /api/search           analysis -> retrieval -> cited answer -> groundedness

The v1 ``src/api/server.py`` is kept untouched; this server wires the v2
``PatentRAGService`` (real OCR corpus, FAISS IVF_FLAT, KG, RRF, CE rerank).
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.core.patent_service import PatentRAGService

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web" / "static"
MEDIA_DIR = ROOT / "data" / "multimodal" / "images"
CONFIG_PATH = os.getenv("PATENT_RAG_CONFIG", "config/demo.yaml")
MEDIA_MARKER = "data/multimodal/images/"

app = FastAPI(
    title="Patent RAG Studio",
    description="专利多模态混合检索与可溯源问答",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if MEDIA_DIR.exists():
    app.mount("/media", StaticFiles(directory=str(MEDIA_DIR)), name="media")

_service: Optional[PatentRAGService] = None
_service_error: Optional[str] = None
_service_lock = threading.Lock()


def get_service() -> PatentRAGService:
    """Lazily build the heavy service once (FastAPI sync routes run in a pool)."""
    global _service, _service_error
    if _service is None:
        with _service_lock:
            if _service is None:
                try:
                    _service = PatentRAGService(CONFIG_PATH)
                    _service_error = None
                except Exception as exc:  # noqa: BLE001 - surface the real error
                    _service_error = f"{type(exc).__name__}: {exc}"
                    logger.exception("PatentRAGService initialization failed")
                    raise
    return _service


def media_url(path: Any) -> Optional[str]:
    """Map a stored relative image path to the /media static URL."""
    if not path:
        return None
    normalized = str(path).replace("\\", "/")
    if MEDIA_MARKER in normalized:
        return "/media/" + normalized.split(MEDIA_MARKER, 1)[1]
    return None


def attach_media(payload: Dict[str, Any]) -> Dict[str, Any]:
    for hit in payload.get("hits", []):
        chunk = hit.get("chunk") or {}
        chunk["image_url"] = media_url(chunk.get("image"))
    for citation in payload.get("citations", []):
        citation["image_url"] = media_url(citation.get("image"))
    for patent in payload.get("patents", []):
        patent["image_url"] = media_url(patent.get("image"))
    return payload


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="检索问题")
    top_k: int = Field(10, ge=1, le=50)
    domain: Optional[str] = None
    language: Optional[str] = None
    ipc: Optional[str] = None
    enable_graph: bool = True
    enable_rerank: bool = True
    use_cache: bool = True
    route_override: Optional[str] = None
    ablation: Optional[str] = None


@app.get("/")
def index() -> FileResponse:
    path = WEB_DIR / "index.html"
    if not path.exists():
        raise HTTPException(status_code=500, detail="web/static/index.html missing")
    return FileResponse(path)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    try:
        service = get_service()
    except Exception as exc:  # noqa: BLE001
        return {
            "ready": False,
            "error": _service_error or f"{type(exc).__name__}: {exc}",
        }
    return {
        "ready": True,
        "corpus": service.index.stats(),
        "config": CONFIG_PATH,
        "generators": {
            "answer": "extractive + citations",
            "llm_enabled": bool(service.config.get("llm", {}).get("enabled")),
        },
    }


@app.get("/api/stats")
def stats() -> Dict[str, Any]:
    try:
        service = get_service()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=_service_error or str(exc)) from exc
    payload = service.stats()
    payload["ui"] = {
        "media_available": MEDIA_DIR.exists(),
        "eval_available": (ROOT / "data" / "eval_results.json").exists(),
    }
    return payload


@app.get("/api/graph")
def graph() -> Dict[str, Any]:
    try:
        return get_service().graph_data()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=_service_error or str(exc)) from exc


@app.get("/api/patent/{patent_id}")
def patent(patent_id: str) -> Dict[str, Any]:
    try:
        detail = get_service().patent_detail(patent_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=_service_error or str(exc)) from exc
    if not detail:
        raise HTTPException(status_code=404, detail=f"patent not found: {patent_id}")
    for chunk in detail.get("chunks", []):
        chunk["image_url"] = media_url(chunk.get("image"))
    return detail


@app.get("/api/eval")
def eval_results() -> Dict[str, Any]:
    path = ROOT / "data" / "eval_results.json"
    if not path.exists():
        return {"available": False, "hint": "运行 python scripts/evaluate_patent_rag.py"}
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.post("/api/search")
def search(request: SearchRequest) -> Dict[str, Any]:
    try:
        service = get_service()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=_service_error or str(exc)) from exc
    try:
        result = service.search(
            request.query,
            top_k=request.top_k,
            domain=request.domain,
            language=request.language,
            ipc=request.ipc,
            enable_graph=request.enable_graph,
            enable_rerank=request.enable_rerank,
            use_cache=request.use_cache,
            route_override=request.route_override,
            ablation=request.ablation,
        )
        return attach_media(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - do not hide runtime failures
        logger.exception("search failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


def load_server_config() -> Dict[str, Any]:
    path = Path(CONFIG_PATH)
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
