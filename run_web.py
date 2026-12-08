"""Launch the Patent RAG Studio web UI.

Usage:
    python run_web.py                 # config/demo.yaml, 127.0.0.1:8010
    python run_web.py --port 8011
    PATENT_RAG_CONFIG=config/demo.yaml python run_web.py

The first request builds the FAISS/BM25 index and loads the FastEmbed models;
subsequent requests are fast (see the cache badge in the UI).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn
import yaml

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/demo.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ["PATENT_RAG_CONFIG"] = args.config
    cfg = {}
    if Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    server = cfg.get("server", {})
    host = args.host or server.get("host", "127.0.0.1")
    port = args.port or int(server.get("port", 8010))

    print(f"Patent RAG Studio -> http://{host}:{port}")
    print(f"config: {args.config}")
    uvicorn.run(
        "src.api.demo_server:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
