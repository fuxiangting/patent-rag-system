"""Evaluate retrieval/answer quality with ablations on the demo patent corpus.

This is a *labelled demo set*, not a public benchmark.  Each query has one or
more expected patent ids (patent-level relevance).  We report Hit@10, MRR,
NDCG@10, citation hit (does the first cited patent match) and the
four-dimensional groundedness score.

Ablations:
  bm25    : BM25 only
  dense   : FAISS IVF_FLAT only
  hybrid  : BM25 + dense + RRF
  graph   : hybrid + knowledge-graph expansion
  full    : graph + BGE CrossEncoder reranking

Usage:
    python scripts/evaluate_patent_rag.py
    python scripts/evaluate_patent_rag.py --top-k 10 --output data/eval_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.patent_service import PatentRAGService  # noqa: E402

MODES = ["bm25", "dense", "hybrid", "graph", "full"]
MODE_LABELS = {
    "bm25": "BM25",
    "dense": "Dense (FAISS IVF_FLAT)",
    "hybrid": "BM25 + Dense + RRF",
    "graph": "Hybrid + KG expansion",
    "full": "Graph + BGE CrossEncoder",
}

QUERIES: List[Dict[str, Any]] = [
    {
        "query": "碳酸锂 制备 磷酸铁锂 正极材料",
        "expected": ["CN115648723A", "CN202310000001A"],
        "domain": "new_energy",
    },
    {
        "query": "三元锂离子电池 正极材料 前驱体",
        "expected": ["CN116342156A", "CN202310000002A"],
        "domain": "new_energy",
    },
    {
        "query": "钙钛矿太阳能电池 制备方法 稳定性",
        "expected": ["CN117231456A", "CN202310000003A"],
        "domain": "new_energy",
    },
    {
        "query": "石墨烯 碳纳米管 复合导热材料",
        "expected": ["CN118123789A", "CN202310000004A", "CN202310000006A"],
        "domain": "new_material",
    },
    {
        "query": "CRISPR-Cas9 基因编辑 疾病治疗",
        "expected": ["CN118234567A", "CN202310000005A"],
        "domain": "biomed",
    },
    {
        "query": "固态锂电池 电解质 离子电导率",
        "expected": ["CN118345678A", "CN202310000007A"],
        "domain": "new_energy",
    },
    {
        "query": "量子点 发光材料 显示器件",
        "expected": ["CN118456789A"],
        "domain": "new_material",
    },
    {
        "query": "PD-1 抗体 肿瘤免疫治疗",
        "expected": ["CN118567890A", "CN202310000008A"],
        "domain": "biomed",
    },
    {
        "query": "钠离子电池 正极材料",
        "expected": ["CN202310000009A"],
        "domain": "new_energy",
    },
    {
        "query": "mRNA 疫苗 脂质纳米颗粒",
        "expected": ["CN202310000010A"],
        "domain": "biomed",
    },
    {
        "query": "TGFBR2-ECD 突变体 降解 融合蛋白",
        "expected": ["CN116390940A"],
        "domain": "biomed",
    },
    {
        "query": "PageRank 链接数据库 节点排序",
        "expected": ["US6285999B1"],
        "domain": "computer",
    },
]


def first_relevant_rank(patents: Sequence[str], expected: Iterable[str]) -> int:
    expected_set = set(expected)
    for rank, patent_id in enumerate(patents, 1):
        if patent_id in expected_set:
            return rank
    return 0


def ndcg_at_k(patents: Sequence[str], expected: Iterable[str], k: int) -> float:
    expected_set = set(expected)
    gains = [1.0 if p in expected_set else 0.0 for p in patents[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(expected_set), k)))
    return dcg / ideal if ideal else 0.0


def run_mode(service: PatentRAGService, spec: Dict[str, Any], mode: str, top_k: int) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        result = service.search(
            spec["query"],
            top_k=top_k,
            domain=spec.get("domain"),
            use_cache=False,
            ablation=mode,
        )
        patents: List[str] = []
        for hit in result["hits"]:
            pid = hit["patent"]["patent_id"]
            if pid not in patents:
                patents.append(pid)
        rank = first_relevant_rank(patents, spec["expected"])
        cited = [c["patent_id"] for c in result.get("citations", [])]
        return {
            "ok": True,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "rank": rank,
            "hit@10": 1.0 if rank and rank <= top_k else 0.0,
            "mrr": 1.0 / rank if rank else 0.0,
            "ndcg@10": round(ndcg_at_k(patents, spec["expected"], top_k), 4),
            "citation_hit": 1.0 if cited and cited[0] in set(spec["expected"]) else 0.0,
            "groundedness": result.get("groundedness", {}).get("quality_score", 0.0),
            "top_patents": patents[:top_k],
            "answer": result.get("answer", ""),
            "route": result.get("route", {}).get("complexity"),
            "mode_flags": result.get("retrieval", {}).get("mode", {}),
        }
    except Exception as exc:  # noqa: BLE001 - evaluation must report, not hide
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "rank": 0,
            "hit@10": 0.0,
            "mrr": 0.0,
            "ndcg@10": 0.0,
            "citation_hit": 0.0,
            "groundedness": 0.0,
            "top_patents": [],
        }


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_rows = [r for r in rows if r.get("ok")]
    n = len(ok_rows)
    if not n:
        return {"count": 0}
    keys = ["hit@10", "mrr", "ndcg@10", "citation_hit", "groundedness", "latency_ms"]
    return {
        "count": n,
        **{k: round(sum(r[k] for r in ok_rows) / n, 4) for k in keys},
    }


def print_table(results: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 88)
    print(f"{'Mode':30s} {'Hit@10':>8s} {'MRR':>8s} {'NDCG@10':>9s} {'CiteHit':>8s} {'Ground':>8s} {'ms':>8s}")
    print("-" * 88)
    for mode in MODES:
        agg = results[mode]["aggregate"]
        print(
            f"{MODE_LABELS[mode]:30s} {agg.get('hit@10', 0):8.3f} {agg.get('mrr', 0):8.3f} "
            f"{agg.get('ndcg@10', 0):9.3f} {agg.get('citation_hit', 0):8.3f} "
            f"{agg.get('groundedness', 0):8.3f} {agg.get('latency_ms', 0):8.1f}"
        )
    print("=" * 88)
    failures = [
        (mode, row["query"], row.get("error"))
        for mode in MODES
        for row in results[mode]["queries"]
        if not row.get("ok")
    ]
    if failures:
        print("\n[FAILURES]")
        for mode, query, error in failures:
            print(f"  {mode:8s} {query} -> {error}")
    print(
        "\nCaveat: 12 条人工标注查询 / 20 篇专利；演示回归集，"
        "不是统计意义上的 benchmark。"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/demo.yaml")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="data/eval_results.json")
    parser.add_argument("--modes", default=",".join(MODES))
    args = parser.parse_args()

    service = PatentRAGService(args.config)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        rows: List[Dict[str, Any]] = []
        print(f"\n[{mode}] running {len(QUERIES)} queries...")
        for spec in QUERIES:
            row = run_mode(service, spec, mode, args.top_k)
            row["query"] = spec["query"]
            row["expected"] = spec["expected"]
            rows.append(row)
            status = f"rank={row['rank']}" if row.get("ok") else "FAILED"
            print(f"  {status:>8s}  {spec['query']}")
        results[mode] = {"aggregate": aggregate(rows), "queries": rows}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "top_k": args.top_k,
        "corpus": service.stats(),
        "queries": QUERIES,
        "modes": results,
        "caveat": "12 条人工标注查询 / 20 篇专利；这是用于回归和演示的小规模评测集，不是统计意义上的 benchmark。",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(results)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
