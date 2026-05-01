#!/usr/bin/env python3
# =============================================================================
# 专利检索效果评估脚本
# 评估系统检索质量
# =============================================================================

import json
import time
import sys
import os
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import requests

# API配置
API_URL = "http://localhost:8000"

# 评估用的标准查询和相关专利
# 注意：这是模拟数据，实际使用时需要领域专家标注
EVAL_QUERIES = [
    {
        "query": "磷酸铁锂电池正极材料",
        "expected_ipc": ["H01M"],
        "expected_keywords": ["磷酸铁锂", "正极", "锂离子电池"],
        "domain": "新能源"
    },
    {
        "query": "固态电池电解质",
        "expected_ipc": ["H01M"],
        "expected_keywords": ["固态电池", "电解质", "固体电解质"],
        "domain": "新能源"
    },
    {
        "query": "石墨烯导热材料",
        "expected_ipc": ["C01B", "B32B"],
        "expected_keywords": ["石墨烯", "导热", "散热"],
        "domain": "新材料"
    },
    {
        "query": "CRISPR基因编辑",
        "expected_ipc": ["C12N"],
        "expected_keywords": ["CRISPR", "基因编辑", "Cas9"],
        "domain": "生物医药"
    },
    {
        "query": "PD-1抗体药物",
        "expected_ipc": ["C07K", "A61K"],
        "expected_keywords": ["PD-1", "抗体", "免疫治疗"],
        "domain": "生物医药"
    },
    {
        "query": "mRNA疫苗递送",
        "expected_ipc": ["C12N", "A61K"],
        "expected_keywords": ["mRNA", "疫苗", "脂质纳米粒"],
        "domain": "生物医药"
    },
    {
        "query": "锂离子电池硅碳负极",
        "expected_ipc": ["H01M"],
        "expected_keywords": ["硅碳", "负极", "锂离子电池"],
        "domain": "新能源"
    },
    {
        "query": "碳纤维复合材料",
        "expected_ipc": ["B32B", "C01B"],
        "expected_keywords": ["碳纤维", "复合材料", "增强"],
        "domain": "新材料"
    },
    {
        "query": "CAR-T细胞治疗",
        "expected_ipc": ["C12N", "A61K"],
        "expected_keywords": ["CAR-T", "细胞治疗", "肿瘤"],
        "domain": "生物医药"
    },
    {
        "query": "动力电池热管理",
        "expected_ipc": ["H01M", "B60L"],
        "expected_keywords": ["热管理", "散热", "电池"],
        "domain": "新能源"
    }
]


@dataclass
class EvaluationResult:
    """评估结果"""
    query: str
    domain: str
    success: bool
    response_time: float
    patent_count: int
    
    # 检索质量指标
    ipc_match_score: float = 0.0  # IPC分类匹配度
    keyword_match_score: float = 0.0  # 关键词匹配度
    relevance_score: float = 0.0  # 总体相关性
    
    # 详细结果
    matched_patents: List[Dict] = None
    
    def __post_init__(self):
        if self.matched_patents is None:
            self.matched_patents = []


def evaluate_single_query(api_url: str, eval_query: Dict) -> EvaluationResult:
    """评估单个查询"""
    
    start_time = time.time()
    
    try:
        response = requests.post(
            f"{api_url}/api/search",
            json={
                "query": eval_query["query"],
                "top_k": 10,
                "use_rerank": True
            },
            timeout=30
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code != 200:
            return EvaluationResult(
                query=eval_query["query"],
                domain=eval_query["domain"],
                success=False,
                response_time=elapsed,
                patent_count=0
            )
        
        data = response.json()
        patents = data.get("patents", [])
        
        # 计算IPC匹配度
        expected_ipc = set(eval_query.get("expected_ipc", []))
        ipc_matches = 0
        total_ipc_checks = 0
        
        for patent in patents[:5]:
            patent_ipc = patent.get("ipc_class", "")
            if patent_ipc:
                for ipc in expected_ipc:
                    if ipc in patent_ipc:
                        ipc_matches += 1
                        break
                total_ipc_checks += 1
        
        ipc_match = ipc_matches / total_ipc_checks if total_ipc_checks > 0 else 0
        
        # 计算关键词匹配度
        expected_keywords = set(eval_query.get("expected_keywords", []))
        keyword_matches = 0
        total_keyword_checks = 0
        
        for patent in patents[:5]:
            title = patent.get("title", "").lower()
            snippet = patent.get("snippet", "").lower()
            
            for keyword in expected_keywords:
                if keyword.lower() in title or keyword.lower() in snippet:
                    keyword_matches += 1
                total_keyword_checks += 1
        
        keyword_match = keyword_matches / total_keyword_checks if total_keyword_checks > 0 else 0
        
        # 计算相关性得分（基于返回专利的平均相关性分数）
        relevances = [p.get("relevance", 0) for p in patents[:5] if p.get("relevance")]
        avg_relevance = sum(relevances) / len(relevances) if relevances else 0
        
        return EvaluationResult(
            query=eval_query["query"],
            domain=eval_query["domain"],
            success=True,
            response_time=elapsed,
            patent_count=len(patents),
            ipc_match_score=ipc_match,
            keyword_match_score=keyword_match,
            relevance_score=avg_relevance,
            matched_patents=[
                {"id": p.get("id"), "title": p.get("title"), "relevance": p.get("relevance")}
                for p in patents[:3]
            ]
        )
        
    except Exception as e:
        elapsed = time.time() - start_time
        return EvaluationResult(
            query=eval_query["query"],
            domain=eval_query["domain"],
            success=False,
            response_time=elapsed,
            patent_count=0
        )


def generate_evaluation_report(
    results: List[EvaluationResult],
    output_file: Optional[str] = None
) -> Dict[str, Any]:
    """生成评估报告"""
    
    total = len(results)
    success_results = [r for r in results if r.success]
    
    if not success_results:
        print("⚠ 没有成功的查询，无法生成评估报告")
        return {}
    
    # 总体统计
    avg_response_time = sum(r.response_time for r in success_results) / len(success_results)
    avg_ipc_match = sum(r.ipc_match_score for r in success_results) / len(success_results)
    avg_keyword_match = sum(r.keyword_match_score for r in success_results) / len(success_results)
    avg_relevance = sum(r.relevance_score for r in success_results) / len(success_results)
    
    # 按时域统计
    domain_stats = {}
    for domain in set(r.domain for r in success_results):
        domain_results = [r for r in success_results if r.domain == domain]
        domain_stats[domain] = {
            "count": len(domain_results),
            "avg_response_time": sum(r.response_time for r in domain_results) / len(domain_results),
            "avg_ipc_match": sum(r.ipc_match_score for r in domain_results) / len(domain_results),
            "avg_keyword_match": sum(r.keyword_match_score for r in domain_results) / len(domain_results),
            "avg_relevance": sum(r.relevance_score for r in domain_results) / len(domain_results)
        }
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_queries": total,
            "successful_queries": len(success_results),
            "success_rate": f"{len(success_results)/total*100:.1f}%",
            "overall_metrics": {
                "avg_response_time": f"{avg_response_time:.2f}s",
                "avg_ipc_match": f"{avg_ipc_match:.2%}",
                "avg_keyword_match": f"{avg_keyword_match:.2%}",
                "avg_relevance": f"{avg_relevance:.2f}"
            }
        },
        "domain_statistics": domain_stats,
        "quality_rating": {
            "response_time": "优秀" if avg_response_time < 2 else "良好" if avg_response_time < 5 else "一般",
            "ipc_match": "优秀" if avg_ipc_match > 0.7 else "良好" if avg_ipc_match > 0.4 else "一般",
            "keyword_match": "优秀" if avg_keyword_match > 0.6 else "良好" if avg_keyword_match > 0.3 else "一般",
            "relevance": "优秀" if avg_relevance > 0.7 else "良好" if avg_relevance > 0.5 else "一般"
        },
        "detailed_results": [asdict(r) for r in results]
    }
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n📄 报告已保存: {output_file}")
    
    return report


def print_report(report: Dict[str, Any]):
    """打印评估报告"""
    
    if not report:
        return
    
    summary = report.get("summary", {})
    overall = summary.get("overall_metrics", {})
    quality = report.get("quality_rating", {})
    
    print("\n" + "=" * 60)
    print("   评估报告摘要")
    print("=" * 60)
    
    print(f"\n📊 查询统计:")
    print(f"   总查询数: {summary.get('total_queries', 0)}")
    print(f"   成功: {summary.get('successful_queries', 0)}")
    print(f"   成功率: {summary.get('success_rate', 'N/A')}")
    
    print(f"\n⏱️ 响应时间:")
    print(f"   平均响应: {overall.get('avg_response_time', 'N/A')}")
    print(f"   评级: {quality.get('response_time', 'N/A')}")
    
    print(f"\n🔍 检索质量:")
    print(f"   IPC分类匹配: {overall.get('avg_ipc_match', 'N/A')} ({quality.get('ipc_match', 'N/A')})")
    print(f"   关键词匹配: {overall.get('avg_keyword_match', 'N/A')} ({quality.get('keyword_match', 'N/A')})")
    print(f"   总体相关性: {overall.get('avg_relevance', 'N/A')} ({quality.get('relevance', 'N/A')})")
    
    print(f"\n📈 按时域分析:")
    domain_stats = report.get("domain_statistics", {})
    for domain, stats in domain_stats.items():
        print(f"\n   [{domain}]")
        print(f"     查询数: {stats['count']}")
        print(f"     平均响应: {stats['avg_response_time']:.2f}s")
        print(f"     IPC匹配: {stats['avg_ipc_match']:.1%}")
        print(f"     关键词匹配: {stats['avg_keyword_match']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="专利检索效果评估")
    parser.add_argument("--api", default=API_URL, help="API地址")
    parser.add_argument("--queries", "-q", type=str, help="查询JSON文件")
    parser.add_argument("--output", "-o", default="data/evaluation_report.json",
                       help="输出报告文件")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("   专利检索系统 - 效果评估")
    print("=" * 60)
    print(f"\nAPI地址: {args.api}")
    
    # 检查API
    try:
        response = requests.get(f"{args.api}/health", timeout=5)
        if response.status_code != 200:
            print("✗ API服务不可用")
            return
    except:
        print("✗ 无法连接API，请先启动服务")
        return
    
    # 加载查询
    if args.queries and os.path.exists(args.queries):
        with open(args.queries, 'r', encoding='utf-8') as f:
            eval_queries = json.load(f)
        print(f"✓ 从文件加载 {len(eval_queries)} 个查询")
    else:
        eval_queries = EVAL_QUERIES
        print(f"✓ 使用内置查询: {len(eval_queries)} 个")
    
    # 执行评估
    print(f"\n开始评估...")
    results = []
    
    for i, eq in enumerate(eval_queries, 1):
        print(f"\n[{i}/{len(eval_queries)}] {eq['query']}", end="", flush=True)
        
        result = evaluate_single_query(args.api, eq)
        results.append(result)
        
        if result.success:
            print(f" ✓ ({result.response_time:.2f}s, {result.patent_count}篇)")
            if args.verbose:
                for p in result.matched_patents[:2]:
                    print(f"    - {p['title'][:35]}...")
        else:
            print(f" ✗")
    
    # 生成报告
    report = generate_evaluation_report(results, args.output)
    print_report(report)
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
