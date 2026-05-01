#!/usr/bin/env python3
# =============================================================================
# 专利检索测试脚本
# 测试各种查询场景
# =============================================================================

import json
import time
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional
import requests

# API配置
API_URL = "http://localhost:8000"

# 测试查询列表
TEST_QUERIES = {
    "新能源领域": [
        "磷酸铁锂电池正极材料的最新专利",
        "宁德时代三元锂电池技术",
        "固态电池电解质研究进展",
        "锂离子电池硅碳负极材料",
        "动力电池热管理系统"
    ],
    "新材料领域": [
        "石墨烯导热材料制备方法",
        "碳纤维复合材料应用",
        "聚酰亚胺薄膜性能优化",
        "碳化硅功率器件散热",
        "5G低介电常数材料"
    ],
    "生物医药领域": [
        "CRISPR基因编辑技术应用",
        "PD-1抗体药物专利",
        "mRNA疫苗递送系统",
        "CAR-T细胞治疗实体瘤",
        "双特异性抗体开发"
    ]
}


def test_health(api_url: str) -> bool:
    """测试API健康状态"""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"  ✓ 系统健康状态: {data.get('status', 'unknown')}")
            print(f"  ✓ 索引数量: {data.get('index_count', 0)}")
            return True
    except Exception as e:
        print(f"  ✗ 健康检查失败: {e}")
    return False


def test_query(api_url: str, query: str, top_k: int = 5) -> Dict[str, Any]:
    """执行单个查询测试"""
    
    start_time = time.time()
    
    try:
        response = requests.post(
            f"{api_url}/api/search",
            json={
                "query": query,
                "top_k": top_k,
                "use_rerank": True,
                "check_relevance": True,
                "check_hallucination": True
            },
            timeout=30
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            patents = data.get("patents", [])
            
            return {
                "success": True,
                "query": query,
                "elapsed": elapsed,
                "patent_count": len(patents),
                "answer": data.get("answer", ""),
                "patents": [
                    {
                        "id": p.get("id", ""),
                        "title": p.get("title", ""),
                        "relevance": p.get("relevance", 0)
                    }
                    for p in patents[:3]
                ],
                "metadata": data.get("metadata", {})
            }
        else:
            return {
                "success": False,
                "query": query,
                "elapsed": elapsed,
                "error": f"HTTP {response.status_code}"
            }
            
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "query": query,
            "elapsed": 30,
            "error": "请求超时"
        }
    except Exception as e:
        return {
            "success": False,
            "query": query,
            "elapsed": time.time() - start_time,
            "error": str(e)
        }


def print_result(result: Dict[str, Any], verbose: bool = False):
    """打印单个测试结果"""
    
    if result["success"]:
        print(f"  ✓ 查询成功 (耗时: {result['elapsed']:.2f}s)")
        print(f"    返回专利: {result['patent_count']} 篇")
        
        if verbose and result.get("patents"):
            print("    专利列表:")
            for i, p in enumerate(result["patents"], 1):
                title = p.get("title", "N/A")[:40]
                rel = p.get("relevance", 0)
                print(f"      {i}. {title}... (相关性: {rel:.3f})")
        
        if verbose and result.get("answer"):
            answer = result["answer"][:200]
            print(f"    生成答案: {answer}...")
    else:
        print(f"  ✗ 查询失败: {result.get('error', '未知错误')}")


def generate_report(results: List[Dict[str, Any]], output_file: Optional[str] = None):
    """生成测试报告"""
    
    total = len(results)
    success = sum(1 for r in results if r["success"])
    failed = total - success
    
    success_times = [r["elapsed"] for r in results if r["success"]]
    avg_time = sum(success_times) / len(success_times) if success_times else 0
    max_time = max(success_times) if success_times else 0
    min_time = min(success_times) if success_times else 0
    
    total_patents = sum(r.get("patent_count", 0) for r in results if r["success"])
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_queries": total,
            "success": success,
            "failed": failed,
            "success_rate": f"{success/total*100:.1f}%" if total > 0 else "0%",
            "avg_response_time": f"{avg_time:.2f}s",
            "max_response_time": f"{max_time:.2f}s",
            "min_response_time": f"{min_time:.2f}s",
            "total_patents_returned": total_patents
        },
        "detailed_results": results
    }
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n📄 报告已保存: {output_file}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description="专利检索测试脚本")
    parser.add_argument("--api", default=API_URL, help="API地址")
    parser.add_argument("--query", "-q", nargs="+", help="指定查询")
    parser.add_argument("--domain", "-d", choices=["新能源", "新材料", "生物医药"],
                       help="指定领域")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="返回数量")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    parser.add_argument("--output", "-o", help="输出报告文件")
    parser.add_argument("--no-header", action="store_true", help="跳过头部")
    
    args = parser.parse_args()
    
    # 选择查询
    if args.query:
        queries = [{"domain": "自定义", "queries": args.query}]
    elif args.domain:
        queries = [{k: v} for k, v in TEST_QUERIES.items() if k == args.domain]
        if not queries:
            print(f"错误: 未知领域 '{args.domain}'")
            return
    else:
        queries = [{"全部": sum(TEST_QUERIES.values(), [])}]
    
    # 头部
    if not args.no_header:
        print("=" * 60)
        print("   专利智能检索RAG系统 - 测试查询")
        print("=" * 60)
        print(f"\nAPI地址: {args.api}")
        print(f"返回数量: {args.top_k}")
    
    # 健康检查
    if not args.no_header:
        print("\n[健康检查]")
    
    if not test_health(args.api):
        print("✗ API服务不可用，请先启动服务")
        print("  运行: ./scripts/start.sh 或 ./scripts/start_lite.sh")
        return
    
    # 执行测试
    results = []
    
    for query_group in queries:
        domain = list(query_group.keys())[0]
        domain_queries = query_group[domain]
        
        if not args.no_header:
            print(f"\n{'='*60}")
            print(f"   {domain}领域测试")
            print(f"{'='*60}")
        
        for i, query in enumerate(domain_queries, 1):
            if not args.no_header:
                print(f"\n[{i}/{len(domain_queries)}] {query}")
            
            result = test_query(args.api, query, args.top_k)
            result["domain"] = domain
            results.append(result)
            
            if not args.no_header:
                print_result(result, args.verbose)
    
    # 生成报告
    print("\n" + "=" * 60)
    print("   测试总结")
    print("=" * 60)
    
    report = generate_report(results, args.output)
    summary = report["summary"]
    
    print(f"\n查询统计:")
    print(f"  总查询数: {summary['total_queries']}")
    print(f"  成功: {summary['success']}")
    print(f"  失败: {summary['failed']}")
    print(f"  成功率: {summary['success_rate']}")
    
    print(f"\n响应时间:")
    print(f"  平均: {summary['avg_response_time']}")
    print(f"  最快: {summary['min_response_time']}")
    print(f"  最慢: {summary['max_response_time']}")
    
    print(f"\n检索结果:")
    print(f"  总返回专利数: {summary['total_patents_returned']}")


if __name__ == "__main__":
    main()
