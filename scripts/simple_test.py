#!/usr/bin/env python3
"""
简化测试脚本 - 直接测试RAG系统
"""
import sys
import os
import time
import json
from pathlib import Path

# 添加项目路径
sys.path.insert(0, '/app/data/所有对话/主对话/用户上传/patent-rag-system-v3')

from src.core.config import Config
from src.core.rag_system import PatentRAG

def test_system():
    print("=" * 60)
    print("专利RAG系统功能测试")
    print("=" * 60)
    
    # 测试配置加载
    print("\n[1] 测试配置加载...")
    try:
        config = Config.load('/app/data/所有对话/主对话/用户上传/patent-rag-system-v3/config/default.yaml')
        print(f"    ✓ 配置加载成功")
        print(f"    - 嵌入模型: {config.embedding.model}")
        print(f"    - 设备: {config.embedding.device}")
        print(f"    - 向量存储: {config.vector_store.type}")
    except Exception as e:
        print(f"    ✗ 配置加载失败: {e}")
        return
    
    # 测试RAG系统初始化
    print("\n[2] 测试RAG系统初始化...")
    try:
        rag = PatentRAG(config=config)
        print(f"    ✓ RAG系统初始化成功")
    except Exception as e:
        print(f"    ✗ RAG系统初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 测试数据目录
    print("\n[3] 测试专利数据...")
    data_dir = Path('/app/data/所有对话/主对话/用户上传/patent-rag-system-v3/data/real_patents')
    json_files = list(data_dir.glob('*.json'))
    print(f"    ✓ 找到 {len(json_files)} 个专利文件")
    
    # 读取样本专利
    sample = json.load(open(json_files[0], 'r', encoding='utf-8'))
    print(f"    - 样本专利ID: {sample.get('patent_id')}")
    print(f"    - 标题: {sample.get('title')}")
    print(f"    - 领域: {sample.get('domain', 'N/A')}")
    
    # 测试检索
    print("\n[4] 测试专利检索...")
    queries = [
        "锂电池正极材料",
        "固态电池电解质",
        "石墨烯导热"
    ]
    
    for query in queries:
        try:
            start = time.time()
            result = rag.search(
                query=query,
                top_k=3,
                use_rerank=False,  # 跳过重排序（模型未安装）
                check_relevance=False,
                check_hallucination=False
            )
            elapsed = time.time() - start
            
            print(f"\n    查询: {query}")
            print(f"    - 耗时: {elapsed:.2f}s")
            print(f"    - 找到专利: {len(result.patents)}")
            
            for i, p in enumerate(result.patents[:3], 1):
                print(f"      {i}. [{p.id}] {p.title[:30]}... (相关度: {p.relevance:.2f})")
                
        except Exception as e:
            print(f"    ✗ 检索失败: {e}")
    
    # 系统统计
    print("\n[5] 系统统计信息...")
    try:
        stats = rag.get_stats()
        print(f"    - 总专利数: {stats.get('total_patents', 0)}")
        print(f"    - 检索缓存: {'启用' if stats.get('cache_enabled') else '禁用'}")
    except Exception as e:
        print(f"    ⚠ 获取统计失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    test_system()
