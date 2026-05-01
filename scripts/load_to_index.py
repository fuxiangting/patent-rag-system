#!/usr/bin/env python3
"""
加载专利数据到向量索引
"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, '/app/data/所有对话/主对话/用户上传/patent-rag-system-v3')

from src.core.config import Config
from src.core.rag_system import PatentRAG

def load_patents_to_index():
    print("=" * 60)
    print("专利数据向量化导入")
    print("=" * 60)
    
    # 加载配置
    config = Config.load('/app/data/所有对话/主对话/用户上传/patent-rag-system-v3/config/default.yaml')
    
    # 强制使用CPU
    config.embedding.device = 'cpu'
    print(f"\n设备设置: {config.embedding.device}")
    
    # 初始化RAG系统
    print("\n初始化RAG系统...")
    rag = PatentRAG(config=config)
    
    # 检查嵌入模型
    if rag.retriever.embedding_model is None:
        print("\n⚠ 警告: 嵌入模型未加载（sentence-transformers未安装）")
        print("  检索功能将受限")
    
    # 读取专利文件
    data_dir = Path('/app/data/所有对话/主对话/用户上传/patent-rag-system-v3/data/real_patents')
    json_files = sorted(data_dir.glob('*.json'))
    print(f"\n找到 {len(json_files)} 个专利文件")
    
    # 加载文档
    documents = []
    for f in json_files:
        with open(f, 'r', encoding='utf-8') as fp:
            data = json.load(fp)
            # 构建文档
            doc = {
                'id': data.get('patent_id', f.stem),
                'title': data.get('title', ''),
                'content': f"{data.get('title', '')} {data.get('abstract', '')} {data.get('description', '')}",
                'abstract': data.get('abstract', ''),
                'ipc_class': data.get('ipc_class', ''),
                'applicant': data.get('applicant', ''),
                'date': data.get('filing_date', ''),
                'domain': data.get('domain', '')
            }
            documents.append(doc)
    
    print(f"准备导入 {len(documents)} 个文档")
    
    # 添加到索引
    print("\n开始向量化...")
    start = time.time()
    
    try:
        rag.retriever.add_documents(documents)
        elapsed = time.time() - start
        print(f"\n✓ 向量化完成，耗时: {elapsed:.2f}s")
    except Exception as e:
        print(f"\n✗ 向量化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 检查文档数量
    doc_count = rag.retriever.get_document_count()
    print(f"当前索引文档数: {doc_count}")
    
    # 测试检索
    print("\n测试检索...")
    test_queries = [
        "锂电池正极材料",
        "固态电池电解质",
        "石墨烯导热"
    ]
    
    for query in test_queries:
        try:
            results = rag.retriever.search(query, top_k=3)
            print(f"\n  查询: {query}")
            print(f"  结果数: {len(results)}")
            for r in results[:3]:
                print(f"    - [{r.get('id')}] {r.get('title', '')[:30]}... (相关度: {r.get('score', 0):.2f})")
        except Exception as e:
            print(f"  检索失败: {e}")
    
    print("\n" + "=" * 60)
    print("向量化导入完成")
    print("=" * 60)

if __name__ == "__main__":
    load_patents_to_index()
