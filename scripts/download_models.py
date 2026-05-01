#!/usr/bin/env python3
"""
下载模型脚本
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import Config


def download_embedding_model(model_name: str = "BAAI/bge-large-zh-v1.5"):
    """下载嵌入模型"""
    print(f"\n{'='*60}")
    print(f"正在下载嵌入模型: {model_name}")
    print(f"{'='*60}\n")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # 下载模型
        model = SentenceTransformer(model_name)
        
        # 测试
        print("\n测试模型...")
        test_embedding = model.encode("测试文本")
        print(f"✓ 模型加载成功，向量维度: {len(test_embedding)}")
        
        return True
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False


def download_reranker_model(model_name: str = "BAAI/bge-reranker-v2-m3"):
    """下载重排序模型"""
    print(f"\n{'='*60}")
    print(f"正在下载重排序模型: {model_name}")
    print(f"{'='*60}\n")
    
    try:
        from sentence_transformers import CrossEncoder
        
        # 下载模型
        model = CrossEncoder(model_name)
        
        # 测试
        print("\n测试模型...")
        test_score = model.predict([["查询", "文档"]])
        print(f"✓ 模型加载成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False


def main():
    """主函数"""
    print("\n" + "="*60)
    print("  专利智能检索RAG系统 - 模型下载工具")
    print("="*60)
    
    # 加载配置
    config = Config.load()
    
    # 下载嵌入模型
    embedding_success = download_embedding_model(
        config.embedding.model
    )
    
    # 下载重排序模型
    reranker_success = download_reranker_model(
        config.reranker.model
    )
    
    # 总结
    print("\n" + "="*60)
    print("  下载完成")
    print("="*60)
    
    if embedding_success:
        print(f"✓ 嵌入模型: {config.embedding.model}")
    else:
        print(f"✗ 嵌入模型下载失败")
    
    if reranker_success:
        print(f"✓ 重排序模型: {config.reranker.model}")
    else:
        print(f"✗ 重排序模型下载失败")
    
    print("\n模型缓存位置: ~/.cache/huggingface/")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
