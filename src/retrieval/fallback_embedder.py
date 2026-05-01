#!/usr/bin/env python3
"""
备选嵌入模块 - 在无法下载预训练模型时使用
基于TF-IDF和字符级特征的嵌入方案
"""
import os
import sys
import re
import numpy as np
from typing import List, Optional
from collections import defaultdict

class FallbackEmbeddingModel:
    """
    基于TF-IDF和字符n-gram的备选嵌入模型
    用于在没有预训练模型时进行基本的文本嵌入
    """
    
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.vocab = {}
        self.idf = {}
        self.char_vocab = {}
        self.fitted = False
        
    def _tokenize(self, text: str) -> List[str]:
        """中文分词（简单字符级）"""
        # 移除特殊字符，保留中文、英文、数字
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        # 按字符分割
        chars = list(text.replace(' ', ''))
        return chars
    
    def _get_char_ngrams(self, text: str, n: int = 3) -> List[str]:
        """获取字符n-gram"""
        chars = self._tokenize(text)
        ngrams = []
        for i in range(len(chars) - n + 1):
            ngrams.append(''.join(chars[i:i+n]))
        return ngrams
    
    def fit(self, texts: List[str]):
        """基于语料库构建词汇表"""
        print("Building vocabulary from corpus...")
        
        # 词频统计
        word_freq = defaultdict(int)
        doc_freq = defaultdict(int)
        total_docs = len(texts)
        
        for text in texts:
            # 字符n-gram
            ngrams = self._get_char_ngrams(text, n=3)
            unique_ngrams = set(ngrams)
            for ng in ngrams:
                word_freq[ng] += 1
            for ng in unique_ngrams:
                doc_freq[ng] += 1
        
        # 构建字符词汇表（限制大小）
        sorted_words = sorted(word_freq.items(), key=lambda x: -x[1])
        self.char_vocab = {word: idx for idx, (word, _) in enumerate(sorted_words[:self.dim // 2])}
        
        # 构建中文词汇表
        chinese_chars = defaultdict(int)
        for text in texts:
            for char in self._tokenize(text):
                if '\u4e00' <= char <= '\u9fff':
                    chinese_chars[char] += 1
        
        sorted_chinese = sorted(chinese_chars.items(), key=lambda x: -x[1])
        chinese_vocab = {char: idx + len(self.char_vocab) 
                        for idx, (char, _) in enumerate(sorted_chinese[:self.dim // 4])}
        
        # 合并词汇表
        self.vocab = {**self.char_vocab, **chinese_vocab}
        
        # 计算IDF
        for word, df in doc_freq.items():
            if word in self.vocab:
                self.idf[word] = np.log(total_docs / (df + 1)) + 1
        
        self.fitted = True
        print(f"  Vocabulary size: {len(self.vocab)}")
        print(f"  Training complete!")
        
    def encode(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        """编码文本为向量"""
        vectors = []
        
        for text in texts:
            vec = np.zeros(self.dim)
            
            # 字符n-gram特征
            ngrams = self._get_char_ngrams(text, n=3)
            for ng in ngrams:
                if ng in self.char_vocab:
                    idx = self.char_vocab[ng]
                    vec[idx] += self.idf.get(ng, 1.0)
            
            # 中文单字特征
            for char in self._tokenize(text):
                if '\u4e00' <= char <= '\u9fff' and char in self.vocab:
                    idx = self.vocab[char]
                    vec[idx] += 0.5
            
            # 英文词特征
            english_words = re.findall(r'[a-zA-Z]+', text.lower())
            for word in english_words:
                if word in self.vocab:
                    idx = self.vocab[word]
                    vec[idx] += 2.0
            
            # L2归一化
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            else:
                # 随机向量作为后备
                vec = np.random.randn(self.dim)
                vec /= np.linalg.norm(vec)
            
            vectors.append(vec)
        
        return np.array(vectors)
    
    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


# 全局模型实例
_fallback_model = None

def get_embedding_model(model_name: str = "BAAI/bge-large-zh-v1.5", 
                        device: str = "cpu",
                        dim: int = 1024) -> FallbackEmbeddingModel:
    """
    获取嵌入模型，如果预训练模型不可用则使用备选方案
    """
    global _fallback_model
    
    # 尝试导入sentence_transformers
    try:
        from sentence_transformers import SentenceTransformer
        os.environ["HF_HUB_OFFLINE"] = "1"
        model = SentenceTransformer(model_name, device=device)
        return model
    except Exception as e:
        print(f"Warning: Cannot load pretrained model: {e}")
        print("Using fallback TF-IDF based embedding...")
        
        if _fallback_model is None:
            _fallback_model = FallbackEmbeddingModel(dim=dim)
        return _fallback_model


if __name__ == "__main__":
    # 测试
    print("="*60)
    print("Testing Fallback Embedding Model")
    print("="*60)
    
    model = FallbackEmbeddingModel(dim=1024)
    
    # 模拟训练语料
    corpus = [
        "磷酸铁锂电池是一种新型锂离子电池正极材料",
        "CRISPR基因编辑技术是新一代基因工程方法",
        "石墨烯具有优异的导热性能和力学特性",
        "锂电池电解液是电池的重要组成部分",
        "基因治疗可以用于治疗遗传性疾病"
    ]
    
    model.fit(corpus)
    
    # 测试编码
    test_texts = [
        "磷酸铁锂电池技术",
        "CRISPR基因编辑",
        "石墨烯导热材料"
    ]
    
    embeddings = model.encode(test_texts)
    print(f"\nEmbedding shape: {embeddings.shape}")
    
    # 计算相似度
    sim_01 = np.dot(embeddings[0], embeddings[1])
    sim_02 = np.dot(embeddings[0], embeddings[2])
    sim_12 = np.dot(embeddings[1], embeddings[2])
    
    print(f"\nSimilarity tests:")
    print(f"  battery vs CRISPR: {sim_01:.4f}")
    print(f"  battery vs graphene: {sim_02:.4f}")
    print(f"  CRISPR vs graphene: {sim_12:.4f}")
    
    print("\n" + "="*60)
    print("Test complete!")
