"""
混合检索器 - 结合稠密向量检索(Milvus)和稀疏检索(BM25)
支持大规模专利数据的向量检索
"""
import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict

from src.core.config import Config

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    混合检索器
    - 稠密向量检索: Milvus向量数据库
    - 稀疏向量检索: BM25算法
    - 融合排序: RRF算法
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.documents = []  # 文档列表（本地缓存）
        self.doc_embeddings = None  # 稠密向量（本地缓存 / Milvus后备）
        self.bm25_index = None  # BM25索引
        
        # 初始化嵌入模型
        self._init_embedding_model()
        
        # 初始化向量存储
        self._init_vector_store()
        
        # 初始化BM25
        self._init_bm25()
        
        logger.info("混合检索器初始化完成")
    
    def _init_embedding_model(self):
        """初始化嵌入模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"正在加载嵌入模型: {self.config.embedding.model}")
            
            self.embedding_model = SentenceTransformer(
                self.config.embedding.model,
                device=self.config.embedding.device
            )
            
            logger.info("嵌入模型加载完成")
            
        except Exception as e:
            logger.error(f"加载嵌入模型失败: {e}")
            self.embedding_model = None
    
    def _init_vector_store(self):
        """初始化向量存储（Milvus）"""
        try:
            from src.retrieval.milvus_store import MilvusVectorStore, MilvusConfig
            
            # 构建Milvus配置
            milvus_config = MilvusConfig(
                host=self.config.vector_store.milvus.host,
                port=self.config.vector_store.milvus.port,
                collection_name=self.config.vector_store.milvus.collection_name,
                dim=1024,  # bge-large-zh-v1.5向量维度
                metric_type=self.config.vector_store.milvus.index_params.metric_type,
                index_type=self.config.vector_store.milvus.index_params.index_type,
                nlist=self.config.vector_store.milvus.index_params.params.nlist,
                nprobe=self.config.vector_store.milvus.search_params.params.nprobe,
            )
            
            self.vector_store = MilvusVectorStore(milvus_config)
            logger.info(f"Milvus向量存储初始化成功: {milvus_config.collection_name}")
            
        except Exception as e:
            logger.error(f"Milvus初始化失败: {e}")
            logger.warning("将使用内存模式（FAISS）作为后备方案")
            self.vector_store = None
    
    def _init_bm25(self):
        """初始化BM25"""
        try:
            from rank_bm25 import BM25Okapi
            self.bm25_class = BM25Okapi
            self.bm25_index = None
            logger.info("BM25初始化完成")
        except Exception as e:
            logger.error(f"BM25初始化失败: {e}")
            self.bm25_class = None
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档到索引
        
        Args:
            documents: 文档列表，每个文档包含id, title, content等字段
        """
        if not documents:
            return
        
        logger.info(f"正在添加 {len(documents)} 个文档...")
        
        # 存储文档
        self.documents.extend(documents)
        
        # 生成嵌入向量
        texts = [self._get_doc_text(doc) for doc in documents]
        
        if self.embedding_model:
            embeddings = self.embedding_model.encode(
                texts,
                batch_size=self.config.embedding.batch_size,
                normalize_embeddings=self.config.embedding.normalize,
                show_progress_bar=True
            )
            
            # 本地缓存一份向量，保证 Milvus 不可用时稠密检索仍可用
            if self.doc_embeddings is None:
                self.doc_embeddings = embeddings
            else:
                self.doc_embeddings = np.vstack([self.doc_embeddings, embeddings])

            # 写入 Milvus（生产路径）；失败时保留本地向量，不静默丢失检索能力
            if self.vector_store is not None:
                try:
                    self.vector_store.insert(
                        ids=[str(doc.get("id") or f"doc_{len(self.documents) + i}") for i, doc in enumerate(documents)],
                        patent_ids=[str(doc.get("patent_id") or doc.get("id") or "") for doc in documents],
                        chunk_ids=list(range(len(documents))),
                        embeddings=embeddings,
                        metadata=documents,
                    )
                except Exception as e:
                    logger.error(f"写入Milvus失败，保留本地向量索引: {e}")
        
        # 更新BM25索引
        if self.bm25_class:
            tokenized_corpus = [self._tokenize(text) for text in texts]
            self.bm25_index = self.bm25_class(tokenized_corpus)
        
        logger.info(f"文档添加完成，当前总数: {len(self.documents)}")
    
    def search(
        self,
        query: str,
        top_k: int = 50,
        filters: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            filters: 过滤条件
            
        Returns:
            检索结果列表
        """
        if not self.documents:
            logger.warning("索引为空，无法检索")
            return []
        
        # 稠密检索
        dense_results = self._dense_search(query, top_k * 2)
        
        # 稀疏检索
        sparse_results = self._sparse_search(query, top_k * 2)
        
        # 融合结果
        fused_results = self._fuse_results(
            dense_results,
            sparse_results,
            dense_weight=self.config.retrieval.dense_weight,
            sparse_weight=self.config.retrieval.sparse_weight
        )
        
        # 应用过滤
        if filters:
            fused_results = self._apply_filters(fused_results, filters)
        
        # 返回top_k
        results = fused_results[:top_k]
        
        # 构建返回格式
        output = []
        for idx, score in results:
            doc = self.documents[idx]
            output.append({
                "id": doc.get("id", ""),
                "title": doc.get("title", ""),
                "content": doc.get("content", ""),
                "snippet": doc.get("content", "")[:200],
                "relevance": float(score),
                "ipc_class": doc.get("ipc_class", ""),
                "applicant": doc.get("applicant", ""),
                "date": doc.get("date", "")
            })
        
        return output
    
    def _dense_search(
        self,
        query: str,
        top_k: int
    ) -> List[Tuple[int, float]]:
        """稠密向量检索"""
        if not self.embedding_model or self.doc_embeddings is None:
            return []
        
        # 查询向量化
        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=self.config.embedding.normalize
        )
        
        # 计算相似度
        similarities = np.dot(self.doc_embeddings, query_embedding)
        
        # 获取top_k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [(int(idx), float(similarities[idx])) for idx in top_indices]
    
    def _sparse_search(
        self,
        query: str,
        top_k: int
    ) -> List[Tuple[int, float]]:
        """BM25稀疏检索"""
        if not self.bm25_index:
            return []
        
        # 查询分词
        tokenized_query = self._tokenize(query)
        
        # BM25检索
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # 获取top_k
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        return [(int(idx), float(scores[idx])) for idx in top_indices]
    
    def _fuse_results(
        self,
        dense_results: List[Tuple[int, float]],
        sparse_results: List[Tuple[int, float]],
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3
    ) -> List[Tuple[int, float]]:
        """
        RRF融合结果
        
        使用Reciprocal Rank Fusion算法融合稠密和稀疏检索结果
        """
        # 计算RRF分数
        rrf_scores = defaultdict(float)
        k = 60  # RRF常数
        
        # 稠密检索分数
        for rank, (idx, _) in enumerate(dense_results, 1):
            rrf_scores[idx] += dense_weight / (k + rank)
        
        # 稀疏检索分数
        for rank, (idx, _) in enumerate(sparse_results, 1):
            rrf_scores[idx] += sparse_weight / (k + rank)
        
        # 排序
        sorted_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_results
    
    def _apply_filters(
        self,
        results: List[Tuple[int, float]],
        filters: Dict[str, Any]
    ) -> List[Tuple[int, float]]:
        """应用过滤条件"""
        filtered = []
        
        for idx, score in results:
            doc = self.documents[idx]
            
            # IPC分类过滤
            if "ipc_classes" in filters:
                doc_ipc = doc.get("ipc_class", "")
                if not any(doc_ipc.startswith(ipc) for ipc in filters["ipc_classes"]):
                    continue
            
            # 申请人过滤
            if "applicants" in filters:
                doc_applicant = doc.get("applicant", "")
                if not any(a in doc_applicant for a in filters["applicants"]):
                    continue
            
            # 日期过滤
            if "date_from" in filters or "date_to" in filters:
                doc_date = doc.get("date", "")
                if "date_from" in filters and doc_date < filters["date_from"]:
                    continue
                if "date_to" in filters and doc_date > filters["date_to"]:
                    continue
            
            filtered.append((idx, score))
        
        return filtered
    
    def _get_doc_text(self, doc: Dict[str, Any]) -> str:
        """获取文档文本"""
        parts = []
        if doc.get("title"):
            parts.append(doc["title"])
        if doc.get("abstract"):
            parts.append(doc["abstract"])
        if doc.get("content"):
            parts.append(doc["content"])
        return " ".join(parts)
    
    def _tokenize(self, text: str) -> List[str]:
        """简单分词（可替换为更复杂的分词器）"""
        # 简单字符分割 + 停用词过滤
        tokens = list(text)
        stopwords = set(['的', '了', '在', '是', '和', '与', '或', '等', '及'])
        return [t for t in tokens if t not in stopwords and len(t.strip()) > 0]
    
    def get_document_count(self) -> int:
        """获取文档数量"""
        return len(self.documents)
    
    def save_index(self, path: str):
        """保存索引"""
        import pickle
        
        data = {
            "documents": self.documents,
            "doc_embeddings": self.doc_embeddings
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"索引已保存到: {path}")
    
    def load_index(self, path: str):
        """加载索引"""
        import pickle
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.documents = data["documents"]
        self.doc_embeddings = data["doc_embeddings"]
        
        # 重建BM25索引
        if self.bm25_class:
            texts = [self._get_doc_text(doc) for doc in self.documents]
            tokenized_corpus = [self._tokenize(text) for text in texts]
            self.bm25_index = self.bm25_class(tokenized_corpus)
        
        logger.info(f"索引已加载，文档数: {len(self.documents)}")
