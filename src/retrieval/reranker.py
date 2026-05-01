"""
重排序器 - 使用BGE-Reranker进行精准重排序
"""
import logging
from typing import List, Dict, Any

from src.core.config import Config

logger = logging.getLogger(__name__)


class Reranker:
    """重排序器"""
    
    def __init__(self, config: Config):
        self.config = config
        self.reranker_model = None
        
        # 初始化重排序模型
        self._init_model()
        
        logger.info("重排序器初始化完成")
    
    def _init_model(self):
        """初始化重排序模型"""
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"正在加载重排序模型: {self.config.reranker.model}")
            
            self.reranker_model = CrossEncoder(
                self.config.reranker.model,
                max_length=512,
                device=self.config.reranker.device
            )
            
            logger.info("重排序模型加载完成")
            
        except Exception as e:
            logger.error(f"加载重排序模型失败: {e}")
            logger.warning("将跳过重排序步骤")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_n: int = None
    ) -> List[Dict[str, Any]]:
        """
        对检索结果进行重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_n: 返回数量
            
        Returns:
            重排序后的文档列表
        """
        if not self.reranker_model or not documents:
            return documents
        
        top_n = top_n or self.config.reranker.top_n
        
        # 准备文档对
        pairs = []
        for doc in documents:
            text = doc.get("title", "")
            if doc.get("content"):
                text += " " + doc.get("content", "")[:500]
            pairs.append([query, text])
        
        # 计算重排序分数
        try:
            scores = self.reranker_model.predict(
                pairs,
                batch_size=self.config.reranker.batch_size
            )
            
            # 更新相关性分数
            for i, doc in enumerate(documents):
                doc["relevance"] = float(scores[i])
            
            # 按分数排序
            documents.sort(key=lambda x: x["relevance"], reverse=True)
            
            # 返回top_n
            return documents[:top_n]
            
        except Exception as e:
            logger.error(f"重排序失败: {e}")
            return documents[:top_n]
    
    def is_available(self) -> bool:
        """检查重排序器是否可用"""
        return self.reranker_model is not None
