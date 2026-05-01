"""
专利检索RAG系统核心类
"""
import time
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from src.core.config import Config
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.graph.workflow import PatentRAGGraph

logger = logging.getLogger(__name__)


@dataclass
class Patent:
    """专利信息"""
    id: str
    title: str
    relevance: float
    snippet: str = ""
    ipc_class: str = ""
    applicant: str = ""
    date: str = ""
    content: str = ""


@dataclass
class SearchResult:
    """检索结果"""
    query: str
    answer: str
    patents: List[Patent]
    metadata: Dict[str, Any]


@dataclass
class IngestStats:
    """导入统计"""
    success: int = 0
    failed: int = 0
    time: float = 0.0


class PatentRAG:
    """专利检索RAG系统"""
    
    def __init__(
        self,
        config: Optional[Config] = None,
        config_path: Optional[str] = None,
        domain_config: Optional[str] = None
    ):
        """
        初始化RAG系统
        
        Args:
            config: 配置对象
            config_path: 配置文件路径
            domain_config: 领域配置路径
        """
        # 加载配置
        if config is None:
            config = Config.load(config_path or "config/default.yaml")
        
        self.config = config
        
        # 加载领域配置
        if domain_config:
            domain_cfg = Config._load_domain_config(domain_config)
            if domain_cfg:
                self.config.domains[domain_cfg.domain] = domain_cfg
        
        # 初始化组件
        self._init_components()
        
        logger.info("PatentRAG系统初始化完成")
    
    def _init_components(self):
        """初始化各组件"""
        # 初始化检索器
        logger.info("正在初始化检索器...")
        self.retriever = HybridRetriever(self.config)
        
        # 初始化重排序器
        if self.config.graph.enable_rerank:
            logger.info("正在初始化重排序器...")
            self.reranker = Reranker(self.config)
        else:
            self.reranker = None
        
        # 初始化工作流
        logger.info("正在初始化LangGraph工作流...")
        self.workflow = PatentRAGGraph(self.config, self.retriever, self.reranker)
    
    def search(
        self,
        query: str,
        top_k: int = None,
        domain: str = None,
        ipc_classes: List[str] = None,
        date_from: str = None,
        date_to: str = None,
        applicants: List[str] = None,
        use_rerank: bool = True,
        check_relevance: bool = True,
        check_hallucination: bool = True,
        **kwargs
    ) -> SearchResult:
        """
        执行专利检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            domain: 指定领域
            ipc_classes: IPC分类过滤
            date_from: 起始日期
            date_to: 结束日期
            applicants: 申请人过滤
            use_rerank: 是否启用重排序
            check_relevance: 是否进行相关性校验
            check_hallucination: 是否进行幻觉检测
            
        Returns:
            SearchResult: 检索结果
        """
        start_time = time.time()
        
        logger.info(f"执行检索: {query}")
        
        # 构建检索参数
        search_params = {
            "query": query,
            "top_k": top_k or self.config.retrieval.top_k,
            "domain": domain,
            "ipc_classes": ipc_classes,
            "date_from": date_from,
            "date_to": date_to,
            "applicants": applicants,
            "use_rerank": use_rerank and self.config.graph.enable_rerank,
            "check_relevance": check_relevance and self.config.graph.enable_relevance_check,
            "check_hallucination": check_hallucination and self.config.graph.enable_hallucination_check,
        }
        
        # 通过工作流执行
        result = self.workflow.run(search_params)
        
        # 构建结果
        retrieval_time = time.time() - start_time
        
        patents = []
        for p in result.get("patents", []):
            patents.append(Patent(
                id=p.get("id", ""),
                title=p.get("title", ""),
                relevance=p.get("relevance", 0.0),
                snippet=p.get("snippet", ""),
                ipc_class=p.get("ipc_class", ""),
                applicant=p.get("applicant", ""),
                date=p.get("date", "")
            ))
        
        return SearchResult(
            query=query,
            answer=result.get("answer", ""),
            patents=patents,
            metadata={
                "total_found": result.get("total_found", 0),
                "retrieval_time": retrieval_time,
                "llm_time": result.get("llm_time", 0),
                "total_time": retrieval_time,
                "domain": domain
            }
        )
    
    def ingest_file(
        self,
        file_path: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        导入单个专利文件
        
        Args:
            file_path: 文件路径
            metadata: 元数据
            
        Returns:
            导入结果
        """
        from src.ingestion.ingestor import PatentIngestor
        ingestor = PatentIngestor(self.config)
        return ingestor.ingest_file(file_path, metadata)
    
    def ingest_directory(
        self,
        directory: str,
        batch_size: int = 1000,
        num_workers: int = 8
    ) -> IngestStats:
        """
        批量导入专利目录
        
        Args:
            directory: 目录路径
            batch_size: 批次大小
            num_workers: 并行进程数
            
        Returns:
            导入统计
        """
        from src.ingestion.ingestor import PatentIngestor
        ingestor = PatentIngestor(self.config)
        return ingestor.ingest_directory(directory, batch_size, num_workers)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        return {
            "total_patents": self.retriever.get_document_count(),
            "index_type": self.config.vector_store.type,
            "domains": list(self.config.domains.keys())
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        return {
            "status": "healthy",
            "components": {
                "retriever": "healthy" if self.retriever else "unhealthy",
                "reranker": "healthy" if self.reranker else "disabled",
                "workflow": "healthy" if self.workflow else "unhealthy"
            }
        }
