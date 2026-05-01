"""
基础测试
"""
import pytest
from src.core.config import Config
from src.core.rag_system import PatentRAG


def test_config_loading():
    """测试配置加载"""
    config = Config.load("config/default.yaml")
    
    assert config.server.port == 8000
    assert config.embedding.model == "BAAI/bge-large-zh-v1.5"
    assert config.retrieval.dense_weight == 0.7


def test_rag_initialization():
    """测试RAG系统初始化"""
    config = Config.load("config/default.yaml")
    rag = PatentRAG(config=config)
    
    assert rag.retriever is not None
    assert rag.workflow is not None


def test_keyword_extraction():
    """测试关键词提取"""
    from src.graph.workflow import PatentRAGGraph
    
    config = Config.load("config/default.yaml")
    graph = PatentRAGGraph(config, None, None)
    
    keywords = graph._extract_keywords("磷酸铁锂电池正极材料")
    
    assert "磷酸铁锂" in keywords or "电池" in keywords


def test_domain_detection():
    """测试领域检测"""
    from src.graph.workflow import PatentRAGGraph
    
    config = Config.load("config/default.yaml")
    graph = PatentRAGGraph(config, None, None)
    
    domain = graph._detect_domain("磷酸铁锂电池正极材料")
    assert domain == "new_energy"
    
    domain = graph._detect_domain("CRISPR基因编辑技术")
    assert domain == "biomed"


def test_ipc_prediction():
    """测试IPC预测"""
    from src.graph.workflow import PatentRAGGraph
    
    config = Config.load("config/default.yaml")
    graph = PatentRAGGraph(config, None, None)
    
    ipc = graph._predict_ipc("锂电池正极材料")
    assert "H01M" in ipc
    
    ipc = graph._predict_ipc("基因编辑技术")
    assert "C12N" in ipc


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
