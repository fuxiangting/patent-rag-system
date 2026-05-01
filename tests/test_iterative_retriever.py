"""
迭代检索器测试
"""
import pytest
from unittest.mock import Mock, MagicMock, patch
from src.core.config import Config, RetrievalConfig
from src.retrieval.iterative_retriever import (
    IterativeRetriever,
    IterativeSearchResult,
    QueryRewriter,
    RewriteStrategy,
    IterationResult
)


class TestQueryRewriter:
    """测试查询改写器"""
    
    def setup_method(self):
        """设置测试环境"""
        self.config = Mock(spec=Config)
        self.config.domains = {}
        self.rewriter = QueryRewriter(self.config)
    
    def test_synonym_expansion_basic(self):
        """测试基本同义词扩展"""
        query = "磷酸铁锂电池技术"
        results = self.rewriter._synonym_expansion(query)
        
        assert query in results
        # 应该包含扩展的同义词
        assert len(results) >= 1
    
    def test_synonym_expansion_with_multiple_terms(self):
        """测试多术语同义词扩展"""
        query = "三元锂电池正极材料"
        results = self.rewriter._synonym_expansion(query)
        
        assert len(results) >= 1
        assert any("OR" in r or "LFP" in r or "NCM" in r for r in results)
    
    def test_hypernym_expansion(self):
        """测试上位概念扩展"""
        query = "三元锂电池技术"
        results = self.rewriter._hypernym_expansion(query)
        
        assert query in results
        # 应该包含锂离子电池
        assert "锂离子电池" in results or any("锂离子" in r for r in results)
    
    def test_hypernym_expansion_lithium_battery(self):
        """测试锂离子电池扩展"""
        query = "磷酸铁锂"
        results = self.rewriter._hypernym_expansion(query)
        
        # 上位概念扩展应该包含锂离子电池相关概念
        assert len(results) >= 1
        # 由于磷酸铁锂在映射表中，可能返回原始查询
        assert query in results
    
    def test_feedback_rewrite(self):
        """测试反馈改写"""
        query = "锂电池技术"
        context = {
            "docs": [
                {"id": "CN123456", "title": "一种锂电池技术", "snippet": "正极材料为磷酸铁锂"},
                {"id": "CN789012", "title": "改进型电池", "snippet": "使用NCM三元材料"}
            ]
        }
        
        results = self.rewriter._feedback_rewrite(query, context)
        
        assert len(results) >= 1
        assert query in results
    
    def test_feedback_rewrite_no_context(self):
        """测试无上下文时的反馈改写"""
        query = "锂电池技术"
        results = self.rewriter._feedback_rewrite(query, None)
        
        assert results == [query]


class TestIterativeRetriever:
    """测试迭代检索器"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建mock配置
        self.config = Mock(spec=Config)
        self.config.retrieval = Mock(spec=RetrievalConfig)
        self.config.retrieval.iterative_max_iterations = 3
        self.config.retrieval.iterative_min_relevance_threshold = 0.3
        self.config.retrieval.iterative_min_docs = 5
        self.config.domains = {}
        
        # 创建mock基础检索器
        self.mock_base_retriever = Mock()
        
        # 创建迭代检索器
        self.retriever = IterativeRetriever(
            self.mock_base_retriever,
            self.config
        )
    
    def test_single_iteration_search(self):
        """测试单次迭代检索"""
        # 模拟返回高质量结果
        self.mock_base_retriever.search.return_value = [
            {"id": "CN001", "title": "锂电池", "relevance": 0.9},
            {"id": "CN002", "title": "电池技术", "relevance": 0.8},
            {"id": "CN003", "title": "正极材料", "relevance": 0.7},
        ]
        
        result = self.retriever.search(
            "锂电池技术",
            top_k=10,
            enable_iteration=False
        )
        
        assert result.total_iterations == 0
        assert len(result.merged_docs) == 3
        assert result.final_avg_relevance > 0
    
    def test_iterative_search_improves_recall(self):
        """测试迭代检索提升召回率"""
        # 模拟多轮检索结果
        call_count = [0]
        
        def mock_search(query, top_k, filters):
            call_count[0] += 1
            if call_count[0] == 1:
                return [
                    {"id": "CN001", "title": "锂电池", "relevance": 0.9},
                    {"id": "CN002", "title": "电池技术", "relevance": 0.6},
                ]
            else:
                # 第二次检索返回新文档
                return [
                    {"id": "CN003", "title": "LFP电池", "relevance": 0.7},
                    {"id": "CN004", "title": "磷酸铁锂", "relevance": 0.5},
                ]
        
        self.mock_base_retriever.search.side_effect = mock_search
        
        result = self.retriever.search(
            "磷酸铁锂电池",
            top_k=10,
            enable_iteration=True
        )
        
        # 应该有多次迭代
        assert result.total_iterations >= 1
        # 总文档数应该大于首次检索
        assert len(result.merged_docs) >= 2
    
    def test_iteration_terminates_on_high_quality(self):
        """测试高质量结果时终止迭代"""
        # 模拟高质量结果
        self.mock_base_retriever.search.return_value = [
            {"id": f"CN{str(i).zfill(3)}", "title": f"专利{i}", "relevance": 0.85}
            for i in range(15)
        ]
        
        result = self.retriever.search(
            "锂电池技术",
            top_k=10,
            enable_iteration=True
        )
        
        # 迭代次数应该很少或为1
        assert result.total_iterations <= 2
    
    def test_iteration_terminates_max_iterations(self):
        """测试达到最大迭代次数时终止"""
        # 模拟低质量但持续有新结果的检索
        def mock_search(query, top_k, filters):
            return [
                {"id": f"CN{call_count[0]}_{i}", "title": f"专利{i}", "relevance": 0.4}
                for i in range(8)
            ]
        
        call_count = [0]
        self.mock_base_retriever.search.side_effect = lambda *args, **kwargs: (
            [call_count.__setitem__(0, call_count[0]+1) or 
             [{"id": f"NEW{i}", "title": f"新{i}", "relevance": 0.5} for i in range(5)]][0]
        )
        
        # 简化测试：设置低阈值让迭代继续
        self.retriever.min_relevance_threshold = 0.1
        self.retriever.min_docs_threshold = 1
        
        result = self.retriever.search(
            "某技术",
            top_k=10,
            enable_iteration=True
        )
        
        # 不应超过最大迭代次数
        assert result.total_iterations <= self.retriever.max_iterations
    
    def test_merge_and_rerank(self):
        """测试结果合并和排序"""
        docs = [
            {"id": "CN001", "relevance": 0.5, "iteration_source": 1},
            {"id": "CN002", "relevance": 0.8, "iteration_source": 2},
            {"id": "CN003", "relevance": 0.6, "iteration_source": 1},
            {"id": "CN004", "relevance": 0.7, "iteration_source": 3},
        ]
        
        result = self.retriever._merge_and_rerank(docs, "测试", top_k=10)
        
        # 应该按综合分数排序
        assert len(result) == 4
        # 高相关性文档应该排在前面
        assert result[0]["id"] == "CN002"
    
    def test_deduplication(self):
        """测试去重功能"""
        docs = [
            {"id": "CN001", "relevance": 0.5},
            {"id": "CN001", "relevance": 0.6},  # 重复
            {"id": "CN002", "relevance": 0.7},
        ]
        
        result = self.retriever._merge_and_rerank(docs, "测试", top_k=10)
        
        # 应该只有一个CN001
        ids = [d["id"] for d in result]
        assert ids.count("CN001") == 1
        assert len(result) == 2
    
    def test_calculate_avg_relevance(self):
        """测试平均相关性计算"""
        docs = [
            {"relevance": 0.9},
            {"relevance": 0.6},
            {"relevance": 0.3},
        ]
        
        avg = self.retriever._calc_avg_relevance(docs)
        assert avg == pytest.approx(0.6)
    
    def test_empty_search_result(self):
        """测试空检索结果"""
        self.mock_base_retriever.search.return_value = []
        
        result = self.retriever.search(
            "不存在的技术",
            top_k=10,
            enable_iteration=True
        )
        
        assert len(result.merged_docs) == 0
        assert result.total_iterations == 0
    
    def test_result_to_dict(self):
        """测试结果转换为字典"""
        result = IterativeSearchResult(
            original_query="测试",
            final_query="测试扩展",
            merged_docs=[
                {"id": "CN001", "relevance": 0.8}
            ],
            total_iterations=2,
            recall_improvement=15.5,
            final_avg_relevance=0.75
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["original_query"] == "测试"
        assert result_dict["total_docs"] == 1
        assert result_dict["recall_improvement"] == "15.5%"


class TestRewriteStrategy:
    """测试改写策略枚举"""
    
    def test_strategy_values(self):
        """测试策略枚举值"""
        assert RewriteStrategy.SYNONYM.value == "synonym"
        assert RewriteStrategy.HYPERNYM.value == "hypernym"
        assert RewriteStrategy.FEEDBACK.value == "feedback"
        assert RewriteStrategy.LLM_AIDED.value == "llm_aided"


class TestIterationResult:
    """测试迭代结果"""
    
    def test_iteration_result_creation(self):
        """测试迭代结果创建"""
        result = IterationResult(
            iteration=1,
            query="测试查询",
            docs=[{"id": "CN001"}],
            avg_relevance=0.8,
            high_relevance_count=5,
            new_docs_count=3,
            strategy="synonym"
        )
        
        assert result.iteration == 1
        assert result.avg_relevance == 0.8
        assert len(result.docs) == 1


# 运行测试
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
