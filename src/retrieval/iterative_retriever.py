"""
迭代检索器 - 通过多轮检索迭代提升召回率
支持查询改写、同义词扩展、上位概念扩展等策略
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

from src.core.config import Config

logger = logging.getLogger(__name__)


class RewriteStrategy(Enum):
    """查询改写策略"""
    SYNONYM = "synonym"              # 同义词扩展
    HYPERNYM = "hypernym"            # 上位概念扩展
    FEEDBACK = "feedback"            # 反馈改写
    LLM_AIDED = "llm_aided"          # LLM辅助改写


class RelevanceLevel(Enum):
    """相关性等级"""
    HIGH = "high"      # 高相关性
    MEDIUM = "medium"  # 中等相关性
    LOW = "low"        # 低相关性
    NONE = "none"      # 无相关性


@dataclass
class IterationResult:
    """单次迭代结果"""
    iteration: int
    query: str
    docs: List[Dict[str, Any]]
    avg_relevance: float
    high_relevance_count: int
    new_docs_count: int
    strategy: str
    success: bool = True


@dataclass
class IterativeSearchResult:
    """迭代检索最终结果"""
    original_query: str
    final_query: str
    all_docs: List[Dict[str, Any]] = field(default_factory=list)
    iterations: List[IterationResult] = field(default_factory=list)
    merged_docs: List[Dict[str, Any]] = field(default_factory=list)
    
    total_iterations: int = 0
    recall_improvement: float = 0.0  # 召回率提升百分比
    final_avg_relevance: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "original_query": self.original_query,
            "final_query": self.final_query,
            "total_docs": len(self.merged_docs),
            "total_iterations": self.total_iterations,
            "recall_improvement": f"{self.recall_improvement:.1f}%",
            "final_avg_relevance": self.final_avg_relevance,
            "iterations": [
                {
                    "iteration": i.iteration,
                    "query": i.query,
                    "docs_found": len(i.docs),
                    "avg_relevance": i.avg_relevance,
                    "new_docs": i.new_docs_count,
                    "strategy": i.strategy
                }
                for i in self.iterations
            ]
        }


class QueryRewriter:
    """查询改写器"""
    
    # 专利领域同义词词典
    PATENT_SYNONYMS = {
        # 锂电池相关
        "磷酸铁锂": ["LiFePO4", "LFP", "磷酸铁锂电池"],
        "三元锂电池": ["NCM", "NCA", "三元材料", "镍钴锰酸锂"],
        "锂离子电池": ["锂电池", "LIB", "锂电"],
        "固态电池": ["全固态电池", "半固态电池", "固态锂电池"],
        
        # 材料相关
        "正极材料": ["阴极材料", " cathode"],
        "负极材料": ["阳极材料", " anode"],
        "石墨烯": ["graphene", "单层石墨"],
        "硅碳负极": ["Si-C复合", "硅碳复合材料"],
        
        # 技术相关
        "BMS": ["电池管理系统", "battery management system"],
        "热管理": ["温度控制", "散热系统"],
        "快充": ["快速充电", "闪充", "fast charging"],
        "针刺": ["针刺实验", "穿透测试"],
    }
    
    # 上位概念映射
    HYPERNYM_MAPPING = {
        "三元锂电池": "锂离子电池",
        "磷酸铁锂电池": "锂离子电池",
        "固态电池": "新型电池",
        "钠离子电池": "新型电池",
        "钠电池": "新型电池",
        "石墨烯电池": "新型电池",
        "BMS": "电池管理技术",
        "热管理": "电池安全技术",
        "Si-C复合": "硅基负极",
        "NCM": "三元材料",
        "NCA": "三元材料",
    }
    
    # 通用中文术语上位概念
    GENERIC_HYPERNYMS = {
        "三元": "镍钴锰",
        "钴酸锂": "锂离子正极材料",
        "锰酸锂": "锂离子正极材料",
        "钛酸锂": "锂离子负极材料",
    }
    
    def __init__(self, config: Config, llm=None):
        self.config = config
        self.llm = llm
        
        # 加载领域特定同义词
        self.domain_synonyms = self._load_domain_synonyms()
    
    def _load_domain_synonyms(self) -> Dict[str, List[str]]:
        """从配置加载领域同义词"""
        synonyms = {}
        
        if hasattr(self.config, 'domains'):
            for domain_name, domain_config in self.config.domains.items():
                if hasattr(domain_config, 'synonyms'):
                    synonyms.update(domain_config.synonyms)
        
        return synonyms
    
    def rewrite(
        self,
        query: str,
        strategy: RewriteStrategy,
        context: Dict[str, Any] = None
    ) -> List[str]:
        """
        执行查询改写
        
        Args:
            query: 原始查询
            strategy: 改写策略
            context: 上下文信息（可选）
            
        Returns:
            改写后的查询列表
        """
        if strategy == RewriteStrategy.SYNONYM:
            return self._synonym_expansion(query)
        elif strategy == RewriteStrategy.HYPERNYM:
            return self._hypernym_expansion(query)
        elif strategy == RewriteStrategy.FEEDBACK:
            return self._feedback_rewrite(query, context)
        elif strategy == RewriteStrategy.LLM_AIDED:
            return self._llm_aided_rewrite(query, context)
        else:
            return [query]
    
    def _synonym_expansion(self, query: str) -> List[str]:
        """
        同义词扩展改写
        例如: 磷酸铁锂 → [磷酸铁锂, LiFePO4, LFP, 磷酸铁锂电池]
        """
        expanded_queries = [query]

        # 合并内置词典与领域配置，领域配置只做补充而不是覆盖内置同义词。
        synonym_map = {term: list(syns) for term, syns in self.PATENT_SYNONYMS.items()}
        for term, syns in self.domain_synonyms.items():
            merged = synonym_map.get(term, []) + list(syns)
            synonym_map[term] = list(dict.fromkeys(merged))

        # 构建所有可能的同义词组合
        terms_to_expand = []
        term_positions = []

        for term, synonyms in synonym_map.items():
            if term in query:
                terms_to_expand.append((term, synonyms))
                start_idx = query.find(term)
                term_positions.append((start_idx, start_idx + len(term)))

        if not terms_to_expand:
            return expanded_queries
        
        # 生成扩展查询
        def generate_combinations(idx: int, current: List[str]):
            if idx >= len(terms_to_expand):
                expanded_queries.append(" ".join(current))
                return
            
            term, synonyms = terms_to_expand[idx]
            for syn in synonyms + [term]:
                new_current = current.copy()
                # 找到并替换该词
                if term in " ".join(current) or not current:
                    if current:
                        new_query = " ".join(current).replace(term, syn)
                    else:
                        new_query = query.replace(term, syn)
                    new_current = [new_query]
                generate_combinations(idx + 1, new_current)
        
        generate_combinations(0, [])
        
        # 去重
        combinations = list(dict.fromkeys(expanded_queries))

        # 生成OR查询，并放在组合查询之前，避免被截断丢弃。
        or_queries = []
        for term, synonyms in terms_to_expand:
            or_query = query.replace(term, f"({term} OR {' OR '.join(synonyms)})")
            or_queries.append(or_query)

        expanded_queries = list(dict.fromkeys(combinations + or_queries))

        logger.info(f"同义词扩展: {query} → {len(expanded_queries)} 个查询")

        return expanded_queries[:8]  # 限制查询数量
    
    def _hypernym_expansion(self, query: str) -> List[str]:
        """
        上位概念扩展
        例如: 三元锂电池 → [三元锂电池, 锂离子电池]
        """
        expanded_queries = [query]
        
        # 扩展上位概念
        for term, hypernym in {**self.HYPERNYM_MAPPING, **self.GENERIC_HYPERNYMS}.items():
            if term in query and hypernym not in query:
                new_query = query.replace(term, f"{term} OR {hypernym}")
                expanded_queries.append(new_query)
        
        # 如果查询包含具体技术，添加通用概念
        if any(kw in query for kw in ["电池", "材料", "技术"]):
            # 检查是否需要添加上位概念
            if "三元" in query or "磷酸铁锂" in query:
                expanded_queries.append("锂离子电池")
        
        logger.info(f"上位概念扩展: {query} → {expanded_queries}")
        
        return list(set(expanded_queries))
    
    def _feedback_rewrite(self, query: str, context: Dict[str, Any] = None) -> List[str]:
        """
        基于反馈的查询改写
        根据初始检索结果中发现的实体进行改写
        """
        expanded_queries = [query]
        
        if not context:
            return expanded_queries
        
        # 从上下文中提取有用的信息
        initial_docs = context.get("docs", [])
        if not initial_docs:
            return expanded_queries
        
        # 收集文档中的关键实体
        entities = set()
        
        for doc in initial_docs[:20]:
            # 从标题提取实体
            title = doc.get("title", "")
            if title:
                # 提取括号内容（如CN123456）
                patent_ids = re.findall(r'CN\d+', title)
                entities.update(patent_ids)
            
            # 从摘要提取关键术语
            snippet = doc.get("snippet", "")
            if snippet:
                # 提取关键技术词汇
                tech_terms = re.findall(r'[\u4e00-\u9fa5]{3,}(?:材料|电池|技术|系统|装置|方法)', snippet)
                entities.update(tech_terms)
        
        # 生成新的查询组合
        if entities:
            # 使用文档中的实体扩展查询
            for entity in list(entities)[:5]:
                if entity not in query and len(entity) > 2:
                    new_query = f"{query} {entity}"
                    expanded_queries.append(new_query)
        
        logger.info(f"反馈改写: {query} → {len(expanded_queries)} 个查询")
        
        return expanded_queries[:5]
    
    def _llm_aided_rewrite(self, query: str, context: Dict[str, Any] = None) -> List[str]:
        """
        LLM辅助查询改写
        使用LLM生成更好的查询变体
        """
        if not self.llm:
            return [query]
        
        try:
            prompt = f"""你是一个专利检索专家。请将以下查询改写成3-5个不同的检索查询，
            以提高专利检索的召回率。请考虑：
            1. 同义词和技术术语
            2. 中英文表达
            3. 上位概念和下位概念
            4. 相关的技术领域

原始查询: {query}

改写后的查询（每行一个）："""
            
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, 'content') else str(response)
            
            # 解析LLM响应
            lines = content.strip().split('\n')
            queries = [q.strip().lstrip('0123456789.-、') for q in lines if q.strip()]
            queries = [q for q in queries if q and len(q) > 3]
            
            if queries:
                logger.info(f"LLM改写: {query} → {len(queries)} 个查询")
                return queries[:5]
            
        except Exception as e:
            logger.warning(f"LLM改写失败: {e}")
        
        return [query]


class IterativeRetriever:
    """
    迭代检索器
    
    通过多轮检索迭代来提升召回率：
    1. 初始检索 → 评估结果
    2. 查询改写 → 再次检索
    3. 结果合并 → 去重排序
    """
    
    def __init__(self, base_retriever, config: Config, llm=None):
        """
        初始化迭代检索器
        
        Args:
            base_retriever: 基础检索器（HybridRetriever）
            config: 配置
            llm: LLM实例（用于LLM辅助改写）
        """
        self.base_retriever = base_retriever
        self.config = config
        self.llm = llm
        
        # 迭代配置
        self.max_iterations = getattr(config.retrieval, 'iterative_max_iterations', 3)
        self.min_relevance_threshold = getattr(
            config.retrieval, 'iterative_min_relevance_threshold', 0.3
        )
        self.min_docs_threshold = getattr(
            config.retrieval, 'iterative_min_docs', 10
        )
        
        # 初始化查询改写器
        self.rewriter = QueryRewriter(config, llm)
        
        logger.info(
            f"迭代检索器初始化完成: max_iterations={self.max_iterations}, "
            f"threshold={self.min_relevance_threshold}"
        )
    
    def search(
        self,
        query: str,
        top_k: int = 50,
        filters: Dict[str, Any] = None,
        enable_iteration: bool = True
    ) -> IterativeSearchResult:
        """
        执行迭代检索
        
        Args:
            query: 查询文本
            top_k: 返回数量
            filters: 过滤条件
            enable_iteration: 是否启用迭代
            
        Returns:
            迭代检索结果
        """
        result = IterativeSearchResult(
            original_query=query,
            final_query=query
        )
        
        if not enable_iteration:
            # 非迭代模式，直接返回基础检索结果
            docs = self.base_retriever.search(query, top_k, filters)
            result.merged_docs = docs
            result.all_docs = docs
            result.final_avg_relevance = self._calc_avg_relevance(docs)
            return result
        
        # 收集所有检索到的文档
        all_docs_dict = {}  # doc_id -> doc
        
        current_query = query
        initial_doc_count = 0
        
        # 迭代检索
        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"=== 迭代 {iteration}/{self.max_iterations}: {current_query} ===")
            
            # 执行检索
            docs = self.base_retriever.search(current_query, top_k, filters)
            
            if not docs:
                logger.info(f"迭代 {iteration}: 未找到文档")
                break
            
            # 计算新文档数量
            new_docs = self._get_new_docs(docs, all_docs_dict)
            new_doc_count = len(new_docs)
            
            # 更新文档池
            for doc in docs:
                doc_id = doc.get("id", str(id(doc)))
                if doc_id not in all_docs_dict:
                    doc["iteration_source"] = iteration
                    all_docs_dict[doc_id] = doc
            
            # 记录初始文档数
            if iteration == 1:
                initial_doc_count = len(docs)
            
            # 评估当前结果
            avg_relevance = self._calc_avg_relevance(docs)
            high_rel_count = self._count_high_relevance(docs)
            
            # 记录迭代结果
            iteration_result = IterationResult(
                iteration=iteration,
                query=current_query,
                docs=docs,
                avg_relevance=avg_relevance,
                high_relevance_count=high_rel_count,
                new_docs_count=new_doc_count,
                strategy="initial" if iteration == 1 else "rewrite"
            )
            result.iterations.append(iteration_result)
            
            logger.info(
                f"迭代 {iteration} 结果: 找到 {len(docs)} 文档, "
                f"新增 {new_doc_count}, 平均相关度 {avg_relevance:.3f}, "
                f"高相关 {high_rel_count}"
            )
            
            # 评估是否需要继续迭代
            should_continue, next_query = self._evaluate_and_decide(
                query=current_query,
                docs=docs,
                avg_relevance=avg_relevance,
                high_rel_count=high_rel_count,
                iteration=iteration,
                context={"docs": docs}
            )
            
            if not should_continue:
                logger.info(f"迭代终止条件满足，停止检索")
                break
            
            current_query = next_query
        
        # 合并和排序结果
        result.all_docs = list(all_docs_dict.values())
        result.merged_docs = self._merge_and_rerank(
            result.all_docs,
            query,
            top_k
        )
        result.final_query = current_query
        result.total_iterations = len(result.iterations)
        result.final_avg_relevance = self._calc_avg_relevance(result.merged_docs)
        
        # 计算召回率提升
        if initial_doc_count > 0:
            total_count = len(result.merged_docs)
            result.recall_improvement = (
                (total_count - initial_doc_count) / initial_doc_count * 100
            )
        
        logger.info(
            f"迭代检索完成: 总文档 {len(result.merged_docs)}, "
            f"迭代 {result.total_iterations} 次, "
            f"召回率提升 {result.recall_improvement:.1f}%"
        )
        
        return result
    
    def _evaluate_and_decide(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        avg_relevance: float,
        high_rel_count: int,
        iteration: int,
        context: Dict[str, Any]
    ) -> Tuple[bool, str]:
        """
        评估检索结果并决定是否继续迭代
        
        Returns:
            (是否继续, 下一查询)
        """
        # 终止条件1: 文档数量不足
        if len(docs) < self.min_docs_threshold:
            if iteration < self.max_iterations:
                # 尝试改写查询
                next_query = self._generate_fallback_query(query)
                return True, next_query
            return False, query
        
        # 终止条件2: 相关性足够高
        if avg_relevance >= 0.7 and high_rel_count >= 10:
            return False, query
        
        # 终止条件3: 达到最大迭代次数
        if iteration >= self.max_iterations:
            return False, query
        
        # 终止条件4: 新文档数为0（没有新发现）
        if context.get("docs") and self._get_new_docs(docs, {}).count == 0:
            return False, query
        
        # 需要继续迭代，选择改写策略
        if iteration == 1:
            # 第一次迭代：使用同义词扩展
            rewrite_strategy = RewriteStrategy.SYNONYM
        elif iteration == 2:
            # 第二次迭代：使用上位概念扩展
            rewrite_strategy = RewriteStrategy.HYPERNYM
        else:
            # 后续迭代：使用反馈改写
            rewrite_strategy = RewriteStrategy.FEEDBACK
        
        rewritten_queries = self.rewriter.rewrite(query, rewrite_strategy, context)
        
        if rewritten_queries and len(rewritten_queries) > 1:
            next_query = rewritten_queries[1]  # 使用改写后的查询
        else:
            next_query = rewritten_queries[0] if rewritten_queries else query
        
        return True, next_query
    
    def _generate_fallback_query(self, query: str) -> str:
        """当文档不足时生成备选查询"""
        # 简化查询，去除复杂约束
        simplified = re.sub(r'[^\w\s\u4e00-\u9fa5]', ' ', query)
        words = simplified.split()
        
        if len(words) > 3:
            # 取前三个词
            return " ".join(words[:3])
        
        return query
    
    def _calc_avg_relevance(self, docs: List[Dict[str, Any]]) -> float:
        """计算平均相关性"""
        if not docs:
            return 0.0
        
        relevances = [doc.get("relevance", 0) for doc in docs]
        return sum(relevances) / len(relevances) if relevances else 0.0
    
    def _count_high_relevance(self, docs: List[Dict[str, Any]], threshold: float = 0.5) -> int:
        """统计高相关性文档数量"""
        return sum(1 for doc in docs if doc.get("relevance", 0) >= threshold)
    
    def _get_new_docs(
        self,
        docs: List[Dict[str, Any]],
        existing_docs: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """获取新文档"""
        new_docs = []
        for doc in docs:
            doc_id = doc.get("id", str(id(doc)))
            if doc_id not in existing_docs:
                new_docs.append(doc)
        return new_docs
    
    def _merge_and_rerank(
        self,
        docs: List[Dict[str, Any]],
        query: str,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        合并多轮检索结果并重新排序
        
        - 按相关性排序
        - 考虑来源迭代轮次（新发现的文档加分）
        - 去重
        """
        if not docs:
            return []
        
        # 计算综合分数
        for doc in docs:
            relevance = doc.get("relevance", 0)
            iteration = doc.get("iteration_source", 1)
            
            # 新发现的文档加分
            iteration_bonus = (self.max_iterations - iteration + 1) * 0.05
            
            doc["final_score"] = relevance + iteration_bonus
        
        # 按综合分数排序
        sorted_docs = sorted(docs, key=lambda x: x.get("final_score", 0), reverse=True)
        
        # 去重（基于id）
        seen_ids = set()
        unique_docs = []
        for doc in sorted_docs:
            doc_id = doc.get("id", str(id(doc)))
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_docs.append(doc)
        
        return unique_docs[:top_k]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取迭代检索统计信息"""
        return {
            "max_iterations": self.max_iterations,
            "min_relevance_threshold": self.min_relevance_threshold,
            "min_docs_threshold": self.min_docs_threshold,
            "available_strategies": [s.value for s in RewriteStrategy]
        }
