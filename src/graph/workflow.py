"""
LangGraph工作流 - 智能专利检索工作流（带动态路由和多级缓存）

支持：
- 动态工作流路由（根据查询复杂度选择最优路径）
- 多级缓存（内存LRU + Redis + 磁盘持久化）
- 超时熔断机制
- 节点超时控制
- 迭代检索（提升召回率）
- 增强幻觉检测（事实/数值/引用/逻辑校验）

查询复杂度分类：
- 简单查询：长度<10词，单实体，无对比需求 -> 延迟目标<300ms
- 中等查询：多实体，有约束条件 -> 延迟目标<800ms  
- 复杂查询：对比分析，多领域，深度推理 -> 延迟目标<2000ms
"""
import logging
import time
import threading
from enum import Enum
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from functools import wraps

from src.core.config import Config

logger = logging.getLogger(__name__)


class QueryComplexity(Enum):
    """查询复杂度等级"""
    SIMPLE = "simple"      # 简单查询
    MEDIUM = "medium"      # 中等查询
    COMPLEX = "complex"    # 复杂查询


class WorkflowPath(Enum):
    """工作流路径"""
    SIMPLE = "simple"           # query_analysis → simple_search → return
    MEDIUM = "medium"            # query_analysis → hybrid_retrieval → rerank → generate
    COMPLEX = "complex"          # query_analysis → ipc_routing → hybrid_retrieval → rerank → relevance_check → generate → hallucination_check
    ITERATIVE = "iterative"      # 迭代检索路径（支持多轮查询改写）


@dataclass
class GraphState:
    """工作流状态"""
    query: str = ""
    domain: Optional[str] = None
    ipc_classes: List[str] = field(default_factory=list)
    top_k: int = 50
    
    # 复杂度评估结果
    complexity: QueryComplexity = QueryComplexity.MEDIUM
    workflow_path: WorkflowPath = WorkflowPath.MEDIUM
    
    # 增强查询分析结果
    analyzed_query: Dict[str, Any] = None
    
    # 增强查询理解结果
    query_intent: Optional[str] = None
    query_entities: List[Dict[str, Any]] = field(default_factory=list)
    query_constraints: Dict[str, Any] = field(default_factory=dict)
    expanded_query: str = ""
    
    # 迭代检索相关
    iterative_result: Any = None
    iterative_iterations: int = 0
    iterative_recall_improvement: float = 0.0
    
    # 中间结果
    retrieved_docs: List[Dict[str, Any]] = None
    reranked_docs: List[Dict[str, Any]] = None
    checked_docs: List[Dict[str, Any]] = None
    
    # 幻觉检测相关
    hallucination_report: Any = None
    hallucination_detected: bool = False
    
    # 最终结果
    patents: List[Dict[str, Any]] = None
    answer: str = ""
    total_found: int = 0
    answer_quality_score: float = 1.0
    
    # 性能指标
    timings: Dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    cache_level: str = ""
    llm_time: float = 0.0
    
    # 错误处理
    retry_count: int = 0
    error: Optional[str] = None
    degraded: bool = False  # 是否降级执行
    
    # 超时标记
    timeout_occurred: bool = False


def timeout_handler(seconds: float):
    """超时处理装饰器"""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            state = args[1] if len(args) > 1 else None
            result = [None]
            exception = [None]
            
            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    exception[0] = e
            
            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()
            thread.join(seconds)
            
            if thread.is_alive():
                logger.warning(f"节点 {func.__name__} 执行超时 ({seconds}s)")
                if state and isinstance(state, GraphState):
                    state.timeout_occurred = True
                return args[1] if len(args) > 1 else None
            
            if exception[0]:
                raise exception[0]
            
            return result[0]
        return wrapper
    return decorator


class QueryComplexityAnalyzer:
    """查询复杂度分析器"""
    
    # 简单查询关键词
    SIMPLE_KEYWORDS = ["专利", "技术", "方法", "材料"]
    
    # 复杂查询关键词
    COMPLEX_KEYWORDS = [
        "对比", "比较", "差异", "优劣", "分析", "趋势",
        "侵权", "风险", "布局", "竞争对手", "竞品",
        "空白", "机会", "突破", "创新点"
    ]
    
    # 多实体关键词
    MULTI_ENTITY_KEYWORDS = [
        "和", "与", "及", "、", "或者", "还是",
        "区别", "哪个", "哪些"
    ]
    
    # 时间范围关键词
    TIME_KEYWORDS = ["最新", "最近", "近五年", "近三年", "2020", "2021", "2022", "2023", "2024"]
    
    @classmethod
    def analyze(cls, query: str, entities: List[Dict] = None) -> QueryComplexity:
        """
        分析查询复杂度
        
        评估因素：
        1. 查询长度
        2. 实体数量
        3. 意图类型
        4. 是否需要对比
        5. 时间范围
        """
        score = 0
        
        # 1. 查询长度评分
        words = len(query)
        if words < 10:
            score -= 1
        elif words > 30:
            score += 1
        
        # 2. 实体数量评分
        entity_count = len(entities) if entities else 0
        if entity_count >= 3:
            score += 2
        elif entity_count >= 2:
            score += 1
        
        # 3. 意图类型评分（从查询推断）
        query_lower = query.lower()
        for kw in cls.COMPLEX_KEYWORDS:
            if kw in query_lower:
                score += 1
                break
        
        # 4. 多实体指示词
        for kw in cls.MULTI_ENTITY_KEYWORDS:
            if kw in query:
                score += 1
                break
        
        # 5. 时间范围指示
        for kw in cls.TIME_KEYWORDS:
            if kw in query:
                score += 0.5
                break
        
        # 6. 领域复杂度
        if entities:
            entity_types = set(e.get("type", "") for e in entities)
            if len(entity_types) >= 3:
                score += 1
        
        # 根据评分判断复杂度
        if score <= 0:
            return QueryComplexity.SIMPLE
        elif score <= 3:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.COMPLEX
    
    @classmethod
    def get_workflow_path(cls, complexity: QueryComplexity, enable_iterative: bool = False) -> WorkflowPath:
        """根据复杂度和配置选择工作流路径"""
        # 复杂查询且启用迭代检索时使用迭代路径
        if enable_iterative and complexity == QueryComplexity.COMPLEX:
            return WorkflowPath.ITERATIVE
        
        mapping = {
            QueryComplexity.SIMPLE: WorkflowPath.SIMPLE,
            QueryComplexity.MEDIUM: WorkflowPath.MEDIUM,
            QueryComplexity.COMPLEX: WorkflowPath.COMPLEX
        }
        return mapping.get(complexity, WorkflowPath.MEDIUM)


@dataclass
class NodeTimeout:
    """节点超时配置"""
    simple: float = 0.3      # 简单路径: 300ms
    medium: float = 0.8     # 中等路径: 800ms
    complex: float = 2.0    # 复杂路径: 2000ms
    iterative: float = 3.0  # 迭代路径: 3000ms


class PatentRAGGraph:
    """专利检索RAG工作流（动态路由版，支持迭代检索和幻觉检测）"""
    
    # 各路径的延迟目标（秒）
    LATENCY_TARGETS = {
        WorkflowPath.SIMPLE: 0.3,
        WorkflowPath.MEDIUM: 0.8,
        WorkflowPath.COMPLEX: 2.0,
        WorkflowPath.ITERATIVE: 3.0
    }
    
    def __init__(self, config: Config, retriever, reranker, cache=None):
        self.config = config
        self.retriever = retriever
        self.reranker = reranker
        self.cache = cache
        
        # 初始化增强查询理解引擎
        self._init_query_understanding()
        
        # 初始化LLM
        self._init_llm()
        
        # 初始化迭代检索器
        self._init_iterative_retriever()
        
        # 初始化幻觉检测器
        self._init_hallucination_detector()
        
        # 初始化记忆管理器（可选功能）
        self._init_memory_manager()
        
        # 节点超时配置
        self._node_timeouts = NodeTimeout()
        
        logger.info("动态路由工作流初始化完成（支持迭代检索和幻觉检测）")
    
    def _init_iterative_retriever(self):
        """初始化迭代检索器"""
        try:
            from src.retrieval.iterative_retriever import IterativeRetriever
            
            self.iterative_retriever = IterativeRetriever(
                base_retriever=self.retriever,
                config=self.config,
                llm=self.llm
            )
            logger.info("迭代检索器初始化完成")
            
        except Exception as e:
            logger.warning(f"迭代检索器初始化失败: {e}，迭代检索功能不可用")
            self.iterative_retriever = None
    
    def _init_hallucination_detector(self):
        """初始化幻觉检测器"""
        try:
            from src.validation.hallucination_detector import HallucinationDetector, DegradationHandler
            
            self.hallucination_detector = HallucinationDetector(self.config, self.llm)
            self.degradation_handler = DegradationHandler(self.config)
            logger.info("幻觉检测器初始化完成")
            
        except Exception as e:
            logger.warning(f"幻觉检测器初始化失败: {e}，幻觉检测功能不可用")
            self.hallucination_detector = None
            self.degradation_handler = None
    
    def _init_memory_manager(self):
        """初始化记忆管理器（可选功能）"""
        try:
            from src.memory.manager import MemoryManager
            
            self.memory = MemoryManager(self.config)
            
            if self.memory.is_available:
                logger.info("记忆管理器初始化完成")
            else:
                logger.info("记忆功能未启用")
                
        except Exception as e:
            logger.warning(f"记忆管理器初始化失败: {e}，记忆功能不可用")
            self.memory = None
    
    def _init_query_understanding(self):
        """初始化增强查询理解引擎"""
        try:
            from src.query.understanding import QueryUnderstandingEngine
            
            domain = self.config.domains.get("default")
            domain_config = {}
            
            if domain:
                domain_config = {
                    "name": domain.name,
                    "keywords": domain.keywords,
                    "ipc_classes": domain.ipc_classes,
                    "synonyms": domain.synonyms,
                    "formula_patterns": domain.formula_patterns,
                    "term_weights": domain.term_weights
                }
            
            self.query_engine = QueryUnderstandingEngine(domain_config)
            logger.info("增强查询理解引擎初始化完成")
            
        except Exception as e:
            logger.warning(f"增强查询理解引擎初始化失败: {e}，使用基础功能")
            self.query_engine = None
    
    def _init_llm(self):
        """初始化LLM"""
        try:
            if self.config.llm.provider == "openai":
                from langchain_openai import ChatOpenAI
                
                self.llm = ChatOpenAI(
                    model=self.config.llm.model,
                    temperature=self.config.llm.temperature,
                    max_tokens=self.config.llm.max_tokens,
                    api_key=self.config.llm.api_key
                )
            elif self.config.llm.provider == "dashscope":
                from langchain_community.llms import Tongyi
                
                self.llm = Tongyi(
                    model_name=self.config.llm.model,
                    temperature=self.config.llm.temperature
                )
            else:
                self.llm = None
                logger.warning("未配置LLM，将跳过答案生成步骤")
                
        except Exception as e:
            logger.error(f"LLM初始化失败: {e}")
            self.llm = None
    
    def _generate_cache_key(self, params: Dict[str, Any]) -> str:
        """生成缓存键"""
        try:
            from src.cache.multi_level_cache import MultiLevelCache
            return MultiLevelCache.generate_cache_key(
                query=params.get("query", ""),
                domain=params.get("domain"),
                filters=params.get("filters"),
                top_k=params.get("top_k", 50)
            )
        except ImportError:
            # 降级：使用简单哈希
            import hashlib
            key_str = f"{params.get('query', '')}|{params.get('domain', '')}"
            return hashlib.md5(key_str.encode()).hexdigest()[:32]
    
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        运行工作流（动态路由）
        
        Args:
            params: 检索参数
            
        Returns:
            工作流结果
        """
        start_time = time.time()
        
        # 1. 初始化状态
        state = GraphState(
            query=params.get("query", ""),
            domain=params.get("domain"),
            ipc_classes=params.get("ipc_classes"),
            top_k=params.get("top_k", self.config.retrieval.top_k)
        )
        
        # 2. 检查缓存
        if self.cache and params.get("use_cache", True):
            cache_key = self._generate_cache_key(params)
            cached_result, hit_level = self.cache.get(cache_key)
            
            if cached_result:
                cached_result["cache_hit"] = True
                cached_result["cache_level"] = hit_level
                cached_result["total_time"] = time.time() - start_time
                logger.info(f"缓存命中 ({hit_level})，跳过工作流执行")
                return cached_result
        
        # 3. 检查记忆（跨会话智能推荐）
        user_id = params.get("user_id")
        memory_hit = False
        
        if self.memory and self.memory.is_available and user_id:
            try:
                similar_results = self.memory.recall_similar(
                    user_id=user_id,
                    query=params.get("query", ""),
                    top_k=1,
                    min_similarity=getattr(self.config.memory, 'similarity_threshold', 0.9)
                )
                
                if similar_results and similar_results[0]["similarity"] > 0.9:
                    # 找到高相似度的历史结果，直接返回
                    cached_result = similar_results[0]["result"].copy()
                    cached_result["cache_hit"] = True
                    cached_result["cache_level"] = "memory"
                    cached_result["total_time"] = time.time() - start_time
                    cached_result["memory_similarity"] = similar_results[0]["similarity"]
                    logger.info(
                        f"记忆命中 (相似度={similar_results[0]['similarity']:.2f})，"
                        f"跳过工作流执行"
                    )
                    return cached_result
            except Exception as e:
                logger.warning(f"记忆查询失败: {e}")
        
        # 4. 执行动态工作流
        try:
            self._execute_workflow(state, params)
        except Exception as e:
            logger.error(f"工作流执行失败: {e}", exc_info=True)
            state.error = str(e)
        
        # 4. 记录总耗时
        total_time = time.time() - start_time
        state.timings["total"] = total_time
        
        # 5. 构建结果
        result = {
            "query": state.query,
            "answer": state.answer,
            "patents": state.patents or [],
            "total_found": state.total_found,
            "llm_time": state.llm_time,
            "timings": state.timings,
            "complexity": state.complexity.value,
            "workflow_path": state.workflow_path.value,
            "cache_hit": state.cache_hit,
            "error": state.error,
            "total_time": total_time,
            "timeout_occurred": state.timeout_occurred,
            # 迭代检索结果
            "iterative_iterations": state.iterative_iterations,
            "iterative_recall_improvement": state.iterative_recall_improvement,
            # 幻觉检测结果
            "hallucination_detected": state.hallucination_detected,
            "answer_quality_score": state.answer_quality_score,
        }
        
        # 6. 写入缓存
        if self.cache and state.patents and not state.error:
            if self.cache:
                self.cache.set(cache_key, result)
        
        # 7. 记住这次查询（跨会话记忆）
        if self.memory and self.memory.is_available and user_id and state.patents and not state.error:
            try:
                metadata = {
                    "domain": state.domain,
                    "complexity": state.complexity.value,
                    "workflow_path": state.workflow_path.value,
                }
                self.memory.remember_query(user_id, params.get("query", ""), result, metadata)
            except Exception as e:
                logger.warning(f"记忆保存失败: {e}")
        
        # 8. 检查延迟目标
        target = self.LATENCY_TARGETS.get(state.workflow_path, 1.0)
        if total_time > target * 1.5:
            logger.warning(
                f"延迟超出目标: {total_time:.2f}s > {target:.2f}s (目标), "
                f"路径={state.workflow_path.value}"
            )
        
        return result
    
    def _execute_workflow(self, state: GraphState, params: Dict[str, Any]) -> None:
        """根据复杂度执行工作流"""
        
        # ========== 步骤1: 查询分析 + 复杂度评估 ==========
        enable_iterative = params.get("enable_iterative", 
            getattr(self.config.graph, 'enable_iterative_retrieval', True))
        state = self._analyze_and_classify(state, enable_iterative=enable_iterative)
        
        logger.info(
            f"工作流开始: 查询='{state.query[:30]}...', "
            f"复杂度={state.complexity.value}, "
            f"路径={state.workflow_path.value}"
        )
        
        # ========== 简单路径 ==========
        if state.workflow_path == WorkflowPath.SIMPLE:
            self._execute_simple_path(state, params)
            return
        
        # ========== 中等路径 ==========
        if state.workflow_path == WorkflowPath.MEDIUM:
            self._execute_medium_path(state, params)
            return
        
        # ========== 复杂路径 ==========
        if state.workflow_path == WorkflowPath.COMPLEX:
            self._execute_complex_path(state, params)
            return
        
        # ========== 迭代路径 ==========
        if state.workflow_path == WorkflowPath.ITERATIVE:
            self._execute_iterative_path(state, params)
            return
    
    def _analyze_and_classify(self, state: GraphState, enable_iterative: bool = False) -> GraphState:
        """分析查询并分类"""
        node_start = time.time()
        
        # 查询分析
        state = self._analyze_query(state)
        
        # 复杂度评估
        state.complexity = QueryComplexityAnalyzer.analyze(
            state.query,
            state.query_entities
        )
        
        # 选择工作流路径
        state.workflow_path = QueryComplexityAnalyzer.get_workflow_path(
            state.complexity, 
            enable_iterative=enable_iterative
        )
        
        state.timings["query_analysis"] = time.time() - node_start
        
        return state
    
    def _execute_iterative_path(self, state: GraphState, params: Dict[str, Any]) -> None:
        """迭代路径: query_analysis → iterative_retrieval → rerank → generate → hallucination_check
        
        迭代检索流程：
        1. 初始检索 → 评估结果质量
        2. 查询改写 → 再次检索
        3. 结果合并 → 去重排序
        4. 生成答案 → 幻觉检测
        """
        # ========== 迭代检索 ==========
        if self.iterative_retriever and params.get("use_iterative", True):
            node_start = time.time()
            state = self._iterative_retrieve(state)
            state.timings["iterative_retrieve"] = time.time() - node_start
            
            if state.timeout_occurred:
                state.degraded = True
                state = self._generate_answer(state)
                return
            
            logger.info(
                f"迭代检索完成: {state.iterative_iterations} 次迭代, "
                f"召回率提升 {state.iterative_recall_improvement:.1f}%"
            )
        else:
            # 回退到普通混合检索
            node_start = time.time()
            state = self._hybrid_retrieve(state)
            state.timings["hybrid_retrieve"] = time.time() - node_start
        
        # ========== 重排序 ==========
        if params.get("use_rerank", True) and self.reranker:
            node_start = time.time()
            state = self._rerank(state)
            state.timings["rerank"] = time.time() - node_start
            
            if state.timeout_occurred:
                state.degraded = True
                state.answer = self._generate_summary(state.retrieved_docs or [])
                state.patents = (state.retrieved_docs or [])[:10]
                return
        
        # ========== 生成答案 ==========
        node_start = time.time()
        state = self._generate_answer(state)
        state.timings["generate"] = time.time() - node_start
        
        # ========== 幻觉检测 ==========
        if params.get("check_hallucination", True):
            node_start = time.time()
            state = self._check_hallucination_enhanced(state)
            state.timings["hallucination_check"] = time.time() - node_start
            
            # 根据检测结果决定是否需要重新生成
            if state.hallucination_detected:
                should_regen, reason = self._should_regenerate(state)
                if should_regen:
                    logger.warning(f"检测到幻觉 ({reason})，重新生成答案...")
                    state = self._generate_answer(state)
                    # 重新检测
                    state = self._check_hallucination_enhanced(state)
    
    def _execute_simple_path(self, state: GraphState, params: Dict[str, Any]) -> None:
        """简单路径: query_analysis → simple_search → return"""
        
        # 简单检索
        node_start = time.time()
        state = self._simple_retrieve(state)
        state.timings["simple_retrieve"] = time.time() - node_start
        
        # 直接返回结果
        state.answer = self._generate_summary(state.retrieved_docs or [])
        state.patents = (state.retrieved_docs or [])[:5]
        state.total_found = len(state.retrieved_docs or [])
    
    def _execute_medium_path(self, state: GraphState, params: Dict[str, Any]) -> None:
        """中等路径: query_analysis → hybrid_retrieval → rerank → generate"""
        
        # 混合检索
        node_start = time.time()
        state = self._hybrid_retrieve(state)
        state.timings["hybrid_retrieve"] = time.time() - node_start
        
        if state.timeout_occurred:
            state.degraded = True
            state.answer = self._generate_summary(state.retrieved_docs or [])
            state.patents = (state.retrieved_docs or [])[:10]
            return
        
        # 重排序
        if params.get("use_rerank", True) and self.reranker:
            node_start = time.time()
            state = self._rerank(state)
            state.timings["rerank"] = time.time() - node_start
            
            if state.timeout_occurred:
                state.degraded = True
                state.answer = self._generate_summary(state.retrieved_docs or [])
                state.patents = (state.retrieved_docs or [])[:10]
                return
        
        # 生成答案
        node_start = time.time()
        state = self._generate_answer(state)
        state.timings["generate"] = time.time() - node_start
    
    def _execute_complex_path(self, state: GraphState, params: Dict[str, Any]) -> None:
        """复杂路径: query_analysis → ipc_routing → hybrid_retrieval → rerank → relevance_check → generate → hallucination_check"""
        
        # IPC路由
        node_start = time.time()
        state = self._ipc_routing(state)
        state.timings["ipc_routing"] = time.time() - node_start
        
        # 混合检索
        node_start = time.time()
        state = self._hybrid_retrieve(state)
        state.timings["hybrid_retrieve"] = time.time() - node_start
        
        if state.timeout_occurred:
            state.degraded = True
            state = self._generate_answer(state)
            return
        
        # 重排序
        if params.get("use_rerank", True) and self.reranker:
            node_start = time.time()
            state = self._rerank(state)
            state.timings["rerank"] = time.time() - node_start
            
            if state.timeout_occurred:
                state.degraded = True
                state = self._generate_answer(state)
                return
        
        # 相关性校验
        if params.get("check_relevance", True):
            node_start = time.time()
            state = self._check_relevance(state)
            state.timings["relevance_check"] = time.time() - node_start
            
            if state.timeout_occurred:
                state.degraded = True
        
        # 生成答案
        node_start = time.time()
        state = self._generate_answer(state)
        state.timings["generate"] = time.time() - node_start
        
        # 幻觉检测
        if params.get("check_hallucination", True):
            node_start = time.time()
            state = self._check_hallucination(state)
            state.timings["hallucination_check"] = time.time() - node_start
    
    def _analyze_query(self, state: GraphState) -> GraphState:
        """查询分析 - 支持增强的查询理解"""
        logger.info(f"分析查询: {state.query}")
        
        if self.query_engine:
            try:
                analysis = self.query_engine.analyze(state.query)
                
                state.analyzed_query = analysis.to_dict()
                state.query_intent = analysis.intent.value
                state.query_entities = [
                    {
                        "text": e.text,
                        "type": e.entity_type.value,
                        "synonyms": e.synonyms,
                        "confidence": e.confidence
                    }
                    for e in analysis.entities
                ]
                state.query_constraints = {
                    "time_range": analysis.constraints.time_range,
                    "regions": analysis.constraints.regions,
                    "applicants": analysis.constraints.applicants,
                    "patent_type": analysis.constraints.patent_type
                }
                state.expanded_query = analysis.expanded_query
                
                if not state.ipc_classes and analysis.predicted_ipc:
                    state.ipc_classes = analysis.predicted_ipc[:5]
                
                if not state.domain and analysis.domain:
                    state.domain = analysis.domain
                
                logger.info(
                    f"增强查询分析完成: 意图={analysis.intent.value}, "
                    f"实体数={len(analysis.entities)}, "
                    f"IPC={state.ipc_classes[:3] if state.ipc_classes else 'None'}"
                )
                
                return state
                
            except Exception as e:
                logger.warning(f"增强查询分析失败: {e}，使用基础分析")
        
        # 基础查询分析
        analyzed = {
            "original_query": state.query,
            "keywords": self._extract_keywords(state.query),
            "domain": state.domain or self._detect_domain(state.query),
            "predicted_ipc": self._predict_ipc(state.query)
        }
        
        state.analyzed_query = analyzed
        
        if not state.ipc_classes and analyzed["predicted_ipc"]:
            state.ipc_classes = analyzed["predicted_ipc"]
        
        logger.info(f"查询分析完成: 领域={analyzed['domain']}, IPC={state.ipc_classes}")
        
        return state
    
    def _ipc_routing(self, state: GraphState) -> GraphState:
        """IPC路由 - 根据预测的IPC分类优化检索"""
        if not state.ipc_classes:
            state.ipc_classes = self._predict_ipc(state.query)
        
        logger.info(f"IPC路由: {state.ipc_classes}")
        return state
    
    def _simple_retrieve(self, state: GraphState) -> GraphState:
        """简单检索"""
        logger.info("执行简单检索...")
        
        docs = self.retriever.search(
            query=state.query,
            top_k=10,  # 简单查询只取Top10
            filters=None
        )
        
        state.retrieved_docs = docs
        state.total_found = len(docs)
        
        logger.info(f"简单检索完成，找到 {len(docs)} 个文档")
        
        return state
    
    def _hybrid_retrieve(self, state: GraphState) -> GraphState:
        """混合检索"""
        logger.info("执行混合检索...")
        
        filters = {}
        if state.ipc_classes:
            filters["ipc_classes"] = state.ipc_classes
        
        docs = self.retriever.search(
            query=state.query,
            top_k=state.top_k,
            filters=filters if filters else None
        )
        
        state.retrieved_docs = docs
        state.total_found = len(docs)
        
        logger.info(f"混合检索完成，找到 {len(docs)} 个文档")
        
        return state
    
    def _rerank(self, state: GraphState) -> GraphState:
        """重排序"""
        if not state.retrieved_docs:
            return state
        
        logger.info("执行重排序...")
        
        reranked = self.reranker.rerank(
            query=state.query,
            documents=state.retrieved_docs,
            top_n=self.config.reranker.top_n
        )
        
        state.reranked_docs = reranked
        
        logger.info(f"重排序完成，保留 {len(reranked)} 个文档")
        
        return state
    
    def _check_relevance(self, state: GraphState) -> GraphState:
        """相关性校验"""
        docs = state.reranked_docs or state.retrieved_docs
        
        if not docs or not self.llm:
            state.checked_docs = docs
            return state
        
        logger.info("执行相关性校验...")
        
        threshold = self.config.graph.relevance_threshold
        
        checked = []
        for doc in docs:
            if doc.get("relevance", 0) >= threshold:
                checked.append(doc)
        
        if len(checked) < 3 and state.retry_count < self.config.graph.max_retries:
            logger.warning(f"相关文档不足 ({len(checked)}), 尝试重试...")
            state.retry_count += 1
            state.top_k = min(state.top_k * 2, 200)
            return self._hybrid_retrieve(state)
        
        state.checked_docs = checked or docs[:10]
        
        logger.info(f"相关性校验完成，保留 {len(state.checked_docs)} 个文档")
        
        return state
    
    def _generate_answer(self, state: GraphState) -> GraphState:
        """生成答案"""
        docs = state.checked_docs or state.reranked_docs or state.retrieved_docs
        
        if not docs:
            state.answer = "未找到相关专利。"
            state.patents = []
            return state
        
        if not self.llm:
            state.answer = self._generate_summary(docs)
            state.patents = docs[:10]
            return state
        
        logger.info("生成答案...")
        
        llm_start = time.time()
        
        contexts = []
        for i, doc in enumerate(docs[:10], 1):
            contexts.append(
                f"[{i}] 专利号: {doc.get('id', '')}\n"
                f"标题: {doc.get('title', '')}\n"
                f"摘要: {doc.get('snippet', '')}\n"
            )
        
        context_str = "\n".join(contexts)
        
        prompt = f"""根据以下专利文档，回答用户问题。请准确引用专利编号。

用户问题: {state.query}

相关专利:
{context_str}

请给出详细、准确的回答，并标注引用的专利来源。"""
        
        try:
            response = self.llm.invoke(prompt)
            state.answer = response.content if hasattr(response, 'content') else str(response)
            state.llm_time = time.time() - llm_start
        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            state.answer = self._generate_summary(docs)
        
        state.patents = docs[:10]
        
        logger.info(f"答案生成完成，耗时 {state.llm_time:.2f}s")
        
        return state
    
    def _iterative_retrieve(self, state: GraphState) -> GraphState:
        """执行迭代检索"""
        if not self.iterative_retriever:
            return self._hybrid_retrieve(state)
        
        logger.info("执行迭代检索...")
        
        # 构建过滤条件
        filters = {}
        if state.ipc_classes:
            filters["ipc_classes"] = state.ipc_classes
        
        # 执行迭代检索
        iterative_result = self.iterative_retriever.search(
            query=state.query,
            top_k=state.top_k,
            filters=filters if filters else None,
            enable_iteration=True
        )
        
        # 更新状态
        state.iterative_result = iterative_result
        state.retrieved_docs = iterative_result.merged_docs
        state.total_found = len(iterative_result.merged_docs)
        state.iterative_iterations = iterative_result.total_iterations
        state.iterative_recall_improvement = iterative_result.recall_improvement
        
        logger.info(
            f"迭代检索完成: {iterative_result.total_iterations} 次迭代, "
            f"找到 {len(iterative_result.merged_docs)} 个文档, "
            f"召回率提升 {iterative_result.recall_improvement:.1f}%"
        )
        
        return state
    
    def _check_hallucination_enhanced(self, state: GraphState) -> GraphState:
        """增强幻觉检测"""
        if not state.answer:
            return state
        
        # 如果没有配置幻觉检测器，使用基础版本
        if not self.hallucination_detector:
            return self._check_hallucination(state)
        
        logger.info("执行增强幻觉检测...")
        
        docs = state.checked_docs or state.reranked_docs or state.retrieved_docs
        
        # 执行幻觉检测
        report = self.hallucination_detector.detect(
            answer=state.answer,
            source_docs=docs or [],
            query=state.query
        )
        
        # 更新状态
        state.hallucination_report = report
        state.hallucination_detected = report.has_hallucinations
        state.answer_quality_score = report.overall_quality_score
        
        if report.has_hallucinations:
            logger.warning(
                f"检测到 {len(report.hallucinations)} 个潜在幻觉, "
                f"质量评分: {report.overall_quality_score:.3f}"
            )
            
            # 记录各类问题
            for h in report.hallucinations[:3]:  # 只记录前3个
                logger.info(
                    f"  - [{h.hallucination_type.value}] {h.description[:50]}..."
                )
        else:
            logger.info("幻觉检测通过，未发现问题")
        
        return state
    
    def _should_regenerate(self, state: GraphState) -> Tuple[bool, str]:
        """判断是否需要重新生成答案"""
        if not state.hallucination_report or not self.degradation_handler:
            return False, ""
        
        return self.degradation_handler.should_regenerate(state.hallucination_report)
    
    def _check_hallucination(self, state: GraphState) -> GraphState:
        """基础幻觉检测（保留兼容性）"""
        if not state.answer or not self.llm:
            return state
        
        logger.info("执行基础幻觉检测...")
        
        patent_ids = {doc.get("id", "") for doc in state.patents}
        
        # 简单的引用验证
        cited_patents = set()
        import re
        for match in re.finditer(r'CN\d+', state.answer):
            cited_patents.add(match.group())
        
        invalid_citations = cited_patents - patent_ids
        if invalid_citations:
            logger.warning(f"发现无效引用: {invalid_citations}")
        
        logger.info("幻觉检测完成")
        
        return state
    
    def _extract_keywords(self, query: str) -> List[str]:
        """提取关键词"""
        import re
        
        stopwords = set(['的', '了', '在', '是', '和', '与', '或', '等', '及', '一种', '最新'])
        
        try:
            import jieba

            for term in (
                "磷酸铁锂", "三元材料", "固态电解质", "钙钛矿", "石墨烯",
                "碳纳米管", "量子点", "基因编辑", "融合蛋白", "抗体",
            ):
                jieba.add_word(term)
            words = [w.strip() for w in jieba.lcut(query) if w.strip()]
        except Exception:
            words = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z]+|\d+', query)
            expanded: List[str] = []
            for word in words:
                if re.fullmatch(r'[\u4e00-\u9fa5]{3,}', word):
                    expanded.extend(word[i:i + 2] for i in range(len(word) - 1))
                else:
                    expanded.append(word)
            words = expanded

        keywords = [w for w in words if w not in stopwords and len(w) > 1]
        return list(dict.fromkeys(keywords))
    
    def _detect_domain(self, query: str) -> Optional[str]:
        """检测领域"""
        domain_keywords = {
            "new_energy": ["电池", "锂电", "光伏", "风电", "氢能", "储能"],
            "new_material": ["纳米", "石墨烯", "复合材料", "半导体材料"],
            "biomed": ["基因", "蛋白质", "抗体", "疫苗", "药物", "CRISPR"]
        }
        
        for domain, keywords in domain_keywords.items():
            if any(kw in query for kw in keywords):
                return domain
        
        return None
    
    def _predict_ipc(self, query: str) -> List[str]:
        """预测IPC分类"""
        ipc_mapping = {
            "电池": ["H01M"],
            "锂电": ["H01M"],
            "光伏": ["H02S"],
            "风电": ["F03D"],
            "基因": ["C12N"],
            "蛋白质": ["C12N"],
            "抗体": ["C12N", "A61K"],
            "疫苗": ["A61K39"]
        }
        
        ipc_classes = []
        for keyword, ipc_list in ipc_mapping.items():
            if keyword in query:
                ipc_classes.extend(ipc_list)
        
        return list(set(ipc_classes)) if ipc_classes else None
    
    def _generate_summary(self, docs: List[Dict[str, Any]]) -> str:
        """生成简单摘要"""
        if not docs:
            return "未找到相关专利。"
        
        summary = f"找到 {len(docs)} 个相关专利：\n\n"
        
        for i, doc in enumerate(docs[:5], 1):
            summary += f"{i}. {doc.get('title', '无标题')}\n"
            summary += f"   专利号: {doc.get('id', '')}\n"
            summary += f"   相关度: {doc.get('relevance', 0):.2f}\n\n"
        
        return summary
    
    def get_stats(self) -> Dict[str, Any]:
        """获取工作流统计"""
        stats = {
            "node_timeouts": self._node_timeouts,
            "latency_targets": {k.value: v for k, v in self.LATENCY_TARGETS.items()}
        }
        
        if self.cache:
            stats["cache"] = self.cache.get_stats()
        
        return stats
