"""
查询理解模块

提供增强的专利查询理解能力，包括：
- 实体识别（化学物质、技术术语、IPC分类、组织机构）
- 意图分类（技术调研、侵权检索、竞品分析、空白点发现）
- 查询改写（同义词扩展、约束提取、复杂查询拆解）
- IPC分类预测

示例:
    >>> from src.query.understanding import create_query_understanding_engine
    >>> engine = create_query_understanding_engine(domain="new_energy")
    >>> analysis = engine.analyze("宁德时代的磷酸铁锂电池最新专利")
    >>> print(analysis.intent.value)
    'technology_research'
"""

from src.query.understanding import (
    # 核心类
    QueryUnderstandingEngine,
    ChemicalRecognizer,
    IPCRecognizer,
    OrganizationRecognizer,
    IntentClassifier,
    QueryRewriter,
    IPCPredictor,
    
    # 数据类
    QueryEntity,
    QueryConstraint,
    QueryAnalysis,
    
    # 枚举
    QueryIntent,
    EntityType,
    
    # 便捷函数
    create_query_understanding_engine
)

__all__ = [
    "QueryUnderstandingEngine",
    "ChemicalRecognizer",
    "IPCRecognizer",
    "OrganizationRecognizer",
    "IntentClassifier",
    "QueryRewriter",
    "IPCPredictor",
    "QueryEntity",
    "QueryConstraint",
    "QueryAnalysis",
    "QueryIntent",
    "EntityType",
    "create_query_understanding_engine"
]
