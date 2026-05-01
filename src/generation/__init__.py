"""
答案生成模块

提供结构化的专利答案生成能力，包括：
- 答案类型分类（技术概览、专利对比、侵权分析等）
- 三大领域专业模板（新能源、新材料、生物医药）
- 模板填充逻辑

示例:
    >>> from src.generation.templates import create_answer_generator
    >>> generator = create_answer_generator(domain="new_energy")
    >>> answer = generator.generate(query="磷酸铁锂电池最新技术", patents=[...])
    >>> print(answer)
"""

from src.generation.templates import (
    # 核心类
    AnswerTemplateEngine,
    StructuredAnswerGenerator,
    
    # 数据类
    PatentInfo,
    AnswerContext,
    
    # 枚举
    AnswerType,
    
    # 便捷函数
    create_answer_generator,
    generate_structured_answer
)

__all__ = [
    "AnswerTemplateEngine",
    "StructuredAnswerGenerator",
    "PatentInfo",
    "AnswerContext",
    "AnswerType",
    "create_answer_generator",
    "generate_structured_answer"
]
