"""
结构化答案模板模块

提供专利领域的结构化答案生成能力，包括：
- 答案类型分类
- 三大领域专业模板（新能源、新材料、生物医药）
- 模板填充逻辑

作者: Patent RAG System
版本: 1.0.0
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class AnswerType(Enum):
    """答案类型枚举"""
    TECHNOLOGY_OVERVIEW = "technology_overview"       # 技术概览
    PATENT_COMPARISON = "patent_comparison"           # 专利对比
    INFRINGEMENT_ANALYSIS = "infringement_analysis"   # 侵权分析
    GAP_ANALYSIS = "gap_analysis"                     # 空白点分析
    COMPETITOR_ANALYSIS = "competitor_analysis"       # 竞品分析
    GENERAL = "general"                               # 一般回答


@dataclass
class PatentInfo:
    """专利信息"""
    patent_id: str                                     # 专利号
    title: str                                         # 标题
    applicant: str = ""                               # 申请人
    inventors: List[str] = field(default_factory=list)  # 发明人
    filing_date: str = ""                            # 申请日
    publication_date: str = ""                       # 公开日
    ipc_classes: List[str] = field(default_factory=list)  # IPC分类
    abstract: str = ""                                # 摘要
    claims: List[str] = field(default_factory=list)  # 权利要求
    key_features: List[str] = field(default_factory=list)  # 关键特征
    technical_advantages: List[str] = field(default_factory=list)  # 技术优势


@dataclass
class AnswerContext:
    """答案上下文"""
    answer_type: AnswerType                           # 答案类型
    domain: str                                        # 领域
    query: str                                         # 用户查询
    retrieved_patents: List[PatentInfo] = field(default_factory=list)  # 检索到的专利
    related_queries: List[str] = field(default_factory=list)  # 相关查询
    metadata: Dict[str, Any] = field(default_factory=dict)  # 其他元数据


class AnswerTypeClassifier:
    """答案类型分类器"""
    
    # 查询意图到答案类型的映射
    INTENT_MAPPING = {
        "technology_research": [
            AnswerType.TECHNOLOGY_OVERVIEW,
            AnswerType.GAP_ANALYSIS
        ],
        "infringement_check": [
            AnswerType.INFRINGEMENT_ANALYSIS
        ],
        "competitor_analysis": [
            AnswerType.COMPETITOR_ANALYSIS,
            AnswerType.PATENT_COMPARISON
        ],
        "gap_discovery": [
            AnswerType.GAP_ANALYSIS
        ],
        "general": [
            AnswerType.GENERAL
        ]
    }
    
    # 答案类型关键词
    TYPE_KEYWORDS = {
        AnswerType.TECHNOLOGY_OVERVIEW: [
            "技术", "原理", "方法", "方案", "最新", "进展",
            "有哪些", "怎么样", "如何", "性能", "效果"
        ],
        AnswerType.PATENT_COMPARISON: [
            "对比", "比较", "差异", "优缺点", "哪个好",
            "区别", "不同", "优势", "劣势"
        ],
        AnswerType.INFRINGEMENT_ANALYSIS: [
            "侵权", "风险", "冲突", "保护范围", "新颖性", "创造性"
        ],
        AnswerType.GAP_ANALYSIS: [
            "空白", "机会", "空白点", "突破口", "未布局", "创新点"
        ],
        AnswerType.COMPETITOR_ANALYSIS: [
            "竞争对手", "竞品", "布局", "申请量", "哪家强", "市场"
        ]
    }
    
    def classify(self, query: str, intent: str = None) -> AnswerType:
        """
        分类答案类型
        
        Args:
            query: 用户查询
            intent: 意图类型（可选）
            
        Returns:
            答案类型
        """
        # 如果提供了意图，直接从映射中获取
        if intent and intent in self.INTENT_MAPPING:
            types = self.INTENT_MAPPING[intent]
            return types[0]
        
        # 基于关键词分类
        query_lower = query.lower()
        scores = {}
        
        for answer_type, keywords in self.TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            scores[answer_type] = score
        
        if not scores or max(scores.values()) == 0:
            return AnswerType.GENERAL
        
        return max(scores, key=scores.get)


class TemplateEngine:
    """模板引擎基类"""
    
    def __init__(self, domain: str):
        """
        初始化模板引擎
        
        Args:
            domain: 领域名称
        """
        self.domain = domain
    
    def render(
        self,
        context: AnswerContext,
        template: str
    ) -> str:
        """
        渲染模板
        
        Args:
            context: 答案上下文
            template: 模板字符串
            
        Returns:
            渲染后的答案
        """
        # 基本替换
        result = template.replace("{{query}}", context.query)
        result = result.replace("{{domain}}", context.domain)
        result = result.replace("{{patent_count}}", str(len(context.retrieved_patents)))
        
        return result
    
    def format_patent_table(
        self,
        patents: List[PatentInfo],
        fields: List[str]
    ) -> str:
        """
        格式化专利表格
        
        Args:
            patents: 专利列表
            fields: 字段列表
            
        Returns:
            格式化后的表格
        """
        if not patents:
            return "暂无相关专利数据"
        
        # 构建表头
        header_map = {
            "patent_id": "专利号",
            "title": "标题",
            "applicant": "申请人",
            "filing_date": "申请日",
            "ipc_classes": "IPC分类"
        }
        
        headers = [header_map.get(f, f) for f in fields]
        
        # 构建表格
        table = []
        table.append("| " + " | ".join(headers) + " |")
        table.append("| " + " | ".join(["---"] * len(fields)) + " |")
        
        for patent in patents:
            row = []
            for field in fields:
                value = getattr(patent, field, "")
                if isinstance(value, list):
                    value = ", ".join(str(v) for v in value[:3])  # 最多3个
                row.append(str(value)[:50])  # 限制长度
            table.append("| " + " | ".join(row) + " |")
        
        return "\n".join(table)


class NewEnergyTemplateEngine(TemplateEngine):
    """新能源领域模板引擎"""
    
    def __init__(self):
        super().__init__("新能源")
        self._init_templates()
    
    def _init_templates(self):
        """初始化新能源领域模板"""
        
        # 技术概览模板
        self.technology_overview_template = """## 技术概览：{{query}}

### 📋 概述
根据检索到的 {patent_count} 篇相关专利，以下是关于"{{query}}"的技术分析：

### 🔬 技术现状

{{#each patents}}
#### {index}. {title}
- **专利号**: {patent_id}
- **申请人**: {applicant}
- **IPC分类**: {ipc_classes}
- **申请日**: {filing_date}

**技术方案**:
 {abstract}

**关键特征**:
{{#each key_features}}
  - {feature}
{{/each}}

**技术优势**:
{{#each technical_advantages}}
  - {advantage}
{{/each}}

---
{{/each}}

### 📊 技术趋势分析

基于上述专利分析，该领域的技术发展趋势主要包括：

1. **材料创新**：向高能量密度、高安全性方向发展
2. **结构优化**：通过电池结构设计提升性能
3. **制备工艺**：简化制备流程，降低成本
4. **应用拓展**：从消费电子向动力电池、储能领域扩展

### 💡 建议关注的技术方向

- 高镍三元材料/磷酸铁锂技术路线
- 固态电池等下一代电池技术
- 大圆柱电池等新结构形式
"""
        
        # 专利对比模板
        self.patent_comparison_template = """## 专利对比分析：{{query}}

### 📋 对比概览

以下是对 {patent_count} 篇相关专利的对比分析：

{table}

### 🔍 技术路线对比

| 技术路线 | 代表专利 | 核心差异 | 适用场景 |
|---------|---------|---------|---------|
{{#each patents}}
| {route} | {patent_id} | {difference} | {application} |
{{/each}}

### ⚖️ 优劣势分析

**优势方面**:
{{#each advantages}}
- {advantage}
{{/each}}

**劣势/挑战**:
{{#each disadvantages}}
- {challenge}
{{/each}}

### 🎯 选型建议

基于上述分析，针对不同应用场景的推荐如下：
1. **动力电池**：优先考虑能量密度和循环寿命
2. **储能系统**：优先考虑成本和安全性
3. **消费电子**：优先考虑能量密度和体积
"""
        
        # 侵权分析模板
        self.infringement_analysis_template = """## 侵权风险分析

**分析目标**: {{query}}
**涉及专利数**: {patent_count}

### ⚠️ 风险专利识别

{{#each high_risk_patents}}
#### {index}. {title} ({patent_id})
- **权利要求**: {claims}
- **保护范围**: {scope}
- **风险等级**: {risk_level}

**分析依据**:
{analysis}
---
{{/each}}

### 📋 规避建议

1. **设计规避**：对技术方案进行针对性修改
2. **无效宣告**：对稳定性不足的专利提起无效宣告
3. **许可谈判**：与专利权人协商许可
4. **等待过期**：关注专利保护期限
"""


class NewMaterialTemplateEngine(TemplateEngine):
    """新材料领域模板引擎"""
    
    def __init__(self):
        super().__init__("新材料")
        self._init_templates()
    
    def _init_templates(self):
        """初始化新材料领域模板"""
        
        # 技术概览模板
        self.technology_overview_template = """## 新材料技术概览：{{query}}

### 📋 概述
检索到 {patent_count} 篇相关专利，涉及纳米材料、复合材料、半导体材料等领域。

### 🧪 材料体系分析

{{#each patents}}
#### {material_name}
- **专利号**: {patent_id}
- **材料成分**: {composition}
- **制备方法**: {preparation}

**核心特性**:
{{#each properties}}
- {property}
{{/each}}

**应用领域**:
{{#each applications}}
- {application}
{{/each}}

---
{{/each}}

### 📈 性能指标对比

| 指标 | 数值 | 测试条件 | 来源专利 |
|-----|-----|---------|---------|
{{#each performance_data}}
| {metric} | {value} | {condition} | {source} |
{{/each}}

### 🔮 发展方向

1. **复合化**：多种材料协同作用
2. **纳米化**：尺寸效应带来的性能提升
3. **功能化**：特定应用场景定制
4. **绿色化**：环保制备工艺
"""
        
        # 专利对比模板
        self.patent_comparison_template = """## 新材料专利对比：{{query}}

### 材料对比表

| 材料 | 成分 | 性能特点 | 优势 | 劣势 |
|-----|-----|---------|-----|-----|
{{#each materials}}
| {name} | {composition} | {features} | {pros} | {cons} |
{{/each}}

### 制备工艺对比

| 工艺 | 专利 | 步骤 | 温度/时间 | 成本 |
|-----|-----|-----|----------|-----|
{{#each processes}}
| {name} | {patent} | {steps} | {conditions} | {cost} |
{{/each}}

### 💡 应用建议

针对您的具体应用需求：
- 高强度需求：推荐[材料A]
- 耐高温需求：推荐[材料B]
- 成本敏感：推荐[材料C]
"""


class BiomedTemplateEngine(TemplateEngine):
    """生物医药领域模板引擎"""
    
    def __init__(self):
        super().__init__("生物医药")
        self._init_templates()
    
    def _init_templates(self):
        """初始化生物医药领域模板"""
        
        # 技术概览模板
        self.technology_overview_template = """## 生物医药技术概览：{{query}}

### 📋 概述
检索到 {patent_count} 篇相关专利，涵盖基因编辑、蛋白质工程、药物研发等领域。

### 🧬 技术领域分析

{{#each patents}}
#### {index}. {title}
- **专利号**: {patent_id}
- **靶点/适应症**: {target}
- **技术类型**: {tech_type}
- **研发阶段**: {stage}

**核心技术**:
{core_tech}

**关键数据**:
| 指标 | 结果 | 说明 |
|-----|-----|-----|
{{#each data}}
| {metric} | {value} | {note} |
{{/each}}

**专利布局**:
{{#each related_patents}}
- {patent_id}: {description}
{{/each}}

---
{{/each}}

### 📊 竞争格局

1. **头部企业**：关注专利数量和质量
2. **技术路线**：CRISPR vs 传统技术
3. **专利壁垒**：核心专利许可情况

### 💊 药物研发建议

1. **靶点选择**：优先考虑未充分布局的靶点
2. **技术路线**：评估专利风险
3. **专利布局**：及早进行专利申请
"""
        
        # 侵权分析模板
        self.infringement_analysis_template = """## 专利侵权风险分析报告

### 基本信息
- **分析对象**: {{query}}
- **分析专利数**: {patent_count}
- **生成时间**: {timestamp}

### ⚠️ 高风险专利

{{#each high_risk_patents}}
#### {index}. {title}
| 字段 | 内容 |
|-----|-----|
| 专利号 | {patent_id} |
| 权利要求 | {claims} |
| 保护范围 | {scope} |
| 风险等级 | {risk_level} |
| 到期日 | {expiry_date} |

**风险理由**: {risk_reason}

**替代方案**: {alternatives}
---
{{/each}}

### 🔍 中等风险专利

{{#each medium_risk_patents}}
- **{patent_id}**: {brief_description}
{{/each}}

### ✅ 低风险专利

{{#each low_risk_patents}}
- **{patent_id}**: {brief_description}
{{/each}}

### 📋 应对策略

1. **专利规避设计**：调整技术方案避免侵权
2. **专利许可**：与专利权人协商许可
3. **专利挑战**：对稳定性差的专利提无效
4. **市场选择**：选择专利风险低的地区

### ⚖️ 法律建议

建议咨询专利律师进行更详细的自由实施分析(FTO)。
"""
        
        # 专利对比模板
        self.patent_comparison_template = """## 生物医药专利对比：{{query}}

### 靶点/技术对比

| 靶点/技术 | 专利 | 研发企业 | 技术优势 | 临床阶段 |
|---------|-----|---------|---------|---------|
{{#each targets}}
| {name} | {patent} | {company} | {advantage} | {phase} |
{{/each}}

### 专利保护范围对比

| 专利 | 权利要求类型 | 保护范围 | 地域 |
|-----|-------------|---------|-----|
{{#each patents}}
| {patent_id} | {claim_type} | {scope} | {region} |
{{/each}}

### 💡 布局建议

1. **差异化创新**：寻找专利空白点
2. **专利引进**：考虑技术引进或授权
3. **专利申请**：及早进行专利布局
4. **风险监控**：持续监控竞争对手专利
"""


class AnswerTemplateEngine:
    """答案模板引擎 - 整合所有领域模板"""
    
    _engines = {}
    
    def __init__(self):
        """初始化答案模板引擎"""
        self._init_engines()
        self.classifier = AnswerTypeClassifier()
    
    def _init_engines(self):
        """初始化各领域引擎"""
        self._engines = {
            "new_energy": NewEnergyTemplateEngine(),
            "new_material": NewMaterialTemplateEngine(),
            "biomed": BiomedTemplateEngine(),
        }
    
    def get_engine(self, domain: str) -> TemplateEngine:
        """
        获取指定领域的模板引擎
        
        Args:
            domain: 领域名称
            
        Returns:
            模板引擎
        """
        return self._engines.get(domain, NewEnergyTemplateEngine())
    
    def generate(
        self,
        context: AnswerContext
    ) -> str:
        """
        生成结构化答案
        
        Args:
            context: 答案上下文
            
        Returns:
            格式化后的答案
        """
        # 获取对应领域的引擎
        domain_key = context.domain.lower().replace(" ", "_")
        engine = self.get_engine(domain_key)
        
        # 根据答案类型选择模板
        if context.answer_type == AnswerType.TECHNOLOGY_OVERVIEW:
            template = getattr(
                engine, 
                'technology_overview_template', 
                engine.technology_overview_template
            )
        elif context.answer_type == AnswerType.PATENT_COMPARISON:
            template = engine.patent_comparison_template
        elif context.answer_type == AnswerType.INFRINGEMENT_ANALYSIS:
            template = getattr(
                engine, 
                'infringement_analysis_template',
                engine.technology_overview_template  # 默认使用概览模板
            )
        else:
            template = engine.technology_overview_template
        
        # 渲染模板
        return engine.render(context, template)
    
    def generate_simple(
        self,
        query: str,
        patents: List[Dict[str, Any]],
        answer_type: AnswerType = AnswerType.TECHNOLOGY_OVERVIEW,
        domain: str = "新能源"
    ) -> str:
        """
        简单生成答案（从字典列表）
        
        Args:
            query: 用户查询
            patents: 专利字典列表
            answer_type: 答案类型
            domain: 领域
            
        Returns:
            格式化后的答案
        """
        # 转换专利信息
        patent_infos = [
            PatentInfo(
                patent_id=p.get("patent_id", p.get("id", "")),
                title=p.get("title", ""),
                applicant=p.get("applicant", ""),
                inventors=p.get("inventors", []),
                filing_date=p.get("filing_date", ""),
                publication_date=p.get("publication_date", ""),
                ipc_classes=p.get("ipc_classes", []),
                abstract=p.get("abstract", ""),
                claims=p.get("claims", []),
                key_features=p.get("key_features", []),
                technical_advantages=p.get("technical_advantages", [])
            )
            for p in patents
        ]
        
        # 构建上下文
        context = AnswerContext(
            answer_type=answer_type,
            domain=domain,
            query=query,
            retrieved_patents=patent_infos
        )
        
        return self.generate(context)


class StructuredAnswerGenerator:
    """结构化答案生成器"""
    
    def __init__(self, domain: str = None):
        """
        初始化生成器
        
        Args:
            domain: 领域名称
        """
        self.domain = domain or "new_energy"
        self.template_engine = AnswerTemplateEngine()
        self.classifier = AnswerTypeClassifier()
    
    def generate(
        self,
        query: str,
        patents: List[Dict[str, Any]],
        intent: str = None,
        format_type: str = "markdown"
    ) -> str:
        """
        生成结构化答案
        
        Args:
            query: 用户查询
            patents: 检索到的专利列表
            intent: 查询意图
            format_type: 输出格式 (markdown/html/text)
            
        Returns:
            结构化答案
        """
        # 分类答案类型
        answer_type = self.classifier.classify(query, intent)
        
        # 生成答案
        answer = self.template_engine.generate_simple(
            query=query,
            patents=patents,
            answer_type=answer_type,
            domain=self.domain
        )
        
        # 根据格式类型转换
        if format_type == "html":
            answer = self._markdown_to_html(answer)
        
        return answer
    
    def _markdown_to_html(self, markdown: str) -> str:
        """Markdown转HTML"""
        # 简单转换
        html = markdown
        
        # 标题
        html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
        html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
        html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)
        
        # 列表
        html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
        
        # 表格（简化处理）
        lines = html.split('\n')
        in_table = False
        result = []
        
        for line in lines:
            if line.startswith('|'):
                if not in_table:
                    result.append('<table>')
                    in_table = True
                result.append('<tr>' + re.sub(r'\|', '<td>', line) + '</td></tr>')
            else:
                if in_table:
                    result.append('</table>')
                    in_table = False
                result.append(line)
        
        if in_table:
            result.append('</table>')
        
        return '\n'.join(result)


# 便捷函数
def create_answer_generator(domain: str = None) -> StructuredAnswerGenerator:
    """
    创建答案生成器
    
    Args:
        domain: 领域名称 (new_energy, new_material, biomed)
        
    Returns:
        答案生成器实例
    """
    return StructuredAnswerGenerator(domain=domain)


def generate_structured_answer(
    query: str,
    patents: List[Dict[str, Any]],
    domain: str = "新能源",
    answer_type: str = None
) -> str:
    """
    便捷函数：生成结构化答案
    
    Args:
        query: 用户查询
        patents: 专利列表
        domain: 领域
        answer_type: 答案类型 (可选)
        
    Returns:
        结构化答案
    """
    generator = create_answer_generator(domain)
    return generator.generate(
        query=query,
        patents=patents,
        intent=answer_type
    )
