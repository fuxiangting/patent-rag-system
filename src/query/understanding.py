"""
查询理解增强模块

提供专利领域的查询理解能力，包括：
- 实体识别（化学物质、技术术语、IPC分类、组织机构）
- 意图分类（技术调研、侵权检索、竞品分析、空白点发现）
- 查询改写（同义词扩展、约束提取、复杂查询拆解）
- IPC分类预测

作者: Patent RAG System
版本: 1.0.0
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """查询意图枚举"""
    TECHNOLOGY_RESEARCH = "technology_research"       # 技术调研
    INFRINGEMENT_CHECK = "infringement_check"           # 侵权检索
    COMPETITOR_ANALYSIS = "competitor_analysis"         # 竞品分析
    GAP_DISCOVERY = "gap_discovery"                     # 空白点发现
    GENERAL = "general"                                  # 一般查询


class EntityType(Enum):
    """实体类型枚举"""
    CHEMICAL = "chemical"                                # 化学物质
    TECHNICAL_TERM = "technical_term"                   # 技术术语
    IPC_CLASS = "ipc_class"                              # IPC分类号
    ORGANIZATION = "organization"                        # 组织机构
    MATERIAL = "material"                                # 材料名称


@dataclass
class QueryEntity:
    """查询实体"""
    text: str                                            # 实体文本
    entity_type: EntityType                              # 实体类型
    synonyms: List[str] = field(default_factory=list)   # 同义词列表
    confidence: float = 1.0                              # 置信度
    start_pos: int = 0                                   # 起始位置
    end_pos: int = 0                                      # 结束位置


@dataclass
class QueryConstraint:
    """查询约束条件"""
    time_range: Optional[Tuple[str, str]] = None         # 时间范围 (开始, 结束)
    regions: List[str] = field(default_factory=list)     # 地域限制
    applicants: List[str] = field(default_factory=list)  # 申请人限制
    patent_type: Optional[str] = None                   # 专利类型 (发明/实用新型/外观设计)


@dataclass
class QueryAnalysis:
    """查询分析结果"""
    original_query: str                                  # 原始查询
    intent: QueryIntent                                  # 查询意图
    
    # 实体信息
    entities: List[QueryEntity] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    domain: Optional[str] = None                         # 领域
    
    # 约束条件
    constraints: QueryConstraint = field(default_factory=QueryConstraint)
    
    # 改写后的查询
    expanded_query: str = ""                             # 扩展后的查询
    rewritten_queries: List[str] = field(default_factory=list)
    
    # IPC预测
    predicted_ipc: List[str] = field(default_factory=list)
    ipc_confidence: Dict[str, float] = field(default_factory=dict)
    
    # 技术层面
    technical_features: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "original_query": self.original_query,
            "intent": self.intent.value,
            "entities": [
                {
                    "text": e.text,
                    "type": e.entity_type.value,
                    "synonyms": e.synonyms,
                    "confidence": e.confidence
                }
                for e in self.entities
            ],
            "keywords": self.keywords,
            "domain": self.domain,
            "constraints": {
                "time_range": self.constraints.time_range,
                "regions": self.constraints.regions,
                "applicants": self.constraints.applicants,
                "patent_type": self.constraints.patent_type
            },
            "expanded_query": self.expanded_query,
            "rewritten_queries": self.rewritten_queries,
            "predicted_ipc": self.predicted_ipc,
            "ipc_confidence": self.ipc_confidence,
            "technical_features": self.technical_features
        }


class ChemicalRecognizer:
    """化学物质识别器"""
    
    # 常见的化学式模式
    FORMULA_PATTERNS = [
        # 锂化合物
        r"Li[A-Z][a-z]?\d*O\d*",                         # LiCoO2, LiFePO4
        r"Li\d*[A-Z]\d*[A-Z]\d*O\d+",                    # LiNi0.8Co0.1Mn0.1O2
        r"Li(NCM|NCA|LFP)",                             # 简称形式
        
        # 通用化合物
        r"[A-Z][a-z]?\d*[A-Z][a-z]?\d*[A-Z][a-z]?\d+",  # 通用化合物 (如 H2SO4)
        r"[A-Z]{2,}\d+",                                 # 元素组合 (如 NaCl)
        
        # 有机化合物
        r"C\d*H\d+[NOPS]?\d*",                          # 有机物通式
        r"C\d+H\d+",                                    # 烃类
        
        # 生物序列标记
        r"[A-Z]{2,}-\d+",                               # 蛋白/基因标记
    ]
    
    # 已知的化学物质词典
    KNOWN_CHEMICALS = {
        # 锂电池材料
        "磷酸铁锂": ["LiFePO4", "LFP"],
        "钴酸锂": ["LiCoO2"],
        "锰酸锂": ["LiMn2O4", "LMO"],
        "镍钴锰酸锂": ["NCM", "LiNixCoyMnzO2"],
        "镍钴铝酸锂": ["NCA"],
        "石墨": ["C", "graphite"],
        "硅碳": ["Si-C", "SiC"],
        "六氟磷酸锂": ["LiPF6"],
        "碳酸锂": ["Li2CO3"],
        "氢氧化锂": ["LiOH"],
        
        # 钙钛矿材料
        "甲脒铅碘": ["FAPbI3"],
        "甲胺铅碘": ["MAPbI3"],
        "铯铅碘": ["CsPbI3"],
        
        # 新材料
        "石墨烯": ["graphene", "C"],
        "碳纳米管": ["CNT", "carbon nanotube"],
        "富勒烯": ["C60", "C70", "fullerene"],
        "量子点": ["QD", "quantum dot"],
        
        # 溶剂和电解液
        "碳酸乙烯酯": ["EC"],
        "碳酸二甲酯": ["DMC"],
        "碳酸甲乙酯": ["EMC"],
    }
    
    def __init__(self, custom_patterns: List[str] = None):
        """
        初始化化学物质识别器
        
        Args:
            custom_patterns: 自定义化学式模式
        """
        self.patterns = self.FORMULA_PATTERNS.copy()
        if custom_patterns:
            self.patterns.extend(custom_patterns)
        
        # 编译正则表达式
        self.compiled_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.patterns
        ]
        
        # 合并已知化学物质词典
        self.known_chemicals = dict(self.KNOWN_CHEMICALS)
    
    def recognize(self, text: str) -> List[QueryEntity]:
        """
        识别文本中的化学物质
        
        Args:
            text: 输入文本
            
        Returns:
            识别的化学实体列表
        """
        entities = []
        
        # 使用正则匹配化学式
        for pattern in self.compiled_patterns:
            for match in pattern.finditer(text):
                entity = QueryEntity(
                    text=match.group(),
                    entity_type=EntityType.CHEMICAL,
                    confidence=0.95,
                    start_pos=match.start(),
                    end_pos=match.end()
                )
                entities.append(entity)
        
        # 匹配已知化学物质
        for chemical, synonyms in self.known_chemicals.items():
            for match in re.finditer(re.escape(chemical), text):
                # 检查是否已存在
                if not any(
                    e.start_pos <= match.start() and e.end_pos >= match.end()
                    for e in entities
                ):
                    entity = QueryEntity(
                        text=chemical,
                        entity_type=EntityType.CHEMICAL,
                        synonyms=synonyms,
                        confidence=0.98,
                        start_pos=match.start(),
                        end_pos=match.end()
                    )
                    entities.append(entity)
                
                # 添加同义词
                for syn in synonyms:
                    syn_match = re.search(re.escape(syn), text)
                    if syn_match and not any(
                        e.text == syn for e in entities
                    ):
                        entity = QueryEntity(
                            text=syn,
                            entity_type=EntityType.CHEMICAL,
                            synonyms=[chemical] + [s for s in synonyms if s != syn],
                            confidence=0.95,
                            start_pos=syn_match.start(),
                            end_pos=syn_match.end()
                        )
                        entities.append(entity)
        
        return entities
    
    def add_chemical(self, name: str, synonyms: List[str]):
        """
        添加自定义化学物质
        
        Args:
            name: 化学物质名称
            synonyms: 同义词列表
        """
        self.known_chemicals[name] = synonyms


class IPCRecognizer:
    """IPC分类号识别器"""
    
    # IPC分类号正则: 大写字母 + 数字/字母组合，可带细分类号
    IPC_PATTERN = re.compile(
        r'\b([A-H][A-Z]\d{1,2}(?:/\d{2,4})?(?:[-–]\d{1,2})?)\b'
    )
    
    # IPC分类层级映射
    IPC_LEVELS = {
        "A": "人类生活必需",
        "B": "作业；运输",
        "C": "化学；冶金",
        "D": "纺织；造纸",
        "E": "固定建筑物",
        "F": "机械工程",
        "G": "物理",
        "H": "电学"
    }
    
    def __init__(self):
        """初始化IPC识别器"""
        pass
    
    def recognize(self, text: str) -> List[QueryEntity]:
        """
        识别文本中的IPC分类号
        
        Args:
            text: 输入文本
            
        Returns:
            识别的IPC实体列表
        """
        entities = []
        
        for match in self.IPC_PATTERN.finditer(text):
            ipc_code = match.group()
            main_class = ipc_code[0]  # A-H
            
            entity = QueryEntity(
                text=ipc_code,
                entity_type=EntityType.IPC_CLASS,
                synonyms=[self.IPC_LEVELS.get(main_class, "")],
                confidence=0.99,
                start_pos=match.start(),
                end_pos=match.end()
            )
            entities.append(entity)
        
        return entities


class OrganizationRecognizer:
    """组织机构识别器"""
    
    # 组织机构后缀
    ORG_SUFFIXES = [
        "公司", "集团", "有限公司", "股份有限公司", "株式会社",
        "研究所", "研究院", "大学", "学院", "高校",
        "医院", "中心", "实验室", "工厂", "企业"
    ]
    
    # 知名企业/机构词典
    KNOWN_ORGS = {
        # 新能源领域
        "宁德时代": ["CATL", "Contemporary Amperex Technology"],
        "比亚迪": ["BYD"],
        "特斯拉": ["Tesla"],
        "松下": ["Panasonic"],
        "LG新能源": ["LG Energy Solution"],
        "三星SDI": ["Samsung SDI"],
        "亿纬锂能": ["EVE Energy"],
        "国轩高科": ["Guoxuan High-Tech"],
        "中创新航": ["CALB"],
        "蜂巢能源": ["SVOLT"],
        
        # 新材料领域
        "中国科学院": ["CAS", "中科院"],
        "清华大学": ["Tsinghua"],
        "北京大学": ["PKU"],
        
        # 生物医药领域
        "辉瑞": ["Pfizer"],
        "诺华": ["Novartis"],
        "罗氏": ["Roche"],
        "默克": ["Merck"],
        "强生": ["Johnson & Johnson"],
        "阿斯利康": ["AstraZeneca"],
        "百济神州": ["BeiGene"],
        "恒瑞医药": ["Hengrui"],
        "药明康德": ["WuXi AppTec"],
    }
    
    def __init__(self, custom_orgs: Dict[str, List[str]] = None):
        """
        初始化组织机构识别器
        
        Args:
            custom_orgs: 自定义组织机构词典
        """
        self.known_orgs = dict(self.KNOWN_ORGS)
        if custom_orgs:
            self.known_orgs.update(custom_orgs)
    
    def recognize(self, text: str) -> List[QueryEntity]:
        """
        识别文本中的组织机构
        
        Args:
            text: 输入文本
            
        Returns:
            识别的组织机构实体列表
        """
        entities = []
        
        # 匹配已知组织机构
        for org, aliases in self.known_orgs.items():
            # 匹配主名称
            for match in re.finditer(re.escape(org), text):
                entity = QueryEntity(
                    text=org,
                    entity_type=EntityType.ORGANIZATION,
                    synonyms=[a for a in aliases if a != org],
                    confidence=0.95,
                    start_pos=match.start(),
                    end_pos=match.end()
                )
                entities.append(entity)
            
            # 匹配别名
            for alias in aliases:
                if alias in text:
                    for match in re.finditer(re.escape(alias), text):
                        if not any(
                            e.start_pos == match.start() and e.end_pos == match.end()
                            for e in entities
                        ):
                            entity = QueryEntity(
                                text=alias,
                                entity_type=EntityType.ORGANIZATION,
                                synonyms=[org] + [a for a in aliases if a != alias],
                                confidence=0.90,
                                start_pos=match.start(),
                                end_pos=match.end()
                            )
                            entities.append(entity)
        
        # 使用后缀模式匹配（简化版）
        suffix_pattern = "|".join(re.escape(s) for s in self.ORG_SUFFIXES)
        pattern = re.compile(
            rf'([\u4e00-\u9fa5]{{2,}}(?:{suffix_pattern}))',
            re.MULTILINE
        )
        
        for match in pattern.finditer(text):
            # 排除已知组织（已由上面处理）
            if not any(
                e.start_pos <= match.start() and e.end_pos >= match.end()
                for e in entities
            ):
                entity = QueryEntity(
                    text=match.group(),
                    entity_type=EntityType.ORGANIZATION,
                    confidence=0.70,
                    start_pos=match.start(),
                    end_pos=match.end()
                )
                entities.append(entity)
        
        return entities


class IntentClassifier:
    """查询意图分类器"""
    
    # 意图关键词映射
    INTENT_KEYWORDS = {
        QueryIntent.TECHNOLOGY_RESEARCH: [
            "最新", "技术进展", "发展趋势", "研究现状", "有哪些",
            "什么技术", "原理", "机制", "方法", "技术方案",
            "怎么样", "如何实现", "效果", "性能"
        ],
        QueryIntent.INFRINGEMENT_CHECK: [
            "侵权", "是否侵权", "风险", "冲突", "相同", "相似",
            "落入", "保护范围", "新颖性", "创造性", "无效",
            "纠纷", "诉讼", "规避", "绕开"
        ],
        QueryIntent.COMPETITOR_ANALYSIS: [
            "竞争对手", "竞品", "布局", "申请", "持有", "拥有",
            "专利数量", "申请量", "排名", "哪家强", "对比",
            "市场", "份额", "技术路线", "专利组合"
        ],
        QueryIntent.GAP_DISCOVERY: [
            "空白", "机会", "突破口", "无人做", "未布局", "空缺",
            "改进空间", "优化", "创新点", "差异化", "蓝海",
            "新兴", "待解决", "技术瓶颈"
        ]
    }
    
    def __init__(self, domain_config: Dict[str, Any] = None):
        """
        初始化意图分类器
        
        Args:
            domain_config: 领域配置
        """
        self.domain_config = domain_config or {}
        self.keywords = self.INTENT_KEYWORDS.copy()
    
    def classify(self, query: str) -> Tuple[QueryIntent, float]:
        """
        分类查询意图
        
        Args:
            query: 查询文本
            
        Returns:
            (意图类型, 置信度)
        """
        query_lower = query.lower()
        scores = {}
        
        # 计算每个意图的得分
        for intent, keywords in self.keywords.items():
            score = sum(
                1 for kw in keywords
                if kw.lower() in query_lower
            )
            scores[intent] = score
        
        # 找到最高分的意图
        if not scores or max(scores.values()) == 0:
            return QueryIntent.GENERAL, 0.5
        
        best_intent = max(scores, key=scores.get)
        confidence = min(scores[best_intent] / 3.0, 1.0)  # 归一化
        
        return best_intent, confidence


class QueryRewriter:
    """查询改写器"""
    
    def __init__(
        self,
        synonyms: Dict[str, List[str]] = None,
        term_weights: Dict[str, float] = None
    ):
        """
        初始化查询改写器
        
        Args:
            synonyms: 同义词映射
            term_weights: 术语权重
        """
        self.synonyms = synonyms or {}
        self.term_weights = term_weights or {}
    
    def expand_with_synonyms(self, query: str) -> str:
        """
        使用同义词扩展查询
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询
        """
        expanded_terms = [query]
        
        # 对每个已知术语添加同义词
        for term, synonyms in self.synonyms.items():
            if term in query:
                # 添加英文缩写/全称
                for syn in synonyms:
                    if syn not in query:
                        expanded_terms.append(query.replace(term, f"{term} {syn}"))
        
        return " OR ".join(expanded_terms)
    
    def extract_constraints(self, query: str) -> QueryConstraint:
        """
        提取查询约束条件
        
        Args:
            query: 查询文本
            
        Returns:
            约束条件对象
        """
        constraints = QueryConstraint()
        
        # 提取时间范围
        time_patterns = [
            r'(\d{4})\s*年\s*-\s*(\d{4})\s*年',      # 2020年-2023年
            r'(\d{4})\s*-\s*(\d{4})',                 # 2020-2023
            r'(\d{4})\s*年\s*(?:以来|之后)',          # 2020年以来
            r'(?:近|最近)(\d+)\s*年',                 # 近5年
        ]
        
        for pattern in time_patterns:
            match = re.search(pattern, query)
            if match:
                if "以来" in match.group() or "之后" in match.group():
                    start = match.group(1)
                    constraints.time_range = (start, "至今")
                elif "近" in query:
                    pass  # 需要额外处理
                else:
                    constraints.time_range = (match.group(1), match.group(2))
                break
        
        # 提取地域
        region_keywords = ["中国", "美国", "日本", "欧洲", "德国", "韩国", "WO", "PCT"]
        for region in region_keywords:
            if region in query:
                constraints.regions.append(region)
        
        # 提取申请人
        # 简化：实际应用中需要NER识别
        applicant_pattern = r'(?:申请人|专利权人|发明人)[：:]\s*([^\s,，]+)'
        for match in re.finditer(applicant_pattern, query):
            constraints.applicants.append(match.group(1))
        
        # 提取专利类型
        if "发明" in query:
            constraints.patent_type = "发明"
        elif "实用新型" in query:
            constraints.patent_type = "实用新型"
        elif "外观设计" in query:
            constraints.patent_type = "外观设计"
        
        return constraints
    
    def split_complex_query(self, query: str) -> List[str]:
        """
        拆分复杂查询
        
        Args:
            query: 复杂查询文本
            
        Returns:
            子查询列表
        """
        sub_queries = []
        
        # 按分号、逗号、或"和"、"或"拆分
        separators = r'[；;]|\s+和\s+|\s+或\s+'
        parts = re.split(separators, query)
        
        for part in parts:
            part = part.strip()
            if len(part) >= 2:  # 过滤过短片段
                sub_queries.append(part)
        
        # 如果拆分结果太少，返回原查询
        if len(sub_queries) <= 1:
            return [query]
        
        return sub_queries


class IPCPredictor:
    """IPC分类预测器"""
    
    def __init__(self, ipc_mapping: Dict[str, str] = None):
        """
        初始化IPC预测器
        
        Args:
            ipc_mapping: IPC分类映射 {关键词: IPC分类}
        """
        self.ipc_mapping = ipc_mapping or {}
        self._build_patterns()
    
    def _build_patterns(self):
        """构建IPC预测模式"""
        self.keyword_to_ipc = {}
        
        for keyword, ipc_class in self.ipc_mapping.items():
            if ipc_class not in self.keyword_to_ipc:
                self.keyword_to_ipc[ipc_class] = []
            self.keyword_to_ipc[ipc_class].append(keyword.lower())
    
    def predict(
        self,
        query: str,
        entities: List[QueryEntity] = None
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        预测IPC分类
        
        Args:
            query: 查询文本
            entities: 已识别的实体
            
        Returns:
            (IPC分类列表, 置信度字典)
        """
        query_lower = query.lower()
        scores = {}
        
        # 基于关键词匹配计算得分
        for ipc_class, keywords in self.keyword_to_ipc.items():
            score = 0
            for keyword in keywords:
                if keyword in query_lower:
                    score += 1
            if score > 0:
                scores[ipc_class] = score
        
        # 基于实体匹配
        if entities:
            for entity in entities:
                entity_lower = entity.text.lower()
                for ipc_class, keywords in self.keyword_to_ipc.items():
                    for keyword in keywords:
                        if keyword in entity_lower or entity_lower in keyword:
                            scores[ipc_class] = scores.get(ipc_class, 0) + 0.5
        
        # 排序并返回结果
        if not scores:
            return [], {}
        
        sorted_ipcs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # 计算置信度（归一化）
        max_score = sorted_ipcs[0][1]
        ipc_list = [ipc for ipc, _ in sorted_ipcs]
        confidence = {
            ipc: min(score / max_score, 1.0)
            for ipc, score in sorted_ipcs
        }
        
        return ipc_list, confidence
    
    def add_mapping(self, keyword: str, ipc_class: str):
        """
        添加IPC映射
        
        Args:
            keyword: 关键词
            ipc_class: IPC分类
        """
        self.ipc_mapping[keyword] = ipc_class
        if ipc_class not in self.keyword_to_ipc:
            self.keyword_to_ipc[ipc_class] = []
        self.keyword_to_ipc[ipc_class].append(keyword.lower())


class QueryUnderstandingEngine:
    """查询理解引擎 - 整合所有组件"""
    
    def __init__(
        self,
        domain_config: Dict[str, Any] = None
    ):
        """
        初始化查询理解引擎
        
        Args:
            domain_config: 领域配置，包含以下字段：
                - keywords: 领域关键词列表
                - ipc_classes: IPC分类映射
                - synonyms: 同义词映射
                - formula_patterns: 化学式正则模式
                - term_weights: 术语权重
        """
        self.domain_config = domain_config or {}
        
        # 初始化各组件
        self.chemical_recognizer = ChemicalRecognizer(
            custom_patterns=self.domain_config.get("formula_patterns", [])
        )
        self.ipc_recognizer = IPCRecognizer()
        self.org_recognizer = OrganizationRecognizer()
        self.intent_classifier = IntentClassifier(domain_config)
        self.query_rewriter = QueryRewriter(
            synonyms=self.domain_config.get("synonyms", {}),
            term_weights=self.domain_config.get("term_weights", {})
        )
        self.ipc_predictor = IPCPredictor(
            ipc_mapping=self.domain_config.get("ipc_classes", {})
        )
    
    def analyze(self, query: str) -> QueryAnalysis:
        """
        完整查询分析
        
        Args:
            query: 用户查询文本
            
        Returns:
            查询分析结果
        """
        logger.info(f"开始分析查询: {query}")
        
        # 1. 实体识别
        all_entities = []
        all_entities.extend(self.chemical_recognizer.recognize(query))
        all_entities.extend(self.ipc_recognizer.recognize(query))
        all_entities.extend(self.org_recognizer.recognize(query))
        
        # 去重（按位置）
        seen = set()
        unique_entities = []
        for e in all_entities:
            key = (e.start_pos, e.end_pos)
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)
        
        # 2. 意图分类
        intent, intent_confidence = self.intent_classifier.classify(query)
        
        # 3. 查询改写
        expanded_query = self.query_rewriter.expand_with_synonyms(query)
        rewritten_queries = self.query_rewriter.split_complex_query(query)
        constraints = self.query_rewriter.extract_constraints(query)
        
        # 4. IPC预测
        predicted_ipc, ipc_confidence = self.ipc_predictor.predict(
            query, unique_entities
        )
        
        # 5. 提取关键词
        keywords = self._extract_keywords(query, unique_entities)
        
        # 6. 技术特征提取
        technical_features = self._extract_technical_features(query)
        
        # 构建分析结果
        analysis = QueryAnalysis(
            original_query=query,
            intent=intent,
            entities=unique_entities,
            keywords=keywords,
            domain=self.domain_config.get("name"),
            constraints=constraints,
            expanded_query=expanded_query,
            rewritten_queries=rewritten_queries,
            predicted_ipc=predicted_ipc,
            ipc_confidence=ipc_confidence,
            technical_features=technical_features
        )
        
        logger.info(
            f"查询分析完成: 意图={intent.value}, "
            f"实体数={len(unique_entities)}, "
            f"IPC预测={predicted_ipc[:3] if predicted_ipc else 'None'}"
        )
        
        return analysis
    
    def _extract_keywords(
        self,
        query: str,
        entities: List[QueryEntity]
    ) -> List[str]:
        """提取关键词"""
        keywords = []
        
        # 从实体提取
        for entity in entities:
            if entity.entity_type == EntityType.CHEMICAL:
                keywords.append(entity.text)
                keywords.extend(entity.synonyms)
            elif entity.entity_type == EntityType.TECHNICAL_TERM:
                keywords.append(entity.text)
        
        # 从领域配置提取
        domain_keywords = self.domain_config.get("keywords", [])
        for kw in domain_keywords:
            if kw in query:
                keywords.append(kw)
        
        # 去重
        return list(set(keywords))
    
    def _extract_technical_features(self, query: str) -> List[str]:
        """提取技术特征"""
        features = []
        
        # 性能指标
        performance_keywords = [
            "能量密度", "功率密度", "循环寿命", "倍率性能",
            "安全性", "稳定性", "效率", "容量", "电压"
        ]
        
        for kw in performance_keywords:
            if kw in query:
                features.append(kw)
        
        # 工艺特征
        process_keywords = [
            "制备", "合成", "改性", "掺杂", "包覆",
            "涂覆", "烧结", "热处理", "共沉淀"
        ]
        
        for kw in process_keywords:
            if kw in query:
                features.append(kw)
        
        return features


# 便捷函数
def create_query_understanding_engine(domain: str = None) -> QueryUnderstandingEngine:
    """
    创建查询理解引擎
    
    Args:
        domain: 领域名称 (new_energy, new_material, biomed)
        
    Returns:
        查询理解引擎实例
    """
    domain_config = {}
    
    if domain:
        try:
            import yaml
            from pathlib import Path
            
            config_path = Path(f"config/domains/{domain}.yaml")
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    domain_config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"加载领域配置失败: {e}")
    
    return QueryUnderstandingEngine(domain_config)
