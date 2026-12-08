"""
幻觉检测器 - 检测和修正RAG系统生成答案中的幻觉
支持事实核查、数值校验、引用校验、逻辑一致性检查
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

from src.core.config import Config

logger = logging.getLogger(__name__)


class HallucinationType(Enum):
    """幻觉类型"""
    FACTUAL_ERROR = "factual_error"          # 事实错误
    NUMERIC_ERROR = "numeric_error"          # 数值错误
    CITATION_ERROR = "citation_error"        # 引用错误
    LOGICAL_CONFLICT = "logical_conflict"    # 逻辑冲突
    UNSUPPORTED_CLAIM = "unsupported_claim"   # 无支撑声明
    TEMPORAL_ERROR = "temporal_error"        # 时间错误


class ConfidenceLevel(Enum):
    """置信度等级"""
    HIGH = "high"      # 高置信度（确定是幻觉）
    MEDIUM = "medium"  # 中置信度（可能是幻觉）
    LOW = "low"        # 低置信度（轻微问题）


@dataclass
class HallucinationInstance:
    """幻觉实例"""
    text: str                          # 问题文本
    span: Tuple[int, int]              # 在原文中的位置
    hallucination_type: HallucinationType
    confidence: ConfidenceLevel
    description: str                  # 问题描述
    suggested_fix: str = ""            # 修正建议
    source_evidence: str = ""          # 来源证据
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "position": self.span,
            "type": self.hallucination_type.value,
            "confidence": self.confidence.value,
            "description": self.description,
            "suggested_fix": self.suggested_fix,
            "evidence": self.source_evidence
        }


@dataclass
class HallucinationReport:
    """幻觉检测报告"""
    answer: str
    has_hallucinations: bool = False
    hallucinations: List[HallucinationInstance] = field(default_factory=list)
    
    # 统计信息
    total_claims: int = 0
    unsupported_claims: int = 0
    factual_errors: int = 0
    numeric_errors: int = 0
    citation_errors: int = 0
    logical_conflicts: int = 0
    
    # 质量评分
    overall_quality_score: float = 1.0   # 0-1，1表示无问题
    
    def add_hallucination(self, instance: HallucinationInstance):
        """添加幻觉实例"""
        self.hallucinations.append(instance)
        self.has_hallucinations = True
        
        # 更新统计
        if instance.hallucination_type == HallucinationType.FACTUAL_ERROR:
            self.factual_errors += 1
        elif instance.hallucination_type == HallucinationType.NUMERIC_ERROR:
            self.numeric_errors += 1
        elif instance.hallucination_type == HallucinationType.CITATION_ERROR:
            self.citation_errors += 1
        elif instance.hallucination_type == HallucinationType.LOGICAL_CONFLICT:
            self.logical_conflicts += 1
        elif instance.hallucination_type == HallucinationType.UNSUPPORTED_CLAIM:
            self.unsupported_claims += 1
    
    def calculate_quality_score(self):
        """计算质量评分"""
        if not self.hallucinations:
            self.overall_quality_score = 1.0
            return
        
        # 基于幻觉类型和置信度计算扣分。逻辑冲突会破坏整段答案的可信度，
        # 因此权重高于普通事实/数值瑕疵；引用错误同样属于必须回退的硬错误。
        weights = {
            HallucinationType.FACTUAL_ERROR: 0.3,
            HallucinationType.NUMERIC_ERROR: 0.25,
            HallucinationType.CITATION_ERROR: 0.45,
            HallucinationType.LOGICAL_CONFLICT: 0.6,
            HallucinationType.UNSUPPORTED_CLAIM: 0.2,
            HallucinationType.TEMPORAL_ERROR: 0.15
        }

        confidence_multipliers = {
            ConfidenceLevel.HIGH: 1.0,
            ConfidenceLevel.MEDIUM: 0.95,
            ConfidenceLevel.LOW: 0.85
        }
        
        total_deduction = 0.0
        for h in self.hallucinations:
            weight = weights.get(h.hallucination_type, 0.1)
            multiplier = confidence_multipliers.get(h.confidence, 0.5)
            total_deduction += weight * multiplier
        
        self.overall_quality_score = max(0.0, 1.0 - total_deduction)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_hallucinations": self.has_hallucinations,
            "quality_score": round(self.overall_quality_score, 3),
            "statistics": {
                "total_claims": self.total_claims,
                "factual_errors": self.factual_errors,
                "numeric_errors": self.numeric_errors,
                "citation_errors": self.citation_errors,
                "logical_conflicts": self.logical_conflicts,
                "unsupported_claims": self.unsupported_claims
            },
            "hallucinations": [h.to_dict() for h in self.hallucinations]
        }


class HallucinationDetector:
    """
    幻觉检测器
    
    检测能力：
    1. 事实核查 - 验证答案中的事实是否有来源支撑
    2. 数值校验 - 验证数值是否与源文档匹配
    3. 引用校验 - 验证专利引用是否正确
    4. 逻辑一致性 - 检查答案内部逻辑
    """
    
    def __init__(self, config: Config, llm=None):
        """
        初始化幻觉检测器
        
        Args:
            config: 配置
            llm: LLM实例（用于NLI判断）
        """
        self.config = config
        self.llm = llm
        
        # 配置参数
        self.enable_check = getattr(
            config.graph, 'enable_hallucination_check', True
        )
        self.confidence_threshold = getattr(
            config.graph, 'hallucination_threshold', 0.8
        )
        self.numeric_tolerance = 0.05  # 5%容差
        
        # NLI模型
        self.nli_model = None
        self._init_nli_model()
        
        logger.info(f"幻觉检测器初始化完成: enable={self.enable_check}")
    
    def _init_nli_model(self):
        """初始化NLI模型"""
        try:
            from transformers import pipeline
            
            logger.info("加载NLI模型...")
            self.nli_model = pipeline(
                "textual-entailment",
                model="roberta-large-mnli",
                device=0  # GPU
            )
            logger.info("NLI模型加载完成")
        except Exception as e:
            logger.warning(f"NLI模型加载失败: {e}，将使用规则检测")
    
    def detect(
        self,
        answer: str,
        source_docs: List[Dict[str, Any]],
        query: str = ""
    ) -> HallucinationReport:
        """
        检测答案中的幻觉
        
        Args:
            answer: 生成的答案
            source_docs: 源文档列表
            query: 原始查询
            
        Returns:
            幻觉检测报告
        """
        if not self.enable_check:
            return HallucinationReport(answer=answer)
        
        report = HallucinationReport(answer=answer)
        
        if not answer or not source_docs:
            return report
        
        logger.info(f"开始幻觉检测，答案长度={len(answer)}，源文档数={len(source_docs)}")
        
        # 1. 提取答案中的声明
        claims = self._extract_claims(answer)
        report.total_claims = len(claims)
        
        if not claims:
            logger.info("未提取到可验证的声明")
            return report
        
        # 2. 构建源文档摘要
        source_context = self._build_source_context(source_docs)
        
        # 3. 收集专利ID用于引用校验
        patent_ids = self._extract_patent_ids(source_docs)
        
        # 4. 检测各类幻觉
        for claim in claims:
            # 4.1 数值校验
            numeric_result = self._check_numeric_accuracy(
                claim, source_docs, source_context
            )
            if numeric_result:
                report.add_hallucination(numeric_result)
                continue
            
            # 4.2 引用校验
            citation_result = self._check_citation_accuracy(
                claim, patent_ids, source_docs
            )
            if citation_result:
                report.add_hallucination(citation_result)
                continue
            
            # 4.3 事实核查（NLI判断）
            factual_result = self._check_factual_accuracy(
                claim, source_context, source_docs
            )
            if factual_result:
                report.add_hallucination(factual_result)
                continue
            
            # 4.4 逻辑一致性检查
            logical_result = self._check_logical_consistency(
                claim, answer, source_context
            )
            if logical_result:
                report.add_hallucination(logical_result)
        
        # 5. 检查答案内部的逻辑矛盾
        self._check_internal_consistency(report, answer)
        
        # 6. 计算质量评分
        report.calculate_quality_score()
        
        logger.info(
            f"幻觉检测完成: 发现 {len(report.hallucinations)} 个问题, "
            f"质量评分={report.overall_quality_score:.3f}"
        )
        
        return report
    
    def _extract_claims(self, text: str) -> List[str]:
        """
        从答案中提取可验证的声明
        
        提取策略：
        1. 以句号为分隔符
        2. 识别包含具体信息的句子（数值、引用、比较等）
        """
        claims = []
        
        # 按句子分割
        sentences = re.split(r'[。！？\n]', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 跳过过短的句子
            if len(sentence) < 10:
                continue
            
            # 跳过纯描述性句子
            if any(sentence.startswith(p) for p in ['根据', '依据', '基于', '按照']):
                continue
            
            # 提取包含具体信息的声明
            # - 包含数值（百分比、具体数值）
            # - 包含专利引用
            # - 包含比较级、最高级
            # - 包含具体的技术描述
            
            has_specific_info = (
                re.search(r'\d+(\.\d+)?%', sentence) or  # 百分比
                re.search(r'\d+(\.\d+)?(mAh|g|Wh|K)', sentence) or  # 技术参数
                re.search(r'CN\d+|US\d+|EP\d+', sentence) or  # 专利号
                re.search(r'[最第]+[\w]+', sentence) or  # 最高级/序数词
                re.search(r'(高于|低于|优于|劣于|大于|小于)', sentence)  # 比较
            )
            
            if has_specific_info or len(sentence) > 30:
                claims.append(sentence)
        
        return claims
    
    def _build_source_context(
        self,
        docs: List[Dict[str, Any]]
    ) -> str:
        """构建源文档上下文摘要"""
        contexts = []
        
        for doc in docs[:10]:
            title = doc.get("title", "")
            snippet = doc.get("snippet", "")
            abstract = doc.get("abstract", "")
            
            content = f"【{doc.get('id', 'Unknown')}】{title}"
            if snippet:
                content += f"\n摘要: {snippet[:200]}"
            if abstract:
                content += f"\n详情: {abstract[:200]}"
            
            contexts.append(content)
        
        return "\n\n".join(contexts)
    
    def _extract_patent_ids(self, docs: List[Dict[str, Any]]) -> Set[str]:
        """提取源文档中的专利ID"""
        patent_ids = set()
        
        for doc in docs:
            # 主ID
            if doc.get("id"):
                patent_ids.add(doc["id"])
            
            # 专利号字段
            if doc.get("patent_number"):
                patent_ids.add(doc["patent_number"])
            
            # 从标题提取CN号
            title = doc.get("title", "")
            found_ids = re.findall(r'CN\d+', title)
            patent_ids.update(found_ids)
        
        return patent_ids
    
    def _check_numeric_accuracy(
        self,
        claim: str,
        docs: List[Dict[str, Any]],
        context: str
    ) -> Optional[HallucinationInstance]:
        """
        检查数值准确性
        
        策略：
        1. 从声明中提取数值
        2. 从源文档中查找对应信息
        3. 允许5%容差
        """
        # 提取声明中的数值
        numbers = re.findall(r'(\d+(?:\.\d+)?)\s*(%|mAh|g|Wh|KWh|℃|nm|um|mm)', claim)
        
        if not numbers:
            return None
        
        # 在源文档中查找对应信息
        for num_str, unit in numbers:
            num_value = float(num_str)
            num_str_escaped = re.escape(num_str)
            
            # 搜索源文档
            for doc in docs:
                content = str(doc.get("snippet", "")) + str(doc.get("abstract", ""))
                
                # 查找相同单位的数值
                pattern = rf'(\d+(?:\.\d+)?)\s*{re.escape(unit)}'
                found_numbers = re.findall(pattern, content)
                
                for found_str in found_numbers:
                    found_value = float(found_str)
                    
                    # 计算差异
                    if found_value > 0:
                        diff_ratio = abs(num_value - found_value) / found_value
                        
                        # 超出容差
                        if diff_ratio > self.numeric_tolerance:
                            return HallucinationInstance(
                                text=claim,
                                span=(0, len(claim)),
                                hallucination_type=HallucinationType.NUMERIC_ERROR,
                                confidence=ConfidenceLevel.MEDIUM,
                                description=f"数值 '{num_str}{unit}' 与源文档不符（源文档为 {found_str}{unit}）",
                                suggested_fix=f"建议修正为 {found_str}{unit}",
                                source_evidence=f"来源: {doc.get('title', '')[:50]}"
                            )
        
        return None
    
    def _check_citation_accuracy(
        self,
        claim: str,
        valid_patent_ids: Set[str],
        docs: List[Dict[str, Any]]
    ) -> Optional[HallucinationInstance]:
        """
        检查引用准确性
        
        策略：
        1. 从声明中提取专利引用
        2. 验证引用是否在源文档中存在
        """
        # 提取声明中的专利引用
        cited_patents = re.findall(r'CN\d+', claim)
        
        if not cited_patents:
            return None
        
        # 检查每个引用
        for cited in cited_patents:
            if cited not in valid_patent_ids:
                # 尝试模糊匹配（可能是引用错误）
                similar = [pid for pid in valid_patent_ids if cited[:6] in pid]
                
                if similar:
                    return HallucinationInstance(
                        text=claim,
                        span=(0, len(claim)),
                        hallucination_type=HallucinationType.CITATION_ERROR,
                        confidence=ConfidenceLevel.MEDIUM,
                        description=f"引用专利 '{cited}' 不在提供的源文档中",
                        suggested_fix=f"可能想引用: {', '.join(similar[:2])}",
                        source_evidence="专利引用不在源文档中"
                    )
                else:
                    return HallucinationInstance(
                        text=claim,
                        span=(0, len(claim)),
                        hallucination_type=HallucinationType.CITATION_ERROR,
                        confidence=ConfidenceLevel.HIGH,
                        description=f"引用专利 '{cited}' 未找到支撑",
                        suggested_fix="建议删除该引用或核实专利信息",
                        source_evidence="专利引用不存在于源文档"
                    )
        
        return None
    
    def _check_factual_accuracy(
        self,
        claim: str,
        context: str,
        docs: List[Dict[str, Any]]
    ) -> Optional[HallucinationInstance]:
        """
        检查事实准确性
        
        策略：
        1. 使用NLI模型判断蕴含关系
        2. 规则检测明显的矛盾
        """
        if self.nli_model:
            try:
                # NLI判断：检查claim是否被context蕴含
                result = self.nli_model(context[:2000], claim)
                
                label = result[0]['label']
                score = result[0]['score']
                
                # CONTRADICTION 表示矛盾
                if label == "CONTRADICTION" and score > 0.7:
                    return HallucinationInstance(
                        text=claim,
                        span=(0, len(claim)),
                        hallucination_type=HallucinationType.FACTUAL_ERROR,
                        confidence=ConfidenceLevel.HIGH,
                        description="该声明与源文档内容相矛盾",
                        suggested_fix="建议基于源文档重新表述",
                        source_evidence=f"NLI判断置信度: {score:.2f}"
                    )
                # NEUTRAL 表示无支撑
                elif label == "NEUTRAL" and score > 0.8:
                    return HallucinationInstance(
                        text=claim,
                        span=(0, len(claim)),
                        hallucination_type=HallucinationType.UNSUPPORTED_CLAIM,
                        confidence=ConfidenceLevel.MEDIUM,
                        description="该声明无法从源文档得到支撑",
                        suggested_fix="建议添加来源引用或删除该声明",
                        source_evidence=f"NLI判断置信度: {score:.2f}"
                    )
            except Exception as e:
                logger.warning(f"NLI判断失败: {e}")
        
        # 规则检测：检查明显的矛盾
        # 1. 时间矛盾
        temporal_result = self._check_temporal_consistency(claim, context)
        if temporal_result:
            return temporal_result
        
        return None
    
    def _check_temporal_consistency(
        self,
        claim: str,
        context: str
    ) -> Optional[HallucinationInstance]:
        """检查时间一致性"""
        # 提取声明中的年份
        claim_years = re.findall(r'20[12]\d', claim)
        context_years = re.findall(r'20[12]\d', context)
        
        if not claim_years or not context_years:
            return None
        
        # 检查是否提到"最新"、"最近"等
        if any(kw in claim for kw in ['最新', '最近', '当前']):
            claim_year = max(int(y) for y in claim_years)
            context_year = min(int(y) for y in context_years)
            
            # 如果声称最新但源文档较旧
            if claim_year - context_year > 2:
                return HallucinationInstance(
                    text=claim,
                    span=(0, len(claim)),
                    hallucination_type=HallucinationType.TEMPORAL_ERROR,
                    confidence=ConfidenceLevel.MEDIUM,
                    description="声明中的'最新'描述与源文档的时间不符",
                    suggested_fix="建议使用更准确的时间描述",
                    source_evidence=f"源文档时间: {context_year}"
                )
        
        return None
    
    def _check_logical_consistency(
        self,
        claim: str,
        full_answer: str,
        context: str
    ) -> Optional[HallucinationInstance]:
        """
        检查逻辑一致性
        
        检测：
        1. 因果关系矛盾
        2. 同一事物的矛盾描述
        3. 范围矛盾
        """
        # 检测矛盾修饰词
        contradiction_patterns = [
            (r'无.*?(?:效|作用|影响).*?显著', r'显著.*?(?:效|作用|影响)'),
            (r'不能.*?可以', r'可以.*?不能'),
            (r'未.*?提升.*?提升', r'提升.*?未.*?提升'),
        ]
        
        for pattern1, pattern2 in contradiction_patterns:
            matches1 = re.findall(pattern1, claim)
            matches2 = re.findall(pattern2, claim)
            
            # 检查整个答案中是否有矛盾
            if matches1 and matches2:
                # 在更广的上下文中查找矛盾
                for other_sentence in full_answer.split('。'):
                    if other_sentence != claim and other_sentence.strip():
                        if re.search(pattern1, other_sentence) and re.search(pattern2, other_sentence):
                            return HallucinationInstance(
                                text=claim,
                                span=(0, len(claim)),
                                hallucination_type=HallucinationType.LOGICAL_CONFLICT,
                                confidence=ConfidenceLevel.MEDIUM,
                                description="该声明与答案中其他部分存在逻辑矛盾",
                                suggested_fix="建议统一表述，避免矛盾",
                                source_evidence=f"矛盾内容: {other_sentence[:50]}"
                            )
        
        # 检测范围矛盾
        range_patterns = [
            (r'所有', r'部分'),
            (r'全部', r'仅'),
            (r'仅', r'所有'),
        ]
        
        for more, less in range_patterns:
            if re.search(more, claim):
                # 检查答案其他部分
                for other in full_answer.split('。'):
                    if other != claim and re.search(less, other):
                        return HallucinationInstance(
                            text=claim,
                            span=(0, len(claim)),
                            hallucination_type=HallucinationType.LOGICAL_CONFLICT,
                            confidence=ConfidenceLevel.LOW,
                            description=f"'所有'与'部分'描述共存，存在范围矛盾",
                            suggested_fix="建议明确范围限定",
                            source_evidence=f"矛盾内容: {other[:50]}"
                        )
        
        return None
    
    def _check_internal_consistency(
        self,
        report: HallucinationReport,
        answer: str
    ):
        """检查答案内部的一致性"""
        sentences = [s.strip() for s in re.split(r'[。！？]', answer) if s.strip()]
        
        # 检测数值一致性
        all_numbers = []
        for sent in sentences:
            numbers = re.findall(r'(\d+(?:\.\d+)?)\s*(%|mAh|g|Wh|KWh)', sent)
            all_numbers.extend([(n, u, sent) for n, u in numbers])
        
        # 检测矛盾描述
        for i, (num1, unit1, sent1) in enumerate(all_numbers):
            for num2, unit2, sent2 in all_numbers[i+1:]:
                if unit1 == unit2:
                    try:
                        val1, val2 = float(num1), float(num2)
                        # 如果同一单位数值差异很大，可能是错误
                        if val1 > 0 and val2 > 0:
                            ratio = max(val1, val2) / min(val1, val2)
                            if ratio > 5:  # 差异超过5倍
                                # 检查上下文是否不同
                                if sent1 != sent2:
                                    report.add_hallucination(
                                        HallucinationInstance(
                                            text=f"答案中存在不一致的数值: {num1}{unit1} vs {num2}{unit2}",
                                            span=(0, len(answer)),
                                            hallucination_type=HallucinationType.NUMERIC_ERROR,
                                            confidence=ConfidenceLevel.LOW,
                                            description="同一参数出现多个不一致的数值",
                                            suggested_fix="请核实并统一数值",
                                            source_evidence=f"矛盾数值: {sent1[:30]}... vs {sent2[:30]}..."
                                        )
                                    )
                    except ValueError:
                        pass
    
    def fix_hallucinations(
        self,
        report: HallucinationReport,
        mode: str = "auto"
    ) -> str:
        """
        修正幻觉
        
        Args:
            report: 幻觉检测报告
            mode: 修正模式
                - "auto": 自动修正
                - "mark": 仅标记
                - "remove": 删除问题内容
                
        Returns:
            修正后的答案
        """
        if not report.has_hallucinations:
            return report.answer
        
        answer = report.answer
        
        for h in report.hallucinations:
            if mode == "mark":
                # 添加警示标记
                if h.confidence == ConfidenceLevel.HIGH:
                    marker = "【⚠️高置信度问题】"
                elif h.confidence == ConfidenceLevel.MEDIUM:
                    marker = "【⚠️可能有问题】"
                else:
                    marker = "【❓待核实】"
                
                answer = answer.replace(h.text, f"{marker}{h.text}")
            
            elif mode == "remove":
                # 删除高置信度幻觉
                if h.confidence == ConfidenceLevel.HIGH:
                    answer = answer.replace(h.text, "[此处内容已删除]")
            
            elif mode == "auto":
                # 根据置信度决定处理方式
                if h.confidence == ConfidenceLevel.HIGH:
                    # 删除或替换
                    if h.suggested_fix:
                        answer = answer.replace(h.text, h.suggested_fix)
                    else:
                        answer = answer.replace(h.text, "[内容已修正]")
                elif h.confidence == ConfidenceLevel.MEDIUM:
                    # 添加说明
                    marker = "【⚠️此说法需核实】"
                    answer = answer.replace(h.text, f"{marker}{h.text}")
                else:
                    # 仅记录日志
                    pass
            
            if h.suggested_fix:
                logger.info(f"修正建议: {h.suggested_fix}")
        
        return answer


class DegradationHandler:
    """
    降级处理处理器
    
    根据幻觉检测结果决定系统行为
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.high_threshold = 0.15  # 高置信度幻觉阈值
        self.medium_threshold = 0.30  # 中置信度阈值
    
    def should_regenerate(
        self,
        report: HallucinationReport
    ) -> Tuple[bool, str]:
        """
        判断是否需要重新生成答案
        
        Returns:
            (是否重新生成, 原因)
        """
        if not report.has_hallucinations:
            return False, ""
        
        high_count = sum(
            1 for h in report.hallucinations 
            if h.confidence == ConfidenceLevel.HIGH
        )
        
        if high_count >= 2:
            return True, "存在多个高置信度幻觉"
        
        citation_errors = sum(
            1 for h in report.hallucinations
            if h.hallucination_type == HallucinationType.CITATION_ERROR
        )
        
        if citation_errors >= 1:
            return True, "存在专利引用错误"
        
        if report.overall_quality_score < 0.5:
            return True, f"质量评分过低 ({report.overall_quality_score:.2f})"
        
        return False, ""
    
    def apply_degradation(
        self,
        answer: str,
        report: HallucinationReport
    ) -> str:
        """
        应用降级处理
        
        策略：
        1. 高置信度幻觉：删除或替换
        2. 中等置信度：添加警示标记
        3. 低置信度：保留但记录
        """
        detector = HallucinationDetector(self.config)
        return detector.fix_hallucinations(report, mode="auto")
