"""
智能专利文档分块模块

提供专利领域的智能分块策略，包括：
- 专利结构化分块（按章节、权利要求等）
- 化学式/生物序列保护
- 上下文增强

作者: Patent RAG System
版本: 1.0.0
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, Set
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class PatentSection(Enum):
    """专利文档章节枚举"""
    TITLE = "title"                           # 标题
    ABSTRACT = "abstract"                     # 摘要
    TECHNICAL_FIELD = "technical_field"      # 技术领域
    BACKGROUND = "background"                # 背景技术
    INVENTION_CONTENT = "invention_content"  # 发明内容
    CLAIMS = "claims"                        # 权利要求书
    CLAIM_INDEPENDENT = "claim_independent"  # 独立权利要求
    CLAIM_DEPENDENT = "claim_dependent"      # 从属权利要求
    DETAILED_DESCRIPTION = "detailed_description"  # 具体实施方式
    DRAWINGS = "drawings"                    # 附图说明
    UNKNOWN = "unknown"                       # 未分类


@dataclass
class Chunk:
    """文档分块"""
    content: str                                          # 分块内容
    chunk_id: str                                         # 分块ID
    section: PatentSection                                 # 所属章节
    patent_id: str = ""                                   # 专利ID
    patent_title: str = ""                                # 专利标题
    ipc_classes: List[str] = field(default_factory=list) # IPC分类
    claim_numbers: List[int] = field(default_factory=list)  # 权利要求编号
    parent_claims: List[int] = field(default_factory=list)   # 父权利要求
    metadata: Dict[str, Any] = field(default_factory=dict)  # 其他元数据
    special_tokens: List[str] = field(default_factory=list)  # 特殊标记（化学式等）
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "content": self.content,
            "chunk_id": self.chunk_id,
            "section": self.section.value,
            "patent_id": self.patent_id,
            "patent_title": self.patent_title,
            "ipc_classes": self.ipc_classes,
            "claim_numbers": self.claim_numbers,
            "parent_claims": self.parent_claims,
            "metadata": self.metadata,
            "special_tokens": self.special_tokens
        }


@dataclass
class ChunkingConfig:
    """分块配置"""
    max_chunk_size: int = 500                    # 最大分块大小（字符）
    min_chunk_size: int = 50                     # 最小分块大小（字符）
    overlap_size: int = 50                       # 重叠大小
    chunk_by_section: bool = True                # 按章节分块
    keep_claim_dependency: bool = True          # 保持权利要求依赖关系
    protect_chemicals: bool = True              # 保护化学式不被切断
    protect_sequences: bool = True              # 保护生物序列不被切断
    include_metadata: bool = True                # 包含元数据
    include_section_title: bool = True           # 包含章节标题


class ChemicalProtector:
    """化学式保护器"""
    
    # 化学式正则模式
    CHEMICAL_PATTERNS = [
        # 锂离子电池材料
        r"Li[A-Z][a-z]?\d*O\d*",                          # LiCoO2, LiFePO4
        r"Li\d*[A-Z]\d*[A-Z]\d*O\d+",                     # LiNi0.8Co0.1Mn0.1O2
        r"Li(NCM|NCA|LFP)",                              # 简称形式
        
        # 通用化学式
        r"[A-Z][a-z]?\d*[A-Z][a-z]?\d*[A-Z][a-z]?\d+",  # 通用化合物
        r"[A-Z]{2,}\d*",                                 # 元素组合
        r"C\d+H\d+[NOPS]?\d*",                           # 有机化合物
        r"C\d+H\d+",                                    # 烃类
        
        # 钙钛矿材料
        r"FAPbI\d",                                     # 甲脒铅碘
        r"MAPbI\d",                                     # 甲胺铅碘
        r"CsPbI\d",                                     # 铯铅碘
        
        # 希腊字母开头的化学式
        r"α-?\w+", r"β-?\w+", r"γ-?\w+",               # α-Fe2O3等
        
        # 带括号的化学式
        r"\([A-Z][a-z]?\d*\)\d+",                       # (Li)2O等
    ]
    
    # 生物序列模式
    SEQUENCE_PATTERNS = [
        # DNA/RNA序列
        r"[ATCGUN]{10,}",                                # 10个以上核苷酸
        r"[atcgun]{10,}",
        
        # 氨基酸序列
        r"[A-V格赖丝]{6,}",                              # 6个以上氨基酸
        r"[A-Z][a-z]{2,}[A-Z][a-z]{2,}[A-Z][a-z]{2,}",  # 标准氨基酸
        
        # 蛋白/基因标记
        r"[A-Z]{2,}-\d+",                                # 蛋白标记
        r"[A-Z]{1,2}\d+[A-Z]{1,2}",                      # 基因标记
    ]
    
    def __init__(self, custom_chemical_patterns: List[str] = None):
        """
        初始化化学式保护器
        
        Args:
            custom_chemical_patterns: 自定义化学式模式
        """
        patterns = self.CHEMICAL_PATTERNS.copy()
        if custom_chemical_patterns:
            patterns.extend(custom_chemical_patterns)
        
        self.chemical_regex = re.compile('|'.join(patterns), re.IGNORECASE)
        self.sequence_regex = re.compile('|'.join(self.SEQUENCE_PATTERNS))
        
        # 标记符号
        self.token_marker = "〖SPECIAL_TOKEN_{}〗"
    
    def protect(self, text: str) -> Tuple[str, List[str]]:
        """
        保护文本中的特殊内容
        
        Args:
            text: 输入文本
            
        Returns:
            (标记后的文本, 原始内容列表)
        """
        tokens = []
        token_count = 0
        
        # 保护化学式
        def replace_chemical(match):
            nonlocal token_count
            token = self.token_marker.format(token_count)
            tokens.append(match.group())
            token_count += 1
            return token
        
        protected_text = self.chemical_regex.sub(replace_chemical, text)
        
        # 保护生物序列
        def replace_sequence(match):
            nonlocal token_count
            token = self.token_marker.format(token_count)
            tokens.append(match.group())
            token_count += 1
            return token
        
        protected_text = self.sequence_regex.sub(replace_sequence, protected_text)
        
        return protected_text, tokens
    
    def restore(self, text: str, tokens: List[str]) -> str:
        """
        恢复被保护的文本
        
        Args:
            text: 标记后的文本
            tokens: 原始内容列表
            
        Returns:
            恢复后的文本
        """
        restored_text = text
        
        for i, token in enumerate(tokens):
            marker = self.token_marker.format(i)
            restored_text = restored_text.replace(marker, token)
        
        return restored_text


class PatentSectionParser:
    """专利章节解析器"""
    
    # 章节标题模式
    SECTION_PATTERNS = {
        PatentSection.TITLE: [
            r"^(.+?)\s*\(?\d{4}[-.年]\d{2}[-.月]\d{2}\)?",  # 专利标题通常包含日期
        ],
        PatentSection.ABSTRACT: [
            r"^(?:摘要|ABSTRACT)[:：]?\s*(.+?)(?:\n|$)",
            r"本发明涉及?(.+?)(?:，|\。|$)",
        ],
        PatentSection.TECHNICAL_FIELD: [
            r"技术领域[:：]\s*(.+?)(?=\n|$)",
            r"本发明属于?(.+?)(?:技术|领域)(?:，|\。|$)",
        ],
        PatentSection.BACKGROUND: [
            r"背景技术[:：]?\s*(.+?)(?=发明内容|$)",
            r"现有技术[:：]?\s*(.+?)(?=发明内容|$)",
        ],
        PatentSection.INVENTION_CONTENT: [
            r"发明内容[:：]?\s*(.+?)(?=具体实施方式|权利要求|$)",
            r"发明概要[:：]?\s*(.+?)(?=具体实施方式|权利要求|$)",
        ],
        PatentSection.CLAIMS: [
            r"权利要求书[:：]?\s*(.+?)(?=具体实施方式|附图|$)",
        ],
        PatentSection.DETAILED_DESCRIPTION: [
            r"具体实施方式[:：]?\s*(.+?)(?=权利要求|附图|$)",
            r"详细说明[:：]?\s*(.+?)(?=权利要求|附图|$)",
            r"实施例[:：]?\s*(.+?)(?=权利要求|$)",
        ],
        PatentSection.DRAWINGS: [
            r"附图说明[:：]?\s*(.+?)(?=\n|$)",
        ],
    }
    
    # 权利要求模式
    CLAIM_PATTERN = re.compile(
        r"^(\d+)[.．、]\s*(?:独立)?权利要求\s*(\d+)?.*?(?=\n\d+[.．、]|\Z)",
        re.DOTALL | re.MULTILINE
    )
    
    # 独立/从属权利要求模式
    INDEPENDENT_CLAIM_PATTERN = re.compile(
        r"^(\d+)[.．、]\s*独立权利要求\s*\d*[.．、]",
        re.MULTILINE
    )
    
    DEPENDENT_CLAIM_PATTERN = re.compile(
        r"根据权利要求\s*(\d+)(?:[,，和及]\s*(\d+))*",
        re.MULTILINE
    )
    
    def __init__(self):
        """初始化章节解析器"""
        self.section_compiled = {}
        for section, patterns in self.SECTION_PATTERNS.items():
            self.section_compiled[section] = [
                re.compile(p, re.DOTALL | re.MULTILINE) for p in patterns
            ]
    
    def parse_sections(self, text: str) -> Dict[PatentSection, str]:
        """
        解析专利文档的章节结构
        
        Args:
            text: 专利文档文本
            
        Returns:
            章节到内容的映射
        """
        sections = {}
        
        # 尝试每种章节模式
        for section, patterns in self.section_compiled.items():
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    content = match.group(1).strip()
                    if len(content) > 10:  # 过滤太短的内容
                        sections[section] = content
                        break
        
        return sections
    
    def parse_claims(self, text: str) -> List[Dict[str, Any]]:
        """
        解析权利要求
        
        Args:
            text: 权利要求文本
            
        Returns:
            权利要求列表，每个包含编号、内容、类型等
        """
        claims = []
        
        # 分割权利要求
        lines = text.split('\n')
        current_claim = None
        current_content = []
        
        for line in lines:
            # 检测权利要求编号
            match = re.match(r'^(\d+)[.．、]\s*(.*)$', line.strip())
            
            if match:
                # 保存之前的权利要求
                if current_claim is not None:
                    claims.append({
                        "number": current_claim,
                        "content": '\n'.join(current_content).strip(),
                        "type": self._classify_claim(current_content)
                    })
                
                # 开始新的权利要求
                current_claim = int(match.group(1))
                current_content = [match.group(2)]
            elif current_claim is not None:
                current_content.append(line)
        
        # 保存最后一个
        if current_claim is not None:
            claims.append({
                "number": current_claim,
                "content": '\n'.join(current_content).strip(),
                "type": self._classify_claim(current_content)
            })
        
        return claims
    
    def _classify_claim(self, content: List[str]) -> str:
        """分类权利要求类型"""
        content_text = '\n'.join(content)
        
        if "独立权利要求" in content_text:
            return "independent"
        elif "根据权利要求" in content_text:
            return "dependent"
        else:
            return "independent"  # 默认作为独立权利要求
    
    def extract_parent_claims(self, claim_content: str) -> List[int]:
        """
        提取从属权利要求的父权利要求
        
        Args:
            claim_content: 权利要求内容
            
        Returns:
            父权利要求编号列表
        """
        parents = []
        
        for match in self.DEPENDENT_CLAIM_PATTERN.finditer(claim_content):
            # 提取所有引用的权利要求编号
            for group in match.groups():
                if group and group.isdigit():
                    parents.append(int(group))
        
        return list(set(parents))  # 去重


class PatentChunker:
    """专利文档分块器"""
    
    def __init__(
        self,
        config: ChunkingConfig = None,
        domain_config: Dict[str, Any] = None
    ):
        """
        初始化专利分块器
        
        Args:
            config: 分块配置
            domain_config: 领域配置
        """
        self.config = config or ChunkingConfig()
        self.domain_config = domain_config or {}
        
        # 初始化组件
        self.section_parser = PatentSectionParser()
        self.chemical_protector = ChemicalProtector(
            custom_chemical_patterns=self.domain_config.get("formula_patterns", [])
        )
    
    def chunk(
        self,
        text: str,
        patent_id: str = "",
        metadata: Dict[str, Any] = None
    ) -> List[Chunk]:
        """
        对专利文档进行分块
        
        Args:
            text: 专利文档文本
            patent_id: 专利ID
            metadata: 专利元数据
            
        Returns:
            分块列表
        """
        metadata = metadata or {}
        chunks = []
        chunk_counter = 0
        
        # 提取专利标题
        title = metadata.get("title", "")
        if not title:
            title_match = re.search(r'^[^。\n]+', text)
            if title_match:
                title = title_match.group().strip()
        
        # 提取IPC分类
        ipc_classes = metadata.get("ipc_classes", [])
        
        # 保护化学式和生物序列
        protected_text, special_tokens = self.chemical_protector.protect(text)
        
        # 按章节分块
        if self.config.chunk_by_section:
            chunks = self._chunk_by_section(
                protected_text,
                patent_id,
                title,
                ipc_classes,
                special_tokens,
                metadata
            )
        else:
            # 简单分块
            chunks = self._chunk_simple(
                protected_text,
                patent_id,
                title,
                ipc_classes,
                special_tokens,
                metadata
            )
        
        logger.info(f"专利 {patent_id} 分块完成，共 {len(chunks)} 个块")
        
        return chunks
    
    def _chunk_by_section(
        self,
        text: str,
        patent_id: str,
        title: str,
        ipc_classes: List[str],
        special_tokens: List[str],
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """按章节分块"""
        chunks = []
        chunk_counter = 0
        
        # 解析章节
        sections = self.section_parser.parse_sections(text)
        
        # 处理摘要（单独一块）
        if PatentSection.ABSTRACT in sections:
            abstract = sections[PatentSection.ABSTRACT]
            chunk = Chunk(
                content=abstract,
                chunk_id=f"{patent_id}_abstract",
                section=PatentSection.ABSTRACT,
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                metadata={"original_section": "摘要"},
                special_tokens=[t for t in special_tokens if t in abstract]
            )
            chunks.append(chunk)
            chunk_counter += 1
        
        # 处理权利要求
        if PatentSection.CLAIMS in sections:
            claim_chunks = self._chunk_claims(
                sections[PatentSection.CLAIMS],
                patent_id,
                title,
                ipc_classes,
                special_tokens
            )
            chunks.extend(claim_chunks)
            chunk_counter += len(claim_chunks)
        
        # 处理其他章节
        section_order = [
            PatentSection.TECHNICAL_FIELD,
            PatentSection.BACKGROUND,
            PatentSection.INVENTION_CONTENT,
            PatentSection.DETAILED_DESCRIPTION,
        ]
        
        for section in section_order:
            if section in sections:
                content = sections[section]
                section_chunks = self._split_large_chunk(
                    content,
                    patent_id,
                    section,
                    title,
                    ipc_classes,
                    special_tokens,
                    metadata
                )
                chunks.extend(section_chunks)
                chunk_counter += len(section_chunks)
        
        # 如果没有识别出章节，使用简单分块
        if not chunks:
            chunks = self._chunk_simple(
                text,
                patent_id,
                title,
                ipc_classes,
                special_tokens,
                metadata
            )
        
        return chunks
    
    def _chunk_claims(
        self,
        claims_text: str,
        patent_id: str,
        title: str,
        ipc_classes: List[str],
        special_tokens: List[str]
    ) -> List[Chunk]:
        """分块权利要求"""
        chunks = []
        
        # 解析权利要求
        claims = self.section_parser.parse_claims(claims_text)
        
        # 建立从属关系
        parent_map = {}  # 从属权利要求 -> 父权利要求
        
        for claim in claims:
            if claim["type"] == "dependent":
                parents = self.section_parser.extract_parent_claims(claim["content"])
                parent_map[claim["number"]] = parents
        
        for claim in claims:
            claim_num = claim["number"]
            content = claim["content"]
            
            # 对于从属权利要求，添加父权利要求上下文
            if claim["type"] == "dependent" and self.config.keep_claim_dependency:
                parent_contents = []
                for parent_num in parent_map.get(claim_num, []):
                    # 找到父权利要求内容
                    for pc in claims:
                        if pc["number"] == parent_num:
                            parent_contents.append(pc["content"])
                            break
                
                if parent_contents:
                    # 精简父权利要求内容
                    context = "\n".join([
                        self._simplify_claim(c) for c in parent_contents
                    ])
                    content = f"[引用独立权利要求]: {context}\n[本权利要求]: {content}"
            
            chunk = Chunk(
                content=content,
                chunk_id=f"{patent_id}_claim_{claim_num}",
                section=(
                    PatentSection.CLAIM_INDEPENDENT 
                    if claim["type"] == "independent" 
                    else PatentSection.CLAIM_DEPENDENT
                ),
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                claim_numbers=[claim_num],
                parent_claims=parent_map.get(claim_num, []),
                metadata={
                    "claim_type": claim["type"],
                    "original_section": "权利要求书"
                },
                special_tokens=[t for t in special_tokens if t in content]
            )
            chunks.append(chunk)
        
        return chunks
    
    def _simplify_claim(self, content: str) -> str:
        """精简权利要求内容"""
        # 移除多余空白，保留核心结构
        lines = [l.strip() for l in content.split('\n') if l.strip()]
        
        # 保留前3行（通常包含独立权利要求的核心技术特征）
        if len(lines) > 3:
            return '\n'.join(lines[:3]) + "..."
        return '\n'.join(lines)
    
    def _split_large_chunk(
        self,
        content: str,
        patent_id: str,
        section: PatentSection,
        title: str,
        ipc_classes: List[str],
        special_tokens: List[str],
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """分割过大的分块"""
        chunks = []
        
        if len(content) <= self.config.max_chunk_size:
            chunk = Chunk(
                content=content,
                chunk_id=f"{patent_id}_{section.value}_{0}",
                section=section,
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                metadata={
                    "original_section": section.value
                },
                special_tokens=[t for t in special_tokens if t in content]
            )
            chunks.append(chunk)
            return chunks
        
        # 按段落分割
        paragraphs = self._split_paragraphs(content)
        
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para_size = len(para)
            
            if current_size + para_size <= self.config.max_chunk_size:
                current_chunk.append(para)
                current_size += para_size
            else:
                # 保存当前块
                if current_chunk:
                    chunk = Chunk(
                        content='\n'.join(current_chunk),
                        chunk_id=f"{patent_id}_{section.value}_{len(chunks)}",
                        section=section,
                        patent_id=patent_id,
                        patent_title=title,
                        ipc_classes=ipc_classes,
                        metadata={
                            "original_section": section.value
                        },
                        special_tokens=[t for t in special_tokens if t in content]
                    )
                    chunks.append(chunk)
                
                # 开始新块
                current_chunk = [para]
                current_size = para_size
        
        # 保存最后一个块
        if current_chunk:
            chunk = Chunk(
                content='\n'.join(current_chunk),
                chunk_id=f"{patent_id}_{section.value}_{len(chunks)}",
                section=section,
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                metadata={
                    "original_section": section.value
                },
                special_tokens=[t for t in special_tokens if t in content]
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """按段落分割"""
        # 按双换行分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        # 过滤空段落
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return paragraphs
    
    def _chunk_simple(
        self,
        text: str,
        patent_id: str,
        title: str,
        ipc_classes: List[str],
        special_tokens: List[str],
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """简单分块策略"""
        chunks = []
        
        if len(text) <= self.config.max_chunk_size:
            chunk = Chunk(
                content=text,
                chunk_id=f"{patent_id}_full",
                section=PatentSection.UNKNOWN,
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                metadata=metadata,
                special_tokens=special_tokens
            )
            chunks.append(chunk)
            return chunks
        
        # 按固定大小和重叠分割
        start = 0
        chunk_idx = 0
        
        while start < len(text):
            end = start + self.config.max_chunk_size
            
            chunk = Chunk(
                content=text[start:end],
                chunk_id=f"{patent_id}_chunk_{chunk_idx}",
                section=PatentSection.UNKNOWN,
                patent_id=patent_id,
                patent_title=title,
                ipc_classes=ipc_classes,
                metadata={
                    **metadata,
                    "chunk_index": chunk_idx,
                    "chunk_start": start,
                    "chunk_end": end
                },
                special_tokens=[
                    t for t in special_tokens 
                    if start <= text.find(t) < end if text.find(t) >= 0
                ]
            )
            chunks.append(chunk)
            
            start = end - self.config.overlap_size
            chunk_idx += 1
        
        return chunks
    
    def add_context(self, chunk: Chunk) -> Chunk:
        """
        为分块添加上下文
        
        Args:
            chunk: 原始分块
            
        Returns:
            添加上下文后的分块
        """
        if self.config.include_metadata:
            context_parts = []
            
            # 添加专利标题
            if chunk.patent_title:
                context_parts.append(f"专利标题: {chunk.patent_title}")
            
            # 添加IPC分类
            if chunk.ipc_classes:
                context_parts.append(f"IPC分类: {', '.join(chunk.ipc_classes)}")
            
            # 添加章节标题
            if self.config.include_section_title:
                section_names = {
                    PatentSection.ABSTRACT: "摘要",
                    PatentSection.TECHNICAL_FIELD: "技术领域",
                    PatentSection.BACKGROUND: "背景技术",
                    PatentSection.INVENTION_CONTENT: "发明内容",
                    PatentSection.DETAILED_DESCRIPTION: "具体实施方式",
                    PatentSection.CLAIM_INDEPENDENT: "独立权利要求",
                    PatentSection.CLAIM_DEPENDENT: "从属权利要求",
                }
                section_name = section_names.get(chunk.section, chunk.section.value)
                context_parts.append(f"章节: {section_name}")
            
            # 添加权利要求编号
            if chunk.claim_numbers:
                context_parts.append(f"权利要求: {', '.join(map(str, chunk.claim_numbers))}")
            
            if context_parts:
                context = " | ".join(context_parts)
                chunk.content = f"[{context}]\n{chunk.content}"
        
        return chunk


# 便捷函数
def create_patent_chunker(
    domain: str = None,
    config: ChunkingConfig = None
) -> PatentChunker:
    """
    创建专利分块器
    
    Args:
        domain: 领域名称 (new_energy, new_material, biomed)
        config: 分块配置
        
    Returns:
        专利分块器实例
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
    
    return PatentChunker(config=config, domain_config=domain_config)
