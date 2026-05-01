# 专利智能检索RAG系统 - 全流程改进方案

> 本文档从数据摄入、检索、工作流、答案生成、系统架构、性能优化、用户体验七大维度，提出系统性的改进方向。

---

## 📊 改进总览

| 维度 | 改进项数 | 优先级分布 | 预计收益 |
|------|---------|-----------|---------|
| 数据摄入层 | 6项 | P0×2, P1×3, P2×1 | 召回率+15%, 处理速度+50% |
| 向量检索层 | 8项 | P0×3, P1×3, P2×2 | 检索精度+20%, 延迟-40% |
| 工作流层 | 5项 | P0×2, P1×2, P2×1 | 准确率+25%, 可解释性提升 |
| 重排序层 | 4项 | P0×1, P1×2, P2×1 | 排序精度+15% |
| 答案生成层 | 6项 | P0×2, P1×3, P2×1 | 答案质量+30%, 幻觉率-50% |
| 系统架构层 | 5项 | P0×1, P1×3, P2×1 | 可扩展性+100%, 稳定性提升 |
| 用户体验层 | 4项 | P1×3, P2×1 | 用户满意度+40% |

---

## 一、数据摄入层改进

### 1.1 专利PDF深度解析 (P0)

**当前问题：**
```python
# 现状：仅提取纯文本，丢失结构信息
def _parse_pdf(self, path: Path) -> Dict[str, Any]:
    text = ""
    for page in doc:
        text += page.get_text()  # ❌ 丢失表格、公式、图片
```

**改进方案：**
```python
class PatentPDFParser:
    """专业专利PDF解析器"""
    
    def parse(self, pdf_path: str) -> Dict[str, Any]:
        result = {
            "metadata": self._extract_metadata(pdf_path),      # 专利号、申请人、日期
            "sections": self._extract_sections(pdf_path),      # 技术领域、背景、摘要、权利要求
            "claims": self._extract_claims(pdf_path),          # 权利要求书（结构化）
            "tables": self._extract_tables(pdf_path),          # 表格数据
            "formulas": self._extract_formulas(pdf_path),      # 化学式/数学公式
            "figures": self._extract_figures(pdf_path),        # 附图说明
            "sequences": self._extract_sequences(pdf_path),    # 生物序列
        }
        return result
    
    def _extract_claims(self, pdf_path) -> List[Dict]:
        """结构化权利要求"""
        # 识别独立权利要求和从属权利要求
        # 解析技术特征层级
        # 提取保护范围关键信息
        pass
    
    def _extract_formulas(self, pdf_path) -> List[Dict]:
        """化学式/数学公式提取"""
        # 使用ChemDataExtractor识别化学式
        # 使用Mathpix OCR识别复杂公式
        # 标准化为SMILES/InChI格式
        pass
```

**技术栈：**
- **PyMuPDF** - 基础PDF解析
- **pdfplumber** - 表格提取
- **ChemDataExtractor** - 化学式识别
- **PaddleOCR** - 公式OCR

**预期收益：**
- 权利要求解析准确率：85% → 95%
- 化学式识别准确率：60% → 90%
- 表格数据提取准确率：70% → 92%

---

### 1.2 专利XML标准格式解析 (P0)

**当前问题：**
未充分利用专利XML的结构化数据（WIPO ST.36标准）

**改进方案：**
```python
class PatentXMLParser:
    """WIPO ST.36 XML解析器"""
    
    NAMESPACES = {
        'pat': 'http://www.wipo.int/standards/XMLSchema/ST96',
        'com': 'http://www.wipo.int/standards/XMLSchema/ST96/Common',
    }
    
    def parse(self, xml_path: str) -> Dict[str, Any]:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        return {
            "patent_id": self._get_patent_id(root),
            "title": self._get_title(root),
            "abstract": self._get_abstract(root),
            "applicants": self._get_applicants(root),
            "inventors": self._get_inventors(root),
            "ipc_classes": self._get_ipc_classes(root),
            "cpc_classes": self._get_cpc_classes(root),
            "priority": self._get_priority(root),
            "claims": self._parse_claims_structure(root),  # 结构化权利要求
            "description": self._parse_description_sections(root),
            "citations": self._get_citations(root),  # 引用专利
        }
    
    def _parse_claims_structure(self, root) -> List[Dict]:
        """解析权利要求层级结构"""
        claims = []
        for claim in root.findall('.//pat:Claim', self.NAMESPACES):
            claim_data = {
                "number": claim.get('number'),
                "type": "independent" if self._is_independent(claim) else "dependent",
                "text": self._get_claim_text(claim),
                "depends_on": self._get_dependency(claim),  # 从属权利要求依赖关系
                "features": self._extract_features(claim),   # 技术特征提取
            }
            claims.append(claim_data)
        return claims
```

**数据源支持：**
- 中国专利：CNIPA XML格式
- 美国专利：USPTO XML格式
- 欧洲专利：EPO XML格式
- PCT专利：WIPO XML格式

---

### 1.3 智能分块策略 (P1)

**当前问题：**
```python
# 现状：固定长度分块，可能切断关键信息
chunk_size = 512
chunk_overlap = 50
```

**改进方案：**
```python
class PatentChunker:
    """专利文档智能分块器"""
    
    def __init__(self):
        self.strategies = {
            "semantic": SemanticChunker(),      # 语义分块
            "structure": StructureChunker(),    # 结构分块
            "claim": ClaimChunker(),            # 权利要求分块
            "formula": FormulaChunker(),        # 化学式保护分块
        }
    
    def chunk(self, patent: Dict) -> List[Dict]:
        """智能分块"""
        chunks = []
        
        # 1. 结构化分块：按专利章节
        sections = patent.get("sections", {})
        for section_name, content in sections.items():
            if section_name == "claims":
                # 权利要求特殊处理：每个权利要求独立分块
                chunks.extend(self._chunk_claims(content))
            elif section_name in ["abstract", "summary"]:
                # 摘要和发明内容：语义分块
                chunks.extend(self.strategies["semantic"].chunk(content))
            else:
                # 其他章节：结构分块
                chunks.extend(self.strategies["structure"].chunk(content))
        
        # 2. 化学式/序列保护：不切断
        chunks = self._protect_formulas(chunks, patent.get("formulas", []))
        
        # 3. 上下文增强
        chunks = self._enhance_context(chunks, patent)
        
        return chunks
    
    def _chunk_claims(self, claims: List[Dict]) -> List[Dict]:
        """权利要求分块策略"""
        chunks = []
        for claim in claims:
            # 独立权利要求：完整保留
            if claim["type"] == "independent":
                chunks.append({
                    "content": claim["text"],
                    "type": "independent_claim",
                    "claim_number": claim["number"],
                    "metadata": {
                        "protection_scope": self._extract_scope(claim),
                    }
                })
            # 从属权利要求：附带依赖的独立权利要求上下文
            else:
                dependent_context = self._get_dependent_context(claim, claims)
                chunks.append({
                    "content": f"[独立权要{claim['depends_on']}]{dependent_context}\n\n[从属权要{claim['number']}]{claim['text']}",
                    "type": "dependent_claim",
                    "depends_on": claim["depends_on"],
                })
        return chunks
```

**分块策略对比：**

| 策略 | 适用场景 | 优势 | 劣势 |
|------|---------|------|------|
| 固定长度 | 通用文本 | 简单 | 可能切断语义 |
| 语义分块 | 摘要、说明书 | 语义完整 | 计算成本高 |
| 结构分块 | 专利章节 | 结构清晰 | 需要解析器 |
| 权利要求分块 | 权利要求书 | 保护范围完整 | 需要领域知识 |
| 化学式保护 | 含化学式专利 | 分子完整性 | 需要化学解析 |

---

### 1.4 增量索引更新 (P1)

**当前问题：**
每次更新需要重建全量索引，大规模数据时效率低

**改进方案：**
```python
class IncrementalIndexer:
    """增量索引管理器"""
    
    def __init__(self, vector_store, bm25_store):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.change_log = ChangeLogManager()
    
    def update(self, patents: List[Dict], mode: str = "upsert"):
        """增量更新索引"""
        for patent in patents:
            patent_id = patent["id"]
            
            # 检查是否存在
            existing = self.vector_store.get(patent_id)
            
            if existing and mode == "upsert":
                # 更新：先删除旧向量，再添加新向量
                self.vector_store.delete(patent_id)
                self._add_patent(patent)
                self.change_log.log("update", patent_id)
                
            elif not existing:
                # 新增
                self._add_patent(patent)
                self.change_log.log("add", patent_id)
    
    def delete(self, patent_ids: List[str]):
        """删除索引"""
        for patent_id in patent_ids:
            self.vector_store.delete(patent_id)
            self.bm25_store.delete(patent_id)
            self.change_log.log("delete", patent_id)
    
    def get_changes(self, since: datetime) -> List[Dict]:
        """获取变更记录"""
        return self.change_log.get_changes(since)
```

**Milvus增量更新：**
```python
# Milvus支持高效的增量操作
collection.delete(f"patent_id in {patent_ids}")  # 删除
collection.insert(new_vectors)                    # 插入
# 无需重建索引，自动更新
```

---

### 1.5 多模态数据处理 (P1)

**改进方案：**
```python
class MultiModalProcessor:
    """多模态专利数据处理"""
    
    def __init__(self):
        self.image_encoder = CLIPModel()        # 图像编码
        self.chem_encoder = MolFormerModel()    # 分子编码
        self.seq_encoder = ESMModel()           # 蛋白质序列编码
    
    def process_patent(self, patent: Dict) -> Dict:
        """处理多模态数据"""
        result = {"text_chunks": [], "multimodal_chunks": []}
        
        # 1. 处理化学结构图
        for fig in patent.get("chemical_figures", []):
            # 使用MolFormer编码分子结构
            mol_embedding = self.chem_encoder.encode(fig["smiles"])
            result["multimodal_chunks"].append({
                "type": "chemical_structure",
                "smiles": fig["smiles"],
                "embedding": mol_embedding,
                "metadata": {"source": fig["source"]}
            })
        
        # 2. 处理生物序列
        for seq in patent.get("sequences", []):
            if seq["type"] == "protein":
                seq_embedding = self.seq_encoder.encode(seq["sequence"])
            elif seq["type"] == "dna":
                seq_embedding = self.dna_encoder.encode(seq["sequence"])
            
            result["multimodal_chunks"].append({
                "type": "biological_sequence",
                "sequence": seq["sequence"],
                "embedding": seq_embedding,
                "metadata": {"type": seq["type"]}
            })
        
        # 3. 处理附图
        for figure in patent.get("figures", []):
            img_embedding = self.image_encoder.encode(figure["image"])
            result["multimodal_chunks"].append({
                "type": "figure",
                "description": figure["description"],
                "embedding": img_embedding,
            })
        
        return result
```

**支持的模态：**
- 📷 **专利附图** - CLIP图像编码
- 🧪 **化学结构** - MolFormer/ChemBERTa分子编码
- 🧬 **生物序列** - ESM/ProtTrans蛋白质编码
- 📊 **数据表格** - 结构化提取+向量化

---

### 1.6 数据质量检测 (P2)

**改进方案：**
```python
class DataQualityChecker:
    """数据质量检测器"""
    
    def check(self, patent: Dict) -> QualityReport:
        """检测专利数据质量"""
        report = QualityReport()
        
        # 1. 完整性检查
        required_fields = ["id", "title", "abstract", "ipc_classes"]
        for field in required_fields:
            if not patent.get(field):
                report.add_issue("missing_field", field, severity="error")
        
        # 2. 格式检查
        if patent.get("ipc_classes"):
            for ipc in patent["ipc_classes"]:
                if not self._validate_ipc_format(ipc):
                    report.add_issue("invalid_ipc", ipc, severity="warning")
        
        # 3. 语言检测
        lang = self._detect_language(patent.get("content", ""))
        if lang not in ["zh", "en"]:
            report.add_issue("unsupported_language", lang, severity="warning")
        
        # 4. 重复检测
        if self._is_duplicate(patent):
            report.add_issue("duplicate_patent", patent["id"], severity="error")
        
        # 5. 截断检测
        if self._is_truncated(patent.get("content", "")):
            report.add_issue("truncated_content", severity="warning")
        
        return report
```

---

## 二、向量检索层改进

### 2.1 多向量索引策略 (P0)

**当前问题：**
全文只生成一个向量，丢失局部细节信息

**改进方案：**
```python
class MultiVectorIndexer:
    """多向量索引策略"""
    
    def __init__(self):
        self.strategies = {
            "colbert": ColBERTStrategy(),      # ColBERT late interaction
            "hyde": HyDEStrategy(),            # Hypothetical Document Embeddings
            "summary": SummaryStrategy(),      # 摘要向量
            "title": TitleStrategy(),          # 标题向量
        }
    
    def index_patent(self, patent: Dict) -> List[Dict]:
        """生成多向量"""
        vectors = []
        
        # 1. 标题向量（高权重）
        vectors.append({
            "type": "title",
            "content": patent["title"],
            "weight": 1.5,
        })
        
        # 2. 摘要向量
        vectors.append({
            "type": "abstract",
            "content": patent["abstract"],
            "weight": 1.3,
        })
        
        # 3. 权利要求向量（每个独立权利要求）
        for claim in patent.get("independent_claims", []):
            vectors.append({
                "type": "claim",
                "content": claim["text"],
                "claim_number": claim["number"],
                "weight": 1.2,
            })
        
        # 4. ColBERT向量（细粒度token级向量）
        if self.use_colbert:
            colbert_vectors = self.strategies["colbert"].encode(patent["content"])
            vectors.append({
                "type": "colbert",
                "vectors": colbert_vectors,  # 每个token一个向量
            })
        
        # 5. HyDE向量（假设性文档）
        if self.use_hyde:
            hypothetical_docs = self.strategies["hyde"].generate(patent)
            vectors.extend(hypothetical_docs)
        
        return vectors
```

**ColBERT Late Interaction：**
```python
# 传统检索：query和doc各一个向量
query_vec = encoder(query)      # [1, 768]
doc_vec = encoder(doc)          # [1, 768]
score = cosine(query_vec, doc_vec)

# ColBERT：query每个token和doc每个token计算MaxSim
query_vecs = encoder(query)     # [query_len, 128]
doc_vecs = encoder(doc)         # [doc_len, 128]

def maxsim(query_vecs, doc_vecs):
    score = 0
    for q_vec in query_vecs:
        max_sim = max(cosine(q_vec, d_vec) for d_vec in doc_vecs)
        score += max_sim
    return score

# 优势：保留细粒度匹配信息，提升长文档检索效果
```

---

### 2.2 分片检索策略 (P0)

**当前问题：**
大规模数据时，单collection检索效率下降

**改进方案：**
```python
class ShardedRetriever:
    """分片检索器"""
    
    def __init__(self, milvus_config):
        # 按IPC分类分片
        self.shards = {
            "H01M": MilvusCollection("patents_h01m"),  # 电池
            "H02S": MilvusCollection("patents_h02s"),  # 光伏
            "C12N": MilvusCollection("patents_c12n"),  # 基因工程
            "A61K": MilvusCollection("patents_a61k"),  # 药物
            "default": MilvusCollection("patents_default"),
        }
    
    def search(self, query: str, ipc_hints: List[str] = None) -> List[Dict]:
        """分片检索"""
        # 1. 确定目标分片
        target_shards = self._route_to_shards(ipc_hints)
        
        # 2. 并行检索多个分片
        results = []
        with ThreadPoolExecutor() as executor:
            futures = []
            for shard_name in target_shards:
                shard = self.shards[shard_name]
                futures.append(executor.submit(shard.search, query, top_k=50))
            
            for future in as_completed(futures):
                results.extend(future.result())
        
        # 3. 合并结果
        return self._merge_results(results)
    
    def _route_to_shards(self, ipc_hints: List[str]) -> List[str]:
        """IPC路由"""
        if not ipc_hints:
            return ["default"]
        
        shards = set()
        for ipc in ipc_hints:
            main_class = ipc[:4]  # 如 H01M, C12N
            if main_class in self.shards:
                shards.add(main_class)
            else:
                shards.add("default")
        
        return list(shards)
```

**分片策略对比：**

| 策略 | 适用场景 | 分片数量 | 检索延迟 |
|------|---------|---------|---------|
| IPC分片 | 领域明确 | ~100个 | 最优 |
| 时间分片 | 时效性强 | 按年/月 | 良好 |
| 哈希分片 | 均匀分布 | 自定义 | 中等 |
| 动态分片 | 自动扩展 | 自动调整 | 依赖数据量 |

---

### 2.3 查询理解增强 (P0)

**当前问题：**
```python
# 现状：简单关键词提取
keywords = self._extract_keywords(query)
```

**改进方案：**
```python
class PatentQueryUnderstanding:
    """专利查询深度理解"""
    
    def analyze(self, query: str) -> QueryAnalysis:
        """分析查询意图"""
        result = QueryAnalysis()
        
        # 1. 实体识别
        result.entities = self._extract_entities(query)
        # - 化学物质：磷酸铁锂、LiFePO4
        # - 技术术语：固态电池、CRISPR
        # - 组织机构：宁德时代、辉瑞
        # - IPC分类：H01M（识别查询中提及的分类）
        
        # 2. 意图识别
        result.intent = self._classify_intent(query)
        # - 技术调研："xxx技术的最新进展"
        # - 侵权检索："xxx是否侵犯专利"
        # - 竞品分析："xxx公司的专利布局"
        # - 空白点发现："xxx领域还有哪些机会"
        
        # 3. 查询改写
        result.rewrites = self._rewrite_query(query, result)
        # - 同义扩展："磷酸铁锂" → ["LFP", "LiFePO4", "磷酸铁锂"]
        # - 上位扩展："三元锂电池" → ["锂离子电池", "二次电池"]
        # - 下位扩展："电池正极" → ["磷酸铁锂正极", "三元正极", "钴酸锂正极"]
        
        # 4. 约束提取
        result.constraints = self._extract_constraints(query)
        # - 时间约束："2020年以来"、"近5年"
        # - 地域约束："中国专利"、"美国专利"
        # - 申请人约束："宁德时代"、"比亚迪"
        
        # 5. 复杂查询拆解
        result.sub_queries = self._decompose_query(query)
        # "比较磷酸铁锂和三元锂电池的正极材料专利"
        # → ["磷酸铁锂正极材料专利", "三元锂电池正极材料专利", "对比分析"]
        
        return result
    
    def _extract_entities(self, query: str) -> List[Entity]:
        """实体识别"""
        entities = []
        
        # 化学物质识别
        chemicals = self.chem_ner.extract(query)
        for chem in chemicals:
            entities.append(Entity(
                text=chem.text,
                type="chemical",
                normalized=chem.smiles,  # 标准化为SMILES
                synonyms=self._get_chemical_synonyms(chem.text),
            ))
        
        # 技术术语识别（基于领域词典）
        tech_terms = self.domain_matcher.match(query)
        entities.extend(tech_terms)
        
        # IPC分类识别
        ipc_pattern = r'[A-H]\d{2}[A-Z]\d+/\d+'
        ipcs = re.findall(ipc_pattern, query)
        for ipc in ipcs:
            entities.append(Entity(
                text=ipc,
                type="ipc_class",
                description=self.ipc_lookup.get(ipc),
            ))
        
        return entities
```

---

### 2.4 向量量化与压缩 (P1)

**当前问题：**
1024维float32向量占用大量存储和内存

**改进方案：**
```python
class VectorQuantizer:
    """向量量化器"""
    
    def __init__(self, method: str = "pq"):
        self.method = method
        
    def quantize(self, vectors: np.ndarray) -> np.ndarray:
        """量化向量"""
        if self.method == "pq":
            # Product Quantization: 压缩比约8-16倍
            return self._product_quantize(vectors, m=64, nbits=8)
        elif self.method == "sq":
            # Scalar Quantization: 压缩比约4倍
            return self._scalar_quantize(vectors)
        elif self.method == "binary":
            # Binary Quantization: 压缩比约32倍
            return self._binary_quantize(vectors)
```

**Milvus量化配置：**
```python
# config/milvus.yaml
index_params:
  index_type: IVF_PQ    # Product Quantization
  params:
    nlist: 1024
    m: 64              # 子向量数量
    nbits: 8           # 每个子向量的比特数

# 存储对比：
# - float32: 1024 × 4 bytes = 4096 bytes
# - PQ(m=64, nbits=8): 64 × 1 byte = 64 bytes
# 压缩比：64x
```

---

### 2.5 混合检索权重自适应 (P1)

**当前问题：**
```python
# 固定权重
dense_weight = 0.7
sparse_weight = 0.3
```

**改进方案：**
```python
class AdaptiveHybridRetriever:
    """自适应混合检索"""
    
    def search(self, query: str) -> List[Dict]:
        """自适应权重混合检索"""
        # 1. 分析查询特征
        features = self._analyze_query_features(query)
        
        # 2. 动态调整权重
        weights = self._compute_weights(features)
        
        # 3. 分别检索
        dense_results = self.dense_search(query)
        sparse_results = self.sparse_search(query)
        
        # 4. 加权融合
        return self._weighted_fusion(dense_results, sparse_results, weights)
    
    def _compute_weights(self, features: Dict) -> Tuple[float, float]:
        """计算最优权重"""
        # 基于查询特征的权重调整
        # - 专业术语多 → sparse权重提高
        # - 语义复杂 → dense权重提高
        # - 包含化学式 → sparse权重提高
        
        sparse_score = 0.3  # 基础权重
        
        if features["has_chemical_formula"]:
            sparse_score += 0.15  # 化学式需要精确匹配
        
        if features["has_ipc_class"]:
            sparse_score += 0.10  # IPC分类精确匹配
        
        if features["term_specificity"] > 0.7:
            sparse_score += 0.10  # 高特异术语
        
        if features["query_length"] > 20:
            sparse_score -= 0.10  # 长查询依赖语义理解
        
        dense_score = 1 - sparse_score
        
        return dense_score, sparse_score
```

---

### 2.6 倒排索引优化 (P1)

**改进方案：**
```python
class PatentBM25Index:
    """专利专用BM25索引"""
    
    def __init__(self):
        self.index = None
        self.tokenizer = PatentTokenizer()
    
    def build(self, documents: List[Dict]):
        """构建优化索引"""
        tokenized = []
        for doc in documents:
            tokens = self.tokenizer.tokenize(
                doc["content"],
                preserve_patterns=[  # 保留特殊模式
                    r'\b\d{4,}\b',           # 数字序列
                    r'\b[A-Z]{2,}\d+[A-Z]*\b', # IPC分类号
                    r'[A-Z][a-z]?-\d+',       # 化学元素
                ]
            )
            tokenized.append(tokens)
        
        self.index = BM25Okapi(tokenized)
    
    def search_with_boost(self, query: str, boost_terms: Dict[str, float]) -> List[Dict]:
        """带加权的BM25检索"""
        tokens = self.tokenizer.tokenize(query)
        
        # 对特定术语加权
        boosted_scores = []
        for i, doc_tokens in enumerate(self.index.corpus):
            score = 0
            for token in tokens:
                base_score = self.index.get_score(token, i)
                # 应用术语权重
                if token in boost_terms:
                    base_score *= boost_terms[token]
                score += base_score
            boosted_scores.append((i, score))
        
        return sorted(boosted_scores, key=lambda x: x[1], reverse=True)
```

---

### 2.7 缓存策略优化 (P2)

**改进方案：**
```python
class MultiLevelCache:
    """多级缓存"""
    
    def __init__(self):
        self.l1_cache = LRUCache(maxsize=1000)      # 热点查询
        self.l2_cache = RedisCache()                 # 分布式缓存
        self.l3_cache = DiskCache()                  # 持久化缓存
    
    def get(self, query: str) -> Optional[List[Dict]]:
        """多级查询"""
        # L1: 内存缓存
        if query in self.l1_cache:
            return self.l1_cache[query]
        
        # L2: Redis缓存
        result = self.l2_cache.get(query)
        if result:
            self.l1_cache[query] = result
            return result
        
        # L3: 磁盘缓存
        result = self.l3_cache.get(query)
        if result:
            self.l2_cache.set(query, result)
            self.l1_cache[query] = result
            return result
        
        return None
    
    def set(self, query: str, result: List[Dict], ttl: int = 3600):
        """设置缓存"""
        self.l1_cache[query] = result
        self.l2_cache.set(query, result, ttl=ttl)
```

---

### 2.8 近似最近邻搜索优化 (P2)

**改进方案：**
```python
# Milvus支持多种ANN算法
ann_configs = {
    "HNSW": {
        "M": 16,              # 连接数
        "efConstruction": 256, # 构建时的搜索范围
        "ef": 64,             # 查询时的搜索范围
        "accuracy": 0.95,
        "speed": "fast",
    },
    "IVF_FLAT": {
        "nlist": 1024,
        "nprobe": 64,
        "accuracy": 0.90,
        "speed": "fast",
    },
    "IVF_PQ": {
        "nlist": 1024,
        "m": 64,
        "nbits": 8,
        "accuracy": 0.85,
        "speed": "fastest",
        "memory": "lowest",
    },
    "DISKANN": {
        # 磁盘索引，支持超大规模
        "accuracy": 0.90,
        "speed": "medium",
        "memory": "low",
    }
}
```

---

## 三、工作流层改进

### 3.1 动态工作流路由 (P0)

**当前问题：**
```python
# 现状：固定流程
# 查询分析 → 检索 → 重排序 → 校验 → 生成 → 检测
```

**改进方案：**
```python
from langgraph.graph import StateGraph, END

class DynamicPatentWorkflow:
    """动态工作流"""
    
    def build_graph(self) -> StateGraph:
        """构建动态工作流图"""
        workflow = StateGraph(WorkflowState)
        
        # 添加节点
        workflow.add_node("query_analysis", self.query_analysis)
        workflow.add_node("simple_search", self.simple_search)
        workflow.add_node("complex_search", self.complex_search)
        workflow.add_node("ipc_routing", self.ipc_routing)
        workflow.add_node("hybrid_retrieval", self.hybrid_retrieval)
        workflow.add_node("cross_lingual_search", self.cross_lingual_search)
        workflow.add_node("rerank", self.rerank)
        workflow.add_node("relevance_check", self.relevance_check)
        workflow.add_node("generate_answer", self.generate_answer)
        workflow.add_node("hallucination_check", self.hallucination_check)
        workflow.add_node("query_rewrite", self.query_rewrite)
        
        # 动态路由条件
        workflow.add_conditional_edges(
            "query_analysis",
            self._route_by_query_type,
            {
                "simple": "simple_search",      # 简单查询：快速路径
                "complex": "complex_search",    # 复杂查询：完整路径
                "cross_lingual": "cross_lingual_search",  # 跨语言查询
            }
        )
        
        workflow.add_conditional_edges(
            "complex_search",
            self._route_by_domain,
            {
                "single_domain": "ipc_routing",  # 单领域
                "multi_domain": "hybrid_retrieval",  # 多领域
            }
        )
        
        # 重排序条件路由
        workflow.add_conditional_edges(
            "hybrid_retrieval",
            self._should_rerank,
            {
                True: "rerank",
                False: "relevance_check",
            }
        )
        
        # 相关性检查后的路由
        workflow.add_conditional_edges(
            "relevance_check",
            self._check_relevance_result,
            {
                "pass": "generate_answer",
                "fail": "query_rewrite",  # 重新检索
                "max_retry": END,
            }
        )
        
        return workflow.compile()
    
    def _route_by_query_type(self, state: WorkflowState) -> str:
        """根据查询类型路由"""
        analysis = state.analysis
        
        # 简单查询特征
        if (analysis.query_length < 10 and 
            analysis.entity_count <= 1 and
            not analysis.needs_comparison):
            return "simple"
        
        # 跨语言查询
        if analysis.detected_language != analysis.target_language:
            return "cross_lingual"
        
        # 复杂查询
        return "complex"
    
    def _should_rerank(self, state: WorkflowState) -> bool:
        """是否需要重排序"""
        # 结果数量多、置信度低时需要重排序
        return len(state.retrieved_docs) > 20 or state.confidence < 0.7
```

**工作流可视化：**
```
                    ┌─────────────────┐
                    │  query_analysis │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        ┌──────────┐  ┌──────────┐  ┌────────────────┐
        │  simple  │  │ complex  │  │ cross_lingual  │
        │  search  │  │  search  │  │    search      │
        └────┬─────┘  └────┬─────┘  └───────┬────────┘
             │             │                │
             │      ┌──────┴──────┐         │
             │      ▼             ▼         │
             │ ┌──────────┐ ┌──────────┐    │
             │ │ipc_route │ │ hybrid   │    │
             │ │          │ │ retrieve │    │
             │ └────┬─────┘ └────┬─────┘    │
             │      │            │          │
             │      └─────┬──────┘          │
             │            ▼                 │
             │      ┌──────────┐            │
             │      │  rerank  │◄───────────┘
             │      └────┬─────┘
             │           │
             └─────┬─────┘
                   ▼
            ┌─────────────┐
            │ relevance   │
            │   check     │
            └──────┬──────┘
                   │
         ┌─────────┼─────────┐
         ▼         ▼         ▼
      ┌─────┐ ┌────────┐ ┌────┐
      │pass │ │rewrite │ │END │
      └──┬──┘ └───┬────┘ └────┘
         │        │
         │   ┌────┴────┐
         │   │ query   │
         │   │ rewrite │
         │   └────┬────┘
         │        │
         └────┬───┘
              ▼
       ┌────────────┐
       │  generate  │
       │  answer    │
       └─────┬──────┘
             │
             ▼
       ┌────────────┐
       │ hallucinate│
       │   check    │
       └─────┬──────┘
             │
             ▼
            END
```

---

### 3.2 查询改写与迭代检索 (P0)

**改进方案：**
```python
class QueryRewriter:
    """查询改写器"""
    
    def rewrite(self, query: str, context: QueryContext) -> List[str]:
        """生成改写查询"""
        rewrites = []
        
        # 1. 同义扩展改写
        synonyms = self._get_synonyms(query)
        for syn_query in self._generate_synonym_queries(query, synonyms):
            rewrites.append(syn_query)
        
        # 2. 上位/下位扩展
        broader = self._get_broader_terms(query)
        narrower = self._get_narrower_terms(query)
        rewrites.extend(self._generate_hierarchy_queries(query, broader, narrower))
        
        # 3. 基于初始检索结果的反馈改写
        if context.initial_results:
            feedback_rewrite = self._feedback_rewrite(query, context.initial_results)
            rewrites.append(feedback_rewrite)
        
        # 4. LLM生成改写
        llm_rewrite = self._llm_rewrite(query)
        rewrites.append(llm_rewrite)
        
        return rewrites
    
    def _feedback_rewrite(self, query: str, results: List[Dict]) -> str:
        """基于检索反馈的改写"""
        # 分析初始结果的问题
        # - 结果不相关：增加专业术语
        # - 结果太少：放宽条件
        # - 结果太多：增加约束
        
        avg_relevance = sum(r["score"] for r in results[:5]) / min(5, len(results))
        
        if avg_relevance < 0.5:
            # 结果不相关，提取关键实体并强化
            entities = self._extract_key_entities(results)
            return f"{query} {entities[0]} {entities[1]}"
        
        return query


class IterativeRetriever:
    """迭代检索器"""
    
    def retrieve(self, query: str, max_iterations: int = 3) -> List[Dict]:
        """迭代检索"""
        all_results = []
        seen_ids = set()
        
        for i in range(max_iterations):
            # 1. 执行检索
            results = self.retriever.search(query)
            
            # 2. 去重
            new_results = [r for r in results if r["id"] not in seen_ids]
            seen_ids.update(r["id"] for r in new_results)
            
            all_results.extend(new_results)
            
            # 3. 评估是否继续
            if self._is_satisfied(all_results):
                break
            
            # 4. 改写查询继续检索
            query = self.rewriter.rewrite(query, QueryContext(
                iteration=i,
                initial_results=all_results,
            ))[0]
        
        return self._rank_and_dedup(all_results)
```

---

### 3.3 多阶段相关性校验 (P1)

**改进方案：**
```python
class MultiStageRelevanceChecker:
    """多阶段相关性校验"""
    
    def check(self, query: str, documents: List[Dict]) -> List[Dict]:
        """多阶段校验"""
        # Stage 1: 快速过滤（基于关键词和IPC）
        docs = self._quick_filter(query, documents)
        
        # Stage 2: 语义相关性
        docs = self._semantic_filter(query, docs)
        
        # Stage 3: LLM精细校验
        docs = self._llm_filter(query, docs)
        
        # Stage 4: 领域特定校验
        docs = self._domain_filter(query, docs)
        
        return docs
    
    def _quick_filter(self, query: str, documents: List[Dict]) -> List[Dict]:
        """快速过滤"""
        # 提取查询关键词
        keywords = set(self._extract_keywords(query))
        
        # 检查IPC匹配
        query_ipc = self._extract_ipc(query)
        
        filtered = []
        for doc in documents:
            # 至少一个关键词匹配
            doc_keywords = set(doc.get("keywords", []))
            if keywords & doc_keywords:
                filtered.append(doc)
                continue
            
            # IPC匹配
            doc_ipc = doc.get("ipc_classes", [])
            if any(ipc in query_ipc for ipc in doc_ipc):
                filtered.append(doc)
                continue
        
        return filtered
    
    def _llm_filter(self, query: str, documents: List[Dict]) -> List[Dict]:
        """LLM精细校验"""
        prompt = f"""
        判断以下专利文档是否与用户查询相关。
        
        查询：{query}
        
        专利标题：{doc['title']}
        专利摘要：{doc['abstract'][:500]}
        
        请回答：
        1. 相关性：高度相关/部分相关/不相关
        2. 相关内容：简要说明相关的技术点
        3. 置信度：0-1
        """
        
        results = []
        for doc in documents:
            response = self.llm.generate(prompt.format(doc=doc))
            if "高度相关" in response or "部分相关" in response:
                doc["llm_relevance"] = self._parse_relevance(response)
                results.append(doc)
        
        return results
```

---

### 3.4 工作流可观测性 (P1)

**改进方案：**
```python
class WorkflowObservability:
    """工作流可观测性"""
    
    def __init__(self):
        self.tracer = OpenTelemetryTracer()
        self.metrics = PrometheusMetrics()
        self.logger = StructuredLogger()
    
    def trace_node(self, node_name: str):
        """节点追踪装饰器"""
        def decorator(func):
            @wraps(func)
            def wrapper(state, *args, **kwargs):
                # 开始追踪
                span = self.tracer.start_span(node_name)
                
                # 记录输入
                self.logger.info(f"Node {node_name} started", 
                    extra={"input": state.to_dict()})
                
                start_time = time.time()
                
                try:
                    # 执行节点
                    result = func(state, *args, **kwargs)
                    
                    # 记录成功
                    duration = time.time() - start_time
                    self.metrics.histogram(
                        f"workflow_node_duration_seconds",
                        duration,
                        tags={"node": node_name, "status": "success"}
                    )
                    
                    return result
                    
                except Exception as e:
                    # 记录失败
                    self.metrics.counter(
                        f"workflow_node_errors_total",
                        tags={"node": node_name, "error": type(e).__name__}
                    )
                    raise
                    
                finally:
                    span.end()
            
            return wrapper
        return decorator
    
    def export_trace(self, trace_id: str) -> Dict:
        """导出追踪数据"""
        return {
            "trace_id": trace_id,
            "spans": self.tracer.get_spans(trace_id),
            "timeline": self._build_timeline(trace_id),
            "metrics": self.metrics.get_metrics(trace_id),
        }
```

---

### 3.5 工作流版本管理 (P2)

**改进方案：**
```python
class WorkflowVersionManager:
    """工作流版本管理"""
    
    def __init__(self):
        self.versions = {}
        self.current_version = None
    
    def register_version(self, version: str, workflow: StateGraph, 
                         description: str):
        """注册工作流版本"""
        self.versions[version] = {
            "workflow": workflow,
            "description": description,
            "created_at": datetime.now(),
            "metrics": {},
        }
    
    def activate_version(self, version: str):
        """激活版本"""
        if version not in self.versions:
            raise ValueError(f"Unknown version: {version}")
        self.current_version = version
    
    def compare_versions(self, v1: str, v2: str, test_cases: List[Dict]):
        """对比版本效果"""
        results = {
            v1: self._run_tests(v1, test_cases),
            v2: self._run_tests(v2, test_cases),
        }
        
        return {
            "accuracy_diff": results[v2]["accuracy"] - results[v1]["accuracy"],
            "latency_diff": results[v2]["latency"] - results[v1]["latency"],
            "cost_diff": results[v2]["cost"] - results[v1]["cost"],
        }
    
    def rollback(self, version: str):
        """回滚版本"""
        self.activate_version(version)
        logging.warning(f"Rolled back to version {version}")
```

---

## 四、重排序层改进

### 4.1 多模型集成重排序 (P0)

**改进方案：**
```python
class EnsembleReranker:
    """集成重排序器"""
    
    def __init__(self):
        self.models = {
            "bge_reranker": BGEReranker("BAAI/bge-reranker-v2-m3"),
            "bge_reranker_large": BGEReranker("BAAI/bge-reranker-large"),
            "cohere_reranker": CohereReranker(),
            "colbert_reranker": ColBERTReranker(),
        }
        self.weights = {
            "bge_reranker": 0.3,
            "bge_reranker_large": 0.3,
            "cohere_reranker": 0.2,
            "colbert_reranker": 0.2,
        }
    
    def rerank(self, query: str, documents: List[Dict], top_n: int = 10) -> List[Dict]:
        """集成重排序"""
        all_scores = defaultdict(list)
        
        # 并行计算各模型分数
        with ThreadPoolExecutor() as executor:
            futures = {
                name: executor.submit(model.rerank, query, documents)
                for name, model in self.models.items()
            }
            
            for name, future in futures.items():
                scores = future.result()
                for i, score in enumerate(scores):
                    all_scores[i].append(score * self.weights[name])
        
        # 加权融合
        final_scores = {}
        for i, scores in all_scores.items():
            final_scores[i] = sum(scores)
        
        # 排序
        sorted_indices = sorted(final_scores.keys(), 
                                key=lambda x: final_scores[x], 
                                reverse=True)
        
        return [documents[i] for i in sorted_indices[:top_n]]
```

---

### 4.2 领域感知重排序 (P1)

**改进方案：**
```python
class DomainAwareReranker:
    """领域感知重排序器"""
    
    def __init__(self, domain_configs: Dict[str, DomainConfig]):
        self.domain_configs = domain_configs
        self.base_reranker = BGEReranker()
    
    def rerank(self, query: str, documents: List[Dict], 
               domain: str = None) -> List[Dict]:
        """领域感知重排序"""
        # 1. 基础重排序
        base_scores = self.base_reranker.compute_scores(query, documents)
        
        # 2. 领域特征调整
        if domain:
            domain_config = self.domain_configs.get(domain)
            adjusted_scores = self._adjust_by_domain(
                base_scores, documents, domain_config
            )
        else:
            adjusted_scores = base_scores
        
        # 3. 排序返回
        return self._sort_by_scores(documents, adjusted_scores)
    
    def _adjust_by_domain(self, scores: List[float], 
                          documents: List[Dict],
                          config: DomainConfig) -> List[float]:
        """根据领域特征调整分数"""
        adjusted = []
        
        for score, doc in zip(scores, documents):
            adjustment = 1.0
            
            # IPC匹配加分
            doc_ipc = doc.get("ipc_classes", [])
            for ipc in doc_ipc:
                if ipc in config.ipc_classes:
                    adjustment *= 1.2
            
            # 术语匹配加分
            content = doc.get("content", "")
            for term, weight in config.term_weights.items():
                if term in content:
                    adjustment *= (1 + weight * 0.1)
            
            adjusted.append(score * adjustment)
        
        return adjusted
```

---

### 4.3 学习排序(LTR) (P1)

**改进方案：**
```python
class LearningToRank:
    """学习排序模型"""
    
    def __init__(self):
        self.model = XGBRanker(
            objective='rank:pairwise',
            learning_rate=0.1,
            max_depth=6,
            n_estimators=100,
        )
        self.feature_extractor = RankFeatureExtractor()
    
    def extract_features(self, query: str, documents: List[Dict]) -> np.ndarray:
        """提取排序特征"""
        features = []
        
        for doc in documents:
            feat = []
            
            # 检索特征
            feat.append(doc.get("bm25_score", 0))
            feat.append(doc.get("vector_score", 0))
            feat.append(doc.get("hybrid_score", 0))
            
            # 文本特征
            feat.append(self._title_match_score(query, doc))
            feat.append(self._keyword_overlap(query, doc))
            feat.append(self._entity_match(query, doc))
            
            # 领域特征
            feat.append(self._ipc_match_score(query, doc))
            feat.append(self._recency_score(doc))
            
            # 统计特征
            feat.append(len(doc.get("content", "")))
            feat.append(doc.get("citation_count", 0))
            
            features.append(feat)
        
        return np.array(features)
    
    def train(self, train_data: List[Tuple[str, List[Dict], List[int]]]):
        """训练排序模型"""
        X = []
        y = []
        groups = []
        
        for query, docs, labels in train_data:
            features = self.extract_features(query, docs)
            X.append(features)
            y.append(labels)
            groups.append(len(docs))
        
        self.model.fit(np.vstack(X), np.hstack(y), group=groups)
    
    def predict(self, query: str, documents: List[Dict]) -> List[float]:
        """预测排序分数"""
        features = self.extract_features(query, documents)
        return self.model.predict(features)
```

---

### 4.4 多样性重排序 (P2)

**改进方案：**
```python
class DiversifiedReranker:
    """多样性重排序"""
    
    def rerank(self, query: str, documents: List[Dict], 
               top_n: int = 10,
               diversity_lambda: float = 0.5) -> List[Dict]:
        """MMR多样性重排序"""
        selected = []
        remaining = documents.copy()
        
        # 选择第一个（最高分）
        selected.append(remaining.pop(0))
        
        while len(selected) < top_n and remaining:
            # 计算每个候选的MMR分数
            mmr_scores = []
            for doc in remaining:
                # 相关性分数
                relevance = doc.get("relevance", 0)
                
                # 与已选择文档的最大相似度
                max_sim = max(
                    self._similarity(doc, s) for s in selected
                )
                
                # MMR分数
                mmr = diversity_lambda * relevance - (1 - diversity_lambda) * max_sim
                mmr_scores.append(mmr)
            
            # 选择MMR最高的
            best_idx = np.argmax(mmr_scores)
            selected.append(remaining.pop(best_idx))
        
        return selected
    
    def _similarity(self, doc1: Dict, doc2: Dict) -> float:
        """计算文档相似度"""
        # 基于IPC分类相似度
        ipc1 = set(doc1.get("ipc_classes", []))
        ipc2 = set(doc2.get("ipc_classes", []))
        ipc_sim = len(ipc1 & ipc2) / max(len(ipc1 | ipc2), 1)
        
        # 基于向量相似度
        vec1 = doc1.get("embedding")
        vec2 = doc2.get("embedding")
        if vec1 is not None and vec2 is not None:
            vec_sim = cosine_similarity(vec1, vec2)
        else:
            vec_sim = 0
        
        return 0.5 * ipc_sim + 0.5 * vec_sim
```

---

## 五、答案生成层改进

### 5.1 多文档融合生成 (P0)

**改进方案：**
```python
class MultiDocumentSynthesizer:
    """多文档融合生成器"""
    
    def generate(self, query: str, documents: List[Dict]) -> str:
        """融合多个专利文档生成答案"""
        
        # 1. 信息抽取
        extracted_info = self._extract_key_information(documents)
        
        # 2. 信息聚类
        clusters = self._cluster_information(extracted_info)
        
        # 3. 冲突检测
        conflicts = self._detect_conflicts(clusters)
        
        # 4. 结构化生成
        answer = self._structured_generation(query, clusters, conflicts)
        
        return answer
    
    def _extract_key_information(self, documents: List[Dict]) -> List[Dict]:
        """从多个文档提取关键信息"""
        all_info = []
        
        for doc in documents:
            # 使用LLM提取结构化信息
            prompt = f"""
            从以下专利文档中提取关键信息：
            
            专利号：{doc['id']}
            标题：{doc['title']}
            内容：{doc['content'][:2000]}
            
            请提取：
            1. 技术方案核心要点
            2. 技术参数/指标
            3. 应用领域
            4. 技术优势
            5. 局限性
            """
            
            info = self.llm.generate(prompt)
            info["source"] = doc["id"]
            all_info.append(info)
        
        return all_info
    
    def _detect_conflicts(self, clusters: List[Dict]) -> List[Dict]:
        """检测信息冲突"""
        conflicts = []
        
        for cluster in clusters:
            values = [item["value"] for item in cluster["items"]]
            sources = [item["source"] for item in cluster["items"]]
            
            # 数值冲突检测
            if all(self._is_numeric(v) for v in values):
                std = np.std(values)
                mean = np.mean(values)
                if std / mean > 0.2:  # 变异系数大于20%
                    conflicts.append({
                        "type": "value_conflict",
                        "attribute": cluster["attribute"],
                        "values": list(zip(sources, values)),
                    })
        
        return conflicts
```

---

### 5.2 结构化答案模板 (P0)

**改进方案：**
```python
class StructuredAnswerGenerator:
    """结构化答案生成器"""
    
    templates = {
        "technology_overview": """
## 技术概述

### 核心技术
{core_technology}

### 技术原理
{technical_principle}

### 关键参数
| 参数 | 数值范围 | 来源专利 |
|------|---------|---------|
{parameter_table}

### 技术演进
{technology_evolution}

### 相关专利
{related_patents}
        """,
        
        "patent_comparison": """
## 专利对比分析

### 技术路线对比
{technology_comparison}

### 参数对比
| 指标 | {patent_a} | {patent_b} | {patent_c} |
|------|-----------|-----------|-----------|
{comparison_table}

### 优势分析
{advantage_analysis}

### 应用场景
{application_scenarios}
        """,
        
        "infringement_analysis": """
## 侵权风险分析

### 权利要求比对
{claim_comparison}

### 风险等级
{risk_level}

### 规避建议
{design_around_suggestions}
        """,
    }
    
    def generate(self, query: str, documents: List[Dict], 
                 answer_type: str) -> str:
        """生成结构化答案"""
        
        # 识别答案类型
        if answer_type == "auto":
            answer_type = self._classify_answer_type(query)
        
        # 获取模板
        template = self.templates.get(answer_type, self.templates["technology_overview"])
        
        # 填充模板各部分
        sections = self._generate_sections(query, documents, answer_type)
        
        return template.format(**sections)
    
    def _classify_answer_type(self, query: str) -> str:
        """分类答案类型"""
        if any(kw in query for kw in ["对比", "比较", "区别"]):
            return "patent_comparison"
        elif any(kw in query for kw in ["侵权", "风险", "规避"]):
            return "infringement_analysis"
        else:
            return "technology_overview"
```

---

### 5.3 幻觉检测增强 (P1)

**改进方案：**
```python
class EnhancedHallucinationDetector:
    """增强版幻觉检测器"""
    
    def detect(self, answer: str, sources: List[Dict]) -> HallucinationReport:
        """检测幻觉"""
        report = HallucinationReport()
        
        # 1. 事实核查
        facts = self._extract_facts(answer)
        for fact in facts:
            verified = self._verify_fact(fact, sources)
            if not verified:
                report.add_hallucination(
                    type="unverified_fact",
                    content=fact,
                    severity="high",
                )
        
        # 2. 数值校验
        numbers = self._extract_numbers(answer)
        for num in numbers:
            if not self._verify_number(num, sources):
                report.add_hallucination(
                    type="number_mismatch",
                    content=num,
                    severity="medium",
                )
        
        # 3. 引用校验
        citations = self._extract_citations(answer)
        for citation in citations:
            if not self._verify_citation(citation, sources):
                report.add_hallucination(
                    type="invalid_citation",
                    content=citation,
                    severity="high",
                )
        
        # 4. 逻辑一致性检查
        logical_issues = self._check_logical_consistency(answer)
        report.add_issues(logical_issues)
        
        # 5. LLM自检
        llm_check = self._llm_self_check(answer, sources)
        report.merge(llm_check)
        
        return report
    
    def _verify_fact(self, fact: str, sources: List[Dict]) -> bool:
        """验证事实"""
        # 使用NLI模型判断事实是否可从源文档推导
        for source in sources:
            nli_result = self.nli_model(
                premise=source["content"],
                hypothesis=fact,
            )
            if nli_result["label"] == "entailment":
                return True
        return False
    
    def _verify_number(self, number: Dict, sources: List[Dict]) -> bool:
        """验证数值"""
        # 查找源文档中的对应数值
        # 允许合理的舍入误差
        for source in sources:
            source_numbers = self._extract_numbers(source["content"])
            for src_num in source_numbers:
                if self._numbers_match(number, src_num, tolerance=0.05):
                    return True
        return False
```

---

### 5.4 引用溯源增强 (P1)

**改进方案：**
```python
class CitationEnhancer:
    """引用溯源增强器"""
    
    def enhance_answer(self, answer: str, sources: List[Dict]) -> str:
        """为答案添加精确引用"""
        
        # 1. 分句处理
        sentences = self._split_sentences(answer)
        
        # 2. 为每个句子匹配来源
        cited_sentences = []
        for sent in sentences:
            citation = self._find_source(sent, sources)
            if citation:
                cited_sentences.append(f"{sent} [{citation}]")
            else:
                cited_sentences.append(sent)
        
        # 3. 生成引用列表
        references = self._generate_references(sources)
        
        return "\n".join(cited_sentences) + "\n\n" + references
    
    def _find_source(self, sentence: str, sources: List[Dict]) -> str:
        """查找句子来源"""
        best_match = None
        best_score = 0
        
        for source in sources:
            # 计算句子与源文档各段的相似度
            chunks = source.get("chunks", [source.get("content", "")])
            for chunk in chunks:
                score = self._compute_similarity(sentence, chunk)
                if score > best_score and score > 0.7:
                    best_score = score
                    best_match = source
        
        if best_match:
            return f"专利{best_match['id']}"
        return None
    
    def _generate_references(self, sources: List[Dict]) -> str:
        """生成引用列表"""
        refs = ["## 参考文献\n"]
        for i, source in enumerate(sources, 1):
            refs.append(
                f"[{i}] {source['id']} - {source['title']}, "
                f"IPC: {', '.join(source.get('ipc_classes', []))}"
            )
        return "\n".join(refs)
```

---

### 5.5 多语言答案生成 (P1)

**改进方案：**
```python
class MultilingualGenerator:
    """多语言答案生成器"""
    
    def __init__(self):
        self.translator = MultiLingualTranslator()
        self.cross_lingual_retriever = CrossLingualRetriever()
    
    def generate(self, query: str, target_language: str = "zh") -> str:
        """多语言生成"""
        
        # 1. 检测查询语言
        query_lang = self._detect_language(query)
        
        # 2. 跨语言检索（同时检索中英文专利）
        if query_lang != "en":
            en_query = self.translator.translate(query, target="en")
            en_results = self.cross_lingual_retriever.search(en_query, lang="en")
        else:
            en_results = []
        
        zh_results = self.cross_lingual_retriever.search(query, lang="zh")
        
        # 3. 合并检索结果
        all_results = self._merge_results(zh_results, en_results)
        
        # 4. 生成答案（使用目标语言）
        if target_language == "zh":
            answer = self._generate_chinese(query, all_results)
        else:
            answer = self._generate_english(query, all_results)
        
        return answer
    
    def _generate_chinese(self, query: str, results: List[Dict]) -> str:
        """生成中文答案"""
        # 对英文专利进行翻译
        translated_results = []
        for r in results:
            if r.get("language") == "en":
                r["title"] = self.translator.translate(r["title"], target="zh")
                r["content"] = self.translator.translate(r["content"], target="zh")
            translated_results.append(r)
        
        # 生成答案
        return self.llm.generate(self._build_prompt(query, translated_results))
```

---

### 5.6 答案质量评估 (P2)

**改进方案：**
```python
class AnswerQualityEvaluator:
    """答案质量评估器"""
    
    def evaluate(self, query: str, answer: str, sources: List[Dict]) -> QualityScore:
        """评估答案质量"""
        scores = {}
        
        # 1. 相关性评分
        scores["relevance"] = self._evaluate_relevance(query, answer)
        
        # 2. 完整性评分
        scores["completeness"] = self._evaluate_completeness(query, answer)
        
        # 3. 准确性评分
        scores["accuracy"] = self._evaluate_accuracy(answer, sources)
        
        # 4. 可读性评分
        scores["readability"] = self._evaluate_readability(answer)
        
        # 5. 引用质量评分
        scores["citation_quality"] = self._evaluate_citations(answer, sources)
        
        # 综合评分
        scores["overall"] = self._compute_overall(scores)
        
        return QualityScore(
            scores=scores,
            details=self._generate_details(scores),
        )
    
    def _evaluate_relevance(self, query: str, answer: str) -> float:
        """评估相关性"""
        # 使用NLI模型判断答案是否回答了问题
        result = self.nli_model(
            premise=answer,
            hypothesis=f"这个问题回答了：{query}",
        )
        return result["entailment_score"]
    
    def _evaluate_completeness(self, query: str, answer: str) -> float:
        """评估完整性"""
        # 检查是否覆盖了查询的所有方面
        query_aspects = self._extract_aspects(query)
        covered_aspects = []
        
        for aspect in query_aspects:
            if self._is_aspect_covered(aspect, answer):
                covered_aspects.append(aspect)
        
        return len(covered_aspects) / len(query_aspects) if query_aspects else 1.0
```

---

## 六、系统架构层改进

### 6.1 微服务架构 (P0)

**改进方案：**
```yaml
# docker-compose-microservices.yml
version: '3.8'

services:
  # API网关
  api-gateway:
    image: nginx:alpine
    ports:
      - "8000:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - query-service
      - retrieval-service
      - generation-service
  
  # 查询服务
  query-service:
    build: ./services/query
    environment:
      - MILVUS_HOST=milvus
      - REDIS_HOST=redis
    depends_on:
      - milvus
      - redis
  
  # 检索服务
  retrieval-service:
    build: ./services/retrieval
    environment:
      - MILVUS_HOST=milvus
    deploy:
      replicas: 3  # 检索服务可以水平扩展
  
  # 生成服务
  generation-service:
    build: ./services/generation
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    deploy:
      replicas: 2
  
  # 重排序服务
  rerank-service:
    build: ./services/rerank
    deploy:
      replicas: 2
    gpu: all
  
  # Milvus向量库
  milvus:
    image: milvusdb/milvus:v2.3.0
    ports:
      - "19530:19530"
  
  # Redis缓存
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
  
  # 消息队列
  rabbitmq:
    image: rabbitmq:management
    ports:
      - "5672:5672"
      - "15672:15672"
```

**服务拆分：**
```
┌─────────────────────────────────────────────────────────┐
│                    API Gateway (Nginx)                   │
└─────────────────────┬───────────────────────────────────┘
                      │
       ┌──────────────┼──────────────┐
       ▼              ▼              ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│  Query   │  │Retrieval │  │Generation│
│ Service  │  │ Service  │  │ Service  │
└────┬─────┘  └────┬─────┘  └────┬─────┘
     │             │             │
     └─────────────┼─────────────┘
                   ▼
          ┌────────────────┐
          │ Message Queue  │
          │  (RabbitMQ)    │
          └────────┬───────┘
                   │
     ┌─────────────┼─────────────┐
     ▼             ▼             ▼
┌────────┐  ┌──────────┐  ┌─────────┐
│ Milvus │  │  Redis   │  │ Workers │
│        │  │  Cache   │  │(Async)  │
└────────┘  └──────────┘  └─────────┘
```

---

### 6.2 异步任务处理 (P1)

**改进方案：**
```python
# 使用Celery处理异步任务
from celery import Celery

app = Celery('patent_rag', broker='pyamqp://guest@localhost//')

@app.task
def async_retrieval_task(query: str, params: Dict):
    """异步检索任务"""
    retriever = HybridRetriever()
    results = retriever.search(query, **params)
    
    # 存储结果到Redis
    redis.set(f"task_result:{async_retrieval_task.request.id}", 
              json.dumps(results),
              ex=3600)
    
    return {"status": "completed", "result_count": len(results)}

@app.task
def async_batch_ingest_task(file_paths: List[str]):
    """批量导入任务"""
    ingestor = PatentIngestor()
    stats = ingestor.batch_ingest(file_paths)
    return stats.to_dict()

@app.task
def async_index_build_task(patent_ids: List[str]):
    """索引构建任务"""
    indexer = VectorIndexer()
    indexer.build_index(patent_ids)
    return {"status": "completed", "indexed_count": len(patent_ids)}


# API层
@app.post("/search/async")
async def async_search(request: SearchRequest):
    """异步检索接口"""
    task = async_retrieval_task.delay(request.query, request.params)
    return {"task_id": task.id, "status": "pending"}

@app.get("/search/result/{task_id}")
async def get_result(task_id: str):
    """获取异步结果"""
    result = redis.get(f"task_result:{task_id}")
    if result:
        return json.loads(result)
    return {"status": "pending"}
```

---

### 6.3 限流与熔断 (P1)

**改进方案：**
```python
from fastapi import FastAPI, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from circuitbreaker import circuit

app = FastAPI()
limiter = Limiter(key_func=get_remote_address)

# 限流配置
@app.get("/search")
@limiter.limit("100/minute")  # 每分钟100次
async def search(request: Request, query: str):
    return await do_search(query)

# 熔断配置
@circuit(failure_threshold=5, recovery_timeout=60)
async def call_llm(prompt: str):
    """调用LLM（带熔断）"""
    return llm_client.generate(prompt)

@app.get("/generate")
async def generate_answer(query: str):
    try:
        result = await call_llm(query)
        return {"answer": result}
    except CircuitBreakerError:
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable, please try again later"
        )

# 降级策略
async def generate_answer_with_fallback(query: str):
    """带降级的答案生成"""
    try:
        return await call_llm(query)
    except CircuitBreakerError:
        # 降级：返回检索结果而非生成答案
        results = retriever.search(query)
        return {
            "answer": "服务繁忙，以下为相关专利：\n" + 
                     "\n".join(r["title"] for r in results[:5]),
            "fallback": True
        }
```

---

### 6.4 分布式追踪 (P1)

**改进方案：**
```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger import JaegerExporter

# 配置Jaeger追踪
trace.set_tracer_provider(TracerProvider())
jaeger_exporter = JaegerExporter(
    agent_host_name="localhost",
    agent_port=6831,
)
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(jaeger_exporter)
)

tracer = trace.get_tracer(__name__)

class TracedRetriever:
    """带追踪的检索器"""
    
    @tracer.start_as_current_span("retrieval.search")
    def search(self, query: str) -> List[Dict]:
        with tracer.start_as_current_span("retrieval.vector_search"):
            vector_results = self.vector_store.search(query)
        
        with tracer.start_as_current_span("retrieval.bm25_search"):
            bm25_results = self.bm25_store.search(query)
        
        with tracer.start_as_current_span("retrieval.fusion"):
            merged = self._merge_results(vector_results, bm25_results)
        
        return merged
```

---

### 6.5 灰度发布支持 (P2)

**改进方案：**
```python
class CanaryDeployment:
    """灰度发布管理"""
    
    def __init__(self):
        self.versions = {
            "stable": StableWorkflow(),
            "canary": CanaryWorkflow(),
        }
        self.traffic_split = {
            "stable": 0.9,  # 90%流量走稳定版
            "canary": 0.1,  # 10%流量走灰度版
        }
    
    async def route_request(self, request: Request) -> Response:
        """路由请求"""
        # 根据流量分配路由
        rand = random.random()
        
        if rand < self.traffic_split["canary"]:
            version = "canary"
        else:
            version = "stable"
        
        # 执行请求
        response = await self.versions[version].process(request)
        
        # 记录指标
        self._record_metrics(version, response)
        
        return response
    
    def adjust_traffic(self, canary_metrics: Dict):
        """根据灰度指标调整流量"""
        error_rate = canary_metrics.get("error_rate", 0)
        latency_p99 = canary_metrics.get("latency_p99", 0)
        
        # 错误率过高，回滚
        if error_rate > 0.05:
            self.traffic_split = {"stable": 1.0, "canary": 0.0}
            self._alert_rollback("High error rate in canary")
        
        # 指标良好，增加灰度流量
        elif error_rate < 0.01 and latency_p99 < 1000:
            self.traffic_split["canary"] = min(
                self.traffic_split["canary"] + 0.1,
                1.0
            )
            self.traffic_split["stable"] = 1 - self.traffic_split["canary"]
```

---

## 七、用户体验层改进

### 7.1 智能查询补全 (P1)

**改进方案：**
```python
class QueryAutoComplete:
    """查询自动补全"""
    
    def __init__(self):
        self.trie = self._build_trie()
        self.history = QueryHistory()
    
    def complete(self, partial_query: str, limit: int = 5) -> List[str]:
        """查询补全"""
        suggestions = []
        
        # 1. 基于Trie的术语补全
        trie_suggestions = self.trie.search_prefix(partial_query)
        
        # 2. 基于历史的补全
        history_suggestions = self.history.get_similar(partial_query)
        
        # 3. 基于领域知识的补全
        domain_suggestions = self._domain_suggest(partial_query)
        
        # 合并排序
        suggestions = self._rank_suggestions(
            trie_suggestions, 
            history_suggestions, 
            domain_suggestions
        )
        
        return suggestions[:limit]
    
    def _domain_suggest(self, query: str) -> List[str]:
        """领域知识补全"""
        suggestions = []
        
        # 化学式补全
        if re.match(r'[A-Z][a-z]?$', query):
            elements = self._get_chemical_elements(query)
            suggestions.extend([f"{query}{e}" for e in elements])
        
        # IPC补全
        if re.match(r'[A-H]\d{0,2}$', query):
            ipc_suggestions = self._get_ipc_suggestions(query)
            suggestions.extend(ipc_suggestions)
        
        return suggestions
```

---

### 7.2 检索结果可视化 (P1)

**改进方案：**
```python
# web/components/visualization.py
class PatentVisualizer:
    """专利可视化组件"""
    
    def create_timeline(self, patents: List[Dict]) -> Dict:
        """时间线可视化"""
        return {
            "type": "timeline",
            "data": [
                {
                    "date": p["application_date"],
                    "title": p["title"],
                    "patent_id": p["id"],
                    "ipc": p["ipc_classes"][0] if p.get("ipc_classes") else "",
                }
                for p in sorted(patents, key=lambda x: x["application_date"])
            ]
        }
    
    def create_ipc_tree(self, patents: List[Dict]) -> Dict:
        """IPC分类树可视化"""
        tree = {}
        for p in patents:
            for ipc in p.get("ipc_classes", []):
                main_class = ipc[:4]
                if main_class not in tree:
                    tree[main_class] = {"count": 0, "patents": []}
                tree[main_class]["count"] += 1
                tree[main_class]["patents"].append(p["id"])
        
        return {
            "type": "tree",
            "data": tree,
        }
    
    def create_tech_network(self, patents: List[Dict]) -> Dict:
        """技术关系网络图"""
        # 基于共同IPC、引用关系构建网络
        nodes = []
        edges = []
        
        for p in patents:
            nodes.append({
                "id": p["id"],
                "label": p["title"][:30],
                "group": p["ipc_classes"][0][:4] if p.get("ipc_classes") else "other",
            })
        
        # 添加引用关系边
        for p in patents:
            for cited in p.get("citations", []):
                edges.append({
                    "source": p["id"],
                    "target": cited,
                    "type": "citation",
                })
        
        return {
            "type": "network",
            "nodes": nodes,
            "edges": edges,
        }
    
    def create_comparison_matrix(self, patents: List[Dict]) -> Dict:
        """专利对比矩阵"""
        # 提取关键指标
        metrics = ["efficiency", "cost", "stability", "scalability"]
        
        matrix = []
        for p in patents:
            row = {
                "patent_id": p["id"],
                "title": p["title"][:20],
            }
            for m in metrics:
                row[m] = self._extract_metric(p, m)
            matrix.append(row)
        
        return {
            "type": "heatmap",
            "data": matrix,
        }
```

---

### 7.3 用户反馈闭环 (P1)

**改进方案：**
```python
class UserFeedbackLoop:
    """用户反馈闭环"""
    
    def collect_feedback(self, query_id: str, feedback: Dict):
        """收集用户反馈"""
        feedback_data = {
            "query_id": query_id,
            "timestamp": datetime.now(),
            "rating": feedback.get("rating"),  # 1-5分
            "relevant_docs": feedback.get("relevant_docs", []),  # 用户标注相关文档
            "irrelevant_docs": feedback.get("irrelevant_docs", []),
            "comments": feedback.get("comments"),
        }
        
        self.feedback_store.save(feedback_data)
        
        # 触发模型优化
        if feedback_data["rating"] and feedback_data["rating"] <= 2:
            self._trigger_optimization(query_id)
    
    def _trigger_optimization(self, query_id: str):
        """触发优化"""
        # 获取查询和结果
        query_data = self.query_store.get(query_id)
        
        # 分析问题
        issues = self._analyze_issues(query_data)
        
        if issues["rerank_issue"]:
            # 调整重排序权重
            self._adjust_rerank_weights(query_data)
        
        if issues["retrieval_issue"]:
            # 调整检索策略
            self._adjust_retrieval_params(query_data)
    
    def train_from_feedback(self, feedback_data: List[Dict]):
        """从反馈训练"""
        # 构建训练数据
        train_data = []
        for fb in feedback_data:
            query = fb["query"]
            relevant = fb["relevant_docs"]
            irrelevant = fb["irrelevant_docs"]
            
            # 使用Learning to Rank
            train_data.append((query, relevant + irrelevant, 
                             [1]*len(relevant) + [0]*len(irrelevant)))
        
        # 训练排序模型
        self.ltr_model.train(train_data)
```

---

### 7.4 个性化推荐 (P2)

**改进方案：**
```python
class PersonalizedRecommender:
    """个性化推荐"""
    
    def __init__(self):
        self.user_profiles = UserProfileStore()
        self.cf_model = CollaborativeFilteringModel()
        self.content_model = ContentBasedModel()
    
    def get_recommendations(self, user_id: str, context: Dict) -> List[Dict]:
        """获取个性化推荐"""
        # 1. 获取用户画像
        profile = self.user_profiles.get(user_id)
        
        # 2. 协同过滤推荐
        cf_recs = self.cf_model.recommend(user_id)
        
        # 3. 基于内容推荐
        content_recs = self.content_model.recommend(
            interests=profile.interests,
            recent_queries=profile.recent_queries,
        )
        
        # 4. 混合推荐
        final_recs = self._blend_recommendations(cf_recs, content_recs)
        
        # 5. 上下文调整
        final_recs = self._adjust_by_context(final_recs, context)
        
        return final_recs
    
    def update_profile(self, user_id: str, action: Dict):
        """更新用户画像"""
        profile = self.user_profiles.get(user_id)
        
        # 更新兴趣标签
        if action["type"] == "search":
            profile.interests.update(self._extract_interests(action["query"]))
        
        # 更新历史
        if action["type"] == "view":
            profile.viewed_patents.append(action["patent_id"])
        
        # 更新反馈
        if action["type"] == "feedback":
            profile.feedback_history.append(action)
        
        self.user_profiles.save(profile)
```

---

## 八、实施路线图

### Phase 1: 核心优化（1-2周）
- [ ] P0: 专利PDF深度解析
- [ ] P0: 专利XML标准格式解析
- [ ] P0: 多向量索引策略
- [ ] P0: 分片检索策略
- [ ] P0: 查询理解增强

### Phase 2: 工作流优化（2-3周）
- [ ] P0: 动态工作流路由
- [ ] P0: 查询改写与迭代检索
- [ ] P0: 多文档融合生成
- [ ] P0: 结构化答案模板
- [ ] P0: 多模型集成重排序

### Phase 3: 架构优化（2-3周）
- [ ] P0: 微服务架构
- [ ] P1: 异步任务处理
- [ ] P1: 限流与熔断
- [ ] P1: 分布式追踪
- [ ] P1: 智能分块策略

### Phase 4: 体验优化（1-2周）
- [ ] P1: 智能查询补全
- [ ] P1: 检索结果可视化
- [ ] P1: 用户反馈闭环
- [ ] P1: 幻觉检测增强
- [ ] P1: 引用溯源增强

### Phase 5: 高级特性（按需）
- [ ] P2: 数据质量检测
- [ ] P2: 多样性重排序
- [ ] P2: 工作流版本管理
- [ ] P2: 灰度发布支持
- [ ] P2: 个性化推荐

---

## 九、预期收益评估

### 检索效果提升
| 指标 | 当前 | 目标 | 提升 |
|------|------|------|------|
| 召回率@10 | 0.75 | 0.85 | +13% |
| 精确率@10 | 0.70 | 0.82 | +17% |
| MRR | 0.65 | 0.78 | +20% |
| NDCG@10 | 0.68 | 0.80 | +18% |

### 答案质量提升
| 指标 | 当前 | 目标 | 提升 |
|------|------|------|------|
| 相关性 | 0.72 | 0.85 | +18% |
| 准确性 | 0.68 | 0.82 | +21% |
| 完整性 | 0.65 | 0.78 | +20% |
| 幻觉率 | 15% | 5% | -67% |

### 系统性能提升
| 指标 | 当前 | 目标 | 提升 |
|------|------|------|------|
| P50延迟 | 800ms | 300ms | -63% |
| P99延迟 | 2000ms | 800ms | -60% |
| 吞吐量 | 100 QPS | 500 QPS | +400% |
| 可扩展性 | 单机 | 分布式 | 质变 |

---

*本文档持续更新中，欢迎贡献改进建议！*
