# v2 实战增强：真实 OCR 多模态 + 可解释混合检索

> 这份文档记录本次改造的**真实实现、评测结果、工程取舍和面试讲法**。
> 原则：不把 mock 说成线上能力；无法运行的部分明确标注；保留项目原有的差异化特性。

---

## 1. 为什么做这次改造

原项目已经具备专利 RAG 的骨架：查询理解、专利结构分块、BM25 + 向量检索、RRF、重排序、LangGraph 工作流、多级缓存。但存在三个影响“可演示、可解释、可验证”的问题：

1. **多模态只停留在描述层**：没有真实的扫描件 OCR 数据，附图/表格/页码没有进入检索证据。
2. **若干关键能力没有真正跑起来**：`HybridRetriever.doc_embeddings` 未初始化、Milvus 初始化后未写入、稠密/重排失败会静默跳过。
3. **缺少可验证的评测**：没有标注查询集，也没有 BM25 → Dense → RRF → 图谱 → CrossEncoder 的消融对比。

本次改造保留原有差异化，并新增一条可独立运行的 v2 链路。原 `src/api/server.py`、`src/core/rag_system.py` 保持兼容，不被覆盖。

---

## 2. 保留并强化的差异化能力

| 能力 | 原项目 | v2 实现 |
|---|---|---|
| 混合检索 | BM25 + Milvus/BGE | BM25 + FastEmbed 多语言向量 + 本地 FAISS `IVF_FLAT` |
| 融合排序 | RRF | RRF，`K=60`，对 dense/BM25/graph 三路按排名融合 |
| 重排序 | BGE-Reranker | FastEmbed `BAAI/bge-reranker-base` CrossEncoder（CPU ONNX） |
| 查询理解 | 实体/意图/IPC | 语言、意图、复杂度、实体链接、IPC 预测、图谱扩展 |
| 知识图谱 | 术语图 | 20 专利节点 + 28 术语节点；56 条 mentions + 56 条专利分类边 + 22 条术语边 |
| 专利分块 | 章节/权利要求 | 字段级/页级规则切片 + 页码 + 模态 + OCR 置信度 + 页面图像（旧 `PatentChunker` 的权要依赖/化学式保护尚未接入 v2，见 4.3） |
| 幻觉检测 | 四维检测 | 数值 0.35 / 引用 0.30 / 事实 0.20 / 逻辑 0.15 |
| 缓存 | L1/L2/L3 | L1 LRU + L3 磁盘（L2 Redis 保留配置，默认关闭） |
| 路由 | 简单/中等/复杂 | 简单走 BM25+缓存；复杂走图谱+CE，路由原因可见 |
| 多模态 | 无真实数据 | 中文扫描件 OCR + 英文文本层 + 附图 OCR + 页面图像 |

---

## 3. 真实多模态案例

数据来自两份公开专利 PDF，放在 `data/raw_patents/`：

| 专利 | 语言/领域 | 特点 | 页数 | 切片 |
|---|---|---|---|---|
| `CN116390940A` | 中文 / 生物医药 | PCT 扫描件，正文无文本层，RapidOCR 识别 | 15 | 46 |
| `US6285999B1` | 英文 / 计算机 | PageRank 专利，正文有文本层，附图页 OCR | 12 | 108 |

处理脚本：`scripts/build_multimodal_case.py`

- 页面渲染：PyMuPDF 2x 渲染为 PNG，保存到 `data/multimodal/images/<patent>/page_<n>.png`。
- OCR：RapidOCR（ONNX），保留每页平均置信度。
- 文本层：英文专利使用 `page.get_text("blocks")` 按栏重排，避免 `get_text()` 把左右栏交错成 “Various aspects ... provide Systems” 这类碎片。
- 分块：按段落/句子边界切分，保留 `chunk_id / page / section / modality / image / bbox / ocr_confidence / language`。
- 模态：`text`、`table`、`figure` 三类；页面图像作为证据缩略图和弹窗原图。

真实数据规模（`/api/stats`）：

```text
patents=20, chunks=214
modalities: text=193, table=18, figure=3
languages: zh=106, en=108
graph: 48 nodes / 134 edges (20 patents + 28 terms)
```

> 说明：20 篇专利中 18 篇是项目自带的结构化示例，2 篇是上述真实 OCR 案例。示例数据用于覆盖新能源/新材料/生物医药/计算机四个领域；真实 OCR 案例用于证明多模态链路不是 mock。

---

## 4. 端到端工作流（面试可直接讲）

```text
用户 query + filters
        │
        ▼
[1] Query Understanding
    language / intent / complexity / entities / IPC
        │  entity ids + surface forms
        ▼
[2] Knowledge Graph (three layers)
    term layer: longest alias match → context/IPC disambiguation
    patent layer: patent id → term mentions; same IPC / shared-term neighbors
    term→patent direct boost; patent–patent classification hop ×0.5
    weighted expansion (relation weight × frequency normalization)
    → expanded terms + patent boosts
        │
        ▼
[3] Hybrid Retrieval
    ├─ Dense: FastEmbed MiniLM → FAISS IVF_FLAT (nlist=8, nprobe=4)
    ├─ Sparse: jieba + domain dict → BM25Okapi
    └─ Graph: expanded-term BM25 + linked-patent boost
        │  three ranked lists
        ▼
[4] RRF Fusion (K=60)
    score = Σ weight_i / (K + rank_i)
        │  top rerank_k=30
        ▼
[5] CrossEncoder Rerank
    BAAI/bge-reranker-base → CE score
        │
        ▼
[6] Extractive Answer
    per-patent chunk selection → sentence scoring
    → answer + [C1] citations + page/section/modality
        │
        ▼
[7] Four-dimensional Groundedness
    numeric 0.35 / citation 0.30 / factual 0.20 / logical 0.15
        │
        ▼
answer + citations + groundedness + funnel + timings + cache
```

### 4.1 输入 / 输出 / 中间状态

| 阶段 | 输入 | 中间状态 | 输出 |
|---|---|---|---|
| 查询理解 | query | 语言、意图、复杂度分数、实体、IPC | `analysis` |
| 图谱扩展 | query + linked entities | term→patent boost、专利–专利分类边 0.5 衰减二跳、关系权重、频次归一化 | `expansion.terms` / `patent_boosts` |
| 稠密检索 | query | 384 维归一化向量、IVF 簇探测结果 | `dense_ranked` |
| 稀疏检索 | query | jieba + 领域词典 token、BM25 分数 | `sparse_ranked` |
| 图谱检索 | query + expansion | 扩展词 BM25 + 关联专利 chunk | `graph_ranked` |
| RRF | 三路 ranked list | 每个 chunk 的 `rrf` 分数、各路 rank | `fused` |
| CE 重排 | query + top-30 chunk | CrossEncoder 分数 | `rerank_scores` |
| 答案 | query + hits | 选中的 chunk、句子、引用编号 | `answer` / `citations` |
| 可靠性 | answer + evidence | 四维分数、问题列表 | `groundedness` |

**传递的信息**：实体 id、匹配表面词、关系类型、扩展权重、专利 boost、chunk id、页码、章节、模态、OCR 置信度、三路排名、RRF/CE 分数、缓存层级、各阶段耗时。

### 4.2 为什么这样设计

- **RRF 而不是分数加权**：BM25 与 cosine 量纲不可比，RRF 只用排名，避免归一化误差；`K=60` 降低头部波动。
- **图谱只放大召回，不替换原 query**：避免扩展词把查询带偏；扩展词单独形成 graph 候选路，由 RRF 决定是否进入答案。
- **术语 1-hop + 专利分类二跳衰减**：术语直接连到的专利 boost 为 1.0；再沿专利–专利分类边走一跳，权重乘 0.5，避免同分类专利淹没直接证据；每个节点最多 5 个扩展词/邻居。
- **抽取式答案**：默认不调用 LLM，所有句子来自证据，引用可逐条核对；LLM 改写作为可选配置，不默认开启。
- **四维 groundedness**：数值/引用是硬约束，事实/逻辑是软约束；低分报告问题，不静默放行。

### 4.3 切片与图谱对齐的真实边界

这一节专门澄清“切片方式”和“图谱对齐是否用 NER”，避免把规则实现说成模型能力。

**当前 v2 的切片是三条规则路径：**

1. **结构化示例 JSON**（`load_sample_patents`）：
   - `abstract` 单独一块；
   - `claims` 按条切分，每条权利要求一块；
   - `description` 用 `_split_description` 按 `。！？.`/换行切句，累计到 520 字，**无 overlap**。
2. **OCR PDF**（`build_multimodal_case.py`）：
   - 每页先 OCR 或取文本层；
   - `chunk_page_text` 按 `。！？.;\n` 切句，累计到 520 字；
   - 超长片段用 520 字滑窗、overlap 60；
   - 小于 30 字的碎片丢弃；
   - 每个 chunk 继承页级 `section / modality / image / bbox / ocr_confidence`。
3. **旧版 `PatentChunker`**（`src/ingestion/chunker.py`）：
   - 设计上支持章节解析、权利要求依赖上下文、`ChemicalProtector` 化学式/生物序列保护；
   - 参数为 `max_chunk_size=500`、`min_chunk_size=50`、`overlap_size=50`；
   - **但当前 v2 服务没有接入它**，`create_patent_chunker()` 也没有被 v2 调用。因此 v2 目前**没有**权利要求父级上下文、化学式保护和真正的章节级分块。

**这意味着：** 切片是“可解释的规则/长度切片”，不是语义分块；优点是页码/模态可追溯，缺点是边界依赖标点和 OCR 质量，跨栏/表格可能断裂。若要严格兑现项目介绍里的“智能文档分块”，下一步应把 `PatentChunker` 接入 v2，并补上页码映射。

**图谱是三层异构图，但构图和查询对齐都没有使用 NER 模型。**

- **专利层（20 个节点）**：每个专利号一个节点，带 title、IPC、domain、language、切片数。
- **术语层（28 个节点 / 22 条边）**：人工整理的双语术语图，带名称、别名、类型、IPC、频次、关联专利。
- **专利–术语边（56 条 `mentions`）**：来自术语层已有的 term→patent 映射，例如 `CN115648723A --mentions--> 磷酸铁锂`。
- **专利–专利边（56 条）**：由 `scripts/build_patent_graph.py` 规则生成：
  - `same_ipc_group`（完整 IPC 主组相同，如 `H01M4/58`）最强；
  - `same_ipc_subclass`（IPC 小类相同，如 `H01M`）次之；
  - `shared_terms`（共享术语 Jaccard ≥ 0.2）；
  - `same_domain`（同领域兜底）；
  - 每个专利最多保留 5 个最强邻居，避免图过密。
- 当前分布：`same_ipc_group=5`、`same_ipc_subclass=25`、`shared_terms=9`、`same_domain=17`，合计 56 条专利–专利边。
- 查询时：术语直接命中的专利 boost 为 1.0；同一专利沿分类边再走一跳，boost 乘 0.5；直接输入专利号时，该专利节点 boost 为 1.0，并展开其术语与同分类专利。

查询时的 `PatentKnowledgeGraph.link()` 仍是**别名词典 + 最长匹配**的实体链接（gazetteer / alias-based entity linking）：

- 别名大小写归一；
- 按别名长度降序最长匹配；
- 拉丁词加词边界，避免 `PD-1` 匹配 `PD-10`；
- 重叠区间抑制；
- 类型/IPC/频次做上下文消歧；
- 精确名称置信度 0.98，别名 0.9。

**这不是 NER：** 没有 BIO 标注、没有 BERT/HanLP/LLM 实体抽取，也没有自动 NER+RE 构图。术语层是人工整理的，专利–术语 mentions 来自已有映射，专利–专利边是 IPC/术语重叠规则生成的。

`src/query/understanding.py` 里有 `ChemicalRecognizer`、`IPCRecognizer`、`OrganizationRecognizer`，但都是规则/词典识别，且 v2 服务没有使用这个 v1 引擎；该文件还明确注释“申请人提取：实际应用中需要 NER 识别”。

**如果要补 NER/RE，合理路线是：** HanLP/BERT-NER 或 LLM 抽取实体 → 实体归一化（中英文别名）→ entity linking 到现有图谱 → 关系抽取/人工校验 → 用标注集评估实体 P/R/F1 和链接准确率。当前版本没有声称已经做到这一步。

---

## 5. 答案选择与可溯源

`PatentIndex.answer()` 是抽取式的：

1. 每个专利选一个最佳 chunk：摘要/发明内容/说明书加分，查询词重叠、实体覆盖、解决问题句式（“不易/降低/避免/改善”）加分，元数据/参考文献/表格内容减分。
2. 每个 chunk 选 1–2 个完整句子：优先本发明 + 性质词 + 改善词，惩罚 prior-art 问题描述、表格碎片、页码碎屑、未结束的 chunk 片段。
3. 生成 `[C1]` 引用，附带 `patent_id / title / section / page / modality / image / ocr_confidence / snippet`。
4. 前端证据卡片和弹窗直接展示页面原图，引用与页码一一对应。

典型结果：

- `TGFBR2-ECD 突变体如何降低融合蛋白降解？` → 命中 `CN116390940A` 第 12 页，答案句：
  > 本发明的TGFBR2-ECD突变体为相对于野生型发明的TGFBR2-ECD突变体的双功能分子在生产过程中不易产生降解，具有更好的成药性。
- `PageRank node ranking linked database` → 命中 `US6285999B1` 第 1 页摘要：
  > A method assigns importance ranks to nodes in a linked database...
- `碳酸锂 制备 磷酸铁锂` → 命中磷酸铁锂正极材料专利摘要，并给出多条引用。

---

## 6. 评测与消融

脚本：`scripts/evaluate_patent_rag.py`

- 12 条人工标注查询，覆盖四个领域 + 两个真实 OCR 案例。
- 专利级相关性：每条 query 标注 1–3 个期望专利号。
- 指标：Hit@10、MRR、NDCG@10、引用命中率、Groundedness、平均延迟。
- 消融：`bm25` / `dense` / `hybrid` / `graph` / `full`。

结果（`data/eval_results.json`，top-10）：

| 模式 | Hit@10 | MRR | NDCG@10 | 引用命中 | Groundedness | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.917 | 0.917 | 0.872 | 0.917 | 1.000 | 9.8 ms |
| Dense (FAISS IVF_FLAT) | 1.000 | 1.000 | 0.949 | 1.000 | 0.993 | 11.6 ms |
| BM25 + Dense + RRF | 1.000 | 1.000 | 0.956 | 1.000 | 0.987 | 12.8 ms |
| Hybrid + KG expansion | 1.000 | 1.000 | 0.956 | 1.000 | 0.985 | 13.3 ms |
| Graph + BGE CrossEncoder | 1.000 | 1.000 | 0.956 | 1.000 | 0.993 | 2035.3 ms |

### 6.1 怎么读这张表

- **BM25 的唯一失败**是中文 query `PageRank 链接数据库 节点排序`：英文专利里没有中文关键词，BM25 无法跨语言；Dense 多语言向量把它救回来（Hit@10 0.917 → 1.000）。
- **RRF 把 NDCG@10 从 0.949 提到 0.956**：稠密和稀疏的头部结果互补，融合后相关专利排得更靠前。
- **图谱扩展在这 20 篇小语料上没有继续提升 NDCG**：因为所有查询的期望专利都已被混合检索排到第 1；图谱的价值体现在召回补充和专利 boost，而不是在这个饱和指标上“刷分”。文档保留这个真实结果，不伪造提升。
- **CrossEncoder 在小语料上排序不变，但 CPU 单次约 2.0–2.4 s**：这是本机 ONNX 推理的真实成本；生产应使用 GPU / bge-reranker-v2-m3 / 批量推理，或只在复杂路由启用。
- **Groundedness 满分附近**：答案是抽取式的，引用与数值天然来自证据；这验证了“可溯源”，但也意味着这个指标对抽取式答案偏宽松。

> 重要边界：这是 12 条查询 / 20 篇专利的演示回归集，不是统计意义上的 benchmark。它能证明链路正确、能定位失败模式，但不能外推为线上 1.5M 专利的绝对指标。

---

## 7. Web UI

启动：

```bash
python run_web.py
# http://127.0.0.1:8010
```

四个页签：

1. **智能检索**：query、领域/语言/IPC/Top-K、图谱/CE/缓存开关；回答、引用、四维可靠性、检索漏斗、耗时、证据卡片、命中专利。
2. **多模态证据**：CN/US 案例切换，页面图像 + 章节 + 模态 + OCR 置信度，点击查看原图。
3. **评测与消融**：五模式卡片、NDCG 条形图、指标表、逐查询 rank。
4. **知识图谱**：48 节点双层布局（内圈 20 个专利号，外圈 28 个术语），点击节点高亮 1-hop 邻居；专利节点显示 title/IPC/领域/切片数与同分类专利。

截图：

- `docs/screenshots/search.png`
- `docs/screenshots/multimodal.png`
- `docs/screenshots/multimodal-us.png`
- `docs/screenshots/eval.png`
- `docs/screenshots/graph.png`

---

## 8. 本次修复的工程问题（没有静默降级）

| 问题 | 影响 | 修复 |
|---|---|---|
| `HybridRetriever.doc_embeddings` 从未初始化 | 添加文档即 `AttributeError`，稠密检索不可用 | `__init__` 初始化；写入本地向量；Milvus 可用时同步 `insert`，失败保留本地并记录错误 |
| Milvus 初始化后从未写入/查询 | “Milvus 混合检索”名不副实 | v2 用 FAISS `IVF_FLAT` 真实实现同一算法；v1 补上写入路径 |
| 速率限制中间件把 `bool` 当 `RateLimitResult` | `result.allowed` / `result.headers` 崩溃 | 新增 `RateLimiter.check_key()`，中间件读取完整结果；兼容同步/异步调用 |
| `get_recent_errors()` 反序 | 测试/接口返回顺序与记录顺序相反 | 保持插入顺序 |
| 查询改写 OR 查询被截断、领域词覆盖内置词 | 同义词扩展丢失 `OR/NCM/LFP` | 合并词典、OR 查询前置、上限 8 |
| Groundedness 数值正则 `(?<![\w.])` | Python `\w` 匹配中文，`在900℃` 被跳过 | 改为 ASCII 边界，中文旁数值正常校验 |
| US 首页 `29 Claims` 被识别为权利要求 | 章节标签错误 | 要求 header 形态（`^CLAIMS$` / `What is claimed`） |
| 英文 `get_text()` 左右栏交错 | 答案出现 “provide Systems” 碎片 | `get_text("blocks")` 按栏重排 + 句子完整性过滤 |

完整测试：`77 passed`。

```bash
pytest
```

---

## 9. 生产映射与当前边界

| 维度 | Demo | 生产建议 |
|---|---|---|
| 语料 | 20 篇 / 214 chunks | 1.5M 专利，按 IPC/领域分片 |
| 向量库 | 本地 FAISS `IVF_FLAT` | Milvus `IVF_FLAT`，`nlist=4096`、`nprobe=64`，按 IPC 分区 |
| Embedding | 多语言 MiniLM 384d (ONNX CPU) | BGE-large-zh-v1.5 1024d / 多语言大模型，GPU |
| Reranker | BGE-reranker-base (ONNX CPU) | bge-reranker-v2-m3，GPU，批处理 |
| 图 | 20 专利 + 28 术语，规则构图 134 边 | 专利层按 IPC/引用/术语重叠构图；术语层用 NER+RE/本体对齐，定期更新 |
| 缓存 | L1 + L3 | L1 + Redis L2 + 磁盘 L3 |
| 答案 | 抽取式 + 引用 | 可选 LLM 改写，必须带引用约束与 groundedness 复核 |
| OCR | RapidOCR，前 15/12 页 | 全量 OCR + 版面分析 + 表格结构化 + 人工抽检 |

**明确未做/不夸大**：

- 没有声称 1.5M 专利线上性能；所有数字来自 20 篇 demo 语料。
- 没有默认调用 LLM；`config/demo.yaml` 中 `llm.enabled=false`，回答是抽取式的。
- OCR 有识别误差；页面图像和置信度保留给人工核对。
- 术语层是人工整理的 28 节点图；专利层由规则构图（20 节点、IPC/共享术语边）；查询期是别名词典实体链接，**没有 NER/RE 模型**。
- v2 没有接入旧 `PatentChunker` 的权利要求依赖/化学式保护；当前是字段级/页级规则切片（详见 4.3）。
- CPU CrossEncoder 延迟约 2.0–2.4 s；UI 如实展示 `rerank_ms`，不隐藏成本。

---

## 10. 复现命令

```bash
# 1) 环境
conda create -n patent-rag python=3.12 -y
conda activate patent-rag
pip install -r requirements.txt

# 2) 真实 OCR 案例（已提交 data/multimodal，可跳过；--force 可重建）
python scripts/build_multimodal_case.py --force

# 2.1) 重建三层专利图谱（专利节点 + mentions + IPC/共享术语边）
python scripts/build_patent_graph.py

# 3) 消融评测（生成 data/eval_results.json）
python scripts/evaluate_patent_rag.py --top-k 10

# 4) Web UI
python run_web.py
# http://127.0.0.1:8010

# 5) 测试
pytest
```

首次运行 FastEmbed 会下载模型到 `data/models/fastembed`（已在 `.gitignore` 中排除）。模型下载失败时，`build_embedder` 会回退到 `HashingEmbedder`，UI 顶部的 runtime badge 会显示 `hash`，不会伪装成 fastembed。

---

## 11. 面试讲法（STAR）

**S（场景）**：专利文档长、结构复杂、扫描件多，通用 RAG 只能按段落切、无法解释“为什么召回这条证据”。

**T（任务）**：在保留原有混合检索/领域适配/引用溯源的基础上，做出一条真实可演示的多模态链路，并能用消融证明每一层的价值。

**A（行动）**：
1. 用真实公开专利做 OCR（中文扫描件 + 英文文本层/附图），把页码、章节、模态、置信度写入 chunk。
2. 用 FAISS `IVF_FLAT` 复现生产 Milvus 的索引算法；BM25 + 多语言向量 + 图谱三路召回，RRF 融合，BGE CrossEncoder 重排。
3. 用三层异构图（专利号–术语 mentions、专利–专利 IPC/共享术语边、术语–术语）做实体链接和 1-hop 扩展，扩展词只放大召回，不替换原 query。
4. 答案抽取式生成，逐句绑定引用；四维 groundedness 做数值/引用/事实/逻辑校验。
5. 做 12 条标注查询的五模式消融，记录真实提升与失败模式。

**R（结果）**：BM25 → Dense 把跨语言 PageRank 查询从 Hit@10 0.917 提到 1.000；RRF 把 NDCG@10 从 0.949 提到 0.956；UI 可逐条查看引用页码、页面图像和 OCR 置信度；77 个测试通过。

**如果被问“图谱为什么没提升 NDCG”**：诚实回答小语料已饱和，图谱在这里主要保证召回补充和专利 boost；同时给出失败模式：BM25 跨语言失败、CE CPU 成本高、OCR 碎片需要句子完整性过滤。这比编造一个提升数字更可信。

---

## 12. 文件索引

| 文件 | 作用 |
|---|---|
| `src/core/patent_service.py` | v2 服务编排：分析 → 检索 → 答案 → groundedness → 缓存 |
| `src/retrieval/patent_index.py` | 语料加载、chunk、BM25、FAISS、RRF、CE、答案抽取 |
| `src/retrieval/embedding.py` | FastEmbed 多语言向量 + hash 回退 |
| `src/retrieval/faiss_ivf.py` | 本地 `IVF_FLAT`，nlist/nprobe，保存/加载 |
| `src/retrieval/rerank.py` | BGE CrossEncoder + 词面回退 |
| `src/retrieval/knowledge_graph.py` | 三层异构图加载、别名实体链接、1-hop 扩展、专利 boost |
| `scripts/build_patent_graph.py` | 构建专利节点、mentions 边、IPC/术语重叠的专利–专利边 |
| `src/retrieval/groundedness.py` | 四维可靠性检查 |
| `src/api/demo_server.py` | FastAPI：search/stats/graph/patent/eval/media |
| `scripts/build_multimodal_case.py` | PDF → OCR/文本层 → 页面图像 → chunk |
| `scripts/evaluate_patent_rag.py` | 标注查询 + 五模式消融 |
| `web/static/*` | 检索/多模态/评测/图谱 UI |
| `tests/test_patent_v2.py` | FAISS、图谱、groundedness、服务、API 测试 |
