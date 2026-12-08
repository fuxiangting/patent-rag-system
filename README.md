# 专利智能检索RAG系统

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1+-orange.svg)
![Milvus](https://img.shields.io/badge/Milvus-2.3+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**专为新能源、新材料、生物医药领域打造的专利智能检索系统**

[快速开始](#-快速开始5分钟上手) · [项目结构详解](#-项目结构详解) · [API文档](docs/api.md) · [常见问题](#-常见问题)

</div>

---

## 📖 目录

- [项目简介](#-项目简介)
- [v2 实战增强](#-v2-实战增强真实-ocr-多模态--可解释混合检索)
- [核心特性](#-核心特性)
- [技术架构](#-技术架构)
- [快速开始](#-快速开始5分钟上手)
- [项目结构详解](#-项目结构详解)
- [核心模块详解](#-核心模块详解)
- [配置详解](#-配置详解)
- [使用指南](#-使用指南)
- [API文档](#-api文档)
- [部署指南](#-部署指南)
- [性能优化](#-性能优化)
- [开发指南](#-开发指南)
- [常见问题](#-常见问题)
- [贡献指南](#-贡献指南)

---

## 📌 项目简介

### 这是什么项目？

专利智能检索RAG系统是一个专门针对**新能源、新材料、生物医药**领域专利的智能检索和问答系统。

**核心技术栈：**
- **向量检索**：Milvus向量数据库 + BGE-Large-ZH-v1.5嵌入模型
- **关键词检索**：BM25算法
- **工作流引擎**：LangGraph动态路由
- **LLM集成**：OpenAI GPT-4 / 本地模型
- **API服务**：FastAPI高性能框架

### 解决什么问题？

| 传统方式 | 本系统解决方案 |
|---------|--------------|
| ❌ 只能用关键词检索，无法理解语义 | ✅ **混合检索**：Milvus向量检索 + BM25关键词匹配 |
| ❌ 专利文档复杂，化学式/术语难理解 | ✅ **领域适配**：专业术语识别和化学式解析 |
| ❌ 百万级专利中难以找到相关内容 | ✅ **智能路由**：IPC分类自动路由到相关分片 |
| ❌ 无法验证答案是否来自真实专利 | ✅ **引用溯源**：每个答案都附带专利出处 |
| ❌ 检索结果相关性差 | ✅ **重排序+校验**：BGE-Reranker多轮筛选 |

### 适用人群

- 📋 **专利检索工程师** - 提升检索效率和准确率
- 🔬 **研发人员**（新能源/新材料/生物医药）- 快速了解领域专利布局
- 👔 **知识产权管理者** - 专利分析和风险评估
- 💻 **AI应用开发者** - 学习生产级RAG系统实现

---

## 🚀 v2 实战增强：真实 OCR 多模态 + 可解释混合检索

> 完整设计、算法细节、评测与面试讲法见 **[docs/v2_optimization.md](docs/v2_optimization.md)**。

在原项目“混合检索 + 领域适配 + 引用溯源”的基础上，v2 增加了一条**真实可运行**的多模态链路，并保留了全部原有差异化能力：

- **真实 OCR 语料**：中文扫描件 `CN116390940A`（TGFBR2-ECD 融合蛋白，15 页）用 RapidOCR 识别；英文 `US6285999B1`（PageRank，12 页）使用文本层 + 附图 OCR。页面图像、页码、章节、表格/附图模态、OCR 置信度都进入检索证据。
- **真实索引算法**：FastEmbed 多语言向量 + 本地 FAISS `IVF_FLAT`（`nlist/nprobe`），对应生产 Milvus `IVF_FLAT`；BM25 + dense + 图谱三路召回，RRF `K=60` 融合，BGE CrossEncoder 重排。
- **三层知识图谱**：20 个专利号节点 + 28 个术语节点；56 条 `mentions` + 56 条专利分类边（IPC/共享术语）+ 22 条术语边。最长别名匹配 + 上下文/IPC 消歧 + 术语 1-hop 扩展；专利–专利分类边做 0.5 衰减二跳，扩展词只放大召回，不替换原 query。
- **可溯源答案**：抽取式生成，逐句绑定 `[C1]` 引用，附专利号、页码、章节、模态和页面原图；四维 groundedness（数值 0.35 / 引用 0.30 / 事实 0.20 / 逻辑 0.15）。
- **可验证消融**：12 条标注查询 × 5 种模式，指标为 Hit@10 / MRR / NDCG@10 / 引用命中 / Groundedness / 延迟。

### v2 快速体验

```bash
conda create -n patent-rag python=3.12 -y
conda activate patent-rag
pip install -r requirements.txt

python run_web.py          # http://127.0.0.1:8010
python scripts/evaluate_patent_rag.py --top-k 10
pytest
```

首次运行会下载 FastEmbed 模型到 `data/models/fastembed`（已 gitignore）。如果模型不可用，UI 顶部的 runtime badge 会显示 `hash` 回退，不会伪装成真实向量模型。

### v2 消融结果（20 篇 demo 语料，top-10）

| 模式 | Hit@10 | MRR | NDCG@10 | 引用命中 | Groundedness | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.917 | 0.917 | 0.872 | 0.917 | 1.000 | 9.8 ms |
| Dense (FAISS IVF_FLAT) | 1.000 | 1.000 | 0.949 | 1.000 | 0.993 | 11.6 ms |
| BM25 + Dense + RRF | 1.000 | 1.000 | 0.956 | 1.000 | 0.987 | 12.8 ms |
| Hybrid + KG expansion | 1.000 | 1.000 | 0.956 | 1.000 | 0.985 | 13.3 ms |
| Graph + BGE CrossEncoder | 1.000 | 1.000 | 0.956 | 1.000 | 0.993 | 2035.3 ms |

- BM25 的唯一失败是中文 query 检索英文 PageRank 专利，Dense 多语言向量把 Hit@10 从 0.917 提到 1.000。
- RRF 把 NDCG@10 从 0.949 提到 0.956。
- 图谱在这 20 篇小语料上没有继续提升 NDCG（期望专利已排第 1），它的价值在召回补充和专利 boost；文档保留真实结果，不伪造提升。
- CrossEncoder 在本机 CPU 上约 2.0–2.4 s/query，UI 如实展示 `rerank_ms`；生产应使用 GPU / bge-reranker-v2-m3。

> 边界：这是 12 条查询 / 20 篇专利的演示回归集，不是统计意义上的 benchmark；生产映射（1.5M 专利、Milvus `nlist=4096`、BGE-large、Redis L2）见 [docs/v2_optimization.md](docs/v2_optimization.md)。
>
> 切片与图谱对齐：v2 当前是字段级/页级规则切片（520 字、OCR 60 字 overlap），**尚未接入**旧 `PatentChunker` 的权利要求依赖/化学式保护；图谱是三层异构图（20 专利 + 28 术语，专利层按 IPC/共享术语规则构图），查询期做**别名词典最长匹配实体链接**，**没有 NER/RE 模型**。详见 [docs/v2_optimization.md#43-切片与图谱对齐的真实边界](docs/v2_optimization.md#43-切片与图谱对齐的真实边界)。

### UI 截图

| 智能检索 | 多模态证据 |
|---|---|
| ![检索](docs/screenshots/search.png) | ![多模态](docs/screenshots/multimodal.png) |

| 评测与消融 | 知识图谱 |
|---|---|
| ![评测](docs/screenshots/eval.png) | ![图谱](docs/screenshots/graph.png) |

---

## ⭐ 核心特性

### 1. 增强查询理解

```
用户查询: "宁德时代的磷酸铁锂电池最新专利"
         ↓
    ┌────────────────┐
    │ 实体识别        │ → 宁德时代(组织), 磷酸铁锂(化学), LiFePO4(化学)
    └────────────────┘
         ↓
    ┌────────────────┐
    │ 意图分类        │ → 技术调研 (最新专利)
    └────────────────┘
         ↓
    ┌────────────────┐
    │ 查询改写        │ → 磷酸铁锂 OR LiFePO4 OR LFP
    └────────────────┘
         ↓
    ┌────────────────┐
    │ IPC预测        │ → H01M4/58 (磷酸铁锂材料)
    └────────────────┘
         ↓
    ┌────────────────┐
    │ 约束提取        │ → 申请人:宁德时代, 时间:近5年
    └────────────────┘
```

### 2. 智能文档分块

```
专利文档
    ↓
┌────────────────────────────────────────────────┐
│ 技术领域分块 │ 背景技术分块 │ 发明内容分块     │
│ 摘要分块    │ 权利要求分块 │ 具体实施方式分块  │
└────────────────────────────────────────────────┘
    ↓
- 独立权利要求单独分块
- 从属权利要求携带父权利要求上下文
- 化学式/生物序列完整保留
- 每块附带专利元数据
```

### 3. 结构化答案生成

```
三大领域专业模板
    │
    ├── 新能源领域
    │   ├── 技术概览模板 (包含材料对比表)
    │   └── 侵权分析模板
    │
    ├── 新材料领域
    │   ├── 材料对比模板 (成分/性能)
    │   └── 制备工艺对比
    │
    └── 生物医药领域
        ├── 技术概览模板 (靶点/适应症)
        ├── 专利侵权风险分析模板
        └── 竞品专利对比模板
```

### 4. 混合检索技术

```
用户查询: "磷酸铁锂电池正极材料"
         ↓
    ┌────────────────┐
    │ Milvus向量检索  │ → BGE-Large (1024维)
    └────────────────┘
         ↓
    ┌────────────────┐
    │ BM25关键词检索  │ → 精准匹配
    └────────────────┘
         ↓
    ┌────────────────┐
    │ RRF融合排序     │ → 召回率提升30%
    └────────────────┘
         ↓
    ┌────────────────┐
    │ BGE-Reranker   │ → 精准重排Top-10
    └────────────────┘
         ↓
    精准结果 + 引用来源
```

### 5. 三大领域适配

| 领域 | 关键技术 | IPC分类 |
|------|---------|---------|
| 🔋 **新能源** | 锂电池、光伏、风电、氢能 | H01M, H02S, F03D |
| 🧪 **新材料** | 纳米材料、复合材料、半导体 | C01B, C04B, H01L |
| 💊 **生物医药** | 基因编辑、蛋白质、药物研发 | A61K, C12N, C07K |

### 6. LangGraph智能工作流

```
查询输入
   ↓
[查询分析] → 领域识别、IPC分类预测、关键词提取
   ↓
[IPC路由] → 根据预测的IPC分类路由到对应Milvus分片
   ↓
[混合检索] → Milvus稠密检索 + BM25稀疏检索
   ↓
[重排序] → BGE-Reranker-v2-m3精准排序
   ↓
[相关性校验] → LLM判断文档是否相关
   ↓ (不相关)
[问题重写] → 重写查询，返回检索步骤
   ↓ (相关)
[答案生成] → 基于专利文档生成答案，附带引用
   ↓
[幻觉检测] → 验证答案是否基于文档事实
   ↓
输出结果 + 专利引用
```

### 7. 动态工作流路由

**根据查询复杂度自动选择最优执行路径**

```
用户查询
    ↓
┌─────────────────────────────────────────┐
│          查询复杂度评估                   │
│  • 查询长度、实体数量                    │
│  • 意图类型、对比需求                    │
│  • 时间范围、领域复杂度                  │
└─────────────────────────────────────────┘
    ↓
    ├── 简单 (<300ms) ───────────────────→ 快速路径
    │   query_analysis → simple_search → return
    │
    ├── 中等 (<800ms) ───────────────────→ 标准路径
    │   query_analysis → hybrid_retrieval → rerank → generate
    │
    └── 复杂 (<2000ms) ──────────────────→ 完整路径
        query_analysis → ipc_routing → hybrid_retrieval 
                       → rerank → relevance_check 
                       → generate → hallucination_check
```

**复杂度判断规则：**

| 特征 | 简单 | 中等 | 复杂 |
|------|------|------|------|
| 查询长度 | <10词 | 10-30词 | >30词 |
| 实体数量 | 0-1 | 2-3 | >3 |
| 意图类型 | 基本检索 | 约束检索 | 对比/分析 |
| 时间范围 | 无 | 有 | 复杂 |
| 对比需求 | 无 | 弱 | 强 |

**延迟目标：**

| 路径 | 目标延迟 | 适用场景 |
|------|---------|---------|
| 简单路径 | <300ms | 快速专利检索 |
| 标准路径 | <800ms | 常规技术调研 |
| 完整路径 | <2000ms | 深度对比分析 |

### 8. 多级缓存系统

**三层缓存架构，命中率>30%**

```
┌─────────────────────────────────────────────────────────┐
│                    多级缓存架构                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  L1 内存LRU缓存                                          │
│  ├── 容量: 1000条                                        │
│  ├── TTL: 5分钟                                         │
│  ├── 命中率目标: >20%                                    │
│  └── 延迟: <1ms                                         │
│           ↓                                             │
│  L2 Redis分布式缓存                                      │
│  ├── TTL: 1小时                                         │
│  ├── 支持集群部署                                       │
│  └── 延迟: <5ms                                         │
│           ↓                                             │
│  L3 磁盘持久化缓存                                       │
│  ├── 最大: 500MB                                        │
│  ├── TTL: 24小时                                        │
│  └── 用于冷启动恢复                                     │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**缓存特性：**

- **智能降级**：Redis不可用时自动降级到内存缓存
- **语义缓存**（可选）：支持语义相似查询命中
- **主动失效**：数据更新时自动失效相关缓存
- **统计监控**：实时监控命中率、延迟对比

**缓存键设计：**
```
hash(query + domain + filters + top_k)
```

### 9. 迭代检索机制

**通过多轮查询改写提升召回率**

```
初始查询: "磷酸铁锂电池技术"
         ↓
    ┌────────────────┐
    │ 第1轮检索       │ → 找到基础文档
    └────────────────┘
         ↓ 评估: 相关性不足
    ┌────────────────┐
    │ 同义词改写      │ → 磷酸铁锂 → LiFePO4, LFP
    └────────────────┘
         ↓
    ┌────────────────┐
    │ 第2轮检索       │ → 新增召回
    └────────────────┘
         ↓ 评估: 仍需扩展
    ┌────────────────┐
    │ 上位概念改写    │ → 锂离子电池
    └────────────────┘
         ↓
    ┌────────────────┐
    │ 第3轮检索       │ → 合并去重
    └────────────────┘
         ↓
    最终结果 (召回率提升>5%)
```

**改写策略：**

| 策略 | 描述 | 示例 |
|------|------|------|
| 同义词扩展 | 技术术语同义词 | 磷酸铁锂 → LiFePO4, LFP |
| 上位概念 | 扩展到父级概念 | 三元锂电池 → 锂离子电池 |
| 反馈改写 | 基于结果实体改写 | 添加文档中发现的术语 |
| LLM辅助 | LLM生成优化查询 | 专业领域知识增强 |

**配置参数：**
```yaml
retrieval:
  iterative:
    enabled: true
    max_iterations: 3
    min_relevance_threshold: 0.3
    early_stop:
      high_relevance_count: 10
      avg_relevance: 0.7
```

### 10. 增强幻觉检测

**多维度验证答案质量**

```
生成答案
    ↓
┌─────────────────────────────────────┐
│         幻觉检测                     │
├─────────────────────────────────────┤
│                                     │
│  事实核查                            │
│  ├── NLI模型判断蕴含关系             │
│  └── 声明与源文档一致性              │
│                                     │
│  数值校验                            │
│  ├── 百分比、参数提取                │
│  ├── 与源文档对比（5%容差）          │
│  └── 内部矛盾检测                    │
│                                     │
│  引用校验                            │
│  ├── 专利号存在性验证                │
│  ├── 引用内容匹配检查                │
│  └── 相似专利号纠正                 │
│                                     │
│  逻辑一致性                          │
│  ├── 因果关系合理性                  │
│  ├── 范围描述一致性                  │
│  └── 时间顺序检查                    │
│                                     │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│         降级处理                     │
├─────────────────────────────────────┤
│ 高置信度 → 删除或替换                │
│ 中置信度 → 添加警示标记              │
│ 低置信度 → 记录日志保留             │
└─────────────────────────────────────┘
    ↓
质量评分 + 可选重新生成
```

**检测类型：**

| 类型 | 说明 | 置信度 |
|------|------|--------|
| FACTUAL_ERROR | 事实与源文档矛盾 | 高 |
| NUMERIC_ERROR | 数值超出容差范围 | 中-高 |
| CITATION_ERROR | 引用专利不存在 | 高 |
| LOGICAL_CONFLICT | 答案内部逻辑矛盾 | 中 |
| UNSUPPORTED_CLAIM | 无源文档支撑 | 中 |
| TEMPORAL_ERROR | 时间描述不一致 | 低-中 |

**配置参数：**
```yaml
graph:
  hallucination:
    enable_check: true
    confidence_threshold: 0.8
    numeric_tolerance: 0.05
    degradation:
      auto_fix: true
      regenerate_threshold: 0.5
```

### 11. 超时熔断机制

**保障系统稳定性的最后防线**

```
节点执行
    │
    ├─→ 正常完成 ─→ 返回结果
    │
    └─→ 超时 ─→ 降级返回已有结果
                  │
                  ├─ 检索超时 → 返回原始检索结果
                  ├─ 重排超时 → 使用原始排序
                  └─ 生成超时 → 返回摘要结果
```

**超时配置：**

| 路径 | 超时时间 |
|------|---------|
| 简单路径 | 300ms |
| 标准路径 | 800ms |
| 复杂路径 | 2000ms |
| 迭代路径 | 3000ms |

### 12. Milvus大规模支持

- **分片索引**：按IPC分类创建多个Collection
- **高性能检索**：向量检索 < 5ms
- **水平扩展**：支持千万级向量
- **云原生架构**：Kubernetes部署

### 11. API限流保护

**滑动窗口算法实现，保护系统稳定性**

```
请求进入
    │
    ▼
┌─────────────────────────────────────┐
│         滑动窗口限流器               │
├─────────────────────────────────────┤
│                                     │
│  时间窗口                           │
│  ├─→ [请求1] [请求2] [请求3] ─→    │
│  ├─ 时间: T-2s  T-1s  T-0s         │
│  └─ 窗口内: 3/100                   │
│                                     │
│  标准HTTP响应头                      │
│  ├─ X-RateLimit-Limit: 100         │
│  ├─ X-RateLimit-Remaining: 97      │
│  └─ X-RateLimit-Reset: T+60s       │
│                                     │
└─────────────────────────────────────┘
    │
    ▼
  允许/拒绝
```

**限流策略：**

| 策略 | 限制 | 适用场景 |
|------|------|---------|
| default | 100/minute | 默认全局限制 |
| search | 30/minute | 检索接口 |
| import | 10/minute | 导入接口 |

**存储后端：**

| 后端 | 适用场景 | 特点 |
|------|---------|------|
| memory | 单机部署 | 低延迟，无分布式 |
| redis | 分布式部署 | 跨实例同步，高可用 |

**使用示例：**

```python
from src.middleware.rate_limiter import RateLimiter, RateLimitStrategy

# 创建限流器
limiter = RateLimiter(
    strategy=RateLimitStrategy.SLIDING_WINDOW,
    storage="redis"  # 或 "memory"
)

# 装饰器使用
@app.get("/api/search")
@limiter.limit("search")  # 30/minute
async def search(query: str):
    return await perform_search(query)

# 手动检查
if await limiter.check("default", client_id):
    # 处理请求
    pass
else:
    # 返回 429 Too Many Requests
    raise HTTPException(429)
```

### 12. 监控与可观测性

**全方位指标收集与Prometheus集成**

```
┌─────────────────────────────────────────────────────────────┐
│                    监控体系                                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  请求指标                                                    │
│  ├── 总请求数 (counter)                                     │
│  ├── 请求延迟 P50/P95/P99 (histogram)                       │
│  └── 成功/失败率 (counter)                                  │
│                                                             │
│  业务指标                                                    │
│  ├── 检索延迟 (histogram)                                    │
│  ├── 导入数量 (counter)                                      │
│  └── 缓存命中率 (gauge)                                      │
│                                                             │
│  系统指标                                                    │
│  ├── CPU/内存使用                                            │
│  ├── Milvus连接状态                                         │
│  └── Redis连接状态                                          │
│                                                             │
│  导出方式                                                    │
│  └── /metrics (Prometheus格式)                             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**监控端点：**

| 端点 | 说明 |
|------|------|
| GET /metrics | Prometheus格式指标 |
| GET /health | 健康检查与统计 |

**使用示例：**

```python
from src.monitoring.metrics import MetricsCollector
from src.monitoring.prometheus_exporter import PrometheusExporter

# 收集指标
metrics = MetricsCollector()
metrics.increment("requests_total", tags={"endpoint": "/api/search"})
metrics.observe("retrieval_latency", 0.23)

# 导出到Prometheus
exporter = PrometheusExporter()
exporter.start(port=9090)  # 启动/metrics端点
```

**Prometheus配置：**

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'patent-rag'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
```

### 13. 生产就绪

- ✅ Docker Compose一键部署
- ✅ Milvus + etcd + MinIO完整栈
- ✅ Redis分布式缓存
- ✅ Attu管理界面
- ✅ Prometheus监控
- ✅ 完整API文档

---

## 🏗️ 技术架构

### 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                        用户交互层                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│  │ REST API │  │   CLI    │  │ Web UI   │  │  SDK     │     │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘     │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                      API服务层 (FastAPI)                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐     │
│  │ /search  │  │ /ingest  │  │ /batch   │  │ /health  │     │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘     │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                    LangGraph工作流引擎                        │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐         │
│  │查询分析  │→│IPC路由   │→│混合检索  │→│重排序   │         │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘         │
│       ↓                                                      │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐                     │
│  │相关性校验│→│答案生成  │→│幻觉检测  │                     │
│  └─────────┘  └─────────┘  └─────────┘                     │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                       核心能力层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ 混合检索器    │  │ 嵌入模型      │  │ LLM路由      │       │
│  │ (Milvus+BM25)│  │ (BGE-Large)  │  │ (OpenAI/本地)│       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ 重排序器      │  │ 文档解析器    │  │ 领域适配器   │       │
│  │ (BGE-Reranker)│  │ (PDF/XML)    │  │ (术语/IPC)  │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│                       存储层                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Milvus       │  │ Redis        │  │ 文件系统     │       │
│  │ (向量索引)   │  │ (缓存)       │  │ (专利文档)   │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│  ┌──────────────┐  ┌──────────────┐                         │
│  │ etcd         │  │ MinIO        │                         │
│  │ (元数据)     │  │ (对象存储)   │                         │
│  └──────────────┘  └──────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

### 技术栈详解

| 层级 | 组件 | 版本 | 说明 |
|------|------|------|------|
| **嵌入模型** | BGE-Large-ZH-v1.5 | 1.5 | 中文语义向量，1024维 |
| **重排序** | BGE-Reranker-v2-m3 | 2.0 | 多语言重排序模型 |
| **稀疏检索** | BM25 (rank-bm25) | 0.2.2 | 关键词匹配算法 |
| **向量数据库** | Milvus | 2.3.3 | 生产级向量检索引擎 |
| **元数据存储** | etcd | 3.5.5 | Milvus元数据存储 |
| **对象存储** | MinIO | latest | Milvus数据存储 |
| **工作流引擎** | LangGraph | 0.1+ | 状态化工作流编排 |
| **LLM框架** | LangChain | 0.1+ | LLM应用开发框架 |
| **API框架** | FastAPI | 0.100+ | 高性能异步API |
| **多级缓存** | L1(内存LRU) + L2(Redis) + L3(磁盘) | - | 查询结果缓存 |
| **监控** | Prometheus | - | 性能指标监控 |

---

## 🚀 快速开始（5分钟上手）

### 方式一：Docker部署（推荐）

```bash
# 1. 克隆项目
git clone https://github.com/yourname/patent-rag-system.git
cd patent-rag-system

# 2. 配置环境变量
cp .env.example .env
# 编辑.env，填入OPENAI_API_KEY=sk-xxx

# 3. 一键启动（包含Milvus全家桶）
docker-compose up -d

# 4. 查看服务状态
docker-compose ps

# 5. 访问服务
# API文档：http://localhost:8000/docs
# Milvus管理：http://localhost:3000 (Attu)
# MinIO控制台：http://localhost:9001 (minioadmin/minioadmin)
```

**启动的服务清单：**
- `patent-rag` - 主应用服务（端口8000）
- `milvus` - 向量数据库（端口19530）
- `etcd` - 元数据存储
- `minio` - 对象存储（端口9000/9001）
- `attu` - Milvus管理界面（端口3000）
- `redis` - 缓存服务（端口6379）

### 方式二：本地安装

```bash
# 1. 克隆项目
git clone https://github.com/yourname/patent-rag-system.git
cd patent-rag-system

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动Milvus（必须）
# 方式A：使用Docker
docker run -d --name milvus \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.3 standalone

# 方式B：使用docker-compose（只启动Milvus）
docker-compose up -d milvus etcd minio

# 5. 配置环境变量
cp .env.example .env
# 编辑.env，填入：
# OPENAI_API_KEY=sk-xxx
# MILVUS_HOST=localhost
# MILVUS_PORT=19530

# 6. 启动API服务
python -m src.main --mode server

# 7. 测试
curl http://localhost:8000/health
```

### 第一个查询

```bash
# API调用
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "磷酸铁锂电池正极材料的最新专利",
    "top_k": 5
  }'

# Python SDK
python examples/basic_search.py
```

---

## 📂 项目结构详解

### 目录结构总览

```
patent-rag-system-v3/
│
├── 📁 src/                          # 源代码目录
│   ├── 📄 __init__.py               # 包初始化，导出主要类
│   ├── 📄 main.py                   # 程序入口（CLI/API模式）
│   │
│   ├── 📁 core/                     # 核心模块
│   │   ├── 📄 __init__.py
│   │   ├── 📄 config.py             # 配置管理（加载YAML配置）
│   │   └── 📄 rag_system.py         # RAG系统核心类（PatentRAG）
│   │
│   ├── 📁 retrieval/                # 检索模块
│   │   ├── 📄 __init__.py
│   │   ├── 📄 hybrid_retriever.py   # 混合检索器（Milvus + BM25）
│   │   ├── 📄 iterative_retriever.py # 迭代检索器（多轮查询改写）
│   │   ├── 📄 milvus_store.py       # Milvus向量存储实现
│   │   └── 📄 reranker.py           # BGE-Reranker重排序器
│   │
│   ├── 📁 graph/                    # LangGraph工作流
│   │   ├── 📄 __init__.py
│   │   ├── 📄 workflow.py           # 工作流定义（迭代检索+幻觉检测）
│   │   └── 📄 state.py              # 状态定义（TypedDict）
│   │
│   ├── 📁 query/                    # 查询理解模块
│   │   ├── 📄 __init__.py
│   │   └── 📄 understanding.py       # 增强查询理解引擎
│   │
│   ├── 📁 validation/               # 验证模块 (新增)
│   │   ├── 📄 __init__.py
│   │   └── 📄 hallucination_detector.py # 幻觉检测器
│   │
│   ├── 📁 generation/               # 答案生成模块 (新增)
│   │   ├── 📄 __init__.py
│   │   └── 📄 templates.py           # 结构化答案模板
│   │
│   ├── 📁 api/                      # API服务
│   │   ├── 📄 __init__.py
│   │   ├── 📄 server.py             # FastAPI应用
│   │   ├── 📄 routes/               # 路由模块
│   │   │   ├── search.py            # /api/search 检索接口
│   │   │   ├── ingest.py            # /api/ingest 导入接口
│   │   │   └── health.py            # /api/health 健康检查
│   │   └── 📄 schemas.py            # Pydantic数据模型
│   │
│   ├── 📁 ingestion/                # 数据导入
│   │   ├── 📄 __init__.py
│   │   ├── 📄 ingestor.py           # 批量导入专利
│   │   └── 📄 chunker.py            # 智能文档分块 (新增)
│   │
│   ├── 📁 utils/                    # 工具函数
│   │   ├── 📄 __init__.py
│   │   └── 📄 logger.py             # 日志配置
│   │
│   ├── 📁 middleware/               # 中间件
│   │   ├── 📄 __init__.py
│   │   └── 📄 rate_limiter.py       # API限流器
│   │
│   └── 📁 monitoring/                # 监控模块
│       ├── 📄 __init__.py
│       ├── 📄 metrics.py           # 指标收集
│       └── 📄 prometheus_exporter.py  # Prometheus导出
│
├── 📁 config/                       # 配置文件目录
│   ├── 📄 default.yaml              # 默认配置（Milvus + 嵌入模型）
│   ├── 📄 production.yaml           # 生产环境配置
│   │
│   └── 📁 domains/                  # 领域配置（重点！）
│       ├── 📄 new_energy.yaml       # 新能源领域配置
│       ├── 📄 new_material.yaml     # 新材料领域配置
│       └── 📄 biomed.yaml           # 生物医药领域配置
│
├── 📁 docs/                         # 文档目录
│   ├── 📄 quickstart.md             # 快速开始指南
│   ├── 📄 api.md                    # API详细文档
│   ├── 📄 architecture.md           # 架构设计文档
│   ├── 📄 domain_adaptation.md      # 领域适配说明
│   └── 📄 scaling.md                # 大规模部署指南
│
├── 📁 scripts/                      # 脚本目录
│   ├── 📄 ingest_patents.py         # 导入专利数据
│   ├── 📄 batch_ingest.py           # 批量导入（并行）
│   └── 📄 download_models.py        # 下载嵌入模型
│
├── 📁 examples/                     # 示例代码
│   ├── 📄 basic_search.py           # 基础检索示例
│   └── 📄 custom_workflow.py        # 自定义工作流
│
├── 📁 data/                         # 数据目录
│   ├── 📁 sample_patents/           # 示例专利数据
│   ├── 📁 indexes/                  # FAISS索引（备用）
│   └── 📁 checkpoints/              # 断点续传检查点
│
├── 📁 tests/                        # 测试目录
│   ├── 📄 conftest.py               # pytest配置
│   ├── 📁 unit/                     # 单元测试
│   └── 📁 integration/              # 集成测试
│
├── 📄 README.md                     # 本文档
├── 📄 requirements.txt              # Python依赖列表
├── 📄 .env.example                  # 环境变量模板
├── 📄 Dockerfile                    # Docker镜像构建
├── 📄 docker-compose.yml            # Docker编排（Milvus全家桶）
├── 📄 Makefile                      # 常用命令快捷方式
└── 📄 LICENSE                       # MIT许可证
```

### 每个目录的作用

#### 📁 src/ - 源代码目录

**核心代码都在这里，是项目的"大脑"**

| 子目录 | 作用 | 关键文件 |
|--------|------|---------|
| `core/` | 核心配置和RAG系统 | `config.py`配置加载，`rag_system.py`主类 |
| `retrieval/` | 检索引擎 | `milvus_store.py`向量存储，`hybrid_retriever.py`混合检索 |
| `graph/` | 工作流引擎 | `workflow.py`LangGraph工作流定义（增强查询理解） |
| `query/` | 查询理解 | `understanding.py`实体识别、意图分类、查询改写 (新增) |
| `generation/` | 答案生成 | `templates.py`结构化答案模板 (新增) |
| `api/` | API服务 | `server.py`FastAPI应用，`routes/`各接口实现 |
| `ingestion/` | 数据导入 | `ingestor.py`批量导入，`chunker.py`智能分块 (新增) |
| `utils/` | 工具函数 | `logger.py`日志配置 |

#### 📁 config/ - 配置文件目录

**所有配置都在这里，是项目的"设置中心"**

| 文件 | 作用 | 包含内容 |
|------|------|---------|
| `default.yaml` | 默认配置 | Milvus配置、嵌入模型配置、检索参数 |
| `production.yaml` | 生产配置 | 更高的并发、更多的缓存 |
| `domains/*.yaml` | 领域配置 | 术语词库、IPC映射、提示词模板 |

**领域配置详解（重点！）：**

```yaml
# config/domains/new_energy.yaml
domain: new_energy                    # 领域标识
name: 新能源                          # 领域名称

keywords:                             # 领域关键词
  - 锂电池
  - 光伏
  - 风电

ipc_classes:                          # IPC分类映射
  H01M: 电池
  H02S: 光伏
  F03D: 风电

term_weights:                         # 术语权重（检索加权）
  磷酸铁锂: 1.5
  LiFePO4: 1.5

synonyms:                             # 同义词映射
  磷酸铁锂:
    - LiFePO4
    - LFP

formula_patterns:                     # 化学式正则
  - "Li[A-Z][a-z]?O\\d*"              # 锂化合物

prompts:                              # 提示词模板
  query_analysis: |                   # 查询分析提示词
    分析以下新能源领域专利查询...
```

#### 📁 docs/ - 文档目录

**详细文档都在这里，是项目的"说明书"**

| 文档 | 内容 |
|------|------|
| `quickstart.md` | 5分钟快速上手 |
| `api.md` | 完整API文档 |
| `architecture.md` | 系统架构详解 |
| `domain_adaptation.md` | 如何添加新领域 |
| `scaling.md` | 大规模部署指南 |

#### 📁 scripts/ - 脚本目录

**运维脚本都在这里**

| 脚本 | 用途 |
|------|------|
| `ingest_patents.py` | 导入专利数据到Milvus |
| `batch_ingest.py` | 并行批量导入 |
| `download_models.py` | 预下载BGE模型 |

#### 📁 data/ - 数据目录

**数据存储位置**

| 子目录 | 内容 |
|--------|------|
| `sample_patents/` | 示例专利（10条JSON格式） |
| `indexes/` | FAISS索引文件（开发备用） |
| `checkpoints/` | 断点续传进度文件 |

---

## 🔧 核心模块详解

### 1. 查询理解引擎 (`src/query/understanding.py`)

**增强的专利查询理解能力**

**核心功能：**

| 功能 | 说明 | 示例 |
|------|------|------|
| 实体识别 | 识别化学物质、技术术语、IPC分类、组织机构 | 磷酸铁锂、LiFePO4、H01M、宁德时代 |
| 意图分类 | 技术调研、侵权检索、竞品分析、空白点发现 | "最新专利"→技术调研 |
| 查询改写 | 同义词扩展、约束提取、复杂查询拆解 | 磷酸铁锂→磷酸铁锂 OR LiFePO4 OR LFP |
| IPC预测 | 基于关键词预测相关IPC分类 | 磷酸铁锂→H01M4/58 |

**使用示例：**

```python
from src.query.understanding import QueryUnderstandingEngine

# 创建引擎
engine = QueryUnderstandingEngine({
    "name": "新能源",
    "keywords": ["锂电池", "光伏", "风电"],
    "ipc_classes": {"H01M": "电池", "H02S": "光伏"},
    "synonyms": {"磷酸铁锂": ["LiFePO4", "LFP"]},
    "formula_patterns": ["Li[A-Z][a-z]?O\\d*"]
})

# 分析查询
analysis = engine.analyze("宁德时代的磷酸铁锂电池最新专利")

# 输出结果
print(f"意图: {analysis.intent.value}")  # technology_research
print(f"实体: {[e.text for e in analysis.entities]}")
print(f"IPC预测: {analysis.predicted_ipc}")
print(f"约束: {analysis.constraints.applicants}")
```

**返回的QueryAnalysis对象：**

```python
{
    "original_query": "宁德时代的磷酸铁锂电池最新专利",
    "intent": "technology_research",
    "entities": [
        {"text": "宁德时代", "type": "organization"},
        {"text": "磷酸铁锂", "type": "chemical", "synonyms": ["LiFePO4", "LFP"]},
        {"text": "LiFePO4", "type": "chemical"}
    ],
    "keywords": ["磷酸铁锂", "LiFePO4", "LFP", "锂电池"],
    "constraints": {
        "time_range": ("2020年", "至今"),
        "regions": [],
        "applicants": ["宁德时代"],
        "patent_type": "发明"
    },
    "expanded_query": "磷酸铁锂 OR LiFePO4 OR LFP",
    "predicted_ipc": ["H01M4/58", "H01M10/052", "H01M4"],
    "ipc_confidence": {"H01M4/58": 0.95, ...}
}
```

### 2. 智能文档分块器 (`src/ingestion/chunker.py`)

**专利文档智能分块**

**核心功能：**

| 功能 | 说明 |
|------|------|
| 结构化分块 | 按专利章节分块：技术领域、背景、发明内容、权利要求等 |
| 权利要求分块 | 独立权利要求单独分块，从属权利要求携带父权利要求上下文 |
| 化学式保护 | 化学式、生物序列完整保留，不被切断 |
| 上下文增强 | 每块附带专利元数据（专利号、标题、IPC分类） |

**使用示例：**

```python
from src.ingestion.chunker import PatentChunker, ChunkingConfig

# 创建分块器
config = ChunkingConfig(
    max_chunk_size=500,      # 最大块大小
    min_chunk_size=50,       # 最小块大小
    chunk_by_section=True,    # 按章节分块
    protect_chemicals=True   # 保护化学式
)

chunker = PatentChunker(config=config, domain_config={
    "formula_patterns": ["Li[A-Z][a-z]?O\\d*"]
})

# 分块专利文档
chunks = chunker.chunk(
    text=patent_text,
    patent_id="CN1234567A",
    metadata={
        "title": "磷酸铁锂电池正极材料",
        "ipc_classes": ["H01M4/58"]
    }
)

# 输出结果
for chunk in chunks:
    print(f"[{chunk.section.value}] {chunk.chunk_id}: {chunk.content[:50]}...")
```

**分块类型（PatentSection）：**

| 枚举值 | 说明 |
|--------|------|
| TITLE | 专利标题 |
| ABSTRACT | 摘要（单独分块） |
| TECHNICAL_FIELD | 技术领域 |
| BACKGROUND | 背景技术 |
| INVENTION_CONTENT | 发明内容 |
| CLAIM_INDEPENDENT | 独立权利要求（单独分块） |
| CLAIM_DEPENDENT | 从属权利要求（带父权利上下文） |
| DETAILED_DESCRIPTION | 具体实施方式 |

### 3. 结构化答案模板 (`src/generation/templates.py`)

**三大领域专业答案模板**

**答案类型分类：**

| 答案类型 | 适用场景 | 说明 |
|----------|---------|------|
| TECHNOLOGY_OVERVIEW | 技术调研 | 技术概览、现状分析 |
| PATENT_COMPARISON | 对比分析 | 专利对比、性能对比 |
| INFRINGEMENT_ANALYSIS | 侵权分析 | 侵权风险、规避建议 |
| GAP_ANALYSIS | 空白点发现 | 技术机会、专利空白 |
| COMPETITOR_ANALYSIS | 竞品分析 | 竞争对手专利布局 |

**使用示例：**

```python
from src.generation.templates import StructuredAnswerGenerator

# 创建生成器
generator = StructuredAnswerGenerator(domain="new_energy")

# 生成答案
answer = generator.generate(
    query="磷酸铁锂电池正极材料的最新技术进展",
    patents=[
        {
            "patent_id": "CN1234567A",
            "title": "磷酸铁锂电池正极材料及其制备方法",
            "applicant": "宁德时代",
            "abstract": "本发明公开了...",
            "key_features": ["高能量密度", "长循环寿命"],
            "technical_advantages": ["成本低", "安全性好"]
        }
    ],
    intent="technology_research"
)

print(answer)
```

**领域模板对比：**

| 领域 | 模板特色 |
|------|---------|
| 新能源 | 材料对比表、技术趋势、选型建议 |
| 新材料 | 成分/性能对比、制备工艺对比 |
| 生物医药 | 靶点分析、临床数据、专利侵权风险 |

### 4. PatentRAG核心类 (`src/core/rag_system.py`)

**项目的主入口类，协调所有组件**

```python
from src import PatentRAG

# 初始化
rag = PatentRAG(
    config_path="config/default.yaml",
    domain_config="config/domains/new_energy.yaml"
)

# 检索
result = rag.search(
    query="磷酸铁锂电池正极材料",
    top_k=10,
    ipc_classes=["H01M"]  # 指定IPC分类
)

# 返回结果
print(result.answer)         # 生成的答案
print(result.patents)        # 引用的专利列表
print(result.metadata)       # 元数据（检索耗时等）
```

**核心方法：**

| 方法 | 作用 | 参数 |
|------|------|------|
| `search()` | 执行检索 | query, top_k, ipc_classes, filters |
| `ingest()` | 导入专利 | patent_file, metadata |
| `batch_ingest()` | 批量导入 | patent_dir, batch_size |
| `get_stats()` | 获取统计 | 返回向量数量等 |

### 5. Milvus向量存储 (`src/retrieval/milvus_store.py`)

**Milvus向量数据库的封装**

**核心功能：**
- 创建Collection（集合）
- 插入向量数据
- 向量检索
- IPC分类过滤

**Collection Schema：**

| 字段 | 类型 | 说明 |
|------|------|------|
| id | VARCHAR(64) | 文档唯一ID（主键） |
| patent_id | VARCHAR(64) | 专利号 |
| chunk_id | INT64 | 文本块ID |
| embedding | FLOAT_VECTOR(1024) | BGE向量 |
| ipc_class | VARCHAR(20) | IPC分类号 |
| title | VARCHAR(512) | 专利标题 |
| content | VARCHAR(65535) | 文本内容 |
| applicant | VARCHAR(256) | 申请人 |
| filing_date | INT64 | 申请日期（时间戳） |

**索引配置：**
- 类型：IVF_FLAT（倒排文件索引）
- 相似度：IP（内积）
- nlist：4096（聚类中心数量）
- nprobe：64（搜索的聚类数量）

**使用示例：**

```python
from src.retrieval.milvus_store import MilvusVectorStore, MilvusConfig

# 初始化
config = MilvusConfig(
    host="localhost",
    port=19530,
    collection_name="patents"
)
store = MilvusVectorStore(config)

# 插入数据
store.insert(
    ids=["p1", "p2"],
    patent_ids=["CN1234567A", "CN1234568A"],
    chunk_ids=[0, 0],
    embeddings=embeddings,  # numpy数组
    metadata=[{"ipc_class": "H01M", "title": "..."}]
)

# 检索
results = store.search(
    query_embedding=query_vec,
    top_k=10,
    ipc_filter="H01M"  # 只搜索电池类专利
)
```

### 6. 混合检索器 (`src/retrieval/hybrid_retriever.py`)

**结合Milvus向量检索和BM25关键词检索**

**检索流程：**
1. **Milvus向量检索**：语义相似度，召回Top-100
2. **BM25关键词检索**：精准匹配，召回Top-100
3. **RRF融合**：倒数排名融合，合并结果
4. **重排序**：BGE-Reranker精细排序Top-10

**RRF融合算法：**

```python
# RRF (Reciprocal Rank Fusion)
k = 60  # 常数

# 稠密检索分数
for rank, doc_id in enumerate(dense_results):
    score += 0.7 / (k + rank)

# 稀疏检索分数
for rank, doc_id in enumerate(sparse_results):
    score += 0.3 / (k + rank)

# 最终分数 = 稠密分数 + 稀疏分数
```

### 7. LangGraph工作流 (`src/graph/workflow.py`)

**动态路由工作流，智能化的核心**

**工作流节点：**

| 节点 | 作用 | 输入 | 输出 |
|------|------|------|------|
| `query_analyzer` | 查询分析 | 用户query | 领域、IPC、关键词 |
| `ipc_router` | IPC路由 | IPC分类 | 选择Milvus分片 |
| `retriever` | 混合检索 | query向量 | Top-50候选 |
| `reranker` | 重排序 | Top-50 | Top-10 |
| `relevance_checker` | 相关性校验 | 文档 | 相关/不相关 |
| `answer_generator` | 答案生成 | 文档+query | 答案+引用 |
| `hallucination_checker` | 幻觉检测 | 答案+文档 | 是否幻觉 |

**动态路由：**

```python
# 相关性校验后的路由
if relevance_score > 0.7:
    # 相关，进入答案生成
    next_node = "answer_generator"
else:
    # 不相关，重写问题重新检索
    next_node = "query_rewriter"
```

### 8. 迭代检索器 (`src/retrieval/iterative_retriever.py`)

**通过多轮查询改写提升召回率**

**核心功能：**

| 功能 | 说明 |
|------|------|
| 查询改写 | 同义词扩展、上位概念扩展、反馈改写 |
| 迭代评估 | 判断每轮检索质量，决定是否继续 |
| 结果合并 | 多轮结果合并、去重、综合排序 |

**使用示例：**

```python
from src.retrieval.iterative_retriever import IterativeRetriever

# 创建迭代检索器
iterative_retriever = IterativeRetriever(
    base_retriever=hybrid_retriever,
    config=config,
    llm=llm
)

# 执行迭代检索
result = iterative_retriever.search(
    query="磷酸铁锂电池技术",
    top_k=50,
    enable_iteration=True
)

# 返回结果
print(f"迭代次数: {result.total_iterations}")
print(f"召回率提升: {result.recall_improvement:.1f}%")
print(f"最终文档数: {len(result.merged_docs)}")
```

**改写策略：**

```python
# 同义词扩展
rewrite_strategy = RewriteStrategy.SYNONYM
# 磷酸铁锂 → (磷酸铁锂 OR LiFePO4 OR LFP OR 磷酸铁锂电池)

# 上位概念扩展
rewrite_strategy = RewriteStrategy.HYPERNYM
# 三元锂电池 → (三元锂电池 OR 锂离子电池)

# 反馈改写（基于初始检索结果）
rewrite_strategy = RewriteStrategy.FEEDBACK
# 添加文档中发现的实体
```

### 9. 幻觉检测器 (`src/validation/hallucination_detector.py`)

**多维度验证RAG答案质量**

**检测类型：**

| 类型 | 说明 | 检测方法 |
|------|------|---------|
| FACTUAL_ERROR | 事实错误 | NLI模型/规则 |
| NUMERIC_ERROR | 数值错误 | 5%容差对比 |
| CITATION_ERROR | 引用错误 | 专利ID验证 |
| LOGICAL_CONFLICT | 逻辑矛盾 | 模式匹配 |
| TEMPORAL_ERROR | 时间错误 | 上下文检查 |

**使用示例：**

```python
from src.validation.hallucination_detector import HallucinationDetector

# 创建检测器
detector = HallucinationDetector(config=config, llm=llm)

# 检测答案
report = detector.detect(
    answer="根据专利CN001，该电池容量为150mAh...",
    source_docs=docs,
    query="电池容量是多少"
)

# 检查结果
if report.has_hallucinations:
    print(f"发现 {len(report.hallucinations)} 个问题")
    for h in report.hallucinations:
        print(f"  - [{h.type}] {h.description}")
        print(f"    建议: {h.suggested_fix}")

# 质量评分
print(f"质量评分: {report.overall_quality_score:.3f}")

# 自动修正
if report.has_hallucinations:
    fixed_answer = detector.fix_hallucinations(report, mode="auto")
```

**降级处理：**

```python
from src.validation.hallucination_detector import DegradationHandler

handler = DegradationHandler(config)

# 判断是否需要重新生成
should_regen, reason = handler.should_regenerate(report)
if should_regen:
    print(f"需要重新生成: {reason}")
```

### 10. 领域适配器 (`config/domains/`)

**针对特定领域的术语、IPC、提示词配置**

**三大领域配置文件：**

1. **new_energy.yaml - 新能源**
   - 关键词：锂电池、光伏、风电、氢能
   - IPC：H01M（电池）、H02S（光伏）
   - 术语权重：磷酸铁锂: 1.5
   - 化学式：LiFePO4, LiNiMnCoO2

2. **new_material.yaml - 新材料**
   - 关键词：纳米材料、复合材料、半导体
   - IPC：C01B（纳米）、C04B（复合材料）
   - 术语权重：石墨烯: 1.5

3. **biomed.yaml - 生物医药**
   - 关键词：基因编辑、蛋白质、药物
   - IPC：A61K（药物）、C12N（基因）
   - 特殊处理：DNA序列、SMILES分子式

---

## ⚙️ 配置详解

### 配置文件层级

```
环境变量 (.env)
    ↓ 覆盖
YAML配置 (config/*.yaml)
    ↓ 覆盖
默认值 (代码中)
```

### 核心配置项

#### 1. Milvus配置 (`config/default.yaml`)

```yaml
vector_store:
  type: milvus
  
  milvus:
    host: localhost              # Milvus服务器地址
    port: 19530                  # gRPC端口
    collection_name: patents     # 集合名称
    alias: default               # 连接别名
    
    # 索引配置
    index_params:
      metric_type: IP            # 相似度度量：IP(内积)、L2(欧氏)、COSINE
      index_type: IVF_FLAT       # 索引类型
      params:
        nlist: 4096              # 聚类中心数量
        
    # 搜索配置
    search_params:
      metric_type: IP
      params:
        nprobe: 64               # 搜索的聚类数量
        
    # 分片配置（大规模数据）
    shards_num: 2                # 分片数量
    consistency_level: Strong    # 一致性级别
```

**索引类型选择：**

| 索引类型 | 适用场景 | 检索速度 | 内存占用 |
|---------|---------|---------|---------|
| FLAT | 小规模（<10万） | 慢 | 高 |
| IVF_FLAT | 中规模（<100万） | 快 | 高 |
| IVF_PQ | 大规模（>100万） | 快 | 低 |
| HNSW | 实时检索 | 最快 | 最高 |

#### 2. 嵌入模型配置

```yaml
embedding:
  model: BAAI/bge-large-zh-v1.5   # 模型名称
  device: cuda                     # cuda 或 cpu
  batch_size: 32                   # 批处理大小
  max_length: 512                  # 最大序列长度
  cache_enabled: true              # 启用缓存
  cache_size: 10000                # 缓存数量
  normalize: true                  # 归一化向量
```

**模型选择：**

| 模型 | 维度 | 语言 | 适用场景 |
|------|------|------|---------|
| bge-large-zh-v1.5 | 1024 | 中文 | 中文专利检索（推荐）|
| bge-m3 | 1024 | 多语言 | 中英混合 |
| bge-large-en | 1024 | 英文 | 英文专利 |

#### 3. 检索配置

```yaml
retrieval:
  # 混合检索权重
  dense_weight: 0.7              # 稠密向量权重
  sparse_weight: 0.3             # 稀疏向量权重
  
  # 检索参数
  top_k: 50                      # 初始检索数量
  rerank_top_n: 10               # 重排序后保留数量
  
  # BM25参数
  bm25:
    k1: 1.5                      # 词频饱和参数
    b: 0.75                      # 文档长度归一化参数
```

#### 4. LangGraph配置

```yaml
graph:
  max_retries: 3                 # 最大重试次数
  relevance_threshold: 0.7       # 相关性阈值
  hallucination_threshold: 0.8   # 幻觉检测阈值
  
  # 节点开关
  enable_ipc_routing: true       # 启用IPC路由
  enable_rerank: true            # 启用重排序
  enable_relevance_check: true   # 启用相关性校验
  enable_hallucination_check: true # 启用幻觉检测
```

#### 5. 多级缓存配置

```yaml
cache:
  # 全局开关
  enabled: true
  
  # L1内存LRU缓存
  l1_enabled: true
  l1_max_size: 1000             # 最大条目数
  l1_ttl: 300                   # TTL(秒)
  
  # L2 Redis分布式缓存
  l2_enabled: true
  l2_host: localhost
  l2_port: 6379
  l2_db: 0
  l2_password: ${REDIS_PASSWORD}  # 环境变量
  l2_ttl: 3600                  # TTL(秒)，1小时
  l2_timeout: 5                 # 连接超时(秒)
  
  # L3磁盘持久化缓存
  l3_enabled: true
  l3_cache_dir: ./data/cache
  l3_max_size_mb: 500
  l3_ttl: 86400                # TTL(秒)，24小时
  
  # 语义缓存（可选）
  semantic_cache_enabled: false
  semantic_similarity_threshold: 0.95
  
  # 统计开关
  stats_enabled: true
```

**缓存配置说明：**

| 配置项 | 默认值 | 说明 |
|--------|-------|------|
| `l1_max_size` | 1000 | 内存缓存最大条目数 |
| `l1_ttl` | 300 | 内存缓存TTL(秒) |
| `l2_ttl` | 3600 | Redis缓存TTL(秒) |
| `l3_max_size_mb` | 500 | 磁盘缓存最大使用(MB) |
| `l3_ttl` | 86400 | 磁盘缓存TTL(秒) |
| `semantic_cache_enabled` | false | 是否启用语义缓存 |
| `semantic_similarity_threshold` | 0.95 | 语义相似度阈值 |

**语义缓存说明：**

启用语义缓存后，系统会使用向量相似度匹配缓存。当新查询与缓存中的查询相似度超过阈值时，直接返回缓存结果，无需执行完整工作流。

#### 6. 记忆存储配置（可选功能）

```yaml
# 记忆功能默认关闭，需要用户主动开启
memory:
  enabled: false                    # 是否启用记忆功能
  
  # 存储后端：bailian（百炼记忆库）/ local（本地SQLite）/ none（禁用）
  backend: "bailian"
  
  # 百炼记忆库配置
  bailian:
    api_key: ${BAILIAN_API_KEY}     # 从环境变量读取
    endpoint: "https://bailian.aliyuncs.com"
    namespace: "patent-rag"         # 记忆库命名空间
  
  # 本地存储配置（百炼不可用时的降级方案）
  local:
    db_path: "./data/memory.db"     # SQLite数据库路径
  
  # 记忆保留天数
  ttl_days: 30
  
  # 相似度阈值
  similarity_threshold: 0.9
```

**记忆配置说明：**

| 配置项 | 默认值 | 说明 |
|--------|-------|------|
| `enabled` | false | 是否启用记忆功能 |
| `backend` | "bailian" | 存储后端：bailian/local/none |
| `ttl_days` | 30 | 记忆保留天数 |
| `similarity_threshold` | 0.9 | 相似度阈值，超过此值直接返回缓存 |

**记忆功能特性：**

| 特性 | 说明 |
|------|------|
| 跨会话记忆 | 用户的历史查询会被记住，下次相似查询可直接返回结果 |
| 百炼记忆库 | 使用阿里云百炼服务，支持语义搜索（需要API Key） |
| 本地降级 | 百炼不可用时自动降级到SQLite本地存储 |
| 用户隔离 | 每个用户(user_id)的记忆相互隔离 |
| 自动清理 | 过期记忆自动清理 |

**使用示例：**

```python
# 调用API时传入user_id即可启用记忆功能
result = rag.search(
    query="磷酸铁锂电池技术",
    user_id="user123",  # 启用用户记忆
    top_k=10
)
```

#### 7. API限流配置

```yaml
# 限流配置
rate_limit:
  enabled: true
  storage: redis                    # 存储后端: redis / memory
  
  # 滑动窗口配置
  sliding_window:
    enabled: true
    window_size: 60                 # 窗口大小(秒)
  
  # 限流策略
  strategies:
    default: 100/minute            # 默认策略: 100次/分钟
    search: 30/minute               # 检索策略: 30次/分钟
    import: 10/minute               # 导入策略: 10次/分钟
  
  # Redis连接（分布式限流）
  redis:
    host: localhost
    port: 6379
    db: 1                          # 限流专用数据库
    password: ${REDIS_PASSWORD}
  
  # 响应头配置
  headers:
    enabled: true
    include_limit: true             # X-RateLimit-Limit
    include_remaining: true         # X-RateLimit-Remaining
    include_reset: true             # X-RateLimit-Reset
```

**限流配置说明：**

| 配置项 | 默认值 | 说明 |
|--------|-------|------|
| `enabled` | true | 是否启用限流 |
| `storage` | redis | 存储后端：redis/memory |
| `strategies.default` | 100/minute | 默认限流阈值 |
| `strategies.search` | 30/minute | 检索接口限流 |
| `strategies.import` | 10/minute | 导入接口限流 |

**使用示例：**

```python
# 使用装饰器
@app.get("/api/search")
@rate_limiter.limit("search")
async def search(query: str):
    ...

# 手动检查
if await rate_limiter.check("default", client_id):
    # 处理请求
    pass
```

#### 8. 监控配置

```yaml
# 监控配置
monitoring:
  enabled: true
  
  # Prometheus导出
  prometheus:
    enabled: true
    path: /metrics                  # 监控端点路径
    port: 9090                      # 可选：独立监控端口
  
  # 指标收集
  metrics:
    # 请求指标
    requests:
      enabled: true
      histogram_buckets: [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    
    # 业务指标
    business:
      enabled: true
      - retrieval_latency           # 检索延迟
      - import_count                # 导入数量
      - cache_hit_rate             # 缓存命中率
    
    # 系统指标
    system:
      enabled: true
      - cpu_usage
      - memory_usage
      - milvus_status
      - redis_status
```

**监控指标说明：**

| 指标类型 | 指标名 | 类型 | 说明 |
|---------|--------|------|------|
| 请求 | requests_total | Counter | 总请求数 |
| 请求 | request_duration_seconds | Histogram | 请求延迟P50/P95/P99 |
| 业务 | retrieval_latency_seconds | Histogram | 检索延迟 |
| 业务 | cache_hit_total | Counter | 缓存命中数 |
| 业务 | cache_miss_total | Counter | 缓存未命中数 |
| 系统 | milvus_connected | Gauge | Milvus连接状态 |
| 系统 | redis_connected | Gauge | Redis连接状态 |

**Prometheus抓取配置：**

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'patent-rag'
    static_configs:
      - targets: ['patent-rag:8000']
    metrics_path: '/metrics'
    scrape_interval: 15s
```

### 环境变量配置 (`.env`)

```bash
# API密钥（必填）
OPENAI_API_KEY=sk-xxx

# Milvus配置
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=patents

# Redis配置（缓存）
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=your_password

# 检索配置
VECTOR_STORE_TYPE=milvus
TOP_K=50
DENSE_WEIGHT=0.7
SPARSE_WEIGHT=0.3

# 性能配置
EMBEDDING_DEVICE=cuda
EMBEDDING_BATCH_SIZE=32
PARALLEL_WORKERS=8
```

---

## 📖 使用指南

### 基础检索

#### 1. API调用

```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "磷酸铁锂电池正极材料的最新专利",
    "top_k": 10,
    "ipc_classes": ["H01M"],
    "date_from": "2020-01-01",
    "date_to": "2024-12-31"
  }'
```

**响应：**

```json
{
  "answer": "根据检索结果，磷酸铁锂电池正极材料的最新专利包括...",
  "patents": [
    {
      "id": "CN1234567A",
      "title": "一种磷酸铁锂正极材料及其制备方法",
      "relevance": 0.95,
      "snippet": "本发明涉及一种磷酸铁锂正极材料...",
      "ipc_class": "H01M4/58",
      "applicant": "宁德时代新能源科技股份有限公司",
      "date": "2024-01-15"
    }
  ],
  "metadata": {
    "total_found": 156,
    "retrieval_time": 0.23,
    "llm_time": 1.5,
    "total_time": 1.73
  }
}
```

#### 2. Python SDK

```python
from src import PatentRAG

# 初始化
rag = PatentRAG(config_path="config/default.yaml")

# 基础检索
result = rag.search(
    query="磷酸铁锂电池正极材料",
    top_k=10
)

print(result.answer)
for patent in result.patents:
    print(f"- {patent.id}: {patent.title} (相关度: {patent.relevance})")

# 高级检索
result = rag.search(
    query="固态电池电解质材料",
    top_k=10,
    ipc_classes=["H01M"],           # 指定IPC分类
    domain="new_energy",             # 指定领域
    date_from="2023-01-01",          # 时间范围
    applicants=["宁德时代", "比亚迪"], # 申请人过滤
    use_rerank=True,                 # 启用重排序
    check_relevance=True,            # 相关性校验
    check_hallucination=True         # 幻觉检测
)
```

#### 3. CLI模式

```bash
# 启动CLI
python -m src.main --mode cli

# 输入查询
>>> 磷酸铁锂电池正极材料的最新专利

# 输出结果
找到 10 个相关专利：

1. CN1234567A - 磷酸铁锂正极材料及其制备方法
   相关度：0.95 | IPC: H01M4/58 | 申请人：宁德时代
   摘要：本发明涉及一种磷酸铁锂正极材料...
   
2. CN1234568A - 一种高能量密度磷酸铁锂正极材料
   相关度：0.92 | IPC: H01M4/58 | 申请人：比亚迪
   摘要：...
```

### 增强查询理解

```python
from src.query.understanding import create_query_understanding_engine

# 创建查询理解引擎
engine = create_query_understanding_engine(domain="new_energy")

# 分析查询
analysis = engine.analyze("宁德时代的磷酸铁锂电池最新专利")

# 获取分析结果
print(f"查询意图: {analysis.intent.value}")
print(f"识别的实体:")
for entity in analysis.entities:
    print(f"  - {entity.text} ({entity.entity_type.value})")
print(f"IPC分类预测: {analysis.predicted_ipc}")
print(f"查询约束: 申请人={analysis.constraints.applicants}")
print(f"扩展查询: {analysis.expanded_query}")
```

**支持的分析类型：**

| 分析类型 | 说明 |
|---------|------|
| 实体识别 | 化学物质(磷酸铁锂/LiFePO4)、技术术语、IPC分类、组织机构 |
| 意图分类 | 技术调研、侵权检索、竞品分析、空白点发现 |
| 查询改写 | 同义词扩展(磷酸铁锂→磷酸铁锂 OR LiFePO4 OR LFP) |
| IPC预测 | 基于关键词预测相关IPC分类 |
| 约束提取 | 时间范围、地域、申请人、专利类型 |

### 智能文档分块

```python
from src.ingestion.chunker import create_patent_chunker, ChunkingConfig

# 创建分块器
config = ChunkingConfig(
    max_chunk_size=500,
    chunk_by_section=True,
    protect_chemicals=True
)
chunker = create_patent_chunker(domain="new_energy", config=config)

# 分块专利文档
patent_text = """
技术领域
本发明涉及电池技术领域，具体涉及一种磷酸铁锂电池正极材料。

背景技术
磷酸铁锂作为正极材料...

权利要求书
1. 一种磷酸铁锂电池正极材料，其特征在于...
2. 根据权利要求1所述的材料...
"""

chunks = chunker.chunk(
    text=patent_text,
    patent_id="CN1234567A",
    metadata={
        "title": "磷酸铁锂电池正极材料",
        "ipc_classes": ["H01M4/58"]
    }
)

# 查看分块结果
for chunk in chunks:
    print(f"[{chunk.section.value}] {chunk.content[:60]}...")
```

### 批量导入专利

```python
from src import PatentIngestor

ingestor = PatentIngestor()

# 导入单个文件
ingestor.ingest_file("patents/CN1234567A.pdf")

# 批量导入目录
ingestor.ingest_directory(
    "patents/",
    batch_size=1000,        # 每批1000条
    num_workers=8           # 8个并行进程
)

# 监控进度
for progress in ingestor.ingest_with_progress("patents/"):
    print(f"进度：{progress}%")
```

### 自定义领域配置

```python
from src import PatentRAG

# 加载自定义领域配置
rag = PatentRAG(
    domain_config="config/domains/new_energy.yaml"
)

# 检索时自动应用领域权重
result = rag.search("磷酸铁锂正极材料")
# 系统会自动：
# 1. 识别为新能源领域
# 2. 应用术语权重（磷酸铁锂: 1.5）
# 3. 扩展同义词（LiFePO4, LFP）
# 4. 路由到IPC分类 H01M
```

---

## 🌐 API文档

### 检索接口

**POST /api/search**

检索专利并生成答案。

**请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| query | string | 是 | 查询文本 |
| top_k | int | 否 | 返回数量（默认10） |
| domain | string | 否 | 领域（new_energy/new_material/biomed） |
| ipc_classes | array | 否 | IPC分类列表 |
| date_from | string | 否 | 起始日期（YYYY-MM-DD） |
| date_to | string | 否 | 结束日期（YYYY-MM-DD） |
| applicants | array | 否 | 申请人列表 |
| use_rerank | bool | 否 | 启用重排序（默认true） |
| check_relevance | bool | 否 | 相关性校验（默认true） |
| check_hallucination | bool | 否 | 幻觉检测（默认true） |

**请求示例：**

```json
{
  "query": "磷酸铁锂电池正极材料",
  "top_k": 10,
  "ipc_classes": ["H01M"],
  "date_from": "2020-01-01"
}
```

**响应参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| answer | string | 生成的答案 |
| patents | array | 专利列表 |
| patents[].id | string | 专利号 |
| patents[].title | string | 专利标题 |
| patents[].relevance | float | 相关度（0-1） |
| patents[].snippet | string | 内容摘要 |
| patents[].ipc_class | string | IPC分类 |
| patents[].applicant | string | 申请人 |
| patents[].date | string | 申请日期 |
| metadata | object | 元数据 |
| metadata.total_found | int | 总匹配数 |
| metadata.retrieval_time | float | 检索耗时（秒） |
| metadata.llm_time | float | LLM耗时（秒） |

### 导入接口

**POST /api/ingest**

导入单个专利文档。

**请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| file_path | string | 是 | 专利文件路径 |
| patent_id | string | 是 | 专利号 |
| ipc_class | string | 否 | IPC分类 |
| applicant | string | 否 | 申请人 |

### 批量导入接口

**POST /api/batch/ingest**

批量导入专利文档。

**请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| directory | string | 是 | 专利目录 |
| batch_size | int | 否 | 批次大小（默认1000） |
| num_workers | int | 否 | 并行进程数（默认8） |

### 健康检查

**GET /api/health**

检查服务状态。

**响应：**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models_loaded": true,
  "milvus_connected": true,
  "index_count": 50000
}
```

### 监控端点

#### Prometheus指标接口

**GET /metrics**

返回Prometheus格式的监控指标，供Prometheus服务器抓取。

**响应格式：**

```
# HELP requests_total Total number of requests
# TYPE requests_total counter
requests_total{endpoint="/api/search",method="POST"} 1234

# HELP request_duration_seconds Request duration in seconds
# TYPE request_duration_seconds histogram
request_duration_seconds_bucket{endpoint="/api/search",le="0.1"} 1000
request_duration_seconds_bucket{endpoint="/api/search",le="0.5"} 1200
request_duration_seconds_bucket{endpoint="/api/search",le="+Inf"} 1234

# HELP retrieval_latency_seconds Retrieval latency in seconds
# TYPE retrieval_latency_seconds histogram
retrieval_latency_seconds_bucket{le="0.05"} 500
retrieval_latency_seconds_bucket{le="0.1"} 800
retrieval_latency_seconds_bucket{le="+Inf"} 1000

# HELP cache_hit_total Cache hit count
# TYPE cache_hit_total counter
cache_hit_total 856

# HELP cache_miss_total Cache miss count
# TYPE cache_miss_total counter
cache_miss_total 144

# HELP milvus_connected Milvus connection status
# TYPE milvus_connected gauge
milvus_connected 1

# HELP redis_connected Redis connection status
# TYPE redis_connected gauge
redis_connected 1
```

**常见指标：**

| 指标名 | 类型 | 说明 |
|--------|------|------|
| requests_total | Counter | 总请求数 |
| request_duration_seconds | Histogram | 请求延迟分布 |
| retrieval_latency_seconds | Histogram | 检索延迟分布 |
| import_total | Counter | 导入专利总数 |
| cache_hit_total | Counter | 缓存命中数 |
| cache_miss_total | Counter | 缓存未命中数 |
| milvus_connected | Gauge | Milvus连接状态(1=连接,0=断开) |
| redis_connected | Gauge | Redis连接状态(1=连接,0=断开) |

**使用方式：**

```bash
# 直接访问
curl http://localhost:8000/metrics

# Prometheus抓取配置
# 在prometheus.yml中添加:
scrape_configs:
  - job_name: 'patent-rag'
    static_configs:
      - targets: ['patent-rag:8000']
    metrics_path: '/metrics'
```

#### 健康检查接口

**GET /health**

返回服务健康状态和基本统计信息。

**响应参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| status | string | 服务状态 (healthy/degraded/unhealthy) |
| version | string | 服务版本 |
| uptime | float | 运行时间(秒) |
| models_loaded | bool | 模型加载状态 |
| milvus_connected | bool | Milvus连接状态 |
| redis_connected | bool | Redis连接状态 |
| index_count | int | 索引文档数量 |
| cache_stats | object | 缓存统计 |
| rate_limit_stats | object | 限流统计 |

**响应示例：**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "uptime": 86400.5,
  "models_loaded": true,
  "milvus_connected": true,
  "redis_connected": true,
  "index_count": 50000,
  "cache_stats": {
    "hit_rate": 0.856,
    "hits": 856,
    "misses": 144
  },
  "rate_limit_stats": {
    "requests_current_minute": 45,
    "limit": 100
  }
}
```

---

## 🚢 部署指南

### Docker部署（推荐）

#### 1. 完整部署

```bash
# 启动所有服务
docker-compose up -d

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f patent-rag
```

**服务清单：**

| 服务 | 端口 | 说明 |
|------|------|------|
| patent-rag | 8000 | 主应用 |
| milvus | 19530 | 向量数据库 |
| etcd | 2379 | 元数据存储 |
| minio | 9000/9001 | 对象存储 |
| attu | 3000 | Milvus管理界面 |
| redis | 6379 | 缓存服务 |

#### 2. Redis部署（可选）

Redis用于多级缓存系统的L2层，可选但推荐启用。

```bash
# 方式A：使用Docker运行Redis
docker run -d --name redis \
  -p 6379:6379 \
  -v redis_data:/data \
  redis:7-alpine \
  redis-server --appendonly yes

# 方式B：使用Docker Compose（与Milvus一起）
docker-compose up -d redis

# 方式C：连接远程Redis服务
# 配置环境变量
export REDIS_HOST=your-redis-host
export REDIS_PORT=6379
export REDIS_PASSWORD=your_password
```

**Redis集群部署（生产环境）：**

```yaml
# redis-cluster.yaml
version: '3.8'
services:
  redis-node-1:
    image: redis:7-alpine
    ports:
      - "7001:6379"
    volumes:
      - ./redis-data/node1:/data
    command: redis-server --cluster-enabled yes --cluster-config-file nodes.conf

  redis-node-2:
    image: redis:7-alpine
    ports:
      - "7002:6379"
    volumes:
      - ./redis-data/node2:/data
    command: redis-server --cluster-enabled yes --cluster-config-file nodes.conf

  # ... 更多节点
```

**Redis配置优化：**

```bash
# redis.conf 优化建议
maxmemory 2gb
maxmemory-policy allkeys-lru
appendonly yes
appendfsync everysec
```

#### 3. 仅启动Milvus

```bash
# 只启动Milvus相关服务
docker-compose up -d milvus etcd minio

# 本地运行应用
python -m src.main --mode server
```

#### 4. Kubernetes部署

```bash
# 1. 构建镜像
docker build -t patent-rag:latest .

# 2. 推送到镜像仓库
docker push your-registry/patent-rag:latest

# 3. 部署到K8s
kubectl apply -f scripts/deploy/kubernetes/

# 4. 查看状态
kubectl get pods -n patent-rag
```

### 性能调优

#### 1. Milvus优化

```yaml
# 增大nlist提升精度
index_params:
  params:
    nlist: 8192  # 从4096增加到8192

# 增大nprobe提升召回率
search_params:
  params:
    nprobe: 128  # 从64增加到128
```

#### 2. 嵌入模型优化

```yaml
# GPU加速
embedding:
  device: cuda
  batch_size: 64  # 增大批次

# 启用缓存
embedding:
  cache_enabled: true
  cache_size: 50000  # 增大缓存
```

#### 3. 并行处理

```yaml
# 增加并行进程
scaling:
  parallel_workers: 16  # 从8增加到16
  batch_size: 2000      # 从1000增加到2000
```

---

## 👨‍💻 开发指南

### 添加新领域

1. **创建领域配置文件**

```yaml
# config/domains/ai.yaml
domain: ai
name: 人工智能

keywords:
  - 深度学习
  - 神经网络
  - 自然语言处理

ipc_classes:
  G06N: 机器学习
  G06F: 数据处理

term_weights:
  深度学习: 1.5
  神经网络: 1.3

synonyms:
  深度学习:
    - deep learning
    - DL
```

2. **添加到配置**

```yaml
# config/default.yaml
domains:
  - name: ai
    enabled: true
    config: config/domains/ai.yaml
```

### 自定义工作流节点

```python
from src.graph.workflow import PatentRAGGraph

# 自定义节点
def my_custom_node(state):
    # 你的逻辑
    query = state["query"]
    # ...处理...
    return {"custom_result": result}

# 添加到工作流
graph = PatentRAGGraph(config)
graph.add_node("custom", my_custom_node)
graph.add_edge("retriever", "custom")
```

### 扩展向量存储

```python
from src.retrieval.base import BaseVectorStore

class MyVectorStore(BaseVectorStore):
    def insert(self, ids, embeddings, metadata):
        # 实现插入逻辑
        pass
    
    def search(self, query_embedding, top_k):
        # 实现检索逻辑
        pass
```

---

## ❓ 常见问题

### Q1: Milvus连接失败？

**A:** 检查以下几点：

```bash
# 1. 确认Milvus运行中
docker ps | grep milvus

# 2. 检查端口
telnet localhost 19530

# 3. 查看Milvus日志
docker logs milvus

# 4. 重启Milvus
docker-compose restart milvus
```

### Q2: 嵌入模型下载慢？

**A:** 提前下载模型：

```bash
# 下载模型
python scripts/download_models.py

# 或手动下载到缓存目录
# ~/.cache/huggingface/hub/models--BAAI--bge-large-zh-v1.5/
```

### Q3: 内存不足？

**A:** 调整配置：

```yaml
# 减小批次
embedding:
  batch_size: 16

# 减小缓存
embedding:
  cache_size: 5000

# 使用量化索引
vector_store:
  milvus:
    index_type: IVF_PQ
```

### Q4: 检索结果不准确？

**A:** 尝试以下优化：

```yaml
# 1. 增大检索数量
retrieval:
  top_k: 100

# 2. 增大nprobe
search_params:
  params:
    nprobe: 128

# 3. 调整权重
retrieval:
  dense_weight: 0.8
  sparse_weight: 0.2

# 4. 启用重排序
graph:
  enable_rerank: true
```

### Q5: 如何查看Milvus数据？

**A:** 使用Attu管理界面：

```bash
# 访问 http://localhost:3000
# 连接信息：
# - Host: milvus
# - Port: 19530
```

---

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

### 开发流程

1. Fork项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add AmazingFeature'`)
4. 推送分支 (`git push origin feature/AmazingFeature`)
5. 提交Pull Request

### 代码规范

- 遵循PEP 8
- 添加类型注解
- 编写docstring
- 补充单元测试

---

## 📄 License

MIT License - 详见 [LICENSE](LICENSE) 文件

---

## 🙏 致谢

- [Milvus](https://github.com/milvus-io/milvus) - 高性能向量数据库
- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - 工作流引擎
- [BGE](https://github.com/FlagOpen/FlagEmbedding) - 中文嵌入模型
- [FastAPI](https://github.com/tiangolo/fastapi) - API框架

---

## 📞 支持

- **文档**：[docs/](docs/)
- **问题**：[GitHub Issues](https://github.com/yourname/patent-rag-system/issues)
- **讨论**：[GitHub Discussions](https://github.com/yourname/patent-rag-system/discussions)

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给一个Star！⭐**

Made with ❤️ by [Your Name]

</div>
