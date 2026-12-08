# 项目概览

## 项目结构

```
patent-rag-system-v3/
├── README.md                   # 详细的项目文档（零基础友好）
├── requirements.txt            # Python依赖列表
├── .env.example               # 环境变量示例
├── .gitignore                 # Git忽略配置
├── LICENSE                    # MIT许可证
├── Dockerfile                 # Docker镜像配置
├── docker-compose.yml         # Docker Compose配置
│
├── config/                    # 配置文件目录
│   ├── default.yaml          # 默认配置
│   └── domains/              # 领域配置
│       ├── new_energy.yaml   # 新能源领域
│       ├── new_material.yaml # 新材料领域
│       └── biomed.yaml       # 生物医药领域
│
├── src/                      # 源代码目录
│   ├── __init__.py
│   ├── core/                 # 核心模块
│   │   ├── config.py        # 配置管理
│   │   ├── rag_system.py    # v1 RAG系统核心（保留）
│   │   └── patent_service.py # v2 服务编排
│   ├── retrieval/            # 检索模块
│   │   ├── hybrid_retriever.py  # v1 混合检索器
│   │   ├── reranker.py      # v1 重排序器
│   │   ├── patent_index.py  # v2 BM25 + FAISS + RRF + CE
│   │   ├── embedding.py     # FastEmbed 多语言向量
│   │   ├── faiss_ivf.py     # 本地 IVF_FLAT
│   │   ├── rerank.py        # BGE CrossEncoder
│   │   ├── knowledge_graph.py # 双语图谱链接/扩展
│   │   └── groundedness.py  # 四维可靠性
│   ├── graph/                # 工作流模块
│   │   └── workflow.py      # LangGraph工作流
│   ├── api/                  # API模块
│   │   ├── server.py        # v1 FastAPI服务
│   │   └── demo_server.py   # v2 演示 API
│   ├── ingestion/            # 数据导入模块
│   │   └── ingestor.py      # 数据导入器
│   └── utils/                # 工具模块
│       └── logger.py        # 日志配置
│
├── scripts/                  # 脚本目录
│   ├── download_models.py   # 模型下载脚本
│   ├── ingest_patents.py    # 专利导入脚本
│   ├── batch_ingest.py      # 批量导入脚本
│   ├── build_multimodal_case.py # 真实 PDF OCR/分块
│   ├── build_patent_graph.py    # 三层专利图谱构图
│   └── evaluate_patent_rag.py   # 五模式消融评测
│
├── docs/                     # 文档目录
│   ├── quickstart.md        # 快速开始指南
│   ├── api.md               # API文档
│   ├── architecture.md      # 系统架构说明
│   ├── domain_adaptation.md # 领域适配指南
│   ├── scaling.md           # 大规模部署指南
│   └── v2_optimization.md   # v2 设计/评测/面试讲法
│
├── data/                     # 数据目录
│   ├── sample_patents/      # 示例数据
│   ├── raw_patents/         # 真实公开专利 PDF
│   ├── multimodal/          # OCR JSON + 页面图像
│   ├── patent_graph.json    # 双语知识图谱
│   ├── eval_results.json    # 消融评测结果
│   └── indexes/             # 索引存储
│
├── examples/                 # 示例代码
│   └── basic_search.py      # 基础检索示例
│
└── tests/                    # 测试目录
    └── test_basic.py        # 基础测试
```

## 核心功能

### 1. 混合检索
- 稠密向量检索（BGE-Large-zh-v1.5）
- 稀疏向量检索（BM25）
- RRF融合排序

### 2. 领域适配
- 新能源领域（锂电池、光伏、风电、氢能）
- 新材料领域（纳米材料、复合材料、半导体）
- 生物医药领域（基因工程、蛋白质、药物研发）

### 3. LangGraph工作流
- 查询分析 → IPC路由 → 混合检索 → 重排序 → 相关性校验 → 答案生成 → 幻觉检测

### 4. 生产就绪
- Docker一键部署
- FastAPI服务
- 支持GPU加速

## v2 实战增强（真实 OCR + 可解释检索）

- 真实公开专利 OCR：`CN116390940A`（中文扫描件，15 页）+ `US6285999B1`（英文 PageRank，12 页）；页面图像、页码、章节、表格/附图模态、OCR 置信度进入证据。
- 本地 FAISS `IVF_FLAT`（`nlist/nprobe`）复现生产 Milvus 索引算法；BM25 + dense + 图谱三路召回，RRF `K=60`，BGE CrossEncoder 重排。
- 三层知识图谱：20 个专利号节点 + 28 个术语节点；56 条 mentions + 56 条专利分类边（IPC/共享术语）+ 22 条术语边；最长别名匹配 + 1-hop 扩展 + 专利 boost。
- 抽取式答案 + `[C1]` 引用 + 四维 groundedness；Web UI 可查看页面原图。
- 12 条标注查询 × 5 模式消融：Hit@10 / MRR / NDCG@10 / 引用命中 / 延迟。

完整说明见 [docs/v2_optimization.md](docs/v2_optimization.md)。

```bash
python run_web.py          # http://127.0.0.1:8010
python scripts/evaluate_patent_rag.py
pytest                     # 77 passed
```

## 快速开始

### Docker部署

```bash
# 1. 克隆项目
git clone https://github.com/yourname/patent-rag-system.git
cd patent-rag-system

# 2. 配置环境变量
cp .env.example .env
# 编辑.env，填入OPENAI_API_KEY

# 3. 启动服务
docker-compose up -d

# 4. 访问
# http://localhost:8000/docs
```

### 本地安装

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑.env

# 4. 启动服务
python -m src.main --mode server
```

### 第一个查询

```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "磷酸铁锂电池正极材料", "top_k": 5}'
```

## 配置说明

### 核心配置 (config/default.yaml)

```yaml
# 服务配置
server:
  host: 0.0.0.0
  port: 8000

# 嵌入模型
embedding:
  model: BAAI/bge-large-zh-v1.5
  device: cuda  # 或 cpu

# 检索配置
retrieval:
  dense_weight: 0.7
  sparse_weight: 0.3
  top_k: 50

# 工作流
graph:
  enable_rerank: true
  enable_relevance_check: true
  enable_hallucination_check: true
```

### 环境变量 (.env)

```env
# 必填
OPENAI_API_KEY=sk-xxxx

# 可选
EMBEDDING_DEVICE=cuda
VECTOR_STORE_TYPE=faiss
```

## API接口

### 检索接口

**POST /api/search**

```json
{
  "query": "磷酸铁锂电池正极材料",
  "top_k": 10,
  "domain": "new_energy"
}
```

**响应**

```json
{
  "answer": "根据检索结果...",
  "patents": [
    {
      "id": "CN1234567A",
      "title": "专利标题",
      "relevance": 0.95
    }
  ]
}
```

### 其他接口

- `GET /api/health` - 健康检查
- `POST /api/ingest` - 导入专利
- `GET /api/stats` - 统计信息

## 性能指标

| 指标 | CPU | GPU (V100) |
|------|-----|-----------|
| 检索延迟 | 500ms | 200ms |
| 嵌入速度 | 50 docs/s | 500 docs/s |
| 内存占用 | 8GB | 12GB |

## 扩展性

### 添加新领域

```yaml
# config/domains/custom.yaml
domain: custom
name: 自定义领域
keywords:
  - 关键词1
  - 关键词2
```

### 自定义工作流

```python
from src.graph import build_custom_graph

graph = build_custom_graph(
    nodes=[...],
    edges=[...]
)
```

## 常见问题

### Q: 首次运行很慢？
A: 首次运行会下载BGE模型（约1.3GB）

### Q: 内存不足？
A: 减小batch_size，使用FAISS替代Milvus

### Q: 检索不准确？
A: 启用重排序，调整相关性阈值

## 贡献指南

欢迎提交Issue和Pull Request！

## License

MIT License
