# 快速开始指南

本文档将帮助你在5分钟内快速上手专利智能检索RAG系统。

## 前置要求

- Python 3.10+
- 8GB+ 内存
- （可选）OpenAI API密钥

## 方式一：Docker部署（推荐）

### 1. 克隆项目

```bash
git clone https://github.com/yourname/patent-rag-system.git
cd patent-rag-system
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的API密钥：

```env
OPENAI_API_KEY=sk-your-api-key-here
```

### 3. 启动服务

```bash
docker-compose up -d
```

### 4. 访问服务

- API文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

## 方式二：本地安装

### 1. 克隆项目

```bash
git clone https://github.com/yourname/patent-rag-system.git
cd patent-rag-system
```

### 2. 创建虚拟环境

```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑.env文件，填入OPENAI_API_KEY
```

### 5. 启动服务

```bash
python -m src.main --mode server
```

## 第一个查询

### 使用API

```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "磷酸铁锂电池正极材料",
    "top_k": 5
  }'
```

### 使用Python

```python
import requests

response = requests.post(
    "http://localhost:8000/api/search",
    json={
        "query": "磷酸铁锂电池正极材料",
        "top_k": 5
    }
)

result = response.json()
print(result["answer"])
```

### 使用CLI

```bash
python -m src.main --mode cli

>>> 磷酸铁锂电池正极材料
```

## 导入示例数据

```bash
python scripts/ingest_patents.py --data_dir ./data/sample_patents
```

## 下一步

- 查看 [API文档](api.md) 了解更多接口
- 查看 [配置说明](../README.md#️-配置说明) 进行自定义配置
- 查看 [领域适配](domain_adaptation.md) 添加新领域

## 常见问题

### Q: 首次运行很慢？

A: 首次运行会自动下载BGE模型（约1.3GB），请耐心等待。

### Q: 没有GPU怎么办？

A: 系统默认使用CPU运行。在 `.env` 文件中设置 `EMBEDDING_DEVICE=cpu`。

### Q: 没有OpenAI API密钥？

A: 可以使用本地模型或国内模型。配置 `USE_LOCAL_LLM=true` 或使用 DashScope API。
