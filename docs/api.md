# API文档

本文档详细说明专利智能检索RAG系统的所有API接口。

## 基础信息

- **Base URL**: `http://localhost:8000`
- **API版本**: v1.0.0
- **认证方式**: 无（可扩展）

## 接口列表

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/search` | POST | 专利检索 |
| `/api/ingest` | POST | 导入单个专利 |
| `/api/batch/ingest` | POST | 批量导入 |
| `/api/health` | GET | 健康检查 |
| `/api/stats` | GET | 统计信息 |

---

## 1. 专利检索

### 请求

**POST** `/api/search`

**请求体**：

```json
{
  "query": "磷酸铁锂电池正极材料",
  "top_k": 10,
  "domain": "new_energy",
  "ipc_classes": ["H01M"],
  "date_from": "2020-01-01",
  "date_to": "2024-12-31",
  "applicants": ["宁德时代"],
  "use_rerank": true,
  "check_relevance": true,
  "check_hallucination": true
}
```

**参数说明**：

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| query | string | 是 | 查询文本 |
| top_k | int | 否 | 返回数量，默认10 |
| domain | string | 否 | 领域：new_energy/new_material/biomed |
| ipc_classes | array | 否 | IPC分类过滤 |
| date_from | string | 否 | 起始日期 YYYY-MM-DD |
| date_to | string | 否 | 结束日期 YYYY-MM-DD |
| applicants | array | 否 | 申请人过滤 |
| use_rerank | bool | 否 | 启用重排序，默认true |
| check_relevance | bool | 否 | 相关性校验，默认true |
| check_hallucination | bool | 否 | 幻觉检测，默认true |

### 响应

**成功响应** (200 OK)：

```json
{
  "answer": "根据检索结果，磷酸铁锂(LiFePO4)正极材料的最新专利主要集中在...",
  "patents": [
    {
      "id": "CN1234567A",
      "title": "一种高容量磷酸铁锂正极材料及其制备方法",
      "relevance": 0.95,
      "snippet": "本发明公开了一种磷酸铁锂正极材料...",
      "ipc_class": "H01M4/58",
      "applicant": "宁德时代新能源科技股份有限公司",
      "date": "2024-01-15"
    }
  ],
  "metadata": {
    "query": "磷酸铁锂电池正极材料",
    "domain": "new_energy",
    "total_found": 150,
    "retrieval_time": 0.23,
    "llm_time": 1.5,
    "total_time": 1.73
  }
}
```

**错误响应**：

```json
{
  "error": {
    "code": "INVALID_QUERY",
    "message": "查询文本不能为空"
  }
}
```

---

## 2. 导入专利

### 请求

**POST** `/api/ingest`

**请求体**：

```json
{
  "file_path": "/data/patents/CN1234567A.pdf",
  "metadata": {
    "ipc_class": "H01M",
    "applicant": "宁德时代",
    "date": "2024-01-15"
  }
}
```

### 响应

```json
{
  "status": "success",
  "patent_id": "CN1234567A",
  "vector_generated": true,
  "chunks_created": 15,
  "processing_time": 2.3
}
```

---

## 3. 批量导入

### 请求

**POST** `/api/batch/ingest`

**请求体**：

```json
{
  "directory": "/data/patents/",
  "batch_size": 1000,
  "num_workers": 8
}
```

### 响应

```json
{
  "task_id": "ingest_20240320_103000",
  "status": "running",
  "progress": {
    "total": 10000,
    "processed": 3500,
    "success": 3480,
    "failed": 20,
    "percentage": 35.0
  }
}
```

---

## 4. 健康检查

### 请求

**GET** `/api/health`

### 响应

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "uptime": 86400,
  "models_loaded": true,
  "index_count": 50000,
  "components": {
    "embedding": "healthy",
    "vector_store": "healthy",
    "llm": "healthy",
    "cache": "healthy"
  }
}
```

---

## 5. 统计信息

### 请求

**GET** `/api/stats`

### 响应

```json
{
  "total_patents": 50000,
  "by_domain": {
    "new_energy": 20000,
    "new_material": 15000,
    "biomed": 15000
  },
  "by_ipc": {
    "H01M": 15000,
    "H02S": 8000,
    "C12N": 10000
  },
  "index_size_mb": 2048,
  "last_updated": "2024-03-20T10:00:00Z"
}
```

---

## 错误码

| 错误码 | 说明 | HTTP状态码 |
|--------|------|-----------|
| INVALID_QUERY | 查询文本为空 | 400 |
| MODEL_NOT_LOADED | 模型未加载 | 503 |
| INDEX_NOT_FOUND | 索引不存在 | 404 |
| RATE_LIMIT_EXCEEDED | 请求频率超限 | 429 |
| INTERNAL_ERROR | 内部错误 | 500 |

---

## SDK示例

### Python

```python
import requests

class PatentRAGClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
    
    def search(self, query, **kwargs):
        response = requests.post(
            f"{self.base_url}/api/search",
            json={"query": query, **kwargs}
        )
        return response.json()
    
    def health(self):
        response = requests.get(f"{self.base_url}/api/health")
        return response.json()

# 使用
client = PatentRAGClient()
result = client.search("磷酸铁锂正极材料", top_k=5)
print(result["answer"])
```

### JavaScript

```javascript
const axios = require('axios');

class PatentRAGClient {
  constructor(baseUrl = 'http://localhost:8000') {
    this.baseUrl = baseUrl;
  }
  
  async search(query, options = {}) {
    const response = await axios.post(`${this.baseUrl}/api/search`, {
      query,
      ...options
    });
    return response.data;
  }
  
  async health() {
    const response = await axios.get(`${this.baseUrl}/api/health`);
    return response.data;
  }
}

// 使用
const client = new PatentRAGClient();
const result = await client.search('磷酸铁锂正极材料', { top_k: 5 });
console.log(result.answer);
```
