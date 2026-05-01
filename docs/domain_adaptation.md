# 领域适配指南

本文档说明如何为专利智能检索系统添加新的领域配置。

## 领域配置结构

每个领域配置文件包含以下部分：

```yaml
domain: domain_name           # 领域标识
name: 领域名称                # 显示名称
description: 领域描述         # 详细说明

# 领域关键词
keywords:
  - 关键词1
  - 关键词2

# IPC分类号映射
ipc_classes:
  XXX: 分类说明

# 术语权重
term_weights:
  关键词: 1.5

# 同义词映射
synonyms:
  术语:
    - 同义词1
    - 同义词2

# 化学式正则模式
formula_patterns:
  - "正则表达式"

# 停用词
stopwords:
  - 的
  - 一种
```

## 添加新领域

### 步骤1：创建配置文件

在 `config/domains/` 目录下创建新的YAML文件：

```bash
touch config/domains/my_domain.yaml
```

### 步骤2：编写配置内容

```yaml
# config/domains/my_domain.yaml
domain: my_domain
name: 我的领域
description: 领域详细描述

keywords:
  - 核心关键词1
  - 核心关键词2
  - 核心关键词3

ipc_classes:
  AAA: 分类说明1
  BBB: 分类说明2

term_weights:
  重要术语1: 1.5
  重要术语2: 1.3

synonyms:
  术语1:
    - 同义词A
    - 同义词B
  术语2:
    - 同义词C

formula_patterns:
  - "[A-Z][a-z]?\\d+"  # 化学式模式

stopwords:
  - 的
  - 一种
  - 及其
```

### 步骤3：注册领域

在 `config/default.yaml` 中添加领域配置：

```yaml
domains:
  - name: my_domain
    enabled: true
    config: config/domains/my_domain.yaml
```

### 步骤4：测试

```python
from src import PatentRAG

rag = PatentRAG()
result = rag.search("查询内容", domain="my_domain")
```

## 领域配置详解

### 1. 关键词 (keywords)

用于领域识别和查询分析。

```yaml
keywords:
  - 锂电池      # 基础关键词
  - 磷酸铁锂    # 具体材料
  - 固态电池    # 技术方向
```

### 2. IPC分类 (ipc_classes)

映射IPC分类号到技术领域。

```yaml
ipc_classes:
  H01M: 电池
  H01M4: 电极材料
  H01M10: 二次电池
```

### 3. 术语权重 (term_weights)

提高特定术语的检索权重。

```yaml
term_weights:
  磷酸铁锂: 1.5    # 高权重
  LiFePO4: 1.5     # 化学式
  固态电池: 1.3    # 中权重
```

### 4. 同义词 (synonyms)

扩展检索范围。

```yaml
synonyms:
  磷酸铁锂:
    - LiFePO4
    - LFP
    - 橄榄石结构磷酸铁锂
```

### 5. 化学式模式 (formula_patterns)

识别化学式和专业符号。

```yaml
formula_patterns:
  - "Li[A-Z][a-z]?O\\d*"        # 锂化合物
  - "[ATCG]{10,}"                # DNA序列
  - "[ARNDCQEGHILKMFPSTWYV]{5,}" # 蛋白质序列
```

## 自定义提示词

可以为每个领域定制提示词模板：

```yaml
# config/domains/new_energy.yaml
prompts:
  query_analysis: |
    分析以下新能源领域专利查询...
    
  answer_generation: |
    你是一个专业的新能源专利分析师...
```

## 示例：添加"人工智能"领域

```yaml
# config/domains/ai.yaml
domain: ai
name: 人工智能
description: 机器学习、深度学习、自然语言处理等AI技术专利

keywords:
  - 机器学习
  - 深度学习
  - 神经网络
  - 自然语言处理
  - 计算机视觉
  - 强化学习
  - 知识图谱

ipc_classes:
  G06N: 机器学习
  G06V: 图像识别
  G06F40: 自然语言处理
  G06T: 图像处理

term_weights:
  Transformer: 1.5
  BERT: 1.4
  GPT: 1.4
  卷积神经网络: 1.3
  CNN: 1.3

synonyms:
  深度学习:
    - deep learning
    - 深度神经网络
  机器学习:
    - machine learning
    - ML
  神经网络:
    - neural network
    - NN

formula_patterns:
  - "\\d+×\\d+"               # 矩阵维度
  - "layer\\d+"               # 层编号
  - "\\d+d"                    # 向量维度

stopwords:
  - 的
  - 一种
  - 方法
  - 系统
  - 装置

prompts:
  query_analysis: |
    分析以下人工智能领域专利查询，识别关键技术点...
    
  answer_generation: |
    你是一个专业的AI专利分析师。根据检索到的专利文档，回答用户问题...
```

## 领域配置最佳实践

### 1. 关键词选择

- 选择领域核心术语
- 包含中英文术语
- 涵盖具体技术方向

### 2. 权重设置

- 核心术语：1.5-1.8
- 重要术语：1.2-1.4
- 普通术语：1.0-1.1

### 3. 同义词覆盖

- 中文同义词
- 英文同义词
- 缩写形式
- 专业术语变体

### 4. 测试验证

```python
# 测试领域识别
from src import PatentRAG

rag = PatentRAG()

# 测试不同查询
test_queries = [
    "锂电池正极材料",
    "神经网络优化方法",
    "基因编辑技术"
]

for query in test_queries:
    result = rag.search(query)
    print(f"查询: {query}")
    print(f"识别领域: {result.metadata.get('domain')}")
    print(f"找到专利: {result.metadata.get('total_found')}")
```

## 多领域联合检索

```python
# 跨领域检索
result = rag.search(
    "人工智能在新能源领域的应用",
    domain=None  # 不限制领域
)
```

## 领域优先级

可以在配置中设置领域优先级：

```yaml
domains:
  - name: new_energy
    priority: 1  # 高优先级
    
  - name: new_material
    priority: 2
    
  - name: biomed
    priority: 3
```
