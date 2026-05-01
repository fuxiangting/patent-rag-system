#!/bin/bash
# =============================================================================
# 专利智能检索RAG系统 - 精简版启动脚本
# 使用FAISS + 内存缓存，无需Milvus/Redis
# 适合快速验证和本地开发
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  专利RAG系统 - 精简模式启动 (FAISS)  ${NC}"
echo -e "${BLUE}========================================${NC}"

# =============================================================================
# 1. 检查依赖
# =============================================================================
echo -e "\n${YELLOW}[1/5] 检查系统依赖...${NC}"

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python3 未安装${NC}"
    exit 1
fi
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✓ Python $PYTHON_VERSION 已安装${NC}"

# =============================================================================
# 2. 创建必要目录
# =============================================================================
echo -e "\n${YELLOW}[2/5] 创建必要目录...${NC}"

mkdir -p data/sample_patents
mkdir -p data/real_patents
mkdir -p data/indices
mkdir -p logs

echo -e "${GREEN}✓ 目录创建完成${NC}"

# =============================================================================
# 3. 安装Python依赖（精简版）
# =============================================================================
echo -e "\n${YELLOW}[3/5] 安装Python依赖...${NC}"

# 检查关键依赖
if python3 -c "import fastapi" 2>/dev/null; then
    echo -e "${GREEN}✓ Python依赖已安装${NC}"
else
    echo -e "${YELLOW}正在安装Python依赖...${NC}"
    pip3 install -r requirements.txt --quiet 2>/dev/null || pip3 install -r requirements.txt
    echo -e "${GREEN}✓ Python依赖安装完成${NC}"
fi

# 检查FAISS
if python3 -c "import faiss" 2>/dev/null; then
    echo -e "${GREEN}✓ FAISS 已安装${NC}"
else
    echo -e "${YELLOW}正在安装FAISS...${NC}"
    pip3 install faiss-cpu --quiet
    echo -e "${GREEN}✓ FAISS 安装完成${NC}"
fi

# =============================================================================
# 4. 配置精简模式环境
# =============================================================================
echo -e "\n${YELLOW}[4/5] 配置精简模式...${NC}"

# 设置精简模式环境变量
export VECTOR_STORE_TYPE=faiss
export EMBEDDING_DEVICE=cpu
export LOG_LEVEL=INFO

# 创建精简模式配置文件
cat > config/lite.yaml << 'EOF'
# 精简模式配置
server:
  host: 0.0.0.0
  port: 8000
  workers: 1
  timeout: 60
  cors_origins: ["*"]
  debug: false

embedding:
  model: BAAI/bge-large-zh-v1.5
  device: cpu
  batch_size: 16
  max_length: 512
  cache_enabled: true
  normalize: true

retrieval:
  dense_weight: 0.7
  sparse_weight: 0.3
  top_k: 50
  rerank_top_n: 10
  query_cache_size: 500
  result_cache_ttl: 3600
  bm25:
    k1: 1.5
    b: 0.75
  iterative:
    enabled: true
    max_iterations: 2
    min_relevance_threshold: 0.4
    min_docs_threshold: 5
    rewrite_strategies: [synonym, feedback]
    early_stop:
      high_relevance_count: 5
      avg_relevance: 0.7
      no_new_docs: true
    performance:
      timeout_per_iteration: 5
      max_total_time: 10
      parallel_rewrite: false

reranker:
  model: BAAI/bge-reranker-v2-m3
  device: cpu
  batch_size: 8
  top_n: 10

graph:
  max_retries: 2
  relevance_threshold: 0.7
  hallucination_threshold: 0.8
  enable_ipc_routing: true
  enable_rerank: true
  enable_relevance_check: true
  enable_hallucination_check: false  # 精简模式关闭
  enable_iterative_retrieval: true
  timeout: 20
  hallucination:
    enabled: false

vector_store:
  type: faiss  # 使用FAISS而非Milvus
  index_path: data/indices/patent_index.faiss
  metadata_path: data/indices/patent_metadata.json
  dimension: 1024
EOF

echo -e "${GREEN}✓ 精简模式配置已创建: config/lite.yaml${NC}"

# =============================================================================
# 5. 启动API服务
# =============================================================================
echo -e "\n${YELLOW}[5/5] 启动API服务...${NC}"

# 检查是否已有服务在运行
if curl -s http://localhost:8000/health &>/dev/null; then
    echo -e "${YELLOW}⚠ API服务已在运行 (端口8000)${NC}"
    echo -e "${YELLOW}  如需重启，请先运行: ./scripts/stop.sh${NC}"
else
    echo -e "${YELLOW}正在启动API服务（精简模式）...${NC}"
    
    # 启动服务（后台运行）
    nohup python3 -m uvicorn src.api.server:app \
        --host 0.0.0.0 \
        --port 8000 \
        --workers 1 \
        > logs/api_lite.log 2>&1 &
    
    API_PID=$!
    echo $API_PID > logs/api_lite.pid
    
    # 等待服务启动
    for i in {1..30}; do
        if curl -s http://localhost:8000/health &>/dev/null; then
            echo -e "${GREEN}✓ API服务已启动 (PID: $API_PID)${NC}"
            break
        fi
        if [ $i -eq 30 ]; then
            echo -e "${RED}✗ API服务启动超时${NC}"
            echo -e "${YELLOW}  请检查日志: logs/api_lite.log${NC}"
            exit 1
        fi
        sleep 1
    done
fi

# =============================================================================
# 完成
# =============================================================================
echo -e "\n${BLUE}========================================${NC}"
echo -e "${GREEN}   精简模式启动完成！${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "\n服务地址:"
echo -e "  - API服务:   http://localhost:8000"
echo -e "  - API文档:   http://localhost:8000/docs"
echo -e "  - 健康检查:  http://localhost:8000/health"
echo -e "\n使用配置: config/lite.yaml"
echo -e "\n快速测试:"
echo -e "  ./scripts/health_check.sh"
echo -e "\n停止服务:"
echo -e "  ./scripts/stop.sh"
echo -e "${BLUE}========================================${NC}"
