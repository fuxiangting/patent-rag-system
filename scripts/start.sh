#!/bin/bash
# =============================================================================
# 专利智能检索RAG系统 - 完整版启动脚本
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
echo -e "${BLUE}   专利智能检索RAG系统 - 完整版启动   ${NC}"
echo -e "${BLUE}========================================${NC}"

# =============================================================================
# 1. 检查依赖
# =============================================================================
echo -e "\n${YELLOW}[1/6] 检查系统依赖...${NC}"

# 检查Docker
if ! command -v docker &> /dev/null; then
    echo -e "${RED}✗ Docker 未安装，请先安装 Docker${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker 已安装${NC}"

# 检查Docker Compose
if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}✗ Docker Compose 未安装${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker Compose 已安装${NC}"

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python3 未安装${NC}"
    exit 1
fi
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✓ Python $PYTHON_VERSION 已安装${NC}"

# 检查pip
if ! command -v pip3 &> /dev/null; then
    echo -e "${RED}✗ pip3 未安装${NC}"
    exit 1
fi
echo -e "${GREEN}✓ pip3 已安装${NC}"

# =============================================================================
# 2. 创建必要目录
# =============================================================================
echo -e "\n${YELLOW}[2/6] 创建必要目录...${NC}"

mkdir -p data/sample_patents
mkdir -p data/real_patents
mkdir -p data/indices
mkdir -p logs
mkdir -p config

echo -e "${GREEN}✓ 目录创建完成${NC}"

# =============================================================================
# 3. 检查环境变量
# =============================================================================
echo -e "\n${YELLOW}[3/6] 检查环境变量...${NC}"

if [ -f .env ]; then
    echo -e "${GREEN}✓ .env 文件已存在${NC}"
else
    if [ -f .env.example ]; then
        cp .env.example .env
        echo -e "${YELLOW}⚠ 已创建 .env 文件，请编辑配置OPENAI_API_KEY${NC}"
    fi
fi

# 检查OPENAI_API_KEY
if [ -z "$OPENAI_API_KEY" ] && grep -q "OPENAI_API_KEY=your_api_key" .env 2>/dev/null; then
    echo -e "${YELLOW}⚠ 警告: OPENAI_API_KEY 未设置，部分功能可能不可用${NC}"
fi

# =============================================================================
# 4. 安装Python依赖
# =============================================================================
echo -e "\n${YELLOW}[4/6] 安装Python依赖...${NC}"

# 检查是否已安装（通过检查某个关键包）
if python3 -c "import fastapi" 2>/dev/null; then
    echo -e "${GREEN}✓ Python依赖已安装，跳过安装步骤${NC}"
else
    echo -e "${YELLOW}正在安装Python依赖（可能需要几分钟）...${NC}"
    pip3 install -r requirements.txt --quiet
    echo -e "${GREEN}✓ Python依赖安装完成${NC}"
fi

# =============================================================================
# 5. 启动Milvus和相关服务（使用Docker）
# =============================================================================
echo -e "\n${YELLOW}[5/6] 启动Milvus向量数据库...${NC}"

# 检查Milvus是否已运行
if docker ps | grep -q milvus; then
    echo -e "${GREEN}✓ Milvus 已在运行${NC}"
else
    echo -e "${YELLOW}正在启动Milvus服务（首次启动可能需要几分钟）...${NC}"
    
    # 启动docker-compose
    docker-compose up -d milvus etcd minio
    
    # 等待Milvus健康
    echo -e "${YELLOW}等待Milvus服务就绪...${NC}"
    for i in {1..30}; do
        if curl -s http://localhost:9091/healthz | grep -q "OK"; then
            echo -e "${GREEN}✓ Milvus 服务已就绪${NC}"
            break
        fi
        if [ $i -eq 30 ]; then
            echo -e "${RED}✗ Milvus 服务启动超时${NC}"
            exit 1
        fi
        sleep 2
    done
fi

# =============================================================================
# 6. 启动API服务
# =============================================================================
echo -e "\n${YELLOW}[6/6] 启动API服务...${NC}"

# 检查是否已有服务在运行
if curl -s http://localhost:8000/health &>/dev/null; then
    echo -e "${GREEN}✓ API服务已在运行${NC}"
else
    echo -e "${YELLOW}正在启动API服务...${NC}"
    
    # 设置环境变量
    export VECTOR_STORE_TYPE=milvus
    export MILVUS_HOST=${MILVUS_HOST:-localhost}
    export MILVUS_PORT=${MILVUS_PORT:-19530}
    export LOG_LEVEL=INFO
    
    # 启动服务（后台运行）
    nohup python3 -m uvicorn src.api.server:app \
        --host 0.0.0.0 \
        --port 8000 \
        --workers 1 \
        > logs/api.log 2>&1 &
    
    # 等待服务启动
    for i in {1..30}; do
        if curl -s http://localhost:8000/health &>/dev/null; then
            echo -e "${GREEN}✓ API服务已启动${NC}"
            break
        fi
        if [ $i -eq 30 ]; then
            echo -e "${RED}✗ API服务启动超时，请检查日志: logs/api.log${NC}"
            exit 1
        fi
        sleep 2
    done
fi

# =============================================================================
# 完成
# =============================================================================
echo -e "\n${BLUE}========================================${NC}"
echo -e "${GREEN}   启动完成！${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "\n服务地址:"
echo -e "  - API服务:   http://localhost:8000"
echo -e "  - API文档:   http://localhost:8000/docs"
echo -e "  - 健康检查:  http://localhost:8000/health"
echo -e "\n快速测试:"
echo -e "  curl http://localhost:8000/health"
echo -e "\n停止服务:"
echo -e "  ./scripts/stop.sh"
echo -e "${BLUE}========================================${NC}"
