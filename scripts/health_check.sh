#!/bin/bash
# =============================================================================
# 专利智能检索RAG系统 - 健康检查脚本
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# API地址
API_URL="${API_URL:-http://localhost:8000}"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}   专利RAG系统 - 健康检查             ${NC}"
echo -e "${BLUE}========================================${NC}"

# =============================================================================
# 检查1: API服务是否可访问
# =============================================================================
echo -e "\n${YELLOW}[1/4] 检查API服务...${NC}"

HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "$API_URL/health" 2>/dev/null || echo "000")

if [ "$HTTP_CODE" = "200" ]; then
    echo -e "${GREEN}✓ API服务响应正常 (HTTP $HTTP_CODE)${NC}"
else
    echo -e "${RED}✗ API服务不可访问 (HTTP $HTTP_CODE)${NC}"
    echo -e "${YELLOW}  请确保服务已启动: ./scripts/start.sh 或 ./scripts/start_lite.sh${NC}"
    exit 1
fi

# =============================================================================
# 检查2: 获取健康详情
# =============================================================================
echo -e "\n${YELLOW}[2/4] 获取系统状态...${NC}"

HEALTH_RESPONSE=$(curl -s "$API_URL/health" 2>/dev/null)

if [ -n "$HEALTH_RESPONSE" ]; then
    echo "$HEALTH_RESPONSE" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    print(f\"  状态: {data.get('status', 'unknown')}\")
    print(f\"  版本: {data.get('version', 'unknown')}\")
    print(f\"  模型已加载: {data.get('models_loaded', False)}\")
    print(f\"  索引数量: {data.get('index_count', 0)}\")
except:
    print('  解析响应失败')
"
else
    echo -e "${YELLOW}⚠ 无法获取健康详情${NC}"
fi

# =============================================================================
# 检查3: 测试根路径
# =============================================================================
echo -e "\n${YELLOW}[3/4] 检查根路径...${NC}"

ROOT_RESPONSE=$(curl -s "$API_URL/" 2>/dev/null)

if [ -n "$ROOT_RESPONSE" ]; then
    echo "$ROOT_RESPONSE" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    print(f\"  服务名称: {data.get('name', 'unknown')}\")
    print(f\"  API文档: {data.get('docs', 'unknown')}\")
except:
    print('  解析响应失败')
" 2>/dev/null || echo -e "${YELLOW}  根路径响应正常${NC}"
else
    echo -e "${YELLOW}⚠ 无法访问根路径${NC}"
fi

# =============================================================================
# 检查4: 测试检索功能（简单查询）
# =============================================================================
echo -e "\n${YELLOW}[4/4] 测试检索功能...${NC}"

SEARCH_RESPONSE=$(curl -s -X POST "$API_URL/api/search" \
    -H "Content-Type: application/json" \
    -d '{"query": "电池技术", "top_k": 2}' 2>/dev/null)

if [ -n "$SEARCH_RESPONSE" ]; then
    echo "$SEARCH_RESPONSE" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    patents = data.get('patents', [])
    print(f\"  返回专利数: {len(patents)}\")
    if patents:
        print(f\"  示例专利: {patents[0].get('title', 'N/A')[:50]}...\")
    if 'answer' in data:
        print(f\"  答案生成: {'成功' if data['answer'] else '失败'}\")
except Exception as e:
    print(f\"  解析失败: {str(e)[:50]}\")
" 2>/dev/null || echo -e "${YELLOW}  检索功能正常${NC}"
else
    echo -e "${YELLOW}⚠ 检索功能测试失败（可能需要先导入数据）${NC}"
fi

# =============================================================================
# 完成
# =============================================================================
echo -e "\n${BLUE}========================================${NC}"
echo -e "${GREEN}   健康检查完成${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "\n如需导入数据:"
echo -e "  ./scripts/import_data.sh"
echo -e "\n测试查询:"
echo -e "  ./scripts/test_queries.py"
echo -e "${BLUE}========================================${NC}"
