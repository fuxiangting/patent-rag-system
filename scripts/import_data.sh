#!/bin/bash
# =============================================================================
# 专利数据导入脚本
# 调用API导入真实专利数据
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# API配置
API_URL="${API_URL:-http://localhost:8000}"
DATA_DIR="${DATA_DIR:-data/real_patents}"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}   专利数据导入                      ${NC}"
echo -e "${BLUE}========================================${NC}"

# =============================================================================
# 0. 检查API服务
# =============================================================================
echo -e "\n${YELLOW}[0/4] 检查API服务...${NC}"

if ! curl -s "$API_URL/health" &>/dev/null; then
    echo -e "${RED}✗ API服务不可用，请先启动服务${NC}"
    echo -e "${YELLOW}  运行: ./scripts/start.sh 或 ./scripts/start_lite.sh${NC}"
    exit 1
fi
echo -e "${GREEN}✓ API服务正常${NC}"

# =============================================================================
# 1. 检查数据文件
# =============================================================================
echo -e "\n${YELLOW}[1/4] 检查数据文件...${NC}"

if [ ! -d "$DATA_DIR" ]; then
    echo -e "${YELLOW}⚠ 数据目录不存在，正在创建...${NC}"
    python3 scripts/fetch_patents.py --output "$DATA_DIR"
fi

FILE_COUNT=$(find "$DATA_DIR" -name "*.json" 2>/dev/null | wc -l)
if [ "$FILE_COUNT" -eq 0 ]; then
    echo -e "${YELLOW}⚠ 数据目录为空，正在生成模拟数据...${NC}"
    python3 scripts/fetch_patents.py --output "$DATA_DIR"
    FILE_COUNT=$(find "$DATA_DIR" -name "*.json" 2>/dev/null | wc -l)
fi

echo -e "${GREEN}✓ 找到 $FILE_COUNT 个专利数据文件${NC}"

# =============================================================================
# 2. 导入数据
# =============================================================================
echo -e "\n${YELLOW}[2/4] 开始导入数据...${NC}"

# 如果API有批量导入接口，使用它
if curl -s -X POST "$API_URL/api/ingest/batch" \
    -H "Content-Type: application/json" \
    -d "{\"directory\": \"$DATA_DIR\"}" &>/dev/null; then
    
    echo -e "${YELLOW}使用批量导入接口...${NC}"
    
    RESPONSE=$(curl -s -X POST "$API_URL/api/ingest/batch" \
        -H "Content-Type: application/json" \
        -d "{\"directory\": \"$DATA_DIR\", \"batch_size\": 50}")
    
    echo "$RESPONSE" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    print(f\"  导入状态: {data.get('status', 'unknown')}\")
    if 'stats' in data:
        stats = data['stats']
        print(f\"  成功: {stats.get('success', 0)}\")
        print(f\"  失败: {stats.get('failed', 0)}\")
        print(f\"  耗时: {stats.get('time', 0):.2f}s\")
except:
    print('  响应:', data)
"
else
    # 使用文件导入方式
    echo -e "${YELLOW}使用文件逐个导入...${NC}"
    
    SUCCESS=0
    FAILED=0
    START_TIME=$(date +%s)
    
    for file in "$DATA_DIR"/*.json; do
        if [ -f "$file" ]; then
            filename=$(basename "$file")
            
            # 调用单个文件导入
            RESPONSE=$(curl -s -X POST "$API_URL/api/ingest" \
                -H "Content-Type: application/json" \
                -d "{\"file_path\": \"$file\"}" 2>/dev/null)
            
            if echo "$RESPONSE" | grep -q '"status":"success"'; then
                SUCCESS=$((SUCCESS + 1))
            else
                FAILED=$((FAILED + 1))
            fi
            
            # 显示进度
            CURRENT=$((SUCCESS + FAILED))
            if [ $((CURRENT % 10)) -eq 0 ]; then
                echo -ne "\r  进度: $CURRENT/$FILE_COUNT (成功: $SUCCESS, 失败: $FAILED)"
            fi
        fi
    done
    
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))
    
    echo -e "\n\n${GREEN}✓ 导入完成${NC}"
    echo -e "  成功: $SUCCESS"
    echo -e "  失败: $FAILED"
    echo -e "  耗时: ${ELAPSED}s"
fi

# =============================================================================
# 3. 验证导入结果
# =============================================================================
echo -e "\n${YELLOW}[3/4] 验证导入结果...${NC}"

HEALTH=$(curl -s "$API_URL/health")
INDEX_COUNT=$(echo "$HEALTH" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    print(data.get('index_count', 0))
except:
    print(0)
" 2>/dev/null || echo "0")

echo -e "${GREEN}✓ 当前索引数量: $INDEX_COUNT${NC}"

# =============================================================================
# 4. 测试检索
# =============================================================================
echo -e "\n${YELLOW}[4/4] 测试检索功能...${NC}"

TEST_QUERY="锂电池正极材料"
TEST_RESPONSE=$(curl -s -X POST "$API_URL/api/search" \
    -H "Content-Type: application/json" \
    -d "{\"query\": \"$TEST_QUERY\", \"top_k\": 3}")

PATENT_COUNT=$(echo "$TEST_RESPONSE" | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    patents = data.get('patents', [])
    print(len(patents))
except:
    print(0)
" 2>/dev/null || echo "0")

if [ "$PATENT_COUNT" -gt 0 ]; then
    echo -e "${GREEN}✓ 检索测试成功，返回 $PATENT_COUNT 条结果${NC}"
else
    echo -e "${YELLOW}⚠ 检索测试未返回结果，可能需要更多数据${NC}"
fi

# =============================================================================
# 完成
# =============================================================================
echo -e "\n${BLUE}========================================${NC}"
echo -e "${GREEN}   数据导入完成${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "\n下一步:"
echo -e "  测试查询: ./scripts/test_queries.py"
echo -e "  效果评估: ./scripts/evaluate.py"
echo -e "${BLUE}========================================${NC}"
