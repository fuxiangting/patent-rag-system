"""
限流器单元测试
测试滑动窗口限流器的核心功能和中间件
"""
import pytest
import time
import threading
from unittest.mock import MagicMock

# 导入被测模块
import sys
sys.path.insert(0, './用户上传/patent-rag-system-v3/src')
from src.middleware.rate_limiter import (
    SlidingWindowRateLimiter,
    RateLimiter,
    RateLimitConfig,
    RateLimitResult,
    LimitType,
    create_rate_limit_middleware,
)


class TestSlidingWindowRateLimiter:
    """测试滑动窗口限流器"""

    def test_memory_mode_basic(self):
        """测试内存模式基本限流"""
        # 使用内存模式（不传Redis客户端）
        limiter = SlidingWindowRateLimiter(redis_client=None)
        
        key = "test_ip:192.168.1.1"
        limit = 5
        window = 60
        
        # 前5次请求应该通过
        for i in range(5):
            result = limiter.is_allowed(key, limit, window)
            assert result.allowed is True, f"第{i+1}次请求应该通过"
            assert result.remaining == limit - i - 1
        
        # 第6次请求应该被拒绝
        result = limiter.is_allowed(key, limit, window)
        assert result.allowed is False
        assert result.remaining == 0

    def test_sliding_window_accuracy(self):
        """测试滑动窗口精确性"""
        limiter = SlidingWindowRateLimiter(redis_client=None)
        key = "test_window_accuracy"
        limit = 3
        window = 2  # 2秒窗口
        
        # 快速发送3次请求，耗尽限额
        for i in range(3):
            limiter.is_allowed(key, limit, window)
        
        # 这次应该被拒绝
        result = limiter.is_allowed(key, limit, window)
        assert result.allowed is False
        
        # 等待窗口过期
        time.sleep(window + 0.1)
        
        # 应该可以重新请求
        result = limiter.is_allowed(key, limit, window)
        assert result.allowed is True
        assert result.remaining == limit - 1

    def test_rate_limit_headers(self):
        """测试响应头生成"""
        limiter = SlidingWindowRateLimiter(redis_client=None)
        
        # 测试允许请求的响应头
        result = limiter.is_allowed("test_headers", limit=100, window=60)
        assert "X-RateLimit-Limit" in result.headers
        assert "X-RateLimit-Remaining" in result.headers
        assert "X-RateLimit-Reset" in result.headers
        assert "Retry-After" not in result.headers  # 允许时不应有Retry-After
        
        # 耗尽限额后测试拒绝响应头
        for _ in range(100):
            limiter.is_allowed("test_headers", limit=100, window=60)
        
        result = limiter.is_allowed("test_headers", limit=100, window=60)
        assert result.allowed is False
        assert "Retry-After" in result.headers
        assert result.retry_after is not None
        assert result.retry_after >= 0

    def test_different_strategies(self):
        """测试不同策略（default/search/import）"""
        limiter = RateLimiter(redis_client=None)
        
        # 测试 default 策略: 100次/分钟
        default_config = RateLimitConfig.default_config()
        assert default_config.limit == 100
        assert default_config.window == 60
        
        # 测试 search 策略: 30次/分钟
        search_config = RateLimitConfig.search_config()
        assert search_config.limit == 30
        assert search_config.window == 60
        
        # 测试 import 策略: 10次/分钟
        import_config = RateLimitConfig.import_config()
        assert import_config.limit == 10
        assert import_config.window == 60
        
        # 验证不同策略实际生效
        key = "test_strategy"
        
        # default: 100次
        for _ in range(100):
            assert limiter.is_allowed(key, 100, 60)
        assert not limiter.is_allowed(key, 100, 60)
        
        # search: 30次
        limiter._limiter._memory_store.clear()
        for _ in range(30):
            assert limiter.is_allowed(key, 30, 60)
        assert not limiter.is_allowed(key, 30, 60)

    def test_concurrent_requests(self):
        """测试并发请求"""
        limiter = SlidingWindowRateLimiter(redis_client=None)
        key = "test_concurrent"
        limit = 50
        window = 60
        
        results = []
        errors = []
        
        def make_request():
            try:
                result = limiter.is_allowed(key, limit, window)
                results.append(result.allowed)
            except Exception as e:
                errors.append(e)
        
        # 并发发送100次请求
        threads = []
        for _ in range(100):
            t = threading.Thread(target=make_request)
            threads.append(t)
            t.start()
        
        for t in threads:
            t.join()
        
        # 不应有错误
        assert len(errors) == 0
        
        # 应该有50次成功，50次失败
        allowed_count = sum(1 for r in results if r)
        assert allowed_count == limit, f"期望{limit}次成功，实际{allowed_count}次"


class TestRateLimiterMiddleware:
    """测试限流中间件"""

    def test_middleware_allows_normal_request(self):
        """测试正常请求通过"""
        limiter = RateLimiter(redis_client=None)
        middleware = create_rate_limit_middleware(limiter)
        
        # 创建模拟请求
        mock_request = MagicMock()
        mock_request.headers = {"X-Forwarded-For": "192.168.1.1"}
        mock_request.client.host = "127.0.0.1"
        
        # 创建模拟响应
        mock_response = MagicMock()
        mock_response.headers = {}
        
        async def call_next(req):
            return mock_response
        
        # 执行中间件
        response = middleware(mock_request, call_next)
        
        # 验证请求通过
        assert response is not None
        assert response.status_code != 429
        # 检查限流头是否被添加
        assert len(mock_response.headers) > 0

    def test_middleware_blocks_excess(self):
        """测试超限请求被拒绝"""
        limiter = RateLimiter(redis_client=None)
        middleware = create_rate_limit_middleware(limiter)
        
        # 创建模拟请求
        mock_request = MagicMock()
        mock_request.headers = {"X-Forwarded-For": "192.168.2.1"}
        mock_request.client.host = "127.0.0.1"
        
        async def call_next(req):
            return MagicMock(headers={}, status_code=200)
        
        # 耗尽限额
        for _ in range(100):
            limiter.is_allowed("192.168.2.1", limit=100, window=60)
        
        # 执行中间件
        response = middleware(mock_request, call_next)
        
        # 验证请求被拒绝
        assert response.status_code == 429
        assert "detail" in response.body.decode()
        assert "retry_after" in response.body.decode()

    def test_middleware_ip_extraction(self):
        """测试IP提取逻辑"""
        limiter = RateLimiter(redis_client=None)
        
        # 测试从 X-Forwarded-For 提取
        assert limiter._extract_key(
            LimitType.IP, 
            MagicMock(headers={"X-Forwarded-For": "1.2.3.4, 5.6.7.8"}, client=MagicMock(host="127.0.0.1"))
        ) == "1.2.3.4"
        
        # 测试从 client.host 提取
        assert limiter._extract_key(
            LimitType.IP, 
            MagicMock(headers={}, client=MagicMock(host="10.0.0.1"))
        ) == "10.0.0.1"
        
        # 测试无请求时的全局key
        assert limiter._extract_key(LimitType.IP, None) == "global:ip"

    def test_get_remaining(self):
        """测试获取剩余请求数"""
        limiter = SlidingWindowRateLimiter(redis_client=None)
        key = "test_remaining"
        
        # 初始状态
        remaining = limiter.get_remaining(key, limit=10, window=60)
        assert remaining == 10
        
        # 发送5次请求
        for _ in range(5):
            limiter.is_allowed(key, limit=10, window=60)
        
        remaining = limiter.get_remaining(key, limit=10, window=60)
        assert remaining == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
