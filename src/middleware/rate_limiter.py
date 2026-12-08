"""
API限流器模块 - 滑动窗口限流实现
支持按IP、用户、API Key限流，可配置Redis分布式存储或内存存储
"""
import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Any, Tuple
from threading import Lock
from enum import Enum

logger = logging.getLogger(__name__)


class LimitType(Enum):
    """限流类型"""
    IP = "ip"
    USER = "user"
    API_KEY = "api_key"
    GLOBAL = "global"


@dataclass
class RateLimitConfig:
    """限流配置"""
    limit: int = 100
    window: int = 60
    
    @classmethod
    def default_config(cls) -> "RateLimitConfig":
        """默认策略：100次/分钟"""
        return cls(limit=100, window=60)
    
    @classmethod
    def search_config(cls) -> "RateLimitConfig":
        """搜索API：30次/分钟"""
        return cls(limit=30, window=60)
    
    @classmethod
    def import_config(cls) -> "RateLimitConfig":
        """导入API：10次/分钟"""
        return cls(limit=10, window=60)


@dataclass
class RateLimitResult:
    """限流检查结果"""
    allowed: bool
    remaining: int
    reset_time: float
    retry_after: Optional[int] = None

    @property
    def headers(self) -> Dict[str, Any]:
        """HTTP响应头"""
        headers = {
            "X-RateLimit-Limit": str(self.remaining + (0 if self.allowed else 1)),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(int(self.reset_time)),
        }
        if not self.allowed and self.retry_after:
            headers["Retry-After"] = str(self.retry_after)
        return headers


class SlidingWindowRateLimiter:
    """
    滑动窗口限流器
    
    使用滑动窗口算法，支持Redis分布式存储和内存存储。
    """

    def __init__(self, redis_client: Optional[Any] = None):
        """
        初始化限流器
        
        Args:
            redis_client: Redis客户端，为None时使用内存存储
        """
        self.redis_client = redis_client
        self.use_redis = redis_client is not None
        self._memory_store: Dict[str, list] = defaultdict(list)
        self._lock = Lock()

    def _cleanup_old(self, requests: list, window: int) -> list:
        """清理过期请求"""
        cutoff = time.time() - window
        return [(ts, c) for ts, c in requests if ts > cutoff]

    def _check_memory(self, key: str, limit: int, window: int) -> Tuple[bool, int, float]:
        """内存存储检查"""
        now = time.time()
        reset_time = now + window

        with self._lock:
            requests = self._memory_store[key]
            requests = self._cleanup_old(requests, window)
            current_count = sum(c for _, c in requests)

            if current_count >= limit:
                return False, 0, reset_time

            requests.append((now, 1))
            self._memory_store[key] = requests
            return True, limit - current_count - 1, reset_time

    def _check_redis(self, key: str, limit: int, window: int) -> Tuple[bool, int, float]:
        """Redis存储检查"""
        redis_key = f"rate_limit:{key}"
        now = time.time()
        reset_time = now + window
        cutoff = now - window

        try:
            pipe = self.redis_client.pipeline()
            pipe.zremrangebyscore(redis_key, 0, cutoff)
            pipe.zcard(redis_key)
            results = pipe.execute()
            current_count = results[1]

            if current_count >= limit:
                return False, 0, reset_time

            self.redis_client.zadd(redis_key, {f"{now}:{id(self)}": now})
            self.redis_client.expire(redis_key, window + 1)
            return True, limit - current_count - 1, reset_time

        except Exception as e:
            logger.error(f"Redis限流失败，回退到内存: {e}")
            return self._check_memory(key, limit, window)

    def is_allowed(self, key: str, limit: int = 100, window: int = 60) -> RateLimitResult:
        """检查是否允许请求"""
        if self.use_redis:
            allowed, remaining, reset_time = self._check_redis(key, limit, window)
        else:
            allowed, remaining, reset_time = self._check_memory(key, limit, window)

        retry_after = None
        if not allowed:
            retry_after = int(reset_time - time.time())

        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            reset_time=reset_time,
            retry_after=retry_after
        )

    def get_remaining(self, key: str, limit: int = 100, window: int = 60) -> int:
        """获取剩余请求数"""
        if self.use_redis:
            redis_key = f"rate_limit:{key}"
            cutoff = time.time() - window
            try:
                self.redis_client.zremrangebyscore(redis_key, 0, cutoff)
                current = self.redis_client.zcard(redis_key)
                return max(0, limit - current)
            except Exception as e:
                logger.error(f"Redis获取剩余失败: {e}")

        with self._lock:
            requests = self._cleanup_old(self._memory_store.get(key, []), window)
            current = sum(c for _, c in requests)
            return max(0, limit - current)


class RateLimiter:
    """
    高级限流器封装
    
    提供便捷的限流方法和预定义策略。
    """

    def __init__(self, redis_client: Optional[Any] = None):
        """初始化"""
        self._limiter = SlidingWindowRateLimiter(redis_client)
        self._strategies: Dict[str, RateLimitConfig] = {
            "default": RateLimitConfig.default_config(),
            "search": RateLimitConfig.search_config(),
            "import": RateLimitConfig.import_config(),
        }

    def _extract_key(self, limit_type: LimitType, request: Any) -> str:
        """从请求中提取限流键"""
        if limit_type == LimitType.IP and request:
            forwarded = request.headers.get("X-Forwarded-For")
            if forwarded:
                return forwarded.split(",")[0].strip()
            return request.client.host if request.client else "unknown"
        
        elif limit_type == LimitType.USER and request:
            user_id = request.headers.get("X-User-ID")
            if user_id:
                return f"user:{user_id}"
        
        elif limit_type == LimitType.API_KEY and request:
            api_key = request.headers.get("X-API-Key")
            if api_key:
                return f"apikey:{api_key}"
        
        return f"global:{limit_type.value}"

    def check_rate_limit(
        self,
        request: Any,
        strategy: str = "default",
        limit_type: LimitType = LimitType.IP
    ) -> RateLimitResult:
        """检查请求限流"""
        config = self._strategies.get(strategy, RateLimitConfig.default_config())
        key = self._extract_key(limit_type, request)
        return self._limiter.is_allowed(key, config.limit, config.window)

    def is_allowed(self, key: str, limit: int = 100, window: int = 60) -> bool:
        """直接检查限流（布尔便捷接口）"""
        return self._limiter.is_allowed(key, limit, window).allowed

    def check_key(self, key: str, limit: int = 100, window: int = 60) -> RateLimitResult:
        """检查限流并返回完整结果（供中间件读取 headers/retry_after）"""
        return self._limiter.is_allowed(key, limit, window)

    def get_remaining(self, key: str, limit: int = 100, window: int = 60) -> int:
        """获取剩余请求数"""
        return self._limiter.get_remaining(key, limit, window)


# ================================
# FastAPI中间件
# ================================

def create_rate_limit_middleware(limiter: RateLimiter):
    """创建FastAPI限流中间件。

    FastAPI/Starlette calls the returned callable inside an event loop and
    awaits the coroutine.  Unit tests and scripts often call it synchronously;
    in that case we run the coroutine to completion so both usages work.
    """

    async def _run(request, call_next):
        forwarded = request.headers.get("X-Forwarded-For")
        client_ip = forwarded.split(",")[0].strip() if forwarded else (
            request.client.host if request.client else "unknown"
        )

        result = limiter.check_key(client_ip, limit=100, window=60)

        if not result.allowed:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "请求过于频繁，请稍后再试",
                    "retry_after": result.retry_after,
                },
                headers=result.headers,
            )

        response = await call_next(request)
        for header, value in result.headers.items():
            response.headers[header] = value
        return response

    def middleware(request, call_next):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_run(request, call_next))
        return _run(request, call_next)

    return middleware


# ================================
# 全局限流器
# ================================

_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter(redis_client: Optional[Any] = None) -> RateLimiter:
    """获取或创建全局限流器"""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(redis_client)
    return _rate_limiter


def init_rate_limiter(redis_client: Any) -> None:
    """初始化全局限流器（Redis）"""
    global _rate_limiter
    _rate_limiter = RateLimiter(redis_client)
    logger.info("限流器已初始化，使用Redis存储")
