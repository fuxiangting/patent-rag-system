"""
多级缓存系统 - 专利RAG系统性能优化

L1: 内存LRU缓存 (热点查询)
L2: Redis分布式缓存 (集群部署)
L3: 磁盘持久化缓存 (冷启动恢复)

支持：
- 缓存键语义相似度匹配（可选）
- 超时降级机制
- 命中率监控
"""
import hashlib
import json
import logging
import time
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CacheConfig:
    """缓存配置"""
    # 开关
    enabled: bool = True
    
    # L1内存缓存配置
    l1_enabled: bool = True
    l1_max_size: int = 1000
    l1_ttl: int = 300  # 5分钟
    
    # L2 Redis缓存配置
    l2_enabled: bool = True
    l2_host: str = "localhost"
    l2_port: int = 6379
    l2_db: int = 0
    l2_password: Optional[str] = None
    l2_ttl: int = 3600  # 1小时
    l2_timeout: int = 5  # 连接超时(秒)
    
    # L3磁盘缓存配置
    l3_enabled: bool = True
    l3_cache_dir: str = "./data/cache"
    l3_max_size_mb: int = 500
    l3_ttl: int = 86400  # 24小时
    
    # 语义缓存配置（可选）
    semantic_cache_enabled: bool = False
    semantic_similarity_threshold: float = 0.95
    
    # 统计开关
    stats_enabled: bool = True


@dataclass
class CacheStats:
    """缓存统计"""
    l1_hits: int = 0
    l1_misses: int = 0
    l2_hits: int = 0
    l2_misses: int = 0
    l3_hits: int = 0
    l3_misses: int = 0
    
    l1_latency_ms: float = 0.0
    l2_latency_ms: float = 0.0
    l3_latency_ms: float = 0.0
    
    total_requests: int = 0
    
    @property
    def total_hits(self) -> int:
        return self.l1_hits + self.l2_hits + self.l3_hits
    
    @property
    def overall_hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.total_hits / self.total_requests
    
    @property
    def l1_hit_rate(self) -> float:
        total = self.l1_hits + self.l1_misses
        return self.l1_hits / total if total > 0 else 0.0
    
    @property
    def l2_hit_rate(self) -> float:
        total = self.l2_hits + self.l2_misses
        return self.l2_hits / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "total_hits": self.total_hits,
            "overall_hit_rate": f"{self.overall_hit_rate:.2%}",
            "l1": {
                "hits": self.l1_hits,
                "misses": self.l1_misses,
                "hit_rate": f"{self.l1_hit_rate:.2%}",
                "latency_ms": f"{self.l1_latency_ms:.2f}"
            },
            "l2": {
                "hits": self.l2_hits,
                "misses": self.l2_misses,
                "hit_rate": f"{self.l2_hit_rate:.2%}",
                "latency_ms": f"{self.l2_latency_ms:.2f}"
            },
            "l3": {
                "hits": self.l3_hits,
                "misses": self.l3_misses,
                "latency_ms": f"{self.l3_latency_ms:.2f}"
            }
        }


class L1Cache:
    """L1内存LRU缓存"""
    
    def __init__(self, max_size: int = 1000, ttl: int = 300):
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict = OrderedDict()
        self._timestamps: Dict[str, float] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._latency = 0.0
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        start = time.time()
        
        with self._lock:
            if key not in self._cache:
                self._misses += 1
                self._latency += (time.time() - start) * 1000
                return None
            
            # 检查TTL
            if time.time() - self._timestamps.get(key, 0) > self.ttl:
                del self._cache[key]
                del self._timestamps[key]
                self._misses += 1
                self._latency += (time.time() - start) * 1000
                return None
            
            # 移到末尾（最近使用）
            self._cache.move_to_end(key)
            self._hits += 1
            self._latency += (time.time() - start) * 1000
            return self._cache[key]
    
    def set(self, key: str, value: Any) -> None:
        """设置缓存"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                self._cache[key] = value
                self._timestamps[key] = time.time()
                
                # LRU淘汰
                while len(self._cache) > self.max_size:
                    oldest = next(iter(self._cache))
                    del self._cache[oldest]
                    del self._timestamps[oldest]
    
    def delete(self, key: str) -> bool:
        """删除缓存"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                del self._timestamps[key]
                return True
            return False
    
    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self._cache.clear()
            self._timestamps.clear()
    
    def get_stats(self) -> Tuple[int, int, float]:
        """获取统计信息"""
        with self._lock:
            return self._hits, self._misses, self._latency
    
    def invalidate_expired(self) -> int:
        """删除过期项"""
        count = 0
        current_time = time.time()
        
        with self._lock:
            expired_keys = [
                k for k, ts in self._timestamps.items()
                if current_time - ts > self.ttl
            ]
            for key in expired_keys:
                del self._cache[key]
                del self._timestamps[key]
                count += 1
        
        return count


class L2Cache:
    """L2 Redis分布式缓存"""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        ttl: int = 3600,
        timeout: int = 5
    ):
        self.host = host
        self.port = port
        self.db = db
        self.password = password
        self.ttl = ttl
        self.timeout = timeout
        
        self._client = None
        self._available = False
        self._lock = threading.Lock()
        
        self._hits = 0
        self._misses = 0
        self._latency = 0.0
        
        self._connect()
    
    def _connect(self) -> None:
        """连接Redis"""
        try:
            import redis
            self._client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                password=self.password,
                socket_timeout=self.timeout,
                socket_connect_timeout=self.timeout,
                decode_responses=True
            )
            # 测试连接
            self._client.ping()
            self._available = True
            logger.info(f"Redis连接成功: {self.host}:{self.port}")
        except ImportError:
            logger.warning("Redis模块未安装，L2缓存不可用")
            self._available = False
        except Exception as e:
            logger.warning(f"Redis连接失败: {e}，L2缓存降级")
            self._available = False
    
    def is_available(self) -> bool:
        """检查是否可用"""
        if not self._available or not self._client:
            return False
        
        try:
            self._client.ping()
            return True
        except:
            return False
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        if not self.is_available():
            self._misses += 1
            return None
        
        start = time.time()
        
        try:
            value = self._client.get(key)
            if value is None:
                self._misses += 1
                self._latency += (time.time() - start) * 1000
                return None
            
            self._hits += 1
            self._latency += (time.time() - start) * 1000
            return json.loads(value)
        except Exception as e:
            logger.warning(f"Redis get失败: {e}")
            self._misses += 1
            self._latency += (time.time() - start) * 1000
            return None
    
    def set(self, key: str, value: Any) -> bool:
        """设置缓存"""
        if not self.is_available():
            return False
        
        start = time.time()
        
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            self._client.setex(key, self.ttl, serialized)
            self._latency += (time.time() - start) * 1000
            return True
        except Exception as e:
            logger.warning(f"Redis set失败: {e}")
            self._latency += (time.time() - start) * 1000
            return False
    
    def delete(self, key: str) -> bool:
        """删除缓存"""
        if not self.is_available():
            return False
        
        try:
            self._client.delete(key)
            return True
        except Exception as e:
            logger.warning(f"Redis delete失败: {e}")
            return False
    
    def clear(self) -> bool:
        """清空缓存"""
        if not self.is_available():
            return False
        
        try:
            self._client.flushdb()
            return True
        except Exception as e:
            logger.warning(f"Redis clear失败: {e}")
            return False
    
    def get_stats(self) -> Tuple[int, int, float]:
        """获取统计信息"""
        with self._lock:
            hits, misses, latency = self._hits, self._misses, self._latency
            self._hits, self._misses, self._latency = 0, 0, 0.0
            return hits, misses, latency


class L3Cache:
    """L3磁盘持久化缓存"""
    
    def __init__(
        self,
        cache_dir: str = "./data/cache",
        max_size_mb: int = 500,
        ttl: int = 86400
    ):
        self.cache_dir = Path(cache_dir)
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.ttl = ttl
        
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._latency = 0.0
        
        # 确保目录存在
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 清理过期文件
        self._cleanup_expired()
    
    def _get_file_path(self, key: str) -> Path:
        """获取缓存文件路径"""
        # 使用哈希避免文件名过长
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"
    
    def _cleanup_expired(self) -> int:
        """清理过期文件"""
        count = 0
        current_time = time.time()
        
        for cache_file in self.cache_dir.glob("*.cache"):
            try:
                mtime = cache_file.stat().st_mtime
                if current_time - mtime > self.ttl:
                    cache_file.unlink()
                    count += 1
            except Exception:
                pass
        
        if count > 0:
            logger.info(f"清理了 {count} 个过期缓存文件")
        
        return count
    
    def _cleanup_by_size(self) -> None:
        """按大小清理（LRU）"""
        total_size = sum(f.stat().st_size for f in self.cache_dir.glob("*.cache"))
        
        if total_size > self.max_size_bytes:
            # 按修改时间排序，删除最旧的
            files = sorted(
                self.cache_dir.glob("*.cache"),
                key=lambda f: f.stat().st_mtime
            )
            
            for f in files:
                if total_size <= self.max_size_bytes * 0.8:  # 清理到80%
                    break
                try:
                    total_size -= f.stat().st_size
                    f.unlink()
                except Exception:
                    pass
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        start = time.time()
        file_path = self._get_file_path(key)
        
        if not file_path.exists():
            self._misses += 1
            self._latency += (time.time() - start) * 1000
            return None
        
        try:
            # 检查TTL
            mtime = file_path.stat().st_mtime
            if time.time() - mtime > self.ttl:
                file_path.unlink()
                self._misses += 1
                self._latency += (time.time() - start) * 1000
                return None
            
            # 读取并更新mtime
            with open(file_path, 'r', encoding='utf-8') as f:
                value = json.load(f)
            
            # 更新访问时间
            file_path.touch()
            
            self._hits += 1
            self._latency += (time.time() - start) * 1000
            return value
        except Exception as e:
            logger.warning(f"L3缓存读取失败: {e}")
            self._misses += 1
            self._latency += (time.time() - start) * 1000
            return None
    
    def set(self, key: str, value: Any) -> bool:
        """设置缓存"""
        start = time.time()
        file_path = self._get_file_path(key)
        
        try:
            serialized = json.dumps(value, ensure_ascii=False, indent=2)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(serialized)
            
            self._latency += (time.time() - start) * 1000
            return True
        except Exception as e:
            logger.warning(f"L3缓存写入失败: {e}")
            self._latency += (time.time() - start) * 1000
            return False
    
    def delete(self, key: str) -> bool:
        """删除缓存"""
        file_path = self._get_file_path(key)
        try:
            if file_path.exists():
                file_path.unlink()
                return True
            return False
        except Exception:
            return False
    
    def clear(self) -> bool:
        """清空缓存"""
        try:
            for cache_file in self.cache_dir.glob("*.cache"):
                cache_file.unlink()
            return True
        except Exception:
            return False
    
    def get_stats(self) -> Tuple[int, int, float]:
        """获取统计信息"""
        with self._lock:
            hits, misses, latency = self._hits, self._misses, self._latency
            self._hits, self._misses, self._latency = 0, 0, 0.0
            return hits, misses, latency


class MultiLevelCache:
    """多级缓存管理器"""
    
    def __init__(self, config: CacheConfig):
        self.config = config
        self.stats = CacheStats()
        
        # 初始化各层缓存
        self._l1: Optional[L1Cache] = None
        self._l2: Optional[L2Cache] = None
        self._l3: Optional[L3Cache] = None
        
        self._lock = threading.RLock()
        
        if config.enabled:
            self._init_caches()
    
    def _init_caches(self) -> None:
        """初始化缓存层"""
        # L1内存缓存
        if self.config.l1_enabled:
            self._l1 = L1Cache(
                max_size=self.config.l1_max_size,
                ttl=self.config.l1_ttl
            )
            logger.info(f"L1缓存初始化: max_size={self.config.l1_max_size}, ttl={self.config.l1_ttl}s")
        
        # L2 Redis缓存
        if self.config.l2_enabled:
            self._l2 = L2Cache(
                host=self.config.l2_host,
                port=self.config.l2_port,
                db=self.config.l2_db,
                password=self.config.l2_password,
                ttl=self.config.l2_ttl,
                timeout=self.config.l2_timeout
            )
            if self._l2.is_available():
                logger.info(f"L2缓存初始化: {self.config.l2_host}:{self.config.l2_port}")
            else:
                logger.warning("L2缓存不可用，将只使用L1/L3缓存")
        
        # L3磁盘缓存
        if self.config.l3_enabled:
            self._l3 = L3Cache(
                cache_dir=self.config.l3_cache_dir,
                max_size_mb=self.config.l3_max_size_mb,
                ttl=self.config.l3_ttl
            )
            logger.info(f"L3缓存初始化: dir={self.config.l3_cache_dir}, max={self.config.l3_max_size_mb}MB")
    
    @staticmethod
    def generate_cache_key(
        query: str,
        domain: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """生成缓存键"""
        key_parts = [query]
        
        if domain:
            key_parts.append(f"domain:{domain}")
        
        if filters:
            # 排序确保一致性
            sorted_filters = sorted(filters.items())
            key_parts.append(f"filters:{json.dumps(sorted_filters, sort_keys=True)}")
        
        # 添加其他参数
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}:{v}")
        
        key_str = "|".join(key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()[:32]
    
    def get(self, key: str) -> Tuple[Optional[Any], str]:
        """
        获取缓存值
        返回: (value, hit_level) 其中hit_level为命中层级
        """
        if not self.config.enabled:
            return None, "disabled"
        
        self.stats.total_requests += 1
        
        # L1 -> L2 -> L3 顺序查找
        if self._l1:
            value = self._l1.get(key)
            if value is not None:
                self.stats.l1_hits += 1
                logger.debug(f"缓存命中 L1: {key[:16]}...")
                return value, "l1"
        
        if self._l2:
            value = self._l2.get(key)
            if value is not None:
                self.stats.l2_hits += 1
                # 升级到L1
                if self._l1:
                    self._l1.set(key, value)
                logger.debug(f"缓存命中 L2: {key[:16]}...")
                return value, "l2"
        
        if self._l3:
            value = self._l3.get(key)
            if value is not None:
                self.stats.l3_hits += 1
                # 升级到L1
                if self._l1:
                    self._l1.set(key, value)
                logger.debug(f"缓存命中 L3: {key[:16]}...")
                return value, "l3"
        
        return None, "miss"
    
    def set(self, key: str, value: Any) -> bool:
        """设置缓存"""
        if not self.config.enabled:
            return False
        
        success = True
        
        # 同时写入各层
        if self._l1:
            self._l1.set(key, value)
        
        if self._l2:
            if not self._l2.set(key, value):
                success = False
        
        if self._l3:
            if not self._l3.set(key, value):
                success = False
        
        return success
    
    def delete(self, key: str) -> bool:
        """删除缓存"""
        success = True
        
        if self._l1:
            self._l1.delete(key)
        
        if self._l2:
            if not self._l2.delete(key):
                success = False
        
        if self._l3:
            if not self._l3.delete(key):
                success = False
        
        return success
    
    def clear(self, level: str = "all") -> bool:
        """
        清空缓存
        level: "all", "l1", "l2", "l3"
        """
        if level == "all":
            success = True
            if self._l1:
                self._l1.clear()
            if self._l2:
                if not self._l2.clear():
                    success = False
            if self._l3:
                if not self._l3.clear():
                    success = False
            return success
        elif level == "l1" and self._l1:
            self._l1.clear()
            return True
        elif level == "l2" and self._l2:
            return self._l2.clear()
        elif level == "l3" and self._l3:
            return self._l3.clear()
        
        return False
    
    def invalidate_by_pattern(self, pattern: str) -> int:
        """
        按模式失效缓存
        注意：这是一个近似操作，L2/L3可能无法精确匹配
        """
        count = 0
        
        if self._l1:
            count += self._l1.clear()
        
        # Redis支持SCAN，可按模式删除
        if self._l2 and self._l2.is_available():
            try:
                for key in self._l2._client.scan_iter(match=pattern):
                    self._l2._client.delete(key)
                    count += 1
            except Exception:
                pass
        
        return count
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        stats = self.stats.to_dict()
        
        # 收集各层统计
        if self._l1:
            hits, misses, latency = self._l1.get_stats()
            stats["l1"]["hits"] = hits
            stats["l1"]["misses"] = misses
            stats["l1"]["latency_ms"] = f"{latency:.2f}"
            if hits + misses > 0:
                stats["l1"]["hit_rate"] = f"{hits/(hits+misses):.2%}"
        
        if self._l2:
            hits, misses, latency = self._l2.get_stats()
            stats["l2"]["hits"] = hits
            stats["l2"]["misses"] = misses
            stats["l2"]["latency_ms"] = f"{latency:.2f}"
            if hits + misses > 0:
                stats["l2"]["hit_rate"] = f"{hits/(hits+misses):.2%}"
        
        if self._l3:
            hits, misses, latency = self._l3.get_stats()
            stats["l3"]["hits"] = hits
            stats["l3"]["misses"] = misses
            stats["l3"]["latency_ms"] = f"{latency:.2f}"
        
        return stats
    
    def get_or_compute(
        self,
        key: str,
        compute_fn,
        ttl: Optional[int] = None
    ) -> Any:
        """
        获取缓存或计算
        这是一个便捷方法，封装了get/set逻辑
        """
        # 尝试获取缓存
        value, hit_level = self.get(key)
        
        if value is not None:
            logger.info(f"缓存命中 ({hit_level}): {key[:16]}...")
            return value
        
        # 计算
        logger.info(f"缓存未命中，计算中: {key[:16]}...")
        value = compute_fn()
        
        # 写入缓存
        self.set(key, value)
        
        return value
