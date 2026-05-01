"""
API监控指标收集模块
提供系统运行时指标采集能力，包括核心性能指标、业务指标和FastAPI中间件集成
"""

import time
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware


@dataclass
class BusinessMetrics:
    """业务指标数据"""
    search_requests: int = 0
    search_latencies: List[float] = field(default_factory=list)
    ingested_documents: int = 0
    vector_index_size: int = 0


class MetricsCollector:
    """指标收集器（线程安全），负责收集和聚合系统运行时指标"""
    
    def __init__(self) -> None:
        self._lock = threading.RLock()
        # 核心指标
        self.request_count: Dict[tuple, int] = defaultdict(int)  # {(endpoint, method, status): count}
        self.response_times: Dict[str, List[float]] = defaultdict(list)  # {endpoint: [latencies]}
        self.errors: List[tuple] = []  # [(timestamp, endpoint, error_info)]
        self.active_connections: int = 0
        # 业务指标
        self.business = BusinessMetrics()
        self._window_start = datetime.now()
    
    def record_request(self, endpoint: str, method: str, status: int) -> None:
        """记录HTTP请求"""
        with self._lock:
            self.request_count[(endpoint, method, status)] += 1
            if status >= 400:
                self.errors.append((datetime.now(), endpoint, f"HTTP {status}"))
                if len(self.errors) > 1000:
                    self.errors = self.errors[-500:]
    
    def record_latency(self, endpoint: str, latency_ms: float) -> None:
        """记录响应延迟"""
        with self._lock:
            self.response_times[endpoint].append(latency_ms)
            if len(self.response_times[endpoint]) > 10000:
                self.response_times[endpoint] = self.response_times[endpoint][-5000:]
    
    def record_error(self, endpoint: str, error_info: str) -> None:
        """记录错误信息"""
        with self._lock:
            self.errors.append((datetime.now(), endpoint, error_info))
            if len(self.errors) > 1000:
                self.errors = self.errors[-500:]
    
    def increment_connection(self) -> None:
        """增加活跃连接数"""
        with self._lock:
            self.active_connections += 1
    
    def decrement_connection(self) -> None:
        """减少活跃连接数"""
        with self._lock:
            self.active_connections = max(0, self.active_connections - 1)
    
    def record_search_request(self, latency_ms: float) -> None:
        """记录检索请求"""
        with self._lock:
            self.business.search_requests += 1
            self.business.search_latencies.append(latency_ms)
            if len(self.business.search_latencies) > 5000:
                self.business.search_latencies = self.business.search_latencies[-2500:]
    
    def record_ingested_documents(self, count: int) -> None:
        """记录导入文档数"""
        with self._lock:
            self.business.ingested_documents += count
    
    def update_vector_index_size(self, size: int) -> None:
        """更新向量索引大小"""
        with self._lock:
            self.business.vector_index_size = size
    
    def get_stats(self) -> Dict[str, Any]:
        """获取完整统计信息"""
        with self._lock:
            total_requests = sum(self.request_count.values())
            error_count = sum(count for (ep, m, s), count in self.request_count.items() if s >= 400)
            return {
                "core": {
                    "total_requests": total_requests,
                    "error_count": error_count,
                    "error_rate": error_count / total_requests if total_requests > 0 else 0.0,
                    "active_connections": self.active_connections,
                },
                "business": {
                    "search_requests": self.business.search_requests,
                    "avg_search_latency_ms": self._avg(self.business.search_latencies),
                    "ingested_documents": self.business.ingested_documents,
                    "vector_index_size": self.business.vector_index_size,
                },
                "timestamp": datetime.now().isoformat(),
            }
    
    def get_percentiles(self, endpoint: Optional[str] = None) -> Dict[str, Any]:
        """获取延迟百分位数（P50/P95/P99）"""
        with self._lock:
            if endpoint:
                latencies = self.response_times.get(endpoint, [])
            else:
                latencies = [l for ls in self.response_times.values() for l in ls]
            
            if not latencies:
                return {"p50": 0, "p95": 0, "p99": 0}
            
            sorted_lat = sorted(latencies)
            n = len(sorted_lat)
            return {
                "p50": sorted_lat[int(n * 0.50)] if n > 0 else 0,
                "p95": sorted_lat[min(int(n * 0.95), n - 1)] if n > 0 else 0,
                "p99": sorted_lat[min(int(n * 0.99), n - 1)] if n > 0 else 0,
                "avg": sum(sorted_lat) / n if n > 0 else 0,
            }
    
    def get_recent_errors(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取最近的错误记录"""
        with self._lock:
            return [
                {"timestamp": ts.isoformat(), "endpoint": ep, "error": err}
                for ts, ep, err in reversed(self.errors[-limit:])
            ]
    
    @staticmethod
    def _avg(values: List[float]) -> float:
        """计算平均值"""
        return sum(values) / len(values) if values else 0.0


# 全局单例
metrics_collector = MetricsCollector()


class MetricsMiddleware(BaseHTTPMiddleware):
    """指标收集中间件，自动记录所有HTTP请求的性能指标"""
    
    async def dispatch(self, request: Request, call_next):
        """中间件处理函数"""
        if request.url.path == "/metrics":  # 跳过指标端点
            return await call_next(request)
        
        metrics_collector.increment_connection()
        start_time = time.time()
        endpoint, method = request.url.path, request.method
        
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as e:
            status = 500
            metrics_collector.record_error(endpoint, str(e))
            raise
        finally:
            latency_ms = (time.time() - start_time) * 1000
            metrics_collector.record_request(endpoint, method, status)
            metrics_collector.record_latency(endpoint, latency_ms)
            metrics_collector.decrement_connection()
        
        return response


def get_metrics_collector() -> MetricsCollector:
    """获取全局指标收集器实例"""
    return metrics_collector
