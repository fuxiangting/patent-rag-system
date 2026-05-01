"""
Prometheus导出器使用示例

演示如何在FastAPI应用中集成Prometheus指标导出器。
"""

from src.monitoring.prometheus_exporter import (
    PrometheusExporter, MetricsCollector,
    CounterMetric, GaugeMetric, HistogramMetric
)
from fastapi import FastAPI


# ================================
# 示例：自定义指标收集器
# ================================

class SystemMetricsCollector(MetricsCollector):
    """系统指标收集器示例"""
    
    def __init__(self):
        # HTTP请求计数器
        self.http_requests = CounterMetric(
            name="http_requests_total",
            help_text="Total HTTP requests",
            value=123,
            labels={"method": "GET", "endpoint": "/health", "status": "200"}
        )
        
        # HTTP请求延迟直方图
        self.http_duration = HistogramMetric(
            name="http_request_duration_seconds",
            help_text="Request duration",
            buckets={"0.1": 100, "0.5": 150, "1.0": 180},
            sum=45.6,
            count=200
        )
        
        # 索引大小仪表
        self.index_size = GaugeMetric(
            name="index_size_bytes",
            help_text="Vector index size",
            value=1234567
        )
    
    def get_counters(self):
        return [self.http_requests]
    
    def get_gauges(self):
        return [self.index_size]
    
    def get_histograms(self):
        return [self.http_duration]


# ================================
# FastAPI集成示例
# ================================

def create_monitored_app():
    """创建带监控的FastAPI应用"""
    app = FastAPI()
    
    # 创建指标收集器和导出器
    collector = SystemMetricsCollector()
    exporter = PrometheusExporter(collector)
    
    # 注册/metrics端点
    exporter.setup_endpoint(app)
    
    # 示例路由
    @app.get("/health")
    async def health():
        return {"status": "ok"}
    
    return app


# ================================
# 直接使用示例
# ================================

if __name__ == "__main__":
    collector = SystemMetricsCollector()
    exporter = PrometheusExporter(collector)
    
    print("=== Prometheus Metrics ===")
    print(exporter.export())
