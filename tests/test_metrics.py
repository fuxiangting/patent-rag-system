"""
监控模块单元测试
测试指标收集器和Prometheus导出器的功能
"""
import pytest
import time
import threading
from unittest.mock import MagicMock

# 导入被测模块
import sys
sys.path.insert(0, './用户上传/patent-rag-system-v3/src')
from src.monitoring.metrics import MetricsCollector
from src.monitoring.prometheus_exporter import (
    PrometheusExporter,
    CounterMetric,
    GaugeMetric,
    HistogramMetric,
)


class TestMetricsCollector:
    """测试指标收集器"""

    def setup_method(self):
        """每个测试前创建新的收集器实例"""
        self.collector = MetricsCollector()

    def test_record_request(self):
        """测试请求记录"""
        # 记录正常请求
        self.collector.record_request("/api/search", "GET", 200)
        self.collector.record_request("/api/search", "GET", 200)
        self.collector.record_request("/api/search", "GET", 404)
        self.collector.record_request("/api/search", "POST", 500)
        
        stats = self.collector.get_stats()
        assert stats["core"]["total_requests"] == 4
        assert stats["core"]["error_count"] == 2  # 404 + 500
        assert stats["core"]["error_rate"] == 0.5

    def test_record_latency(self):
        """测试延迟记录"""
        # 记录多个延迟值
        latencies = [10.5, 25.3, 50.8, 100.2, 200.5]
        for lat in latencies:
            self.collector.record_latency("/api/search", lat)
        
        percentiles = self.collector.get_percentiles("/api/search")
        
        # 验证统计值存在
        assert "p50" in percentiles
        assert "p95" in percentiles
        assert "p99" in percentiles
        assert "avg" in percentiles
        
        # 验证数值合理性（排序后第3个元素约50.8）
        assert percentiles["p50"] >= 50.0
        assert percentiles["avg"] >= 50.0

    def test_get_percentiles(self):
        """测试P50/P95/P99计算"""
        # 生成100个递增的延迟值
        latencies = list(range(1, 101))
        for lat in latencies:
            self.collector.record_latency("/test", lat)
        
        percentiles = self.collector.get_percentiles("/test")
        
        # P50应该接近50
        assert 45 <= percentiles["p50"] <= 55
        # P95应该接近95
        assert 90 <= percentiles["p95"] <= 99
        # P99应该接近99
        assert 95 <= percentiles["p99"] <= 100
        # 平均值应该接近50.5
        assert 48 <= percentiles["avg"] <= 53

    def test_thread_safety(self):
        """测试线程安全"""
        errors = []
        
        def record_operations():
            try:
                for _ in range(100):
                    self.collector.record_request("/api/test", "GET", 200)
                    self.collector.record_latency("/api/test", 50.0)
                    self.collector.increment_connection()
                    self.collector.decrement_connection()
            except Exception as e:
                errors.append(e)
        
        # 启动10个并发线程
        threads = []
        for _ in range(10):
            t = threading.Thread(target=record_operations)
            threads.append(t)
            t.start()
        
        for t in threads:
            t.join()
        
        # 不应有错误
        assert len(errors) == 0
        
        # 验证数据一致性
        stats = self.collector.get_stats()
        assert stats["core"]["total_requests"] == 1000

    def test_get_stats(self):
        """测试统计信息获取"""
        # 记录一些指标
        self.collector.record_request("/api/search", "GET", 200)
        self.collector.record_request("/api/search", "GET", 500)
        self.collector.record_latency("/api/search", 100.0)
        self.collector.record_search_request(50.0)
        self.collector.increment_connection()
        
        stats = self.collector.get_stats()
        
        # 验证核心指标
        assert "core" in stats
        assert stats["core"]["total_requests"] == 2
        assert stats["core"]["error_count"] == 1
        assert stats["core"]["active_connections"] == 1
        
        # 验证业务指标
        assert "business" in stats
        assert stats["business"]["search_requests"] == 1
        assert stats["business"]["avg_search_latency_ms"] == 50.0
        
        # 验证时间戳
        assert "timestamp" in stats

    def test_record_search_request(self):
        """测试搜索请求记录"""
        self.collector.record_search_request(25.5)
        self.collector.record_search_request(30.2)
        self.collector.record_search_request(40.1)
        
        stats = self.collector.get_stats()
        assert stats["business"]["search_requests"] == 3
        assert stats["business"]["avg_search_latency_ms"] == pytest.approx(31.93, rel=0.1)

    def test_record_error(self):
        """测试错误记录"""
        self.collector.record_error("/api/fail", "Connection timeout")
        self.collector.record_error("/api/fail", "Invalid parameter")
        
        errors = self.collector.get_recent_errors(limit=10)
        assert len(errors) == 2
        assert errors[0]["endpoint"] == "/api/fail"
        assert errors[0]["error"] == "Connection timeout"

    def test_active_connections(self):
        """测试活跃连接数"""
        assert self.collector.active_connections == 0
        
        self.collector.increment_connection()
        self.collector.increment_connection()
        assert self.collector.active_connections == 2
        
        self.collector.decrement_connection()
        assert self.collector.active_connections == 1
        
        # 不能减到负数
        self.collector.decrement_connection()
        self.collector.decrement_connection()
        assert self.collector.active_connections == 0


class TestPrometheusExporter:
    """测试Prometheus导出器"""

    def test_export_counter(self):
        """测试Counter导出"""
        # 创建模拟的收集器
        class MockCollector:
            def get_counters(self):
                return [
                    CounterMetric(
                        name="http_requests_total",
                        help_text="Total HTTP requests",
                        value=100.0,
                        labels={"method": "GET", "endpoint": "/api"}
                    )
                ]
            def get_gauges(self): return []
            def get_histograms(self): return []
        
        exporter = PrometheusExporter(MockCollector())
        output = exporter.export()
        
        # 验证格式
        assert "# HELP http_requests_total" in output
        assert "# TYPE http_requests_total counter" in output
        assert 'http_requests_total{method="GET",endpoint="/api"} 100.0' in output

    def test_export_gauge(self):
        """测试Gauge导出"""
        class MockCollector:
            def get_counters(self): return []
            def get_gauges(self):
                return [
                    GaugeMetric(
                        name="active_connections",
                        help_text="Active connections",
                        value=42.0,
                        labels={"service": "api"}
                    )
                ]
            def get_histograms(self): return []
        
        exporter = PrometheusExporter(MockCollector())
        output = exporter.export()
        
        assert "# HELP active_connections" in output
        assert "# TYPE active_connections gauge" in output
        assert 'active_connections{service="api"} 42.0' in output

    def test_export_histogram(self):
        """测试Histogram导出"""
        class MockCollector:
            def get_counters(self): return []
            def get_gauges(self): return []
            def get_histograms(self):
                return [
                    HistogramMetric(
                        name="request_latency_ms",
                        help_text="Request latency in milliseconds",
                        buckets={"0.005": 0, "0.01": 0, "0.025": 5, "0.05": 10, "0.1": 20, "+Inf": 50},
                        sum=1250.0,
                        count=50,
                        labels={"endpoint": "/api"}
                    )
                ]
        
        exporter = PrometheusExporter(MockCollector())
        output = exporter.export()
        
        assert "# HELP request_latency_ms" in output
        assert "# TYPE request_latency_ms histogram" in output
        assert 'request_latency_ms_bucket{endpoint="/api",le="+Inf"} 50' in output
        assert 'request_latency_ms_sum{endpoint="/api"} 1250.0' in output
        assert 'request_latency_ms_count{endpoint="/api"} 50' in output

    def test_format_compliance(self):
        """测试Prometheus格式合规"""
        class MockCollector:
            def get_counters(self):
                return [
                    CounterMetric(
                        name="test_counter",
                        help_text="Test help text",
                        value=123.0,
                        labels={}
                    )
                ]
            def get_gauges(self): return []
            def get_histograms(self): return []
        
        exporter = PrometheusExporter(MockCollector())
        output = exporter.export()
        
        # 验证 HELP 注释格式
        assert output.startswith("# HELP ")
        assert "test_counter" in output.split("\n")[0]
        
        # 验证 TYPE 注释格式
        lines = output.split("\n")
        type_line = [l for l in lines if l.startswith("# TYPE")][0]
        assert type_line.endswith("counter")
        
        # 验证指标行格式: name{labels} value
        metric_line = [l for l in lines if not l.startswith("#")][0]
        assert "test_counter" in metric_line
        assert metric_line.endswith("123.0")

    def test_label_escaping(self):
        """测试标签值转义"""
        class MockCollector:
            def get_counters(self):
                return [
                    CounterMetric(
                        name="test_with_quote",
                        help_text="Test",
                        value=1.0,
                        labels={"path": '/api/v1" && rm -rf /'}
                    )
                ]
            def get_gauges(self): return []
            def get_histograms(self): return []
        
        exporter = PrometheusExporter(MockCollector())
        output = exporter.export()
        
        # 验证特殊字符被转义
        assert '\\"' in output or '"' not in output.split("\n")[-1]

    def test_empty_metrics(self):
        """测试空指标列表"""
        class EmptyCollector:
            def get_counters(self): return []
            def get_gauges(self): return []
            def get_histograms(self): return []
        
        exporter = PrometheusExporter(EmptyCollector())
        output = exporter.export()
        
        assert output == "" or output.endswith("\n")

    def test_multiple_metrics(self):
        """测试多指标导出"""
        class MixedCollector:
            def get_counters(self):
                return [
                    CounterMetric(name="counter_a", help_text="A", value=1.0),
                    CounterMetric(name="counter_b", help_text="B", value=2.0),
                ]
            def get_gauges(self):
                return [
                    GaugeMetric(name="gauge_c", help_text="C", value=3.0),
                ]
            def get_histograms(self):
                return [
                    HistogramMetric(
                        name="histogram_d", help_text="D",
                        buckets={"+Inf": 10}, sum=100.0, count=10
                    )
                ]
        
        exporter = PrometheusExporter(MixedCollector())
        output = exporter.export()
        
        assert "counter_a" in output
        assert "counter_b" in output
        assert "gauge_c" in output
        assert "histogram_d" in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
