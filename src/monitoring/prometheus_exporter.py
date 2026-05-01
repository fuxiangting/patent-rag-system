"""
Prometheus指标导出器 - 支持Counter、Gauge、Histogram三种核心指标类型
"""

from typing import Dict, List
from dataclasses import dataclass, field
from fastapi import FastAPI
from fastapi.responses import Response


@dataclass
class CounterMetric:
    """计数器指标 - 只增不减"""
    name: str
    help_text: str
    value: float = 0.0
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class GaugeMetric:
    """仪表盘指标 - 可增可减"""
    name: str
    help_text: str
    value: float = 0.0
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class HistogramMetric:
    """直方图指标 - 记录分布"""
    name: str
    help_text: str
    buckets: Dict[str, float] = field(default_factory=dict)  # le -> count
    sum: float = 0.0
    count: int = 0
    labels: Dict[str, str] = field(default_factory=dict)


class MetricsCollector:
    """指标收集器接口，子类实现具体指标收集逻辑"""
    def get_counters(self) -> List[CounterMetric]: return []
    def get_gauges(self) -> List[GaugeMetric]: return []
    def get_histograms(self) -> List[HistogramMetric]: return []


class PrometheusExporter:
    """Prometheus指标导出器"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.collector = metrics_collector
        self._content_type = "text/plain; version=0.0.4; charset=utf-8"
    
    def export(self) -> str:
        """导出Prometheus格式文本"""
        lines = []
        for m in self.collector.get_counters(): lines.extend(self._format_counter(m))
        for m in self.collector.get_gauges(): lines.extend(self._format_gauge(m))
        for m in self.collector.get_histograms(): lines.extend(self._format_histogram(m))
        return "\n".join(lines) + "\n"
    
    def _escape(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')
    
    def _labels(self, labels: Dict[str, str]) -> str:
        if not labels: return ""
        return "{" + ",".join(f'{k}="{self._escape(str(v))}"' for k, v in labels.items()) + "}"
    
    def _format_counter(self, m: CounterMetric) -> List[str]:
        ls = self._labels(m.labels)
        return [f"# HELP {m.name} {m.help_text}", f"# TYPE {m.name} counter", f"{m.name}{ls} {m.value}"]
    
    def _format_gauge(self, m: GaugeMetric) -> List[str]:
        ls = self._labels(m.labels)
        return [f"# HELP {m.name} {m.help_text}", f"# TYPE {m.name} gauge", f"{m.name}{ls} {m.value}"]
    
    def _format_histogram(self, m: HistogramMetric) -> List[str]:
        lines = [f"# HELP {m.name} {m.help_text}", f"# TYPE {m.name} histogram"]
        base, bls = m.labels.copy(), self._labels(m.labels)
        for le in sorted(m.buckets.keys(), key=lambda x: float('inf') if x == "+Inf" else float(x)):
            b = base.copy(); b["le"] = le
            lines.append(f"{m.name}_bucket{self._labels(b)} {m.buckets[le]}")
        lines.append(f"{m.name}_bucket{self._labels({**base, 'le': '+Inf'})} {m.count}")
        lines.append(f"{m.name}_sum{bls} {m.sum}")
        lines.append(f"{m.name}_count{bls} {m.count}")
        return lines
    
    def setup_endpoint(self, app: FastAPI) -> None:
        """在FastAPI上注册/metrics端点"""
        @app.get("/metrics", tags=["Monitoring"])
        async def metrics():
            return Response(content=self.export(), media_type=self._content_type)
