"""排序对账、五态等价校验与性能基准契约定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrderComparison:
    """批前/批后候选放蜂点位排序一致性与评分残差对账结果。"""

    total_compared: int
    exact_order_match: bool
    pairwise_concordance: float
    top_k_overlap: float
    max_score_diff: float
    mean_score_diff: float
    rank_shifts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_compared": self.total_compared,
            "exact_order_match": self.exact_order_match,
            "pairwise_concordance": round(self.pairwise_concordance, 6),
            "top_k_overlap": round(self.top_k_overlap, 6),
            "max_score_diff": round(self.max_score_diff, 12),
            "mean_score_diff": round(self.mean_score_diff, 12),
            "rank_shifts": dict(self.rank_shifts),
        }


@dataclass(frozen=True)
class TopologyOutcome:
    """单一归约与累积拓扑（单条/微批/合批/乱序/分片）的输出摘要。"""

    topology: str
    weights: tuple[float, ...]
    bias: float
    ordered_sites: tuple[str, ...]
    ordered_scores: tuple[float, ...]
    active_count: int
    total_weight: float

    def to_dict(self) -> dict[str, object]:
        return {
            "topology": self.topology,
            "weights": [round(v, 12) for v in self.weights],
            "bias": round(self.bias, 12),
            "top_sites": list(self.ordered_sites[:5]),
            "active_count": self.active_count,
            "total_weight": round(self.total_weight, 9),
        }


@dataclass(frozen=True)
class FiveWayParityReport:
    """五态（单条/微批/合批/乱序/分片）等价对拍验收报告。"""

    rule_epoch: str
    passed: bool
    max_weight_diff: float
    max_bias_diff: float
    max_score_diff: float
    order_identical: bool
    moment_identical: bool
    reference_topology: str
    topologies: tuple[TopologyOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_epoch": self.rule_epoch,
            "passed": self.passed,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_score_diff": self.max_score_diff,
            "order_identical": self.order_identical,
            "moment_identical": self.moment_identical,
            "reference_topology": self.reference_topology,
            "topologies": [item.to_dict() for item in self.topologies],
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """O(N) 吞吐、P95 延迟与 tracemalloc 峰值内存基准指标。"""

    routes: int
    batch_size: int
    micro_batches: int
    elapsed_ms: float
    throughput_routes_per_sec: float
    p95_ms: float
    peak_kb: float
    linear_scale_ratio: float
    parity_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "routes": self.routes,
            "batch_size": self.batch_size,
            "micro_batches": self.micro_batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_routes_per_sec": round(self.throughput_routes_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "linear_scale_ratio": round(self.linear_scale_ratio, 3),
            "parity_ok": self.parity_ok,
        }
