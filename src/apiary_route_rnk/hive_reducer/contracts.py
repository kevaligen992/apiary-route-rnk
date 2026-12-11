"""确定性片区归约与定点整数累加契约定义。"""

from __future__ import annotations

from dataclasses import dataclass

WEIGHT_SCALE: int = 10**9
VALUE_SCALE: int = 10**15


@dataclass(frozen=True)
class AnchorMomentState:
    """基于整数锚点平移的加权一阶/二阶中心矩精确累加状态。"""

    count: int = 0
    weight_sum_int: int = 0
    anchor_int: int = 0
    sum_dx_int: int = 0
    sum_dx2_int: int = 0

    def is_empty(self) -> bool:
        return self.count == 0 or self.weight_sum_int == 0


@dataclass(frozen=True)
class MomentMetrics:
    """从整数锚点状态还原的精确统计量。"""

    mean: float
    variance: float
    stddev: float
    total_weight: float
    count: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean": self.mean,
            "variance": self.variance,
            "stddev": self.stddev,
            "total_weight": self.total_weight,
            "count": self.count,
        }


@dataclass(frozen=True)
class ScaledVectorAccum:
    """多维定点缩放（10^15）精确整数向量累加器与各维锚点矩状态。"""

    dimension: int
    count: int
    weight_sum_int: int
    scaled_sums_int: tuple[int, ...]
    moments: tuple[AnchorMomentState, ...]

    @classmethod
    def zero(cls, dimension: int) -> "ScaledVectorAccum":
        return cls(
            dimension=dimension,
            count=0,
            weight_sum_int=0,
            scaled_sums_int=(0,) * dimension,
            moments=tuple(AnchorMomentState() for _ in range(dimension)),
        )


@dataclass(frozen=True)
class ShardReductionSnapshot:
    """单分片或多分片合并后的确定性归约快照。"""

    rule_epoch: str
    shard_ids: tuple[str, ...]
    active_count: int
    skipped_count: int
    feature_accum: ScaledVectorAccum
    label_moment: AnchorMomentState

    def to_summary_dict(self, feature_metrics: tuple[MomentMetrics, ...], label_metrics: MomentMetrics) -> dict[str, object]:
        return {
            "rule_epoch": self.rule_epoch,
            "shard_ids": list(self.shard_ids),
            "active_count": self.active_count,
            "skipped_count": self.skipped_count,
            "feature_means": [m.mean for m in feature_metrics],
            "feature_variances": [m.variance for m in feature_metrics],
            "label_mean": label_metrics.mean,
            "label_variance": label_metrics.variance,
            "total_weight": label_metrics.total_weight,
        }
