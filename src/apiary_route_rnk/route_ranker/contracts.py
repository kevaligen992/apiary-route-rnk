"""转场放蜂点位精排模型与微批梯度累积契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..nectar_norm.contracts import FEATURE_NAMES


class EpochMismatchError(ValueError):
    """跨规则代次混用候选批次或梯度时抛出的强隔离异常。"""


@dataclass(frozen=True)
class RankerRuleConfig:
    """绑定规则代次的精排模型超参与初始权重定义。"""

    rule_epoch: str = "2026-spring-v1"
    learning_rate: float = 0.045
    l2_reg: float = 0.012
    max_grad_norm: float = 2.5
    initial_weights: tuple[float, ...] = (0.42, 0.24, 0.18, -0.31, -0.16, 0.14)
    initial_bias: float = 0.05
    description: str = "春季蜜源转场默认精排规则"

    def __post_init__(self) -> None:
        if len(self.initial_weights) != len(FEATURE_NAMES):
            raise ValueError(f"initial_weights 维度必须等于 {len(FEATURE_NAMES)}")
        if self.learning_rate <= 0.0 or self.l2_reg < 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("精排超参必须满足 lr>0, l2_reg>=0, max_grad_norm>0")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["initial_weights"] = list(self.initial_weights)
        return data


@dataclass(frozen=True)
class RankerWeights:
    """精排模型当前权重状态。"""

    rule_epoch: str
    weights: tuple[float, ...]
    bias: float
    step_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {"rule_epoch": self.rule_epoch, "weights": list(self.weights), "bias": self.bias, "step_count": self.step_count}


@dataclass(frozen=True)
class ShardGradientDelta:
    """单分片在当前规则代次下的定点整数梯度增量。"""

    shard_id: str
    rule_epoch: str
    grad_sums_int: tuple[int, ...]
    bias_grad_int: int
    weight_sum_int: int
    active_count: int


@dataclass(frozen=True)
class GradientAccumState:
    """微批梯度精确整数累积缓冲区快照。"""

    rule_epoch: str
    grad_sums_int: tuple[int, ...]
    bias_grad_int: int
    weight_sum_int: int
    active_count: int
    micro_batch_count: int
    per_shard: dict[str, ShardGradientDelta] = field(default_factory=dict)

    @classmethod
    def empty(cls, rule_epoch: str, dimension: int = len(FEATURE_NAMES)) -> "GradientAccumState":
        return cls(rule_epoch, (0,) * dimension, 0, 0, 0, 0, {})


@dataclass(frozen=True)
class RankedRouteItem:
    """确定性精排输出的单个候选放蜂点位结果。"""

    rank: int
    site_code: str
    shard_id: str
    flora_code: str
    score: float
    raw_logit: float
    effective_weight: float
    status: str
    rare_protected: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RankBatchOutput:
    """微批步进并重排后的完整输出包。"""

    rule_epoch: str
    weights: RankerWeights
    ranked_items: tuple[RankedRouteItem, ...]
    applied_grad_norm: float
    clipped: bool
    active_count: int
    shard_deltas: tuple[ShardGradientDelta, ...]
