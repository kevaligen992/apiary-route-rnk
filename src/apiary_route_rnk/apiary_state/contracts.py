"""SQLite 检查点存储与幂等并发控制契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass


class StateConflictError(RuntimeError):
    """乐观锁版本号不匹配时抛出的并发冲突异常。"""


class IdempotencyConflictError(ValueError):
    """同一 batch_id 携带不同负载摘要重复提交时抛出的冲突异常。"""


class RetractedBatchError(IdempotencyConflictError):
    """重发已随分片撤回、已失去数据依据的批次时抛出的冲突异常。"""


class ShardNotFoundError(KeyError):
    """尝试撤回不存在或已撤回的片区分片时抛出的异常。"""


@dataclass(frozen=True)
class RuleVersionRecord:
    """持久化的放蜂规则代次元数据。"""

    rule_epoch: str
    description: str
    learning_rate: float
    l2_reg: float
    max_grad_norm: float
    initial_weights: tuple[float, ...]
    initial_bias: float
    created_at: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["initial_weights"] = list(self.initial_weights)
        return data


@dataclass(frozen=True)
class BatchReceipt:
    """批次幂等去重提交回执。"""

    batch_id: str
    rule_epoch: str
    payload_digest: str
    shard_ids: tuple[str, ...]
    active_count: int
    checkpoint_version: int
    status: str
    created_at: str
    idempotent_replay: bool = False
    commit_seq: int = 0

    @property
    def is_valid(self) -> bool:
        """回执对应的路线榜是否仍有数据依据（未被分片撤回）。"""
        return self.status == "COMMITTED"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["shard_ids"] = list(self.shard_ids)
        return data


@dataclass(frozen=True)
class CheckpointSnapshot:
    """精排权重检查点快照。"""

    checkpoint_version: int
    rule_epoch: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    total_weight_int: int
    parent_version: int | None
    shard_manifest: tuple[str, ...]
    note: str
    created_at: str
    valid: bool = True

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["total_weight_int"] = str(self.total_weight_int)
        data["shard_manifest"] = list(self.shard_manifest)
        return data


@dataclass(frozen=True)
class RetractionResult:
    """迟到或污染片区分片撤回与确定性回滚结果。"""

    shard_id: str
    rule_epoch: str
    retracted_batches: tuple[str, ...]
    remaining_active_shards: tuple[str, ...]
    new_checkpoint: CheckpointSnapshot
    replayed_batches: tuple[str, ...] = ()
    invalidated_checkpoint_versions: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        ck = self.new_checkpoint
        return {
            "shard_id": self.shard_id,
            "rule_epoch": self.rule_epoch,
            "retracted_batches": list(self.retracted_batches),
            "remaining_active_shards": list(self.remaining_active_shards),
            "new_checkpoint_version": ck.checkpoint_version,
            "weights": list(ck.weights),
            "bias": ck.bias,
            "step_count": ck.step_count,
            "replayed_batches": list(self.replayed_batches),
            "invalidated_checkpoint_versions": list(self.invalidated_checkpoint_versions),
        }
