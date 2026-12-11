"""规则代次锁定精排打分、微批梯度精确累积与换版清零隔离服务。"""

from __future__ import annotations

from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Sequence

from ..hive_reducer.contracts import VALUE_SCALE, WEIGHT_SCALE
from ..hive_reducer.service import quantize_int
from ..nectar_norm.contracts import FEATURE_NAMES
from ..pesticide_gate.contracts import GatedFeatureRow
from .contracts import (
    EpochMismatchError,
    GradientAccumState,
    RankedRouteItem,
    RankerRuleConfig,
    RankerWeights,
    ShardGradientDelta,
)

_DEC_VALUE_SCALE = Decimal(VALUE_SCALE)
_SCORE_TIE_SCALE = 10**12


def default_ranker_config() -> RankerRuleConfig:
    return RankerRuleConfig()


def load_ranker_config(config_path: str | Path | None = None) -> RankerRuleConfig:
    """从 config/forage_limits.json 加载精排默认规则配置。"""
    if config_path is None or not Path(config_path).is_file():
        return default_ranker_config()
    sec = (json.loads(Path(config_path).read_text(encoding="utf-8")).get("ranker_defaults")) or {}
    raw_w = sec.get("initial_weights") or list(RankerRuleConfig().initial_weights)
    return RankerRuleConfig(
        rule_epoch=str(sec.get("rule_epoch", "2026-spring-v1")),
        learning_rate=float(sec.get("learning_rate", 0.045)),
        l2_reg=float(sec.get("l2_reg", 0.012)),
        max_grad_norm=float(sec.get("max_grad_norm", 2.5)),
        initial_weights=tuple(float(v) for v in raw_w),
        initial_bias=float(sec.get("initial_bias", 0.05)),
        description=str(sec.get("description", "配置文件加载的放蜂精排规则")),
    )


def stable_sigmoid(logit: float) -> float:
    """分枝数值稳定 Sigmoid，防止极端正负输入导致 exp 溢出。"""
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


class ApiaryRouteRanker:
    """规则代次锁定的转场放蜂点位精排与微批梯度累积器。"""

    def __init__(self, config: RankerRuleConfig | None = None, initial_state: RankerWeights | None = None) -> None:
        self._config = config or default_ranker_config()
        self._dim = len(FEATURE_NAMES)
        if initial_state is not None:
            if initial_state.rule_epoch != self._config.rule_epoch:
                raise EpochMismatchError(f"初始权重代次 {initial_state.rule_epoch} != {self._config.rule_epoch}")
            self._weights = initial_state
        else:
            self._weights = RankerWeights(self._config.rule_epoch, self._config.initial_weights, self._config.initial_bias, 0)
        self._accum = GradientAccumState.empty(self._config.rule_epoch, self._dim)

    @property
    def config(self) -> RankerRuleConfig:
        return self._config

    @property
    def weights(self) -> RankerWeights:
        return self._weights

    @property
    def pending_accum(self) -> GradientAccumState:
        return self._accum

    def restore_weights(self, state: RankerWeights, flush_pending: bool = True) -> None:
        """恢复指定检查点权重；默认清空未提交梯度以防跨状态漂移。"""
        if state.rule_epoch != self._config.rule_epoch:
            raise EpochMismatchError(f"恢复权重代次 {state.rule_epoch} != {self._config.rule_epoch}")
        self._weights = state
        if flush_pending:
            self._accum = GradientAccumState.empty(self._config.rule_epoch, self._dim)

    def switch_rule_epoch(self, new_config: RankerRuleConfig, reset_weights: bool = True) -> int:
        """切换放蜂规则代次并强制清零未提交微批梯度缓冲，返回被清理的待提交微批数。"""
        discarded = self._accum.micro_batch_count
        self._config = new_config
        if reset_weights:
            self._weights = RankerWeights(new_config.rule_epoch, new_config.initial_weights, new_config.initial_bias, 0)
        else:
            self._weights = RankerWeights(new_config.rule_epoch, self._weights.weights, self._weights.bias, self._weights.step_count)
        self._accum = GradientAccumState.empty(new_config.rule_epoch, self._dim)
        return discarded

    def _compute_sample_gradient(self, features: tuple[float, ...], label: float, base_w: RankerWeights) -> tuple[tuple[float, ...], float]:
        logit = base_w.bias + sum(w * x for w, x in zip(base_w.weights, features))
        err = stable_sigmoid(logit) - label
        return tuple(err * x for x in features), err

    def accumulate_micro_batch(self, items: Sequence[GatedFeatureRow]) -> GradientAccumState:
        """将微批内有效候选点位的梯度按 10^15 定点整数累加至当前代次缓冲区。"""
        epoch = self._weights.rule_epoch
        grad_sums = list(self._accum.grad_sums_int)
        bias_sum, weight_sum, active_count = self._accum.bias_grad_int, self._accum.weight_sum_int, self._accum.active_count
        per_shard = dict(self._accum.per_shard)
        batch_active = 0

        for item in items:
            if not item.is_rankable:
                continue
            if item.row.rule_epoch != epoch:
                raise EpochMismatchError(f"微批含跨代次样本：{epoch} vs {item.row.rule_epoch}")
            w_int = quantize_int(item.effective_weight, WEIGHT_SCALE)
            if w_int <= 0:
                continue

            g_vec, b_grad = self._compute_sample_gradient(item.row.features, item.row.forage_label, self._weights)
            g_ints = tuple(w_int * quantize_int(g_val, VALUE_SCALE) for g_val in g_vec)
            b_int = w_int * quantize_int(b_grad, VALUE_SCALE)
            for idx in range(self._dim):
                grad_sums[idx] += g_ints[idx]
            bias_sum += b_int
            weight_sum += w_int
            active_count += 1
            batch_active += 1

            sid = item.row.shard_id
            prev = per_shard.get(sid)
            if prev is None:
                per_shard[sid] = ShardGradientDelta(sid, epoch, g_ints, b_int, w_int, 1)
            else:
                per_shard[sid] = ShardGradientDelta(
                    sid, epoch, tuple(prev.grad_sums_int[i] + g_ints[i] for i in range(self._dim)),
                    prev.bias_grad_int + b_int, prev.weight_sum_int + w_int, prev.active_count + 1,
                )

        self._accum = GradientAccumState(
            epoch, tuple(grad_sums), bias_sum, weight_sum, active_count,
            self._accum.micro_batch_count + (1 if batch_active > 0 else 0), per_shard,
        )
        return self._accum

    def merge_shard_deltas(self, deltas: Sequence[ShardGradientDelta], rule_epoch: str | None = None) -> GradientAccumState:
        """将多个分片的定点整数梯度增量确定性合并，供分片并行与撤回重放复用。"""
        epoch = rule_epoch or self._weights.rule_epoch
        grad_sums = [0] * self._dim
        bias_sum = weight_sum = active_count = 0
        per_shard: dict[str, ShardGradientDelta] = {}

        for delta in sorted(deltas, key=lambda d: d.shard_id):
            if delta.rule_epoch != epoch:
                raise EpochMismatchError(f"分片梯度代次不匹配：{epoch} vs {delta.rule_epoch}")
            for idx in range(self._dim):
                grad_sums[idx] += delta.grad_sums_int[idx]
            bias_sum += delta.bias_grad_int
            weight_sum += delta.weight_sum_int
            active_count += delta.active_count
            prev = per_shard.get(delta.shard_id)
            if prev is None:
                per_shard[delta.shard_id] = delta
            else:
                per_shard[delta.shard_id] = ShardGradientDelta(
                    delta.shard_id, epoch,
                    tuple(prev.grad_sums_int[i] + delta.grad_sums_int[i] for i in range(self._dim)),
                    prev.bias_grad_int + delta.bias_grad_int,
                    prev.weight_sum_int + delta.weight_sum_int,
                    prev.active_count + delta.active_count,
                )
        return GradientAccumState(epoch, tuple(grad_sums), bias_sum, weight_sum, active_count, 1 if active_count > 0 else 0, per_shard)

    def apply_accumulated_step(
        self,
        external_accum: GradientAccumState | None = None,
    ) -> tuple[RankerWeights, float, bool, tuple[ShardGradientDelta, ...]]:
        """对累积梯度统一施加一次 L2 正则与范数裁剪并更新权重，确保微批与合批严格等价。"""
        accum = external_accum if external_accum is not None else self._accum
        if accum.rule_epoch != self._weights.rule_epoch:
            raise EpochMismatchError(f"提交梯度代次 {accum.rule_epoch} != {self._weights.rule_epoch}")
        shard_deltas = tuple(accum.per_shard[k] for k in sorted(accum.per_shard))
        if accum.weight_sum_int <= 0 or accum.active_count == 0:
            if external_accum is None:
                self._accum = GradientAccumState.empty(self._weights.rule_epoch, self._dim)
            return self._weights, 0.0, False, shard_deltas

        denom = Decimal(accum.weight_sum_int) * _DEC_VALUE_SCALE
        raw_grads = [float(Decimal(g_i) / denom) + self._config.l2_reg * w for g_i, w in zip(accum.grad_sums_int, self._weights.weights)]
        bias_grad = float(Decimal(accum.bias_grad_int) / denom)
        grad_norm = math.sqrt(sum(g * g for g in raw_grads) + bias_grad * bias_grad)
        clipped = grad_norm > self._config.max_grad_norm
        scale = (self._config.max_grad_norm / grad_norm) if clipped else 1.0

        lr = self._config.learning_rate
        new_weights = tuple(w - lr * g * scale for w, g in zip(self._weights.weights, raw_grads))
        updated = RankerWeights(self._weights.rule_epoch, new_weights, self._weights.bias - lr * bias_grad * scale, self._weights.step_count + 1)
        self._weights = updated
        if external_accum is None:
            self._accum = GradientAccumState.empty(self._weights.rule_epoch, self._dim)
        return updated, grad_norm, clipped, shard_deltas

    def score_candidates(self, items: Sequence[GatedFeatureRow], weights: RankerWeights | None = None) -> tuple[RankedRouteItem, ...]:
        """按当前锁定权重对可排序放蜂点位打分，并按确定性平分键输出精排序列。"""
        active_w = weights or self._weights
        scored: list[tuple[int, str, str, GatedFeatureRow, float, float]] = []
        for item in items:
            if not item.is_rankable:
                continue
            if item.row.rule_epoch != active_w.rule_epoch:
                raise EpochMismatchError(f"打分代次不匹配：{active_w.rule_epoch} vs {item.row.rule_epoch}")
            logit = active_w.bias + sum(w * x for w, x in zip(active_w.weights, item.row.features))
            final_score = stable_sigmoid(logit) * (0.85 + 0.15 * min(1.0, item.effective_weight))
            if item.rare_protected:
                final_score = min(1.0, final_score + 0.025)
            scored.append((-quantize_int(final_score, _SCORE_TIE_SCALE), item.row.site_code, item.row.shard_id, item, final_score, logit))

        scored.sort(key=lambda e: (e[0], e[1], e[2]))
        return tuple(
            RankedRouteItem(idx, it.row.site_code, it.row.shard_id, it.row.flora_code, round(sc, 9), round(lg, 9), it.effective_weight, it.status, it.rare_protected)
            for idx, (_, _, _, it, sc, lg) in enumerate(scored, start=1)
        )
