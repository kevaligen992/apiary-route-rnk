"""多片区确定性定点整数归约（10^15 精度）与锚点平移二阶矩服务。"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, getcontext
import math
from typing import Sequence

from ..nectar_norm.contracts import FEATURE_NAMES
from ..pesticide_gate.contracts import GatedFeatureRow
from .contracts import (
    VALUE_SCALE,
    WEIGHT_SCALE,
    AnchorMomentState,
    MomentMetrics,
    ScaledVectorAccum,
    ShardReductionSnapshot,
)

getcontext().prec = 60
_DEC_VALUE_SCALE = Decimal(VALUE_SCALE)
_DEC_WEIGHT_SCALE = Decimal(WEIGHT_SCALE)
_DEC_VALUE_SCALE_SQ = _DEC_VALUE_SCALE * _DEC_VALUE_SCALE


def quantize_int(value: float, scale: int = VALUE_SCALE) -> int:
    """将有限浮点数确定性量化为指定倍率的任意精度整数。"""
    if not math.isfinite(value):
        raise ValueError(f"禁止将非有限值量化为定点整数：{value!r}")
    return int((Decimal.from_float(float(value)) * Decimal(scale)).to_integral_value(rounding=ROUND_HALF_EVEN))


def shift_anchor(state: AnchorMomentState, target_anchor: int) -> AnchorMomentState:
    """使用精确整数恒等式将中心矩从旧锚点平移至目标锚点，零舍入损耗。"""
    if state.is_empty() or state.anchor_int == target_anchor:
        return state
    delta = state.anchor_int - target_anchor
    new_s1 = state.sum_dx_int + state.weight_sum_int * delta
    new_s2 = state.sum_dx2_int + 2 * delta * state.sum_dx_int + state.weight_sum_int * delta * delta
    return AnchorMomentState(state.count, state.weight_sum_int, target_anchor, new_s1, new_s2)


def merge_moments(left: AnchorMomentState, right: AnchorMomentState) -> AnchorMomentState:
    """严格满足交换律与结合律的双状态锚点平移合并。"""
    if left.is_empty():
        return right
    if right.is_empty():
        return left
    common = min(left.anchor_int, right.anchor_int)
    ls, rs = shift_anchor(left, common), shift_anchor(right, common)
    return AnchorMomentState(ls.count + rs.count, ls.weight_sum_int + rs.weight_sum_int, common, ls.sum_dx_int + rs.sum_dx_int, ls.sum_dx2_int + rs.sum_dx2_int)


def finalize_moment(state: AnchorMomentState) -> MomentMetrics:
    """从精确整数锚点状态解算均值、非负方差与标准差。"""
    if state.is_empty():
        return MomentMetrics(0.0, 0.0, 0.0, 0.0, 0)
    w_int = state.weight_sum_int
    w_dec = Decimal(w_int)
    mean_dec = (Decimal(state.anchor_int) + Decimal(state.sum_dx_int) / w_dec) / _DEC_VALUE_SCALE
    numerator = max(0, w_int * state.sum_dx2_int - state.sum_dx_int * state.sum_dx_int)
    variance = float(Decimal(numerator) / (w_dec * w_dec * _DEC_VALUE_SCALE_SQ))
    return MomentMetrics(float(mean_dec), variance, math.sqrt(variance), float(w_dec / _DEC_WEIGHT_SCALE), state.count)


class DeterministicHiveReducer:
    """保证单条、微批、合批、乱序与分片切分五态比特一致的确定性归约器。"""

    def __init__(self, dimension: int = len(FEATURE_NAMES)) -> None:
        if dimension <= 0:
            raise ValueError("特征维度必须大于 0")
        self._dim = dimension

    def single_moment(self, value: float, weight: float = 1.0) -> AnchorMomentState:
        w_int = quantize_int(weight, WEIGHT_SCALE)
        return AnchorMomentState() if w_int <= 0 else AnchorMomentState(1, w_int, quantize_int(value, VALUE_SCALE), 0, 0)

    def reduce_scalar_series(self, values: Sequence[float], weights: Sequence[float] | None = None) -> tuple[AnchorMomentState, MomentMetrics]:
        """对任意标量序列执行抗大偏移抵消的确定性锚点矩归约。"""
        if weights is not None and len(weights) != len(values):
            raise ValueError("weights 长度必须与 values 一致")
        state = AnchorMomentState()
        for idx, val in enumerate(values):
            w = 1.0 if weights is None else float(weights[idx])
            if w > 0.0:
                state = merge_moments(state, self.single_moment(val, w))
        return state, finalize_moment(state)

    def reduce_gated_rows(self, rule_epoch: str, items: Sequence[GatedFeatureRow]) -> ShardReductionSnapshot:
        """对带安全权重的候选特征行执行规范键排序 + 定点整数归约。"""
        ordered = sorted(items, key=lambda it: it.row.canonical_key)
        active_count = skipped_count = weight_sum_int = 0
        shard_set: set[str] = set()
        scaled_sums = [0] * self._dim
        moments = [AnchorMomentState() for _ in range(self._dim)]
        label_moment = AnchorMomentState()

        for item in ordered:
            if not item.is_rankable:
                skipped_count += 1
                continue
            if item.row.rule_epoch != rule_epoch:
                raise ValueError(f"归约代次不匹配：{rule_epoch} vs {item.row.rule_epoch}")
            w_int = quantize_int(item.effective_weight, WEIGHT_SCALE)
            if w_int <= 0:
                skipped_count += 1
                continue
            if len(item.row.features) != self._dim:
                raise ValueError(f"特征维度不匹配：{self._dim} != {len(item.row.features)}")

            active_count += 1
            shard_set.add(item.row.shard_id)
            weight_sum_int += w_int
            for idx, f_val in enumerate(item.row.features):
                x_int = quantize_int(f_val, VALUE_SCALE)
                scaled_sums[idx] += w_int * x_int
                moments[idx] = merge_moments(moments[idx], AnchorMomentState(1, w_int, x_int, 0, 0))
            label_moment = merge_moments(label_moment, AnchorMomentState(1, w_int, quantize_int(item.row.forage_label, VALUE_SCALE), 0, 0))

        accum = ScaledVectorAccum(self._dim, active_count, weight_sum_int, tuple(scaled_sums), tuple(moments))
        return ShardReductionSnapshot(rule_epoch, tuple(sorted(shard_set)), active_count, skipped_count, accum, label_moment)

    def merge_snapshots(self, snapshots: Sequence[ShardReductionSnapshot], rule_epoch: str | None = None) -> ShardReductionSnapshot:
        """确定性合并多个片区或微批归约快照，满足严格交换律与结合律。"""
        if not snapshots:
            epoch = rule_epoch or "2026-spring-v1"
            return ShardReductionSnapshot(epoch, (), 0, 0, ScaledVectorAccum.zero(self._dim), AnchorMomentState())
        target_epoch = rule_epoch or snapshots[0].rule_epoch
        shard_set: set[str] = set()
        active_total = skipped_total = weight_total = 0
        sums_acc = [0] * self._dim
        moments_acc = [AnchorMomentState() for _ in range(self._dim)]
        label_acc = AnchorMomentState()

        for snap in snapshots:
            if snap.rule_epoch != target_epoch or snap.feature_accum.dimension != self._dim:
                raise ValueError("归约快照代次或特征维度不一致")
            shard_set.update(snap.shard_ids)
            active_total += snap.active_count
            skipped_total += snap.skipped_count
            weight_total += snap.feature_accum.weight_sum_int
            for idx in range(self._dim):
                sums_acc[idx] += snap.feature_accum.scaled_sums_int[idx]
                moments_acc[idx] = merge_moments(moments_acc[idx], snap.feature_accum.moments[idx])
            label_acc = merge_moments(label_acc, snap.label_moment)

        accum = ScaledVectorAccum(self._dim, active_total, weight_total, tuple(sums_acc), tuple(moments_acc))
        return ShardReductionSnapshot(target_epoch, tuple(sorted(shard_set)), active_total, skipped_total, accum, label_acc)

    def summarize_snapshot(self, snapshot: ShardReductionSnapshot) -> tuple[tuple[MomentMetrics, ...], MomentMetrics]:
        """解算各特征维及标签的精确均值、方差与总权重。"""
        return tuple(finalize_moment(m) for m in snapshot.feature_accum.moments), finalize_moment(snapshot.label_moment)

    def accumulate_scaled_gradients(self, grad_vectors: Sequence[Sequence[float]], bias_grads: Sequence[float], weights: Sequence[float]) -> tuple[tuple[int, ...], int, int]:
        """将一批样本梯度按 10^15 定点整数加权累加。"""
        if not (len(grad_vectors) == len(bias_grads) == len(weights)):
            raise ValueError("梯度向量、偏置梯度与权重列表长度必须一致")
        grad_sums = [0] * self._dim
        bias_sum = weight_sum = 0
        for g_vec, b_grad, w in zip(grad_vectors, bias_grads, weights):
            w_int = quantize_int(w, WEIGHT_SCALE)
            if w_int <= 0:
                continue
            weight_sum += w_int
            for idx, g_val in enumerate(g_vec):
                grad_sums[idx] += w_int * quantize_int(g_val, VALUE_SCALE)
            bias_sum += w_int * quantize_int(b_grad, VALUE_SCALE)
        return tuple(grad_sums), bias_sum, weight_sum
