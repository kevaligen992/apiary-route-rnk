"""版本化蜜源特征缩放、缺失哨兵隔离与极端尺度稳健映射服务。"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..bloom_ingest.contracts import ApiaryBatchFrame, NormalizedRouteSlot, RouteCandidate
from .contracts import (
    FEATURE_NAMES,
    MISSING_SENTINELS,
    NormBatchResult,
    NormProfile,
    NormalizedFeatureRow,
)

LARGE_SCALE_KNEE = 1e18
TINY_SCALE_KNEE = 1e-18
ZERO_VAR_EPS = 1e-12
ZSCORE_CLIP = 12.0


def is_missing_sentinel(value: Any) -> bool:
    """判断特征值是否为缺失值、非有限数或传感器哨兵码。"""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    if math.isnan(numeric) or math.isinf(numeric):
        return True
    return any(math.isclose(numeric, s, rel_tol=0.0, abs_tol=1e-9) for s in MISSING_SENTINELS)


def compress_extreme_scalar(value: float) -> tuple[float, bool]:
    """将超出安全范围的极端尺度（如 1e120 或 1e-120）平滑压缩到有限单调区间。"""
    abs_val = abs(value)
    if abs_val == 0.0:
        return 0.0, False
    sign = 1.0 if value > 0.0 else -1.0
    if abs_val > LARGE_SCALE_KNEE:
        return sign * (1e6 + 1e3 * (math.log10(abs_val) - math.log10(LARGE_SCALE_KNEE))), True
    if abs_val < TINY_SCALE_KNEE:
        return sign * (1e-6 / (1.0 + max(0.0, abs(math.log10(abs_val)) - 18.0))), True
    return float(value), False


def _extract_raw_vector(cand: RouteCandidate) -> tuple[Any, ...]:
    return (cand.nectar_yield_kg, cand.accumulated_temp_c, cand.sunshine_hours, cand.transfer_distance_km, cand.colony_density, cand.altitude_m)


def _anchor_shifted_stats(values: Sequence[float]) -> tuple[float, float]:
    """使用锚点平移法计算稳健均值与标准差，避免大基线偏移导致的平方抵消。"""
    count = len(values)
    if count == 0:
        return 0.0, 0.0
    anchor = min(values)
    diffs = [val - anchor for val in values]
    mean_diff = sum(diffs) / float(count)
    mean = anchor + mean_diff
    if count == 1:
        return mean, 0.0
    variance = max(0.0, sum((d - mean_diff) * (d - mean_diff) for d in diffs) / float(count))
    return mean, math.sqrt(variance)


class NectarNormalizer:
    """按规则代次隔离的蜜源与转场特征归一化器。"""

    def __init__(self, profiles: dict[str, NormProfile] | None = None) -> None:
        self._profiles: dict[str, NormProfile] = dict(profiles) if profiles else {}

    def register_profile(self, profile: NormProfile) -> None:
        self._profiles[profile.rule_epoch] = profile

    def get_profile(self, rule_epoch: str) -> NormProfile | None:
        return self._profiles.get(rule_epoch)

    def clear_profile(self, rule_epoch: str) -> None:
        """移除指定代次的归一化档案，使后续批次重新从存活数据拟合。"""
        self._profiles.pop(rule_epoch, None)

    def default_profile(self, rule_epoch: str) -> NormProfile:
        return NormProfile(rule_epoch, (38.0, 1450.0, 165.0, 320.0, 28.0, 1100.0), (15.0, 380.0, 42.0, 180.0, 14.0, 750.0), (), 0)

    def fit_profile(self, rule_epoch: str, slots: Sequence[NormalizedRouteSlot], register: bool = True) -> NormProfile:
        """仅在活跃且非缺失的观测上拟合当前规则代次缩放档案，严格屏蔽空槽与哨兵值。"""
        active_slots = [slot for slot in slots if slot.active and slot.candidate.rule_epoch == rule_epoch]
        columns: list[list[float]] = [[] for _ in FEATURE_NAMES]
        for slot in active_slots:
            for idx, raw_val in enumerate(_extract_raw_vector(slot.candidate)):
                if not is_missing_sentinel(raw_val):
                    columns[idx].append(compress_extreme_scalar(float(raw_val))[0])

        centers, scales, zero_var = [], [], []
        fallback = self.default_profile(rule_epoch)
        for idx, col in enumerate(columns):
            if not col:
                centers.append(fallback.centers[idx])
                scales.append(0.0)
                zero_var.append(FEATURE_NAMES[idx])
                continue
            mean, std = _anchor_shifted_stats(col)
            centers.append(mean)
            if std <= ZERO_VAR_EPS or not math.isfinite(std):
                scales.append(0.0)
                zero_var.append(FEATURE_NAMES[idx])
            else:
                scales.append(std)

        profile = NormProfile(rule_epoch, tuple(centers), tuple(scales), tuple(zero_var), len(active_slots))
        if register:
            self._profiles[rule_epoch] = profile
        return profile

    def transform_slots(self, rule_epoch: str, slots: Sequence[NormalizedRouteSlot], profile: NormProfile | None = None) -> NormBatchResult:
        """按锁定代次档案将槽位序列映射为有限、安全、无哨兵污染的特征向量。"""
        active_profile = profile or self._profiles.get(rule_epoch) or self.default_profile(rule_epoch)
        if active_profile.rule_epoch != rule_epoch:
            raise ValueError(f"归一化档案代次不匹配：{rule_epoch} != {active_profile.rule_epoch}")

        missing_counts = {name: 0 for name in FEATURE_NAMES}
        extreme_count = 0
        rows: list[NormalizedFeatureRow] = []
        zeros = (0.0,) * len(FEATURE_NAMES)

        for slot in slots:
            c = slot.candidate
            if not slot.active:
                rows.append(NormalizedFeatureRow(slot.canonical_key, c.site_code, c.shard_id, c.rule_epoch, c.flora_code, zeros, 0, (), False, slot.mask_reason, c.hive_count, c.pesticide_ppm, c.min_temp_c, 0.0, False, c.forage_label))
                continue

            scaled_vals, compressed_fields = [], []
            missing_mask = 0
            for idx, raw_val in enumerate(_extract_raw_vector(c)):
                fname = FEATURE_NAMES[idx]
                if is_missing_sentinel(raw_val):
                    missing_mask |= 1 << idx
                    missing_counts[fname] += 1
                    scaled_vals.append(0.0)
                    continue
                numeric, was_comp = compress_extreme_scalar(float(raw_val))
                if was_comp:
                    extreme_count += 1
                    compressed_fields.append(fname)
                scale = active_profile.scales[idx]
                if scale <= ZERO_VAR_EPS:
                    scaled_vals.append(0.0)
                else:
                    z_val = (numeric - active_profile.centers[idx]) / scale
                    scaled_vals.append(max(-ZSCORE_CLIP, min(ZSCORE_CLIP, z_val if math.isfinite(z_val) else 0.0)))

            safe_alt = 0.0 if is_missing_sentinel(c.altitude_m) else float(compress_extreme_scalar(float(c.altitude_m))[0])
            rows.append(NormalizedFeatureRow(
                slot.canonical_key, c.site_code, c.shard_id, c.rule_epoch, c.flora_code,
                tuple(scaled_vals), missing_mask, tuple(compressed_fields), True, "",
                c.hive_count, c.pesticide_ppm, c.min_temp_c, safe_alt, slot.resolved_rare, max(0.0, min(1.0, float(c.forage_label))),
            ))

        return NormBatchResult(rule_epoch, active_profile, tuple(rows), missing_counts, extreme_count, active_profile.zero_var_fields)

    def transform_frame(self, frame: ApiaryBatchFrame, profile: NormProfile | None = None) -> NormBatchResult:
        """对整帧接入数据执行版本锁定归一化。"""
        return self.transform_slots(frame.rule_epoch, frame.slots, profile=profile)
