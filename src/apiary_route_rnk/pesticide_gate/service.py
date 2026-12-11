"""农残喷洒污染拦截、倒春寒降权与高海拔稀有单花蜜源长尾保留服务。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..nectar_norm.contracts import NormalizedFeatureRow
from .contracts import (
    GatedFeatureRow,
    PesticideGateReport,
    SafetyThreshold,
    ShardHazardSummary,
)


def default_safety_thresholds() -> SafetyThreshold:
    return SafetyThreshold()


def load_safety_thresholds(config_path: str | Path | None = None) -> SafetyThreshold:
    """从 config/forage_limits.json 加载安全阈值，缺失时使用默认参数。"""
    if config_path is None:
        return default_safety_thresholds()
    path = Path(config_path)
    if not path.is_file():
        return default_safety_thresholds()
    raw = json.loads(path.read_text(encoding="utf-8"))
    sec = raw.get("safety_thresholds") or {}
    return SafetyThreshold(
        spray_warn_ppm=float(sec.get("spray_warn_ppm", 0.08)),
        spray_block_ppm=float(sec.get("spray_block_ppm", 0.35)),
        frost_cutoff_c=float(sec.get("frost_cutoff_c", 4.0)),
        frost_hard_floor_c=float(sec.get("frost_hard_floor_c", -3.5)),
        shard_quarantine_ratio=float(sec.get("shard_quarantine_ratio", 0.60)),
        shard_quarantine_damping=float(sec.get("shard_quarantine_damping", 0.25)),
        rare_altitude_m=float(sec.get("rare_altitude_m", 2400.0)),
        rare_preservation_floor=float(sec.get("rare_preservation_floor", 0.35)),
    )


class PesticideSafetyGate:
    """离群农残与倒春寒风险片区降权拦截器，兼顾高海拔稀有蜜源长尾保护。"""

    def __init__(self, threshold: SafetyThreshold | None = None) -> None:
        self._th = threshold or default_safety_thresholds()

    @property
    def threshold(self) -> SafetyThreshold:
        return self._th

    def _compute_base_weight(self, row: NormalizedFeatureRow) -> float:
        """按蜂箱规模做温和对数加权，避免超大蜂场吞没中小蜂场梯度。"""
        hives = max(1, int(row.hive_count))
        return round(min(4.0, 0.5 + 0.5 * math.log2(hives + 1.0)), 6)

    def _is_rare_alpine_eligible(self, row: NormalizedFeatureRow) -> bool:
        """判断点位是否属于受保护的高海拔稀有单花蜜源。"""
        return (
            row.is_rare_monofloral
            and row.altitude_m >= self._th.rare_altitude_m
            and row.pesticide_ppm <= self._th.spray_warn_ppm
            and row.min_temp_c >= self._th.frost_hard_floor_c
        )

    def _is_row_hazardous(self, row: NormalizedFeatureRow) -> bool:
        return (
            row.pesticide_ppm > self._th.spray_warn_ppm
            or row.min_temp_c < self._th.frost_cutoff_c
        )

    def evaluate_row(
        self,
        row: NormalizedFeatureRow,
        shard_damping: float = 1.0,
    ) -> GatedFeatureRow:
        """对单条归一化候选点位执行农残、低温与稀有长尾保护裁决。"""
        if not row.active:
            return GatedFeatureRow(
                row=row,
                base_weight=0.0,
                effective_weight=0.0,
                status="MASKED",
                hazard_flags=(row.mask_reason or "inactive",),
                rare_protected=False,
            )

        base_w = self._compute_base_weight(row)
        flags: list[str] = []
        factor = 1.0
        rare_eligible = self._is_rare_alpine_eligible(row)

        # 1. 农残喷洒污染界限裁决（硬拦截高于一切，稀有蜜源超标也不可放行）
        if not math.isfinite(row.pesticide_ppm) or row.pesticide_ppm >= self._th.spray_block_ppm:
            flags.append("pesticide_blocked")
            return GatedFeatureRow(
                row=row,
                base_weight=base_w,
                effective_weight=0.0,
                status="BLOCKED",
                hazard_flags=tuple(flags),
                rare_protected=False,
            )

        if row.pesticide_ppm > self._th.spray_warn_ppm:
            flags.append("pesticide_warn")
            span = max(1e-6, self._th.spray_block_ppm - self._th.spray_warn_ppm)
            ratio = (row.pesticide_ppm - self._th.spray_warn_ppm) / span
            factor *= math.exp(-2.2 * ratio)

        # 2. 倒春寒低温冻害裁决
        if not math.isfinite(row.min_temp_c) or row.min_temp_c < self._th.frost_hard_floor_c:
            flags.append("severe_frost_blocked")
            return GatedFeatureRow(
                row=row,
                base_weight=base_w,
                effective_weight=0.0,
                status="BLOCKED",
                hazard_flags=tuple(flags),
                rare_protected=False,
            )

        if row.min_temp_c < self._th.frost_cutoff_c:
            flags.append("late_spring_frost")
            chill_span = max(1.0, self._th.frost_cutoff_c - self._th.frost_hard_floor_c)
            chill_ratio = (self._th.frost_cutoff_c - row.min_temp_c) / chill_span
            factor *= max(0.15, 1.0 - 0.75 * chill_ratio)

        # 3. 叠加片区隔离阻尼
        if shard_damping < 1.0:
            flags.append("shard_quarantine_damped")
            factor *= shard_damping

        eff_w = base_w * factor
        rare_protected = False

        # 4. 高海拔稀有单花蜜源长尾保护：确保洁净稀有蜜源不被低温或片区降权清零
        if rare_eligible:
            rare_floor = max(self._th.rare_preservation_floor, base_w * self._th.rare_preservation_floor)
            if eff_w < rare_floor or len(flags) > 0:
                eff_w = max(eff_w, rare_floor)
                rare_protected = True
                flags.append("rare_alpine_preserved")

        if rare_protected:
            status = "RARE_PRESERVED"
        elif flags:
            status = "DOWNWEIGHTED"
        else:
            status = "PASS"

        return GatedFeatureRow(
            row=row,
            base_weight=base_w,
            effective_weight=round(eff_w, 9),
            status=status,
            hazard_flags=tuple(flags),
            rare_protected=rare_protected,
        )

    def evaluate_batch(
        self,
        rule_epoch: str,
        rows: Sequence[NormalizedFeatureRow],
    ) -> PesticideGateReport:
        """按片区统计污染/冻害比例并执行确定性批次裁决（对输入顺序和分片切分不变）。"""
        by_shard_active: dict[str, list[NormalizedFeatureRow]] = {}
        for row in rows:
            if row.active:
                by_shard_active.setdefault(row.shard_id, []).append(row)

        shard_damping: dict[str, float] = {}
        shard_quarantined: dict[str, bool] = {}
        for shard_id, shard_rows in sorted(by_shard_active.items()):
            total = len(shard_rows)
            haz = sum(1 for r in shard_rows if self._is_row_hazardous(r))
            is_quarantined = total >= 2 and (haz / float(total)) >= self._th.shard_quarantine_ratio
            shard_quarantined[shard_id] = is_quarantined
            shard_damping[shard_id] = self._th.shard_quarantine_damping if is_quarantined else 1.0

        # 按规范键排序后再输出，确保无论输入如何乱序都产生一致列表
        ordered_rows = sorted(rows, key=lambda r: (0 if r.active else 1, r.canonical_key))
        gated_items: list[GatedFeatureRow] = []
        blocked_count = 0
        downweighted_count = 0
        rare_preserved_count = 0

        shard_stats_acc: dict[str, list[int]] = {
            sid: [len(srows), 0, 0, 0] for sid, srows in by_shard_active.items()
        }

        for row in ordered_rows:
            damping = shard_damping.get(row.shard_id, 1.0)
            item = self.evaluate_row(row, shard_damping=damping)
            gated_items.append(item)
            if not row.active:
                continue
            acc = shard_stats_acc[row.shard_id]
            if self._is_row_hazardous(row):
                acc[1] += 1
            if item.status == "BLOCKED":
                blocked_count += 1
                acc[2] += 1
            elif item.status == "DOWNWEIGHTED":
                downweighted_count += 1
            elif item.status == "RARE_PRESERVED":
                rare_preserved_count += 1
                acc[3] += 1

        summaries = {
            sid: ShardHazardSummary(
                shard_id=sid,
                active_total=vals[0],
                hazardous_count=vals[1],
                blocked_count=vals[2],
                rare_preserved_count=vals[3],
                quarantined=shard_quarantined[sid],
                damping_applied=shard_damping[sid],
            )
            for sid, vals in sorted(shard_stats_acc.items())
        }

        return PesticideGateReport(
            rule_epoch=rule_epoch,
            items=tuple(gated_items),
            shard_summaries=summaries,
            blocked_count=blocked_count,
            downweighted_count=downweighted_count,
            rare_preserved_count=rare_preserved_count,
        )
