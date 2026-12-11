"""蜜源环境安全裁决与片区降权契约定义。"""

from __future__ import annotations

from dataclasses import dataclass

from ..nectar_norm.contracts import NormalizedFeatureRow


@dataclass(frozen=True)
class SafetyThreshold:
    """农残喷洒污染、倒春寒冻害与高海拔稀有单花蜜源保护阈值。"""

    spray_warn_ppm: float = 0.08
    spray_block_ppm: float = 0.35
    frost_cutoff_c: float = 4.0
    frost_hard_floor_c: float = -3.5
    shard_quarantine_ratio: float = 0.60
    shard_quarantine_damping: float = 0.25
    rare_altitude_m: float = 2400.0
    rare_preservation_floor: float = 0.35

    def to_dict(self) -> dict[str, float]:
        return {
            "spray_warn_ppm": self.spray_warn_ppm,
            "spray_block_ppm": self.spray_block_ppm,
            "frost_cutoff_c": self.frost_cutoff_c,
            "frost_hard_floor_c": self.frost_hard_floor_c,
            "shard_quarantine_ratio": self.shard_quarantine_ratio,
            "shard_quarantine_damping": self.shard_quarantine_damping,
            "rare_altitude_m": self.rare_altitude_m,
            "rare_preservation_floor": self.rare_preservation_floor,
        }


@dataclass(frozen=True)
class GatedFeatureRow:
    """经过安全界限裁决后的带权候选特征行。"""

    row: NormalizedFeatureRow
    base_weight: float
    effective_weight: float
    status: str
    hazard_flags: tuple[str, ...]
    rare_protected: bool

    @property
    def is_rankable(self) -> bool:
        return self.row.active and self.effective_weight > 0.0 and self.status != "BLOCKED"


@dataclass(frozen=True)
class ShardHazardSummary:
    """单一上报片区的风险统计与隔离状态。"""

    shard_id: str
    active_total: int
    hazardous_count: int
    blocked_count: int
    rare_preserved_count: int
    quarantined: bool
    damping_applied: float


@dataclass(frozen=True)
class PesticideGateReport:
    """批次级安全闸门裁决结果。"""

    rule_epoch: str
    items: tuple[GatedFeatureRow, ...]
    shard_summaries: dict[str, ShardHazardSummary]
    blocked_count: int
    downweighted_count: int
    rare_preserved_count: int

    @property
    def active_items(self) -> tuple[GatedFeatureRow, ...]:
        return tuple(item for item in self.items if item.is_rankable)
