"""蜜源特征归一化契约定义。"""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, ...] = (
    "nectar_yield_kg",
    "accumulated_temp_c",
    "sunshine_hours",
    "transfer_distance_km",
    "colony_density",
    "altitude_m",
)

MISSING_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, -99999.0)


@dataclass(frozen=True)
class NormProfile:
    """绑定规则代次的六维特征缩放档案。"""

    rule_epoch: str
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    zero_var_fields: tuple[str, ...]
    sample_count: int

    def __post_init__(self) -> None:
        if len(self.centers) != len(FEATURE_NAMES) or len(self.scales) != len(FEATURE_NAMES):
            raise ValueError(f"NormProfile 维度必须等于 {len(FEATURE_NAMES)}")

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_epoch": self.rule_epoch,
            "centers": list(self.centers),
            "scales": list(self.scales),
            "zero_var_fields": list(self.zero_var_fields),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class NormalizedFeatureRow:
    """单个候选点位归一化后的特征向量与哨兵诊断。"""

    canonical_key: tuple[str, str, str, int, int]
    site_code: str
    shard_id: str
    rule_epoch: str
    flora_code: str
    features: tuple[float, ...]
    missing_mask: int
    compressed_fields: tuple[str, ...]
    active: bool
    mask_reason: str
    hive_count: int
    pesticide_ppm: float
    min_temp_c: float
    altitude_m: float
    is_rare_monofloral: bool
    forage_label: float

    def has_missing_feature(self, index: int) -> bool:
        return bool(self.missing_mask & (1 << index))


@dataclass(frozen=True)
class NormBatchResult:
    """批次归一化输出及统计摘要。"""

    rule_epoch: str
    profile: NormProfile
    rows: tuple[NormalizedFeatureRow, ...]
    missing_counts: dict[str, int]
    extreme_compressed_count: int
    zero_var_fields: tuple[str, ...]

    @property
    def active_rows(self) -> tuple[NormalizedFeatureRow, ...]:
        return tuple(row for row in self.rows if row.active)
