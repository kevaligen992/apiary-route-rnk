"""花期接入与候选路线点位契约定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FloraWindow:
    """单一蜜源植物的花期时间窗定义（半开区间 [bloom_start_day, bloom_end_day)）。"""

    flora_code: str
    species_name: str
    region_code: str
    bloom_start_day: int
    bloom_end_day: int
    peak_nectar_kg: float
    is_rare_monofloral: bool = False

    def contains(self, bloom_day: int) -> bool:
        return self.bloom_start_day <= bloom_day < self.bloom_end_day

    def duration_days(self) -> int:
        return max(1, self.bloom_end_day - self.bloom_start_day)

    def progress(self, bloom_day: int) -> float:
        clamped = min(max(bloom_day, self.bloom_start_day), self.bloom_end_day - 1)
        return (clamped - self.bloom_start_day) / float(self.duration_days())


@dataclass(frozen=True)
class RouteCandidate:
    """蜂场转场放蜂点位原始候选记录。"""

    site_code: str
    shard_id: str
    rule_epoch: str
    flora_code: str
    bloom_day: int
    sequence_no: int = 0
    hive_count: int = 1
    nectar_yield_kg: float | None = 0.0
    accumulated_temp_c: float | None = 0.0
    sunshine_hours: float | None = 0.0
    transfer_distance_km: float | None = 0.0
    colony_density: float | None = 0.0
    altitude_m: float | None = 0.0
    pesticide_ppm: float = 0.0
    min_temp_c: float = 12.0
    forage_label: float = 0.5
    is_padding: bool = False
    is_rare_monofloral: bool = False
    observed_at: str = ""

    def canonical_key(self) -> tuple[str, str, str, int, int]:
        return (self.rule_epoch, self.shard_id, self.site_code, int(self.bloom_day), int(self.sequence_no))

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_epoch: str = "2026-spring-v1") -> "RouteCandidate":
        opt = lambda v: None if (v is None or v == "") else float(v)  # noqa: E731
        return cls(
            site_code=str(payload.get("site_code", "")).strip(),
            shard_id=str(payload.get("shard_id", "shard-default")).strip(),
            rule_epoch=str(payload.get("rule_epoch", default_epoch)).strip(),
            flora_code=str(payload.get("flora_code", "rapeseed_south")).strip(),
            bloom_day=int(payload.get("bloom_day", 1)),
            sequence_no=int(payload.get("sequence_no", 0)),
            hive_count=int(payload.get("hive_count", 0)),
            nectar_yield_kg=opt(payload.get("nectar_yield_kg")),
            accumulated_temp_c=opt(payload.get("accumulated_temp_c")),
            sunshine_hours=opt(payload.get("sunshine_hours")),
            transfer_distance_km=opt(payload.get("transfer_distance_km")),
            colony_density=opt(payload.get("colony_density")),
            altitude_m=opt(payload.get("altitude_m")),
            pesticide_ppm=float(payload.get("pesticide_ppm", 0.0)),
            min_temp_c=float(payload.get("min_temp_c", 12.0)),
            forage_label=float(payload.get("forage_label", 0.5)),
            is_padding=bool(payload.get("is_padding", False)),
            is_rare_monofloral=bool(payload.get("is_rare_monofloral", False)),
            observed_at=str(payload.get("observed_at", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedRouteSlot:
    """经过花期裁剪与空槽掩码处理后的规范槽位。"""

    canonical_key: tuple[str, str, str, int, int]
    candidate: RouteCandidate
    active: bool
    mask_reason: str
    window_clipped: bool
    clipped_bloom_day: int
    window_progress: float
    resolved_rare: bool


@dataclass(frozen=True)
class IngestAudit:
    """批次接入审计计数。"""

    total_received: int
    active_count: int
    padding_masked_count: int
    window_clipped_count: int
    duplicate_dropped_count: int
    epoch_rejected_count: int
    shard_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ApiaryBatchFrame:
    """规范排序后的蜂场花期候选批次帧。"""

    batch_id: str
    rule_epoch: str
    slots: tuple[NormalizedRouteSlot, ...]
    audit: IngestAudit

    @property
    def active_slots(self) -> tuple[NormalizedRouteSlot, ...]:
        return tuple(slot for slot in self.slots if slot.active)

    @property
    def masked_slots(self) -> tuple[NormalizedRouteSlot, ...]:
        return tuple(slot for slot in self.slots if not slot.active)
