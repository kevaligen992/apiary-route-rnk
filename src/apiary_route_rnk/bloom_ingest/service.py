"""花期物候批次接入、时间窗裁剪、填充槽掩码与微批切分服务。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import (
    ApiaryBatchFrame,
    FloraWindow,
    IngestAudit,
    NormalizedRouteSlot,
    RouteCandidate,
)

PLACEHOLDER_SITE_CODES = {"", "PAD", "PADDING", "EMPTY_HIVE", "NULL", "NONE", "N/A"}


def default_flora_windows() -> dict[str, FloraWindow]:
    """内置默认蜜源花期时间窗字典。"""
    entries = (
        FloraWindow("rapeseed_south", "南方油菜花", "yunnan_luoping", 45, 105, 42.0, False),
        FloraWindow("acacia_north", "刺槐洋槐", "shaanxi_yanan", 115, 148, 55.0, False),
        FloraWindow("jujube_plain", "平原枣花", "hebei_cangzhou", 145, 176, 48.0, False),
        FloraWindow("linden_forest", "东北椴树", "heilongjiang_raohe", 175, 212, 64.0, True),
        FloraWindow("vitex_hill", "山地荆条", "shanxi_taihang", 165, 225, 51.0, False),
        FloraWindow("alpine_rhododendron", "高海拔杜鹃雪蜜源", "qinghai_qilian", 160, 230, 29.0, True),
        FloraWindow("buckwheat_plateau", "高原荞麦", "inner_mongolia_chifeng", 205, 262, 37.0, True),
    )
    return {item.flora_code: item for item in entries}


def load_flora_windows(config_path: str | Path | None = None) -> dict[str, FloraWindow]:
    """从 JSON 配置文件加载蜜源花期时间窗，不存在时回退至默认表。"""
    if config_path is None or not Path(config_path).is_file():
        return default_flora_windows()
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    windows: dict[str, FloraWindow] = {}
    for row in raw.get("windows", []):
        item = FloraWindow(
            str(row["flora_code"]), str(row.get("species_name", row["flora_code"])),
            str(row.get("region_code", "generic")), int(row["bloom_start_day"]),
            int(row["bloom_end_day"]), float(row.get("peak_nectar_kg", 40.0)),
            bool(row.get("is_rare_monofloral", False)),
        )
        windows[item.flora_code] = item
    return windows or default_flora_windows()


def parse_observed_day(observed_at: str, fallback_day: int) -> int:
    """解析 UTC ISO-8601 观测时间戳为年内日序，失败或为空时回退至 fallback_day。"""
    if not observed_at:
        return int(fallback_day)
    cleaned = observed_at.strip()
    cleaned = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(cleaned)
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return int(dt.timetuple().tm_yday)
    except ValueError:
        return int(fallback_day)


class BloomIngestEngine:
    """蜂场多蜜源花期候选路线接入与微批切分引擎。"""

    def __init__(self, windows: dict[str, FloraWindow] | None = None, allow_grace_days: int = 0) -> None:
        self._windows = dict(windows) if windows else default_flora_windows()
        self._allow_grace_days = max(0, int(allow_grace_days))

    @property
    def windows(self) -> dict[str, FloraWindow]:
        return dict(self._windows)

    def register_window(self, window: FloraWindow) -> None:
        if window.bloom_end_day <= window.bloom_start_day:
            raise ValueError(f"花期时间窗非法：{window.flora_code}")
        self._windows[window.flora_code] = window

    def _is_padding_slot(self, candidate: RouteCandidate) -> bool:
        return candidate.is_padding or candidate.hive_count <= 0 or candidate.site_code.strip().upper() in PLACEHOLDER_SITE_CODES

    def evaluate_window(self, candidate: RouteCandidate) -> tuple[bool, bool, int, float, bool]:
        """校验花期半开时间窗边界并返回 (in_window, clipped, clipped_day, progress, rare)。"""
        window = self._windows.get(candidate.flora_code)
        eff_day = parse_observed_day(candidate.observed_at, candidate.bloom_day)
        if window is None:
            clamped = min(max(eff_day, 1), 366)
            return True, clamped != eff_day, clamped, (clamped - 1) / 365.0, candidate.is_rare_monofloral

        rare = bool(candidate.is_rare_monofloral or window.is_rare_monofloral)
        if window.contains(eff_day):
            return True, False, eff_day, window.progress(eff_day), rare

        clipped_day = min(max(eff_day, window.bloom_start_day), window.bloom_end_day - 1)
        if self._allow_grace_days > 0 and (window.bloom_start_day - self._allow_grace_days) <= eff_day < (window.bloom_end_day + self._allow_grace_days):
            return True, True, clipped_day, window.progress(clipped_day), rare
        return False, True, clipped_day, window.progress(clipped_day), rare

    def ingest_batch(self, batch_id: str, rule_epoch: str, candidates: Iterable[RouteCandidate], strict_epoch: bool = True) -> ApiaryBatchFrame:
        """执行规范化接入、空槽位掩码、时间窗裁剪、确定性去重与规范键排序。"""
        raw_list = list(candidates)
        dedup_map: dict[tuple[str, str, int], RouteCandidate] = {}
        masked_slots: list[NormalizedRouteSlot] = []
        padding_count = window_clipped_count = dup_dropped = epoch_rejected = 0

        for cand in raw_list:
            if strict_epoch and cand.rule_epoch != rule_epoch:
                epoch_rejected += 1
                masked_slots.append(NormalizedRouteSlot(cand.canonical_key(), cand, False, "epoch_mismatch", False, cand.bloom_day, 0.0, cand.is_rare_monofloral))
                continue
            if self._is_padding_slot(cand):
                padding_count += 1
                masked_slots.append(NormalizedRouteSlot(cand.canonical_key(), cand, False, "padding_slot", False, cand.bloom_day, 0.0, False))
                continue
            dedup_key = (cand.shard_id, cand.site_code, cand.bloom_day)
            prev = dedup_map.get(dedup_key)
            if prev is None:
                dedup_map[dedup_key] = cand
            else:
                dup_dropped += 1
                if cand.canonical_key() > prev.canonical_key():
                    dedup_map[dedup_key] = cand

        evaluated: list[NormalizedRouteSlot] = []
        shard_counts: dict[str, int] = {}
        active_count = 0
        for cand in dedup_map.values():
            in_win, clipped, clipped_day, progress, rare = self.evaluate_window(cand)
            if not in_win:
                window_clipped_count += 1
                evaluated.append(NormalizedRouteSlot(cand.canonical_key(), cand, False, "bloom_window_clipped", True, clipped_day, progress, rare))
            else:
                active_count += 1
                shard_counts[cand.shard_id] = shard_counts.get(cand.shard_id, 0) + 1
                evaluated.append(NormalizedRouteSlot(cand.canonical_key(), cand, True, "", clipped, clipped_day, progress, rare))

        all_slots = evaluated + masked_slots
        all_slots.sort(key=lambda item: (0 if item.active else 1, item.canonical_key, item.mask_reason))
        audit = IngestAudit(len(raw_list), active_count, padding_count, window_clipped_count, dup_dropped, epoch_rejected, dict(sorted(shard_counts.items())))
        return ApiaryBatchFrame(batch_id, rule_epoch, tuple(all_slots), audit)

    def slice_micro_batches(self, frame: ApiaryBatchFrame, micro_batch_size: int, include_masked: bool = False) -> list[tuple[NormalizedRouteSlot, ...]]:
        """按规范键顺序将帧切分为定长微批。"""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size 必须为正整数")
        source: Sequence[NormalizedRouteSlot] = frame.slots if include_masked else frame.active_slots
        return [tuple(source[idx : idx + micro_batch_size]) for idx in range(0, len(source), micro_batch_size)]

    def partition_by_shard(self, frame: ApiaryBatchFrame) -> dict[str, tuple[NormalizedRouteSlot, ...]]:
        """按 shard_id 将活跃槽位划分为多个独立片区分片。"""
        buckets: dict[str, list[NormalizedRouteSlot]] = {}
        for slot in frame.active_slots:
            buckets.setdefault(slot.candidate.shard_id, []).append(slot)
        return {sid: tuple(items) for sid, items in sorted(buckets.items())}
