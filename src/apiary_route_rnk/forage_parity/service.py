"""批前/批后精排一致性对账、五态等价对拍验证与 O(N) 性能基准服务。"""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from ..bloom_ingest.contracts import RouteCandidate
from ..bloom_ingest.service import BloomIngestEngine
from ..hive_reducer.service import DeterministicHiveReducer
from ..nectar_norm.service import NectarNormalizer
from ..pesticide_gate.contracts import GatedFeatureRow
from ..pesticide_gate.service import PesticideSafetyGate
from ..route_ranker.contracts import RankedRouteItem, RankerRuleConfig, RankerWeights
from ..route_ranker.service import ApiaryRouteRanker
from .contracts import (
    BenchmarkMetrics,
    FiveWayParityReport,
    OrderComparison,
    TopologyOutcome,
)

PARITY_TOLERANCE = 1e-12


def generate_synthetic_routes(count: int, rule_epoch: str = "2026-spring-v1", seed: int = 2026) -> list[RouteCandidate]:
    """确定性构造覆盖多蜜源片区、稀疏哨兵与高海拔稀有单花蜜源的测试候选集。"""
    rng = random.Random(seed)
    flora_specs = (
        ("rapeseed_south", 50, 100, 900.0, False),
        ("acacia_north", 118, 145, 780.0, False),
        ("jujube_plain", 148, 173, 180.0, False),
        ("linden_forest", 178, 208, 620.0, True),
        ("vitex_hill", 170, 220, 840.0, False),
        ("alpine_rhododendron", 168, 224, 2950.0, True),
        ("buckwheat_plateau", 210, 256, 2550.0, True),
    )
    shards = ("shard-yunnan", "shard-shaanxi", "shard-qinghai", "shard-heilongjiang")
    records: list[RouteCandidate] = []
    for idx in range(count):
        flora, start_d, end_d, base_alt, rare = flora_specs[idx % len(flora_specs)]
        is_pad = idx > 0 and idx % 29 == 0
        nectar = None if (idx % 23 == 0 and not is_pad) else round(rng.uniform(22.0, 68.0), 3)
        distance = round(rng.uniform(60.0, 680.0), 2)
        records.append(
            RouteCandidate(
                site_code="" if is_pad else f"SITE-{idx:05d}",
                shard_id=shards[idx % len(shards)],
                rule_epoch=rule_epoch,
                flora_code=flora,
                bloom_day=rng.randint(start_d, end_d - 1),
                sequence_no=idx + 1,
                hive_count=0 if is_pad else rng.randint(15, 160),
                nectar_yield_kg=nectar,
                accumulated_temp_c=round(rng.uniform(1050.0, 2100.0), 2),
                sunshine_hours=round(rng.uniform(110.0, 240.0), 2),
                transfer_distance_km=distance,
                colony_density=round(rng.uniform(8.0, 52.0), 2),
                altitude_m=round(base_alt + rng.uniform(-120.0, 180.0), 1),
                pesticide_ppm=0.42 if (idx % 37 == 0 and not rare) else round(rng.uniform(0.0, 0.06), 4),
                min_temp_c=1.5 if (idx % 31 == 0 and not rare) else round(rng.uniform(6.5, 18.0), 2),
                forage_label=round(min(1.0, max(0.05, 0.45 + 0.008 * ((nectar or 38.0) - 35.0) - 0.0005 * distance)), 4),
                is_padding=is_pad,
                is_rare_monofloral=rare,
            )
        )
    return records


class ForageParityAuditor:
    """放蜂路线精排一致性对账器、五态等价对拍器与性能基准器。"""

    def __init__(self, tolerance: float = PARITY_TOLERANCE) -> None:
        self._tol = tolerance
        self._reducer = DeterministicHiveReducer()

    def compare_rankings(self, before_items: Sequence[RankedRouteItem], after_items: Sequence[RankedRouteItem], top_k: int = 5) -> OrderComparison:
        """对拍批前与批后精排列表的序关系一致率、Top-K 重合度与评分残差。"""
        before_map = {item.site_code: item for item in before_items}
        after_map = {item.site_code: item for item in after_items}
        before_order = [item.site_code for item in before_items if item.site_code in after_map]
        after_order = [item.site_code for item in after_items if item.site_code in before_map]
        if not before_order:
            return OrderComparison(0, True, 1.0, 1.0, 0.0, 0.0, {})

        sample_sites = before_order[:120]
        after_pos = {site: idx for idx, site in enumerate(after_order)}
        total_pairs = concordant = 0
        for i in range(len(sample_sites)):
            pos_i = after_pos[sample_sites[i]]
            for j in range(i + 1, len(sample_sites)):
                total_pairs += 1
                concordant += int(pos_i < after_pos[sample_sites[j]])
        concordance = 1.0 if total_pairs == 0 else concordant / float(total_pairs)
        k = min(max(1, top_k), len(before_order))
        overlap = len(set(before_order[:k]) & set(after_order[:k])) / float(k)
        diffs = [abs(before_map[s].score - after_map[s].score) for s in before_order]
        shifts = {s: before_map[s].rank - after_map[s].rank for s in before_order if before_map[s].rank != after_map[s].rank}
        return OrderComparison(len(before_order), before_order == after_order, concordance, overlap, max(diffs), sum(diffs) / float(len(diffs)), shifts)

    def _run_topology(
        self,
        name: str,
        rule_config: RankerRuleConfig,
        base_weights: RankerWeights,
        items: Sequence[GatedFeatureRow],
        micro_batch_size: int | None,
        sharded: bool = False,
    ) -> tuple[TopologyOutcome, tuple[float, ...]]:
        ranker = ApiaryRouteRanker(config=rule_config, initial_state=base_weights)
        snaps = []
        if sharded:
            by_shard: dict[str, list[GatedFeatureRow]] = {}
            for it in items:
                by_shard.setdefault(it.row.shard_id, []).append(it)
            all_deltas = []
            for sid in sorted(by_shard):
                sub = ApiaryRouteRanker(config=rule_config, initial_state=base_weights)
                all_deltas.extend(sub.accumulate_micro_batch(by_shard[sid]).per_shard.values())
                snaps.append(self._reducer.reduce_gated_rows(rule_config.rule_epoch, by_shard[sid]))
            updated, _, _, _ = ranker.apply_accumulated_step(external_accum=ranker.merge_shard_deltas(all_deltas, rule_epoch=rule_config.rule_epoch))
        else:
            step_size = len(items) if micro_batch_size is None else max(1, micro_batch_size)
            for idx in range(0, len(items), step_size):
                chunk = items[idx : idx + step_size]
                ranker.accumulate_micro_batch(chunk)
                snaps.append(self._reducer.reduce_gated_rows(rule_config.rule_epoch, chunk))
            updated, _, _, _ = ranker.apply_accumulated_step()

        merged_snap = self._reducer.merge_snapshots(snaps, rule_epoch=rule_config.rule_epoch)
        ranked = ranker.score_candidates(items, weights=updated)
        feat_m, label_m = self._reducer.summarize_snapshot(merged_snap)
        sig = tuple(m.mean for m in feat_m) + tuple(m.variance for m in feat_m) + (label_m.mean, label_m.variance)
        outcome = TopologyOutcome(
            name, updated.weights, updated.bias, tuple(r.site_code for r in ranked),
            tuple(r.score for r in ranked), merged_snap.active_count, label_m.total_weight,
        )
        return outcome, sig

    def verify_five_way_parity(
        self,
        rule_config: RankerRuleConfig,
        gated_items: Sequence[GatedFeatureRow],
        base_weights: RankerWeights | None = None,
        micro_batch_size: int = 3,
        seed: int = 42,
    ) -> FiveWayParityReport:
        """验证单条/微批/合批/乱序/分片五态归约统计、权重更新与排序结果严格等价。"""
        start_w = base_weights or RankerWeights(rule_config.rule_epoch, rule_config.initial_weights, rule_config.initial_bias, 0)
        canonical = tuple(gated_items)
        shuffled = list(canonical)
        random.Random(seed).shuffle(shuffled)
        runs = (
            self._run_topology("single_record", rule_config, start_w, canonical, 1),
            self._run_topology("micro_batch", rule_config, start_w, canonical, micro_batch_size),
            self._run_topology("full_batch", rule_config, start_w, canonical, None),
            self._run_topology("shuffled_order", rule_config, start_w, shuffled, micro_batch_size),
            self._run_topology("sharded_split", rule_config, start_w, canonical, None, sharded=True),
        )
        ref_out, ref_sig = runs[2]
        max_w = max_b = max_s = 0.0
        order_ok = moment_ok = True
        for out, sig in runs:
            max_w = max(max_w, *(abs(a - b) for a, b in zip(ref_out.weights, out.weights)))
            max_b = max(max_b, abs(ref_out.bias - out.bias))
            order_ok = order_ok and (ref_out.ordered_sites == out.ordered_sites)
            if out.ordered_scores:
                max_s = max(max_s, *(abs(a - b) for a, b in zip(ref_out.ordered_scores, out.ordered_scores)))
            moment_ok = moment_ok and all(abs(a - b) <= self._tol for a, b in zip(ref_sig, sig))
        passed = max_w <= self._tol and max_b <= self._tol and max_s <= self._tol and order_ok and moment_ok
        return FiveWayParityReport(rule_config.rule_epoch, passed, max_w, max_b, max_s, order_ok, moment_ok, "full_batch", tuple(r[0] for r in runs))

    def _run_pipeline_pass(self, candidates: Sequence[RouteCandidate], rule_config: RankerRuleConfig, batch_size: int) -> tuple[list[float], tuple[GatedFeatureRow, ...]]:
        ingest, norm, gate, ranker = BloomIngestEngine(), NectarNormalizer(), PesticideSafetyGate(), ApiaryRouteRanker(config=rule_config)
        frame = ingest.ingest_batch("bench-batch", rule_config.rule_epoch, candidates)
        profile = norm.fit_profile(rule_config.rule_epoch, frame.slots)
        active = gate.evaluate_batch(rule_config.rule_epoch, norm.transform_frame(frame, profile=profile).rows).active_items
        latencies_ms: list[float] = []
        step = max(1, batch_size)
        for idx in range(0, len(active), step):
            t0 = time.perf_counter()
            ranker.accumulate_micro_batch(active[idx : idx + step])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ranker.apply_accumulated_step()
        ranker.score_candidates(active)
        return latencies_ms, active

    def run_benchmark(self, routes: int = 600, batch_size: int = 16, rule_config: RankerRuleConfig | None = None) -> BenchmarkMetrics:
        """执行 O(N) 吞吐、P95 微批延迟与 tracemalloc 峰值内存基准，并抽样验证五态等价。"""
        cfg = rule_config or RankerRuleConfig()
        small_n = max(40, routes // 3)
        small_data = generate_synthetic_routes(small_n, rule_epoch=cfg.rule_epoch, seed=101)
        full_data = generate_synthetic_routes(routes, rule_epoch=cfg.rule_epoch, seed=202)

        t_small = time.perf_counter()
        self._run_pipeline_pass(small_data, cfg, batch_size)
        small_sec = max(1e-6, time.perf_counter() - t_small)

        t_full = time.perf_counter()
        latencies_ms, active_items = self._run_pipeline_pass(full_data, cfg, batch_size)
        elapsed_sec = max(1e-6, time.perf_counter() - t_full)

        # 独立测一次 tracemalloc 内存峰值，避免插桩干扰吞吐与线性度计时
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        self._run_pipeline_pass(full_data, cfg, batch_size)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
        p95_ms = sorted_lat[max(0, min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1))]
        parity_ok = self.verify_five_way_parity(cfg, active_items[:60], micro_batch_size=min(batch_size, 7)).passed
        scale_ratio = (elapsed_sec / small_sec) / max(1.0, routes / float(small_n))
        return BenchmarkMetrics(routes, batch_size, len(latencies_ms), elapsed_sec * 1000.0, routes / elapsed_sec, p95_ms, peak_bytes / 1024.0, scale_ratio, parity_ok)
