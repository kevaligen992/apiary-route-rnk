"""hive_reducer 子包单元测试：10^15 定点整数累加、锚点平移防大偏移抵消与五态归约一致。"""

from __future__ import annotations

import random
import unittest

from apiary_route_rnk.bloom_ingest import BloomIngestEngine, RouteCandidate
from apiary_route_rnk.hive_reducer import (
    DeterministicHiveReducer,
    finalize_moment,
    merge_moments,
)
from apiary_route_rnk.nectar_norm import NectarNormalizer
from apiary_route_rnk.pesticide_gate import PesticideSafetyGate


class TestHiveReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = DeterministicHiveReducer()
        self.epoch = "2026-spring-v1"

    def _build_gated(self, count: int = 12):
        ingest = BloomIngestEngine()
        norm = NectarNormalizer()
        gate = PesticideSafetyGate()
        cands = [
            RouteCandidate(
                site_code=f"SITE-{i:02d}",
                shard_id=f"shard-{i % 3}",
                rule_epoch=self.epoch,
                flora_code="rapeseed_south",
                bloom_day=55 + i,
                sequence_no=i + 1,
                hive_count=30 + i * 7,
                nectar_yield_kg=35.0 + i * 1.75,
                accumulated_temp_c=1380.0 + i * 24.5,
                sunshine_hours=155.0 + i * 4.2,
                transfer_distance_km=120.0 + i * 18.3,
                colony_density=14.0 + i * 1.3,
                altitude_m=800.0 + i * 45.0,
                forage_label=0.4 + (i % 5) * 0.11,
            )
            for i in range(count)
        ]
        frame = ingest.ingest_batch("b-red", self.epoch, cands)
        profile = norm.fit_profile(self.epoch, frame.slots)
        norm_res = norm.transform_frame(frame, profile=profile)
        return gate.evaluate_batch(self.epoch, norm_res.rows).items

    def test_large_offset_1e9_plus_delta_no_cancellation_or_negative_var(self) -> None:
        """1e9 + delta 大偏移序列经锚点平移二阶矩归约无有效位抵消、无负方差。"""
        base = 1_000_000_000.0
        values = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        state, metrics = self.reducer.reduce_scalar_series(values)
        self.assertGreaterEqual(metrics.variance, 0.0)
        self.assertAlmostEqual(metrics.mean, base + 2.5, places=9)
        self.assertAlmostEqual(metrics.variance, 1.25, places=12)
        self.assertEqual(state.count, 4)

    def test_large_offset_sub_unit_deltas_exact_variance(self) -> None:
        """1e9 叠加小数增量（0.125/0.25/0.375）依然精确还原方差。"""
        base = 1_000_000_000.0
        deltas = [0.125, 0.25, 0.375, 0.5]
        values = [base + d for d in deltas]
        _, m_shifted = self.reducer.reduce_scalar_series(values)
        _, m_raw = self.reducer.reduce_scalar_series(deltas)
        self.assertAlmostEqual(m_shifted.variance, m_raw.variance, places=12)
        self.assertAlmostEqual(m_shifted.mean - base, m_raw.mean, places=9)

    def test_five_way_reduction_bit_identical(self) -> None:
        """单条、微批、合批、乱序与分片切分五态归约产出比特级一致的整数累加状态。"""
        items = self._build_gated(15)
        full_snap = self.reducer.reduce_gated_rows(self.epoch, items)

        single_snaps = [self.reducer.reduce_gated_rows(self.epoch, [it]) for it in items]
        merged_single = self.reducer.merge_snapshots(single_snaps)

        micro_snaps = [
            self.reducer.reduce_gated_rows(self.epoch, items[i : i + 4])
            for i in range(0, len(items), 4)
        ]
        merged_micro = self.reducer.merge_snapshots(micro_snaps)

        shuffled = list(items)
        random.Random(99).shuffle(shuffled)
        shuf_snap = self.reducer.reduce_gated_rows(self.epoch, shuffled)

        by_shard: dict[str, list] = {}
        for it in items:
            by_shard.setdefault(it.row.shard_id, []).append(it)
        shard_snaps = [self.reducer.reduce_gated_rows(self.epoch, rows) for rows in by_shard.values()]
        merged_shard = self.reducer.merge_snapshots(shard_snaps)

        for other in (merged_single, merged_micro, shuf_snap, merged_shard):
            self.assertEqual(full_snap.feature_accum.scaled_sums_int, other.feature_accum.scaled_sums_int)
            self.assertEqual(full_snap.feature_accum.weight_sum_int, other.feature_accum.weight_sum_int)
            self.assertEqual(full_snap.feature_accum.moments, other.feature_accum.moments)
            self.assertEqual(full_snap.label_moment, other.label_moment)

    def test_moment_merge_commutativity_and_associativity(self) -> None:
        """不同合并树结构 (A+B)+C 与 A+(C+B) 产生完全相同的锚点矩状态。"""
        s_a, _ = self.reducer.reduce_scalar_series([100.2, 100.9], [1.2, 2.5])
        s_b, _ = self.reducer.reduce_scalar_series([101.4, 99.8], [0.7, 1.9])
        s_c, _ = self.reducer.reduce_scalar_series([100.5], [3.1])

        left_tree = merge_moments(merge_moments(s_a, s_b), s_c)
        right_tree = merge_moments(s_a, merge_moments(s_c, s_b))
        self.assertEqual(left_tree, right_tree)
        self.assertEqual(finalize_moment(left_tree), finalize_moment(right_tree))

    def test_epoch_mismatch_rejected_on_merge(self) -> None:
        """不同规则代次的归约快照禁止合并。"""
        items = self._build_gated(3)
        snap1 = self.reducer.reduce_gated_rows(self.epoch, items)
        snap2 = self.reducer.merge_snapshots([], rule_epoch="2026-summer-v2")
        with self.assertRaises(ValueError):
            self.reducer.merge_snapshots([snap1, snap2])

    def test_scaled_gradient_accumulation_order_independent(self) -> None:
        """10^15 定点整数梯度向量累加对样本顺序完全不敏感。"""
        grads = [(0.123456789123456, -0.5, 0.25, 0.1, -0.3, 0.8), (-0.4, 0.2, 0.75, -0.9, 0.11, -0.22)]
        biases = [0.33, -0.17]
        weights = [1.45, 2.75]
        g1, b1, w1 = self.reducer.accumulate_scaled_gradients(grads, biases, weights)
        g2, b2, w2 = self.reducer.accumulate_scaled_gradients(list(reversed(grads)), list(reversed(biases)), list(reversed(weights)))
        self.assertEqual((g1, b1, w1), (g2, b2, w2))

    def test_empty_snapshot_returns_zero_metrics(self) -> None:
        """空快照归约安全返回零统计量而不抛除零异常。"""
        empty = self.reducer.merge_snapshots([], rule_epoch=self.epoch)
        feats, label = self.reducer.summarize_snapshot(empty)
        self.assertEqual(len(feats), 6)
        self.assertEqual(label.count, 0)
        self.assertEqual(label.variance, 0.0)


if __name__ == "__main__":
    unittest.main()
