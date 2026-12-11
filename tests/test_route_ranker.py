"""route_ranker 子包单元测试：规则代次锁定、微批梯度等价、换版清零隔离与确定性排序。"""

from __future__ import annotations

import unittest

from apiary_route_rnk.bloom_ingest import BloomIngestEngine, RouteCandidate
from apiary_route_rnk.nectar_norm import NectarNormalizer
from apiary_route_rnk.pesticide_gate import PesticideSafetyGate
from apiary_route_rnk.route_ranker import (
    ApiaryRouteRanker,
    EpochMismatchError,
    RankerRuleConfig,
)


class TestRouteRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.epoch = "2026-spring-v1"
        self.config = RankerRuleConfig(rule_epoch=self.epoch)

    def _make_gated(self, count: int = 10, epoch: str | None = None):
        ep = epoch or self.epoch
        ingest = BloomIngestEngine()
        norm = NectarNormalizer()
        gate = PesticideSafetyGate()
        cands = [
            RouteCandidate(
                site_code=f"RT-{i:02d}",
                shard_id=f"sh-{i % 3}",
                rule_epoch=ep,
                flora_code="acacia_north",
                bloom_day=120 + (i % 20),
                sequence_no=i + 1,
                hive_count=40 + i * 5,
                nectar_yield_kg=40.0 + i * 2.1,
                accumulated_temp_c=1500.0 + i * 15.0,
                sunshine_hours=175.0 + i * 3.0,
                transfer_distance_km=140.0 + i * 20.0,
                colony_density=15.0 + i * 1.2,
                altitude_m=700.0 + i * 60.0,
                forage_label=0.35 + (i % 4) * 0.18,
            )
            for i in range(count)
        ]
        frame = ingest.ingest_batch("b-rnk", ep, cands)
        profile = norm.fit_profile(ep, frame.slots)
        res = norm.transform_frame(frame, profile=profile)
        return gate.evaluate_batch(ep, res.rows).active_items

    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        """微批切分（大小 1 / 3）与整批一次步进产出严格等价的权重与偏置。"""
        items = self._make_gated(11)
        r_full = ApiaryRouteRanker(self.config)
        r_full.accumulate_micro_batch(items)
        w_full, _, _, _ = r_full.apply_accumulated_step()

        r_micro = ApiaryRouteRanker(self.config)
        for idx in range(0, len(items), 3):
            r_micro.accumulate_micro_batch(items[idx : idx + 3])
        w_micro, _, _, _ = r_micro.apply_accumulated_step()

        r_single = ApiaryRouteRanker(self.config)
        for item in items:
            r_single.accumulate_micro_batch([item])
        w_single, _, _, _ = r_single.apply_accumulated_step()

        self.assertEqual(w_full.weights, w_micro.weights)
        self.assertEqual(w_full.bias, w_micro.bias)
        self.assertEqual(w_full.weights, w_single.weights)
        self.assertEqual(w_full.bias, w_single.bias)

    def test_rule_epoch_switch_flushes_pending_gradients(self) -> None:
        """切换规则代次时强制清零挂起的微批梯度，旧代次梯度不得泄漏到新代次。"""
        items = self._make_gated(6)
        ranker = ApiaryRouteRanker(self.config)
        ranker.accumulate_micro_batch(items[:3])
        self.assertGreater(ranker.pending_accum.active_count, 0)
        self.assertEqual(ranker.pending_accum.micro_batch_count, 1)

        new_cfg = RankerRuleConfig(rule_epoch="2026-summer-v2", learning_rate=0.03)
        discarded = ranker.switch_rule_epoch(new_cfg, reset_weights=True)
        self.assertEqual(discarded, 1)
        self.assertEqual(ranker.pending_accum.active_count, 0)
        self.assertEqual(ranker.pending_accum.weight_sum_int, 0)
        self.assertEqual(ranker.pending_accum.grad_sums_int, (0, 0, 0, 0, 0, 0))
        self.assertEqual(ranker.weights.rule_epoch, "2026-summer-v2")

    def test_cross_epoch_sample_rejected(self) -> None:
        """向当前代次精排器混入旧代次样本时必须抛出 EpochMismatchError。"""
        ranker = ApiaryRouteRanker(self.config)
        other_items = self._make_gated(4, epoch="2026-autumn-v3")
        with self.assertRaises(EpochMismatchError):
            ranker.accumulate_micro_batch(other_items)
        with self.assertRaises(EpochMismatchError):
            ranker.score_candidates(other_items)

    def test_gradient_clipping_respects_max_grad_norm(self) -> None:
        """超小 max_grad_norm 下触发梯度裁剪并限制单步权重变化幅度。"""
        items = self._make_gated(8)
        tight_cfg = RankerRuleConfig(
            rule_epoch=self.epoch,
            learning_rate=0.5,
            max_grad_norm=0.05,
        )
        ranker = ApiaryRouteRanker(tight_cfg)
        ranker.accumulate_micro_batch(items)
        updated, grad_norm, clipped, _ = ranker.apply_accumulated_step()
        self.assertTrue(clipped)
        self.assertGreater(grad_norm, 0.05)
        delta_sq = sum(
            (a - b) * (a - b) for a, b in zip(updated.weights, tight_cfg.initial_weights)
        ) + (updated.bias - tight_cfg.initial_bias) ** 2
        self.assertLessEqual(delta_sq ** 0.5, tight_cfg.learning_rate * tight_cfg.max_grad_norm + 1e-12)

    def test_deterministic_tie_breaking_on_equal_scores(self) -> None:
        """得分完全相同时按 site_code 与 shard_id 字典序确定性排列。"""
        ingest = BloomIngestEngine()
        norm = NectarNormalizer()
        gate = PesticideSafetyGate()
        cands = [
            RouteCandidate("SITE-C", "sh1", self.epoch, "rapeseed_south", 60, 1, 50, 40.0, 1500.0, 180.0, 200.0, 20.0, 1000.0),
            RouteCandidate("SITE-A", "sh2", self.epoch, "rapeseed_south", 60, 2, 50, 40.0, 1500.0, 180.0, 200.0, 20.0, 1000.0),
            RouteCandidate("SITE-B", "sh1", self.epoch, "rapeseed_south", 60, 3, 50, 40.0, 1500.0, 180.0, 200.0, 20.0, 1000.0),
        ]
        frame = ingest.ingest_batch("b-tie", self.epoch, cands)
        res = norm.transform_frame(frame)
        gated = gate.evaluate_batch(self.epoch, res.rows).active_items

        ranker = ApiaryRouteRanker(self.config)
        r1 = ranker.score_candidates(gated)
        r2 = ranker.score_candidates(list(reversed(gated)))
        self.assertEqual([x.site_code for x in r1], ["SITE-A", "SITE-B", "SITE-C"])
        self.assertEqual([x.site_code for x in r2], ["SITE-A", "SITE-B", "SITE-C"])

    def test_shard_delta_merge_matches_direct_accumulation(self) -> None:
        """各分片独立计算的 ShardGradientDelta 经合并后与整体步进完全一致。"""
        items = self._make_gated(12)
        by_shard: dict[str, list] = {}
        for it in items:
            by_shard.setdefault(it.row.shard_id, []).append(it)

        deltas = []
        for rows in by_shard.values():
            sub = ApiaryRouteRanker(self.config)
            acc = sub.accumulate_micro_batch(rows)
            deltas.extend(acc.per_shard.values())

        merged_ranker = ApiaryRouteRanker(self.config)
        merged_acc = merged_ranker.merge_shard_deltas(deltas)
        w_merged, _, _, _ = merged_ranker.apply_accumulated_step(external_accum=merged_acc)

        direct_ranker = ApiaryRouteRanker(self.config)
        direct_ranker.accumulate_micro_batch(items)
        w_direct, _, _, _ = direct_ranker.apply_accumulated_step()

        self.assertEqual(w_merged.weights, w_direct.weights)
        self.assertEqual(w_merged.bias, w_direct.bias)


if __name__ == "__main__":
    unittest.main()
