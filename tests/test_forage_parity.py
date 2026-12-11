"""forage_parity 子包单元测试：批前/批后排序对账、五态等价校验与 O(N) 性能基准。"""

from __future__ import annotations

import unittest

from apiary_route_rnk.bloom_ingest import BloomIngestEngine
from apiary_route_rnk.forage_parity import ForageParityAuditor, generate_synthetic_routes
from apiary_route_rnk.nectar_norm import NectarNormalizer
from apiary_route_rnk.pesticide_gate import PesticideSafetyGate
from apiary_route_rnk.route_ranker import ApiaryRouteRanker, RankerRuleConfig


class TestForageParity(unittest.TestCase):
    def setUp(self) -> None:
        self.epoch = "2026-spring-v1"
        self.cfg = RankerRuleConfig(rule_epoch=self.epoch)
        self.auditor = ForageParityAuditor()

    def _prepare_gated(self, count: int = 36):
        cands = generate_synthetic_routes(count, rule_epoch=self.epoch, seed=314)
        ingest = BloomIngestEngine()
        norm = NectarNormalizer()
        gate = PesticideSafetyGate()
        frame = ingest.ingest_batch("b-par", self.epoch, cands)
        profile = norm.fit_profile(self.epoch, frame.slots)
        norm_res = norm.transform_frame(frame, profile=profile)
        return gate.evaluate_batch(self.epoch, norm_res.rows).active_items

    def test_five_way_parity_passes_with_zero_drift(self) -> None:
        """单条/微批/合批/乱序/分片五态等价验证零漂移通过。"""
        gated = self._prepare_gated(40)
        report = self.auditor.verify_five_way_parity(self.cfg, gated, micro_batch_size=5, seed=17)
        self.assertTrue(report.passed)
        self.assertTrue(report.order_identical)
        self.assertTrue(report.moment_identical)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)
        self.assertEqual(report.max_score_diff, 0.0)
        self.assertEqual(len(report.topologies), 5)

    def test_five_way_parity_across_prime_micro_batch_sizes(self) -> None:
        """质数微批尺寸（3 与 7）均保持与全量合批一致。"""
        gated = self._prepare_gated(31)
        rep3 = self.auditor.verify_five_way_parity(self.cfg, gated, micro_batch_size=3, seed=5)
        rep7 = self.auditor.verify_five_way_parity(self.cfg, gated, micro_batch_size=7, seed=11)
        self.assertTrue(rep3.passed)
        self.assertTrue(rep7.passed)
        self.assertEqual(rep3.topologies[2].weights, rep7.topologies[1].weights)

    def test_compare_rankings_identical_and_perturbed(self) -> None:
        """批前/批后排序对账精确计算一致率、Top-K 重合度与得分残差。"""
        gated = self._prepare_gated(20)
        ranker = ApiaryRouteRanker(self.cfg)
        before = ranker.score_candidates(gated)
        same_cmp = self.auditor.compare_rankings(before, before, top_k=5)
        self.assertTrue(same_cmp.exact_order_match)
        self.assertEqual(same_cmp.pairwise_concordance, 1.0)
        self.assertEqual(same_cmp.top_k_overlap, 1.0)
        self.assertEqual(same_cmp.max_score_diff, 0.0)

        ranker.accumulate_micro_batch(gated)
        updated, _, _, _ = ranker.apply_accumulated_step()
        after = ranker.score_candidates(gated, weights=updated)
        diff_cmp = self.auditor.compare_rankings(before, after, top_k=5)
        self.assertEqual(diff_cmp.total_compared, len(before))
        self.assertGreater(diff_cmp.max_score_diff, 0.0)
        self.assertGreaterEqual(diff_cmp.pairwise_concordance, 0.5)

    def test_compare_rankings_empty_input_safe(self) -> None:
        """空候选列表对账不抛异常且返回默认一致状态。"""
        empty_cmp = self.auditor.compare_rankings([], [], top_k=5)
        self.assertEqual(empty_cmp.total_compared, 0)
        self.assertTrue(empty_cmp.exact_order_match)

    def test_benchmark_reports_throughput_p95_and_peak_kb(self) -> None:
        """O(N) 性能基准返回有效吞吐量、P95 延迟、tracemalloc 内存峰值且五态通过。"""
        metrics = self.auditor.run_benchmark(routes=180, batch_size=12, rule_config=self.cfg)
        self.assertEqual(metrics.routes, 180)
        self.assertGreater(metrics.throughput_routes_per_sec, 100.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)
        self.assertTrue(metrics.parity_ok)

    def test_synthetic_route_generator_deterministic(self) -> None:
        """同种子构造的合成放蜂候选集完全可复现且包含多片区与稀有蜜源。"""
        r1 = generate_synthetic_routes(50, rule_epoch=self.epoch, seed=888)
        r2 = generate_synthetic_routes(50, rule_epoch=self.epoch, seed=888)
        self.assertEqual(r1, r2)
        self.assertTrue(any(c.is_rare_monofloral for c in r1))
        self.assertTrue(any(c.is_padding for c in r1))


if __name__ == "__main__":
    unittest.main()
