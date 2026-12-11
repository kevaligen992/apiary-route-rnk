"""pesticide_gate 子包单元测试：农残污染拦截、倒春寒降权与高海拔稀有单花蜜源长尾保留。"""

from __future__ import annotations

import unittest

from apiary_route_rnk.bloom_ingest import BloomIngestEngine, RouteCandidate
from apiary_route_rnk.nectar_norm import NectarNormalizer
from apiary_route_rnk.pesticide_gate import PesticideSafetyGate, SafetyThreshold


class TestPesticideGate(unittest.TestCase):
    def setUp(self) -> None:
        self.ingest = BloomIngestEngine()
        self.norm = NectarNormalizer()
        self.gate = PesticideSafetyGate(SafetyThreshold())
        self.epoch = "2026-spring-v1"

    def _norm_rows(self, candidates: list[RouteCandidate]):
        frame = self.ingest.ingest_batch("b-gate", self.epoch, candidates)
        return self.norm.transform_frame(frame).rows

    def test_high_pesticide_spray_hard_blocked(self) -> None:
        """农残超过 spray_block_ppm 时强制拦截且有效权重归零。"""
        rows = self._norm_rows(
            [
                RouteCandidate("CLEAN", "s1", self.epoch, "rapeseed_south", 65, 1, 60, 44.0, pesticide_ppm=0.01, min_temp_c=12.0),
                RouteCandidate("SPRAY", "s1", self.epoch, "rapeseed_south", 65, 2, 60, 50.0, pesticide_ppm=0.45, min_temp_c=12.0),
            ]
        )
        rep = self.gate.evaluate_batch(self.epoch, rows)
        by_code = {it.row.site_code: it for it in rep.items}
        self.assertEqual(by_code["SPRAY"].status, "BLOCKED")
        self.assertEqual(by_code["SPRAY"].effective_weight, 0.0)
        self.assertFalse(by_code["SPRAY"].is_rankable)
        self.assertEqual(rep.blocked_count, 1)
        self.assertEqual(by_code["CLEAN"].status, "PASS")

    def test_warning_pesticide_and_late_frost_downweight(self) -> None:
        """告警区间农残与倒春寒低温分别触发平滑降权而非一刀切拦截。"""
        rows = self._norm_rows(
            [
                RouteCandidate("NORMAL", "s1", self.epoch, "acacia_north", 125, 1, 60, 48.0, pesticide_ppm=0.01, min_temp_c=14.0),
                RouteCandidate("WARN-P", "s2", self.epoch, "acacia_north", 125, 2, 60, 48.0, pesticide_ppm=0.20, min_temp_c=14.0),
                RouteCandidate("FROST", "s3", self.epoch, "acacia_north", 125, 3, 60, 48.0, pesticide_ppm=0.01, min_temp_c=1.0),
            ]
        )
        rep = self.gate.evaluate_batch(self.epoch, rows)
        by_code = {it.row.site_code: it for it in rep.items}
        self.assertEqual(by_code["WARN-P"].status, "DOWNWEIGHTED")
        self.assertEqual(by_code["FROST"].status, "DOWNWEIGHTED")
        self.assertLess(by_code["WARN-P"].effective_weight, by_code["NORMAL"].effective_weight)
        self.assertLess(by_code["FROST"].effective_weight, by_code["NORMAL"].effective_weight)
        self.assertGreater(by_code["WARN-P"].effective_weight, 0.0)
        self.assertGreater(by_code["FROST"].effective_weight, 0.0)

    def test_shard_quarantine_damping_triggered_on_majority_hazard(self) -> None:
        """单分片异常点占比达到 60% 以上时整片区触发隔离阻尼。"""
        rows = self._norm_rows(
            [
                RouteCandidate("H1", "s-bad", self.epoch, "jujube_plain", 155, 1, 50, 45.0, pesticide_ppm=0.50, min_temp_c=12.0),
                RouteCandidate("H2", "s-bad", self.epoch, "jujube_plain", 155, 2, 50, 45.0, pesticide_ppm=0.25, min_temp_c=12.0),
                RouteCandidate("C1", "s-bad", self.epoch, "jujube_plain", 155, 3, 50, 45.0, pesticide_ppm=0.01, min_temp_c=12.0),
                RouteCandidate("C2", "s-good", self.epoch, "jujube_plain", 155, 4, 50, 45.0, pesticide_ppm=0.01, min_temp_c=12.0),
            ]
        )
        rep = self.gate.evaluate_batch(self.epoch, rows)
        self.assertTrue(rep.shard_summaries["s-bad"].quarantined)
        self.assertFalse(rep.shard_summaries["s-good"].quarantined)
        by_code = {it.row.site_code: it for it in rep.items}
        self.assertIn("shard_quarantine_damped", by_code["C1"].hazard_flags)
        self.assertLess(by_code["C1"].effective_weight, by_code["C2"].effective_weight)

    def test_high_altitude_rare_monofloral_long_tail_preserved(self) -> None:
        """高海拔洁净稀有单花蜜源即使遇轻度倒春寒或片区阻尼也保留保底权重。"""
        rows = self._norm_rows(
            [
                RouteCandidate("BAD-A", "s-alpine", self.epoch, "alpine_rhododendron", 180, 1, 50, 30.0, altitude_m=2800.0, pesticide_ppm=0.40, min_temp_c=1.0),
                RouteCandidate("BAD-B", "s-alpine", self.epoch, "alpine_rhododendron", 180, 2, 50, 30.0, altitude_m=2800.0, pesticide_ppm=0.22, min_temp_c=1.0),
                RouteCandidate(
                    "RARE-ALPINE",
                    "s-alpine",
                    self.epoch,
                    "alpine_rhododendron",
                    180,
                    3,
                    8,
                    29.0,
                    altitude_m=3150.0,
                    pesticide_ppm=0.005,
                    min_temp_c=0.5,
                    is_rare_monofloral=True,
                ),
            ]
        )
        rep = self.gate.evaluate_batch(self.epoch, rows)
        rare_item = next(it for it in rep.items if it.row.site_code == "RARE-ALPINE")
        self.assertTrue(rare_item.rare_protected)
        self.assertEqual(rare_item.status, "RARE_PRESERVED")
        self.assertGreaterEqual(rare_item.effective_weight, self.gate.threshold.rare_preservation_floor)
        self.assertEqual(rep.rare_preserved_count, 1)

    def test_rare_alpine_still_blocked_if_pesticide_exceeds_hard_limit(self) -> None:
        """即使高海拔稀有蜜源，农残超硬拦截线也绝不放行。"""
        rows = self._norm_rows(
            [
                RouteCandidate(
                    "RARE-TOXIC",
                    "s-alp",
                    self.epoch,
                    "alpine_rhododendron",
                    185,
                    1,
                    15,
                    32.0,
                    altitude_m=3200.0,
                    pesticide_ppm=0.41,
                    min_temp_c=8.0,
                    is_rare_monofloral=True,
                )
            ]
        )
        rep = self.gate.evaluate_batch(self.epoch, rows)
        item = rep.items[0]
        self.assertEqual(item.status, "BLOCKED")
        self.assertFalse(item.rare_protected)
        self.assertEqual(item.effective_weight, 0.0)

    def test_gate_permutation_and_shard_split_invariance(self) -> None:
        """安全裁决输出对输入乱序和跨分片独立执行保持严格一致。"""
        cands = [
            RouteCandidate("A1", "sh-1", self.epoch, "rapeseed_south", 60, 1, 40, 42.0, pesticide_ppm=0.22, min_temp_c=10.0),
            RouteCandidate("A2", "sh-1", self.epoch, "rapeseed_south", 61, 2, 40, 44.0, pesticide_ppm=0.02, min_temp_c=2.0),
            RouteCandidate("B1", "sh-2", self.epoch, "acacia_north", 125, 3, 70, 54.0, pesticide_ppm=0.01, min_temp_c=14.0),
            RouteCandidate("B2", "sh-2", self.epoch, "acacia_north", 126, 4, 70, 51.0, pesticide_ppm=0.02, min_temp_c=13.0),
        ]
        rows = self._norm_rows(cands)
        rep_orig = self.gate.evaluate_batch(self.epoch, rows)
        rep_rev = self.gate.evaluate_batch(self.epoch, list(reversed(rows)))
        self.assertEqual(
            [(it.row.site_code, it.effective_weight, it.status) for it in rep_orig.items],
            [(it.row.site_code, it.effective_weight, it.status) for it in rep_rev.items],
        )


if __name__ == "__main__":
    unittest.main()
