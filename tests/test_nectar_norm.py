"""nectar_norm 子包单元测试：版本化特征缩放、哨兵隔离、极端尺度压缩与零方差保护。"""

from __future__ import annotations

import math
import unittest

from apiary_route_rnk.bloom_ingest import BloomIngestEngine, RouteCandidate
from apiary_route_rnk.nectar_norm import (
    NectarNormalizer,
    NormProfile,
    compress_extreme_scalar,
    is_missing_sentinel,
)


class TestNectarNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.ingest = BloomIngestEngine()
        self.norm = NectarNormalizer()
        self.epoch = "2026-spring-v1"

    def test_missing_sentinel_detection_and_isolation(self) -> None:
        """None、NaN、Inf 与 -999/-9999 哨兵被隔离且不污染均值方差拟合。"""
        for val in (None, "", float("nan"), float("inf"), float("-inf"), -999.0, -9999.0):
            self.assertTrue(is_missing_sentinel(val))
        self.assertFalse(is_missing_sentinel(0.0))
        self.assertFalse(is_missing_sentinel(42.5))

        candidates = [
            RouteCandidate("S1", "sh1", self.epoch, "rapeseed_south", 60, 1, 50, 30.0, 1400.0, 160.0, 200.0, 20.0, 1000.0),
            RouteCandidate("S2", "sh1", self.epoch, "rapeseed_south", 61, 2, 50, 50.0, 1600.0, 200.0, 300.0, 30.0, 1200.0),
            RouteCandidate("S3", "sh1", self.epoch, "rapeseed_south", 62, 3, 50, -9999.0, float("nan"), None, float("inf"), -999.0, 1100.0),
        ]
        frame = self.ingest.ingest_batch("b-miss", self.epoch, candidates)
        profile = self.norm.fit_profile(self.epoch, frame.slots)
        self.assertAlmostEqual(profile.centers[0], 40.0, places=6)
        self.assertAlmostEqual(profile.centers[1], 1500.0, places=6)

        res = self.norm.transform_frame(frame, profile=profile)
        s3_row = next(r for r in res.active_rows if r.site_code == "S3")
        self.assertTrue(s3_row.has_missing_feature(0))
        self.assertTrue(s3_row.has_missing_feature(1))
        self.assertTrue(s3_row.has_missing_feature(2))
        self.assertTrue(s3_row.has_missing_feature(3))
        self.assertTrue(s3_row.has_missing_feature(4))
        self.assertFalse(s3_row.has_missing_feature(5))
        for feat in s3_row.features:
            self.assertTrue(math.isfinite(feat))
        self.assertEqual(s3_row.features[0], 0.0)

    def test_extreme_scale_1e120_and_1e_neg120_robust_mapping(self) -> None:
        """1e120 超大值与 1e-120 超小值平滑压缩为有限单调值，不溢出也不下溢归零。"""
        big_val, big_flag = compress_extreme_scalar(1e120)
        bigger_val, _ = compress_extreme_scalar(1e240)
        tiny_val, tiny_flag = compress_extreme_scalar(1e-120)
        neg_big, _ = compress_extreme_scalar(-1e120)

        self.assertTrue(big_flag)
        self.assertTrue(tiny_flag)
        self.assertTrue(math.isfinite(big_val * big_val))
        self.assertGreater(bigger_val, big_val)
        self.assertEqual(neg_big, -big_val)
        self.assertGreater(tiny_val, 0.0)
        self.assertTrue(math.isfinite(tiny_val * tiny_val))

        candidates = [
            RouteCandidate("EXT-1", "sh1", self.epoch, "acacia_north", 125, 1, 40, 1e120, 1500.0, 1e-120, 200.0, 20.0, 900.0),
            RouteCandidate("EXT-2", "sh1", self.epoch, "acacia_north", 126, 2, 40, 45.0, 1600.0, 180.0, 250.0, 25.0, 950.0),
        ]
        frame = self.ingest.ingest_batch("b-ext", self.epoch, candidates)
        profile = self.norm.fit_profile(self.epoch, frame.slots)
        res = self.norm.transform_frame(frame, profile=profile)
        self.assertGreaterEqual(res.extreme_compressed_count, 2)
        for row in res.active_rows:
            for val in row.features:
                self.assertTrue(math.isfinite(val))

    def test_zero_variance_protection_no_nan(self) -> None:
        """常量列（零方差）归一化安全输出 0.0，记录 zero_var_fields 且不除零。"""
        candidates = [
            RouteCandidate(f"ZV-{i}", "sh1", self.epoch, "jujube_plain", 150 + i, i, 50, 45.0, 1600.0, 180.0, 250.0, 20.0, 100.0 + i * 10)
            for i in range(4)
        ]
        frame = self.ingest.ingest_batch("b-zv", self.epoch, candidates)
        profile = self.norm.fit_profile(self.epoch, frame.slots)
        self.assertIn("nectar_yield_kg", profile.zero_var_fields)
        self.assertIn("colony_density", profile.zero_var_fields)
        self.assertNotIn("altitude_m", profile.zero_var_fields)

        res = self.norm.transform_frame(frame, profile=profile)
        for row in res.active_rows:
            self.assertEqual(row.features[0], 0.0)
            self.assertEqual(row.features[4], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in row.features))

    def test_padding_slots_do_not_pollute_profile(self) -> None:
        """被掩码的空蜂箱槽即使携带极端数值也不影响正常样本的归一化中心。"""
        candidates = [
            RouteCandidate("OK-1", "sh1", self.epoch, "rapeseed_south", 70, 1, 40, 40.0, 1400.0, 160.0, 200.0, 20.0, 900.0),
            RouteCandidate("OK-2", "sh1", self.epoch, "rapeseed_south", 71, 2, 40, 60.0, 1600.0, 200.0, 300.0, 30.0, 1100.0),
            RouteCandidate("PAD-X", "sh1", self.epoch, "rapeseed_south", 72, 3, 0, 999999.0, 999999.0, 999999.0, 1.0, 1.0, 1.0, is_padding=True),
        ]
        frame = self.ingest.ingest_batch("b-pad-iso", self.epoch, candidates)
        profile = self.norm.fit_profile(self.epoch, frame.slots)
        self.assertAlmostEqual(profile.centers[0], 50.0, places=6)
        self.assertEqual(profile.sample_count, 2)

    def test_profile_rule_epoch_lock_rejects_mismatch(self) -> None:
        """跨规则代次复用归一化档案必须抛出 ValueError。"""
        other_profile = NormProfile(
            rule_epoch="2026-summer-v2",
            centers=(40.0, 1500.0, 180.0, 300.0, 25.0, 1000.0),
            scales=(10.0, 200.0, 30.0, 100.0, 10.0, 500.0),
            zero_var_fields=(),
            sample_count=10,
        )
        frame = self.ingest.ingest_batch(
            "b-ep",
            self.epoch,
            [RouteCandidate("S1", "sh1", self.epoch, "rapeseed_south", 65, 1, 30, 45.0)],
        )
        with self.assertRaises(ValueError):
            self.norm.transform_frame(frame, profile=other_profile)

    def test_zscore_clipping_bounds_outlier_features(self) -> None:
        """极端离群特征在缩放后被裁剪在 [-12.0, 12.0] 安全界限内。"""
        profile = NormProfile(
            rule_epoch=self.epoch,
            centers=(40.0, 1500.0, 180.0, 300.0, 25.0, 1000.0),
            scales=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            zero_var_fields=(),
            sample_count=10,
        )
        frame = self.ingest.ingest_batch(
            "b-clip",
            self.epoch,
            [RouteCandidate("OUT", "sh1", self.epoch, "rapeseed_south", 66, 1, 30, 5000.0, 1500.0, 180.0, -5000.0, 25.0, 1000.0)],
        )
        res = self.norm.transform_frame(frame, profile=profile)
        row = res.active_rows[0]
        self.assertEqual(row.features[0], 12.0)
        self.assertEqual(row.features[3], -12.0)


if __name__ == "__main__":
    unittest.main()
