"""bloom_ingest 子包单元测试：花期窗边界裁剪、空蜂箱填充掩码与规范键微批切分。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from apiary_route_rnk.bloom_ingest import (
    BloomIngestEngine,
    FloraWindow,
    RouteCandidate,
    load_flora_windows,
)


class TestBloomIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = BloomIngestEngine()
        self.epoch = "2026-spring-v1"

    def test_bloom_window_half_open_boundary_clipping(self) -> None:
        """花期时间窗为半开区间 [start, end)：start 保留，end 及之后裁剪屏蔽。"""
        candidates = [
            RouteCandidate("SITE-START", "s1", self.epoch, "rapeseed_south", 45, 1, 50),
            RouteCandidate("SITE-LAST-IN", "s1", self.epoch, "rapeseed_south", 104, 2, 50),
            RouteCandidate("SITE-END-OUT", "s1", self.epoch, "rapeseed_south", 105, 3, 50),
            RouteCandidate("SITE-EARLY-OUT", "s1", self.epoch, "rapeseed_south", 44, 4, 50),
        ]
        frame = self.engine.ingest_batch("b-win", self.epoch, candidates)
        active_codes = [s.candidate.site_code for s in frame.active_slots]
        self.assertEqual(active_codes, ["SITE-LAST-IN", "SITE-START"])
        self.assertEqual(frame.audit.window_clipped_count, 2)
        clipped_reasons = {s.candidate.site_code: s.mask_reason for s in frame.masked_slots}
        self.assertEqual(clipped_reasons["SITE-END-OUT"], "bloom_window_clipped")
        self.assertEqual(clipped_reasons["SITE-EARLY-OUT"], "bloom_window_clipped")

    def test_empty_hive_and_padding_slot_masking(self) -> None:
        """is_padding、hive_count<=0 与占位符 site_code 均须被掩码隔离。"""
        candidates = [
            RouteCandidate("SITE-OK", "s1", self.epoch, "acacia_north", 125, 1, 40),
            RouteCandidate("SITE-ZERO-HIVE", "s1", self.epoch, "acacia_north", 125, 2, 0),
            RouteCandidate("PAD", "s1", self.epoch, "acacia_north", 125, 3, 20),
            RouteCandidate("SITE-PAD-FLAG", "s1", self.epoch, "acacia_north", 125, 4, 30, is_padding=True),
            RouteCandidate("", "s1", self.epoch, "acacia_north", 125, 5, 10),
        ]
        frame = self.engine.ingest_batch("b-pad", self.epoch, candidates)
        self.assertEqual(frame.audit.active_count, 1)
        self.assertEqual(frame.audit.padding_masked_count, 4)
        self.assertEqual(frame.active_slots[0].candidate.site_code, "SITE-OK")

    def test_canonical_dedup_keeps_highest_sequence(self) -> None:
        """同分片同点位同日序重复上报时确定性保留最大 sequence_no 记录。"""
        candidates = [
            RouteCandidate("SITE-DUP", "s2", self.epoch, "jujube_plain", 155, 10, 60, nectar_yield_kg=40.0),
            RouteCandidate("SITE-DUP", "s2", self.epoch, "jujube_plain", 155, 25, 65, nectar_yield_kg=52.0),
            RouteCandidate("SITE-DUP", "s2", self.epoch, "jujube_plain", 155, 15, 62, nectar_yield_kg=44.0),
        ]
        frame = self.engine.ingest_batch("b-dup", self.epoch, candidates)
        self.assertEqual(frame.audit.active_count, 1)
        self.assertEqual(frame.audit.duplicate_dropped_count, 2)
        self.assertEqual(frame.active_slots[0].candidate.sequence_no, 25)
        self.assertEqual(frame.active_slots[0].candidate.nectar_yield_kg, 52.0)

    def test_canonical_order_invariant_to_input_permutation(self) -> None:
        """乱序输入经规范键排序后输出完全一致的槽位序列与微批切分。"""
        base = [
            RouteCandidate(f"SITE-{i:02d}", f"s{i % 3}", self.epoch, "vitex_hill", 180 + i, i, 35)
            for i in range(9)
        ]
        f1 = self.engine.ingest_batch("b-ord", self.epoch, base)
        f2 = self.engine.ingest_batch("b-ord", self.epoch, list(reversed(base)))
        self.assertEqual(
            [s.canonical_key for s in f1.active_slots],
            [s.canonical_key for s in f2.active_slots],
        )
        mb1 = self.engine.slice_micro_batches(f1, 4)
        mb2 = self.engine.slice_micro_batches(f2, 4)
        self.assertEqual([len(c) for c in mb1], [4, 4, 1])
        self.assertEqual(
            [[x.canonical_key for x in c] for c in mb1],
            [[x.canonical_key for x in c] for c in mb2],
        )

    def test_utc_timestamp_day_parsing_and_grace_window(self) -> None:
        """UTC ISO-8601 时间戳自动解析日序，且宽限窗可裁剪归并边界观测。"""
        grace_engine = BloomIngestEngine(allow_grace_days=2)
        # 2026-02-13 为年内第 44 天，rapeseed_south 起点 45，在 2 天宽限内
        cand = RouteCandidate(
            "SITE-UTC",
            "s1",
            self.epoch,
            "rapeseed_south",
            bloom_day=10,
            sequence_no=1,
            hive_count=30,
            observed_at="2026-02-13T08:30:00Z",
        )
        frame = grace_engine.ingest_batch("b-utc", self.epoch, [cand])
        self.assertEqual(frame.audit.active_count, 1)
        slot = frame.active_slots[0]
        self.assertTrue(slot.window_clipped)
        self.assertEqual(slot.clipped_bloom_day, 45)

    def test_load_custom_windows_and_shard_partitioning(self) -> None:
        """支持从 JSON 文件加载自定义花期窗并按分片确定性切分。"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "windows.json"
            cfg.write_text(
                json.dumps(
                    {
                        "windows": [
                            {
                                "flora_code": "wild_thyme",
                                "species_name": "高原百里香",
                                "region_code": "gansu",
                                "bloom_start_day": 150,
                                "bloom_end_day": 210,
                                "peak_nectar_kg": 33.0,
                                "is_rare_monofloral": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            windows = load_flora_windows(cfg)
            self.assertIn("wild_thyme", windows)
            eng = BloomIngestEngine(windows=windows)
            eng.register_window(FloraWindow("clover_west", "白三叶", "xinjiang", 130, 190, 40.0, False))
            frame = eng.ingest_batch(
                "b-part",
                self.epoch,
                [
                    RouteCandidate("A1", "shard-b", self.epoch, "wild_thyme", 165, 1, 20),
                    RouteCandidate("A2", "shard-a", self.epoch, "clover_west", 160, 2, 25),
                ],
            )
            parts = eng.partition_by_shard(frame)
            self.assertEqual(list(parts.keys()), ["shard-a", "shard-b"])
            self.assertTrue(parts["shard-b"][0].resolved_rare)


if __name__ == "__main__":
    unittest.main()
