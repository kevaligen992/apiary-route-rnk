"""apiary_state 子包单元测试：SQLite WAL 持久化、幂等回执、乐观锁冲突与分片撤回回滚。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from apiary_route_rnk.apiary_state import (
    ApiaryStateStore,
    IdempotencyConflictError,
    ShardNotFoundError,
    StateConflictError,
)
from apiary_route_rnk.bloom_ingest import BloomIngestEngine, RouteCandidate
from apiary_route_rnk.nectar_norm import NectarNormalizer
from apiary_route_rnk.pesticide_gate import PesticideSafetyGate
from apiary_route_rnk.route_ranker import ApiaryRouteRanker, RankerRuleConfig


class TestApiaryState(unittest.TestCase):
    def setUp(self) -> None:
        self.epoch = "2026-spring-v1"
        self.cfg = RankerRuleConfig(rule_epoch=self.epoch)
        self.store = ApiaryStateStore(":memory:")
        self.store.ensure_rule_version(self.cfg)

    def tearDown(self) -> None:
        self.store.close()

    def _compute_batch_deltas(self, shard_id: str, seed_offset: int, base_ranker: ApiaryRouteRanker):
        ingest = BloomIngestEngine()
        norm = NectarNormalizer()
        gate = PesticideSafetyGate()
        cands = [
            RouteCandidate(
                site_code=f"{shard_id}-SITE-{i}",
                shard_id=shard_id,
                rule_epoch=self.epoch,
                flora_code="rapeseed_south",
                bloom_day=60 + i,
                sequence_no=seed_offset + i,
                hive_count=45 + i * 10,
                nectar_yield_kg=38.0 + seed_offset + i * 3.0,
                accumulated_temp_c=1450.0 + i * 30.0,
                sunshine_hours=175.0 + i * 5.0,
                transfer_distance_km=200.0 + i * 25.0,
                colony_density=20.0 + i * 2.0,
                altitude_m=950.0 + i * 50.0,
                forage_label=0.45 + 0.1 * i,
            )
            for i in range(4)
        ]
        frame = ingest.ingest_batch(f"b-{shard_id}", self.epoch, cands)
        res = norm.transform_frame(frame)
        gated = gate.evaluate_batch(self.epoch, res.rows).active_items
        base_ranker.accumulate_micro_batch(gated)
        updated, _, _, deltas = base_ranker.apply_accumulated_step()
        return updated, deltas, len(gated)

    def test_idempotent_receipt_dedup_and_digest_conflict(self) -> None:
        """同 batch_id 同摘要返回幂等回执不推进版本；同 batch_id 异摘要抛出冲突。"""
        ranker = ApiaryRouteRanker(self.cfg)
        updated, deltas, active = self._compute_batch_deltas("sh-alpha", 1, ranker)

        rec1, ckpt1 = self.store.commit_batch_checkpoint("batch-001", "digest-aaa", updated, deltas, active)
        self.assertFalse(rec1.idempotent_replay)
        self.assertEqual(ckpt1.checkpoint_version, 2)

        rec2, ckpt2 = self.store.commit_batch_checkpoint("batch-001", "digest-aaa", updated, deltas, active)
        self.assertTrue(rec2.idempotent_replay)
        self.assertEqual(ckpt2.checkpoint_version, 2)

        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_batch_checkpoint("batch-001", "digest-bbb", updated, deltas, active)

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        """提交过期 expected_version 触发 StateConflictError 且不写入脏数据。"""
        ranker = ApiaryRouteRanker(self.cfg)
        updated, deltas, active = self._compute_batch_deltas("sh-lock", 1, ranker)
        self.store.commit_batch_checkpoint("b-lock-1", "d1", updated, deltas, active, expected_version=1)

        updated2, deltas2, active2 = self._compute_batch_deltas("sh-lock-2", 10, ranker)
        with self.assertRaises(StateConflictError):
            self.store.commit_batch_checkpoint("b-lock-2", "d2", updated2, deltas2, active2, expected_version=1)

        self.assertEqual(self.store.get_latest_checkpoint().checkpoint_version, 2)

    def test_late_shard_retraction_rolls_back_deterministically(self) -> None:
        """撤回污染片区分片后，剩余分片确定性重放结果与从未摄入该分片完全一致。"""
        r_both = ApiaryRouteRanker(self.cfg)
        w1, d1, a1 = self._compute_batch_deltas("sh-clean", 1, r_both)
        self.store.commit_batch_checkpoint("b-clean", "dc", w1, d1, a1)

        w2, d2, a2 = self._compute_batch_deltas("sh-polluted", 20, r_both)
        self.store.commit_batch_checkpoint("b-polluted", "dp", w2, d2, a2)

        retract = self.store.retract_shard("sh-polluted", reason="late_spray_report")
        self.assertEqual(retract.retracted_batches, ("b-polluted",))
        self.assertEqual(retract.remaining_active_shards, ("sh-clean",))
        self.assertEqual(retract.new_checkpoint.weights, w1.weights)
        self.assertEqual(retract.new_checkpoint.bias, w1.bias)
        self.assertEqual(retract.new_checkpoint.step_count, 1)

    def test_retract_unknown_or_already_retracted_shard_raises(self) -> None:
        """撤回不存在分片抛出 ShardNotFoundError。"""
        with self.assertRaises(ShardNotFoundError):
            self.store.retract_shard("non-existent-shard")

    def test_rule_epoch_switch_creates_fresh_checkpoint(self) -> None:
        """切换规则代次写入新版本检查点并更新 state_head。"""
        summer_cfg = RankerRuleConfig(
            rule_epoch="2026-summer-v2",
            initial_weights=(0.3, 0.2, 0.1, -0.2, -0.1, 0.2),
            initial_bias=0.12,
        )
        rule_rec, ckpt = self.store.ensure_rule_version(summer_cfg, switch_active=True)
        self.assertEqual(rule_rec.rule_epoch, "2026-summer-v2")
        self.assertEqual(ckpt.rule_epoch, "2026-summer-v2")
        self.assertEqual(ckpt.checkpoint_version, 2)
        self.assertEqual(ckpt.bias, 0.12)
        self.assertEqual(len(self.store.list_rule_versions()), 2)

    def test_sqlite_wal_persistence_across_reopen(self) -> None:
        """真实文件型 SQLite 开启 WAL 模式，关闭重开后完整恢复检查点与回执。"""
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "apiary.sqlite3")
            s1 = ApiaryStateStore(db_file)
            s1.ensure_rule_version(self.cfg)
            ranker = ApiaryRouteRanker(self.cfg)
            w1, d1, a1 = self._compute_batch_deltas("sh-wal", 5, ranker)
            s1.commit_batch_checkpoint("b-wal-1", "dw1", w1, d1, a1)
            s1.close()

            s2 = ApiaryStateStore(db_file)
            try:
                latest = s2.get_latest_checkpoint()
                self.assertEqual(latest.checkpoint_version, 2)
                self.assertEqual(latest.weights, w1.weights)
                overview = s2.get_state_overview()
                self.assertEqual(overview["active_shard_count"], 1)
                self.assertEqual(len(overview["recent_receipts"]), 1)
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
