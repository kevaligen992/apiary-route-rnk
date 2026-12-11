"""撤回语义端到端测试：恢复权重/路线榜与从未摄入一致、旧榜失效判定与并发入账。"""

from __future__ import annotations

import threading
import time
import unittest

from apiary_route_rnk.apiary_state import RetractedBatchError
from apiary_route_rnk.forage_parity import generate_synthetic_routes
from apiary_route_rnk.pipeline import ApiaryRankingPipeline


def _on_shard(count: int, shard_id: str, seed: int):
    return [
        type(c)(**{**c.to_dict(), "shard_id": shard_id})
        for c in generate_synthetic_routes(count, seed=seed)
    ]


class TestRetractionConsistency(unittest.TestCase):
    def setUp(self) -> None:
        # 每个用例都从干净的内存状态库开始
        self.pipe = ApiaryRankingPipeline(db_path=":memory:")
        self.epoch = self.pipe.ranker.weights.rule_epoch

    def tearDown(self) -> None:
        self.pipe.close()

    def _clean_control(self):
        return ApiaryRankingPipeline(db_path=":memory:")

    def test_rollback_equals_never_received_after_later_batches(self) -> None:
        """撤回中间污染分片后，恢复权重与后续批次路线榜与从未收到该分片完全一致。"""
        a = _on_shard(6, "sh-clean-a", 11)
        b = _on_shard(6, "sh-polluted-b", 12)
        c = _on_shard(6, "sh-clean-c", 13)
        pipe = self.pipe
        pipe.process_rank_batch("A", a, verify_parity=False)
        pipe.process_rank_batch("B", b, verify_parity=False)
        pipe.process_rank_batch("C", c, verify_parity=False)

        ret = pipe.retract_shard("sh-polluted-b")

        ctrl = self._clean_control()
        try:
            ctrl.process_rank_batch("A", a, verify_parity=False)
            clean_c = ctrl.process_rank_batch("C", c, verify_parity=False)
        finally:
            ctrl.close()

        self.assertEqual(tuple(ret.new_checkpoint.weights), tuple(clean_c["weights"]))
        self.assertEqual(ret.new_checkpoint.bias, clean_c["bias"])
        self.assertEqual(ret.new_checkpoint.step_count, 2)

        # 幸存批次 C 的幂等重放必须返回按恢复权重重算的干净榜，而不是撤回前的失准榜。
        replay_c = pipe.process_rank_batch("C", c, verify_parity=False)
        self.assertTrue(replay_c["idempotent_replay"])
        self.assertEqual(replay_c["ranked_routes"], clean_c["ranked_routes"])
        self.assertEqual(tuple(replay_c["weights"]), tuple(clean_c["weights"]))
        self.assertIn("C", ret.replayed_batches)

    def test_first_batch_rebuilds_normalization_profile(self) -> None:
        """撤回首批次后，归一化档案与权重均按存活数据重建，新批次与干净对照一致。"""
        a = _on_shard(6, "sh-first", 31)
        b = _on_shard(6, "sh-second", 32)
        d = _on_shard(7, "sh-later", 33)
        pipe = self.pipe
        pipe.process_rank_batch("A", a, verify_parity=False)
        pipe.process_rank_batch("B", b, verify_parity=False)
        pipe.retract_shard("sh-first")
        post = pipe.process_rank_batch("D", d, verify_parity=False)

        ctrl = self._clean_control()
        try:
            ctrl.process_rank_batch("B", b, verify_parity=False)
            clean_d = ctrl.process_rank_batch("D", d, verify_parity=False)
        finally:
            ctrl.close()

        self.assertEqual(tuple(post["weights"]), tuple(clean_d["weights"]))
        self.assertEqual(post["ranked_routes"], clean_d["ranked_routes"])

    def test_batch_spanning_retracted_and_kept_shards_keeps_only_survivors(self) -> None:
        """跨多分片批次仅剔除被撤回分片的候选行，其余行按恢复轨迹重放。"""
        mixed = [
            type(c)(**{**c.to_dict(), "shard_id": ("sh-keep" if i % 2 == 0 else "sh-drop")})
            for i, c in enumerate(generate_synthetic_routes(10, seed=41))
        ]
        other = _on_shard(5, "sh-other", 42)
        pipe = self.pipe
        pipe.process_rank_batch("M", mixed, verify_parity=False)
        pipe.process_rank_batch("O", other, verify_parity=False)
        pipe.retract_shard("sh-drop")

        survivors = [c for c in mixed if c.shard_id == "sh-keep"]
        ctrl = self._clean_control()
        try:
            ctrl.process_rank_batch("M", survivors, verify_parity=False)
            clean_o = ctrl.process_rank_batch("O", other, verify_parity=False)
        finally:
            ctrl.close()

        replay_o = pipe.process_rank_batch("O", other, verify_parity=False)
        self.assertEqual(replay_o["ranked_routes"], clean_o["ranked_routes"])
        self.assertEqual(tuple(replay_o["weights"]), tuple(clean_o["weights"]))

    def test_retracted_batch_cannot_be_resubmitted_to_serve_stale_board(self) -> None:
        """数据已撤回的批次不得重发旧榜，必须换新 batch_id。"""
        a = _on_shard(6, "sh-sole", 51)
        pipe = self.pipe
        pipe.process_rank_batch("ONLY", a, verify_parity=False)
        pipe.retract_shard("sh-sole")
        with self.assertRaises(RetractedBatchError):
            pipe.process_rank_batch("ONLY", a, verify_parity=False)

    def test_sequential_retraction_of_spanning_batch_fully_invalidates_it(self) -> None:
        """先撤一个分片、再撤另一个，跨片批次最终整体失效且权重退化为干净对照。"""
        mixed = [
            type(c)(**{**c.to_dict(), "shard_id": ("sh-x" if i % 2 == 0 else "sh-y")})
            for i, c in enumerate(generate_synthetic_routes(10, seed=61))
        ]
        a = _on_shard(5, "sh-a", 62)
        b = _on_shard(5, "sh-b", 63)
        pipe = self.pipe
        pipe.process_rank_batch("A", a, verify_parity=False)
        pipe.process_rank_batch("M", mixed, verify_parity=False)
        pipe.process_rank_batch("B", b, verify_parity=False)
        pipe.retract_shard("sh-x")
        final = pipe.retract_shard("sh-y")

        ctrl = self._clean_control()
        try:
            ctrl.process_rank_batch("A", a, verify_parity=False)
            clean_b = ctrl.process_rank_batch("B", b, verify_parity=False)
        finally:
            ctrl.close()
        self.assertEqual(tuple(final.new_checkpoint.weights), tuple(clean_b["weights"]))
        with self.assertRaises(RetractedBatchError):
            pipe.process_rank_batch("M", mixed, verify_parity=False)

    def test_concurrent_submit_and_retraction_accounts_within_two_seconds(self) -> None:
        """已有三百批时，与撤回并发提交的新批须在两秒内完整入账并按恢复权重出榜。"""
        for idx in range(300):
            self.pipe.process_rank_batch(
                f"hist-{idx}", generate_synthetic_routes(8, rule_epoch=self.epoch, seed=idx), verify_parity=False,
            )
        new_batch = _on_shard(9, "shard-new", 777)
        outcome: dict[str, object] = {}

        def submit() -> None:
            t0 = time.perf_counter()
            try:
                outcome["result"] = self.pipe.process_rank_batch("new-batch", new_batch, verify_parity=False)
                outcome["ok"] = True
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc
                outcome["ok"] = False
            outcome["elapsed"] = time.perf_counter() - t0

        worker = threading.Thread(target=submit)
        worker.start()
        ret = self.pipe.retract_shard("shard-yunnan")
        worker.join(timeout=2.0)

        self.assertTrue(outcome.get("ok"), msg=repr(outcome.get("error")))
        self.assertLess(float(outcome["elapsed"]), 2.0)
        self.assertEqual(outcome["result"]["active_count"], 8)
        self.assertGreaterEqual(int(outcome["result"]["checkpoint_version"]), 301)

        # 最终库权重必须等于撤回重放后的检查点权重：新批不得落在被撤回的轨迹上。
        latest = self.pipe.store.get_latest_checkpoint()
        self.assertEqual(tuple(latest.weights), tuple(ret.new_checkpoint.weights))
        replay = self.pipe.process_rank_batch("new-batch", new_batch, verify_parity=False)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(tuple(replay["weights"]), tuple(latest.weights))


if __name__ == "__main__":
    unittest.main()
