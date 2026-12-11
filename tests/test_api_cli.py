"""端到端管线、HTTP JSON 接口与 CLI 命令集成测试。"""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from apiary_route_rnk.cli import build_demo_candidates, main as cli_main
from apiary_route_rnk.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2.0)

    def _http_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=3.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_catalog(self) -> None:
        """GET /healthz 与 GET /routes 返回正常状态与完整路由目录。"""
        code, health = self._http_json("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["checkpoint_version"], 1)

        code2, routes = self._http_json("GET", "/routes")
        self.assertEqual(code2, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/apiary/routes/rank", paths)
        self.assertIn("/apiary/shards/retract", paths)
        self.assertIn("/apiary/rules", paths)

    def test_rank_idempotency_and_optimistic_lock_conflict(self) -> None:
        """POST /apiary/routes/rank 支持幂等重放并对过期版本号返回 409。"""
        cands = [c.to_dict() for c in build_demo_candidates("2026-spring-v1")]
        payload = {
            "batch_id": "http-b1",
            "rule_epoch": "2026-spring-v1",
            "micro_batch_size": 2,
            "expected_version": 1,
            "candidates": cands,
        }
        code1, res1 = self._http_json("POST", "/apiary/routes/rank", payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(res1["checkpoint_version"], 2)
        self.assertTrue(res1["parity_summary"]["five_way"]["passed"])

        # 乱序重放同 batch_id 命中幂等去重
        payload_replay = dict(payload)
        payload_replay["candidates"] = list(reversed(cands))
        code2, res2 = self._http_json("POST", "/apiary/routes/rank", payload_replay)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["checkpoint_version"], 2)

        # 过期版本号返回 409 Conflict
        stale_payload = dict(payload)
        stale_payload["batch_id"] = "http-b2-stale"
        stale_payload["expected_version"] = 1
        code3, err3 = self._http_json("POST", "/apiary/routes/rank", stale_payload)
        self.assertEqual(code3, 409)
        self.assertEqual(err3["error"], "conflict")

    def test_state_and_shard_retraction_endpoint(self) -> None:
        """GET /apiary/state 与 POST /apiary/shards/retract 正确回滚分片。"""
        cands = [c.to_dict() for c in build_demo_candidates("2026-spring-v1")]
        self._http_json(
            "POST",
            "/apiary/routes/rank",
            {"batch_id": "http-ret-1", "candidates": cands},
        )
        code_st, state = self._http_json("GET", "/apiary/state")
        self.assertEqual(code_st, 200)
        self.assertGreaterEqual(state["active_shard_count"], 2)

        code_ret, ret = self._http_json(
            "POST",
            "/apiary/shards/retract",
            {"shard_id": "shard-yunnan", "reason": "test_retract"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret["shard_id"], "shard-yunnan")
        self.assertNotIn("shard-yunnan", ret["remaining_active_shards"])

        code_404, _ = self._http_json(
            "POST",
            "/apiary/shards/retract",
            {"shard_id": "shard-yunnan"},
        )
        self.assertEqual(code_404, 404)

    def test_rule_switch_endpoint_and_epoch_mismatch_400(self) -> None:
        """POST /apiary/rules 切换规则代次后，旧代次批次返回 400。"""
        code, switched = self._http_json(
            "POST",
            "/apiary/rules",
            {
                "rule_epoch": "2026-summer-v2",
                "description": "夏季荆条新规则",
                "learning_rate": 0.04,
            },
        )
        self.assertEqual(code, 201)
        self.assertEqual(switched["rule_epoch"], "2026-summer-v2")

        code_bad, err = self._http_json(
            "POST",
            "/apiary/routes/rank",
            {
                "batch_id": "http-old-ep",
                "rule_epoch": "2026-spring-v1",
                "candidates": [],
            },
        )
        self.assertEqual(code_bad, 400)
        self.assertEqual(err["error"], "bad_request")

    def test_cli_demo_outputs_valid_json(self) -> None:
        """CLI demo 输出包含五态等价通过标志的合法 JSON。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["parity_summary"]["five_way"]["passed"])
        self.assertGreater(data["active_count"], 0)

    def test_cli_bench_outputs_metrics(self) -> None:
        """CLI bench 返回吞吐、P95 延迟与 tracemalloc 内存指标。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--routes", "150", "--batch-size", "15"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["routes"], 150)
        self.assertTrue(data["parity_ok"])
        self.assertGreater(data["peak_kb"], 0.0)

    def test_cli_fault_replay_all_passed(self) -> None:
        """CLI fault-replay 全部四个故障场景验证通过。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
