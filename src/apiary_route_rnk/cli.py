"""放蜂路线优选引擎命令行入口（demo / bench / fault-replay / serve）。"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .apiary_state import StateConflictError
from .bloom_ingest import RouteCandidate
from .forage_parity import ForageParityAuditor, generate_synthetic_routes
from .http_api import serve_forever
from .pipeline import ApiaryRankingPipeline
from .route_ranker import EpochMismatchError, RankerRuleConfig


def build_demo_candidates(rule_epoch: str = "2026-spring-v1") -> list[RouteCandidate]:
    """构造覆盖油菜/刺槐/枣花/高海拔杜鹃、填充位、缺失哨兵与农残异常的演示批次。"""
    return [
        RouteCandidate("YN-LUOPING-01", "shard-yunnan", rule_epoch, "rapeseed_south", 68, 1, 85, 48.5, 1520.0, 190.0, 180.0, 22.0, 1480.0, 0.01, 11.0, 0.88),
        RouteCandidate("SN-YANAN-02", "shard-shaanxi", rule_epoch, "acacia_north", 126, 2, 110, 56.2, 1640.0, 212.0, 240.0, 26.0, 980.0, 0.02, 13.5, 0.92),
        RouteCandidate("QH-QILIAN-RARE", "shard-qinghai", rule_epoch, "alpine_rhododendron", 188, 3, 24, 31.0, 1080.0, 235.0, 420.0, 6.5, 3120.0, 0.005, 2.1, 0.84, False, True),
        RouteCandidate("HB-CANGZHOU-SPRAY", "shard-hebei", rule_epoch, "jujube_plain", 156, 4, 75, 46.0, 1750.0, 185.0, 150.0, 31.0, 120.0, 0.52, 14.0, 0.70),
        RouteCandidate("HLJ-RAOHE-MISS", "shard-heilongjiang", rule_epoch, "linden_forest", 192, 5, 90, -9999.0, 1410.0, None, 360.0, 14.0, 540.0, 0.015, 10.0, 0.81, False, True),
        RouteCandidate("SX-TAIHANG-CLIP", "shard-shanxi", rule_epoch, "vitex_hill", 260, 6, 60, 41.0, 1580.0, 170.0, 290.0, 19.0, 890.0, 0.01, 12.0, 0.65),
        RouteCandidate("", "shard-yunnan", rule_epoch, "rapeseed_south", 68, 7, 0, 999.0, is_padding=True),
    ]


def run_demo() -> dict[str, object]:
    """运行端到端演示并返回精排与五态等价对账报告。"""
    pipe = ApiaryRankingPipeline(db_path=":memory:")
    try:
        return pipe.process_rank_batch("demo-batch-001", build_demo_candidates(pipe.ranker.weights.rule_epoch), micro_batch_size=2, verify_parity=True)
    finally:
        pipe.close()


def run_bench(routes: int = 600, batch_size: int = 16) -> dict[str, object]:
    """运行吞吐、P95 延迟与内存基准并返回 JSON 字典。"""
    return ForageParityAuditor().run_benchmark(routes=routes, batch_size=batch_size).to_dict()


def run_fault_replay() -> dict[str, object]:
    """回放农残拦截/稀有保留、规则换版隔离、幂等/乐观锁与分片撤回回滚四大故障场景。"""
    pipe = ApiaryRankingPipeline(db_path=":memory:")
    try:
        epoch1 = pipe.ranker.weights.rule_epoch
        batch1 = build_demo_candidates(epoch1)
        res1 = pipe.process_rank_batch("fault-b1", batch1, micro_batch_size=2, verify_parity=True)
        rare_present = any(r["site_code"] == "QH-QILIAN-RARE" and r["rare_protected"] for r in res1["ranked_routes"])
        spray_blocked = all(r["site_code"] != "HB-CANGZHOU-SPRAY" for r in res1["ranked_routes"])

        replay_res = pipe.process_rank_batch("fault-b1", list(reversed(batch1)), micro_batch_size=3)
        optimistic_conflict_caught = False
        try:
            pipe.process_rank_batch("fault-b2-stale", generate_synthetic_routes(6, rule_epoch=epoch1, seed=77), expected_version=1)
        except StateConflictError:
            optimistic_conflict_caught = True

        retract_res = pipe.retract_shard("shard-yunnan", reason="late_pesticide_lab_alert")
        rolled_ok = "shard-yunnan" not in retract_res.remaining_active_shards and retract_res.new_checkpoint.checkpoint_version > res1["checkpoint_version"]

        pending_rows = pipe.gate.evaluate_batch(epoch1, pipe.normalizer.transform_frame(pipe.ingest.ingest_batch("pending-only", epoch1, batch1)).rows).active_items[:2]
        pipe.ranker.accumulate_micro_batch(pending_rows)
        switch_info = pipe.register_and_switch_rule(RankerRuleConfig(rule_epoch="2026-summer-v2", description="夏季荆条椴树精排规则"))

        cross_epoch_rejected = False
        try:
            pipe.process_rank_batch("fault-cross", batch1, rule_epoch=epoch1)
        except EpochMismatchError:
            cross_epoch_rejected = True

        all_ok = all((
            rare_present, spray_blocked, bool(replay_res["idempotent_replay"]), optimistic_conflict_caught,
            rolled_ok, switch_info["discarded_pending_micro_batches"] >= 1, cross_epoch_rejected,
            bool(res1["parity_summary"]["five_way"]["passed"]),
        ))
        return {
            "all_passed": all_ok,
            "scenarios": {
                "pesticide_block_and_rare_preserve": {"spray_blocked": spray_blocked, "rare_alpine_preserved": rare_present, "five_way_parity": res1["parity_summary"]["five_way"]["passed"]},
                "idempotency_and_optimistic_lock": {"shuffled_replay_deduplicated": replay_res["idempotent_replay"], "stale_version_rejected": optimistic_conflict_caught},
                "late_shard_retraction_rollback": {"retracted_shard": retract_res.shard_id, "remaining_shards": list(retract_res.remaining_active_shards), "new_checkpoint_version": retract_res.new_checkpoint.checkpoint_version, "rolled_ok": rolled_ok},
                "rule_epoch_switch_isolation": {"new_rule_epoch": switch_info["rule_epoch"], "discarded_pending_micro_batches": switch_info["discarded_pending_micro_batches"], "cross_epoch_rejected": cross_epoch_rejected},
            },
        }
    finally:
        pipe.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apiary_route_rnk", description="蜂场蜜源花期转场放蜂点位路线优选工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="运行端到端花期精排与五态等价对账演示")
    p_bench = sub.add_parser("bench", help="运行 O(N) 吞吐、P95 延迟与内存基准")
    p_bench.add_argument("--routes", type=int, default=600, help="合成候选点位数量")
    p_bench.add_argument("--batch-size", type=int, default=16, help="微批大小")
    sub.add_parser("fault-replay", help="回放农残拦截、换版隔离、并发锁与分片撤回故障场景")
    p_serve = sub.add_parser("serve", help="启动 HTTP JSON 服务")
    p_serve.add_argument("--host", default="127.0.0.1", help="监听地址")
    p_serve.add_argument("--port", type=int, default=8080, help="监听端口")
    p_serve.add_argument("--db", default="/tmp/apiary_state.sqlite3", help="SQLite 状态库路径")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(routes=args.routes, batch_size=args.batch_size), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        report = run_fault_replay()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["all_passed"] else 1
    if args.command == "serve":
        serve_forever(host=args.host, port=args.port, db_path=args.db)
        return 0
    return 1
