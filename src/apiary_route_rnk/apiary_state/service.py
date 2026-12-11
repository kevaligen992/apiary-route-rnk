"""SQLite WAL 持久化检查点、批次幂等去重、乐观锁并发校验与分片撤回回滚服务。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import threading
from typing import Sequence

from ..route_ranker.contracts import RankerRuleConfig, RankerWeights, ShardGradientDelta
from ..route_ranker.service import ApiaryRouteRanker
from .contracts import (
    BatchReceipt,
    CheckpointSnapshot,
    IdempotencyConflictError,
    RetractionResult,
    RuleVersionRecord,
    ShardNotFoundError,
    StateConflictError,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS state_head (id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL, active_rule_epoch TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rule_versions (rule_epoch TEXT PRIMARY KEY, description TEXT NOT NULL, learning_rate REAL NOT NULL, l2_reg REAL NOT NULL, max_grad_norm REAL NOT NULL, initial_weights_json TEXT NOT NULL, initial_bias REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS weight_checkpoints (checkpoint_version INTEGER PRIMARY KEY, rule_epoch TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, total_weight_int TEXT NOT NULL, parent_version INTEGER, shard_manifest_json TEXT NOT NULL, note TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, rule_epoch TEXT NOT NULL, payload_digest TEXT NOT NULL, shard_ids_json TEXT NOT NULL, active_count INTEGER NOT NULL, checkpoint_version INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shard_ledger (ledger_seq INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, grad_sums_json TEXT NOT NULL, bias_grad_str TEXT NOT NULL, weight_sum_str TEXT NOT NULL, active_count INTEGER NOT NULL, status TEXT NOT NULL, retracted_reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, UNIQUE (shard_id, batch_id));
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ApiaryStateStore:
    """基于 SQLite WAL 的单机高可靠放蜂精排状态库。"""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_rule(self, row: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(
            str(row["rule_epoch"]), str(row["description"]), float(row["learning_rate"]),
            float(row["l2_reg"]), float(row["max_grad_norm"]),
            tuple(float(v) for v in json.loads(row["initial_weights_json"])),
            float(row["initial_bias"]), str(row["created_at"]),
        )

    def _row_to_ckpt(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(row["checkpoint_version"]), str(row["rule_epoch"]),
            tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), int(row["step_count"]), int(row["total_weight_int"]),
            None if row["parent_version"] is None else int(row["parent_version"]),
            tuple(str(s) for s in json.loads(row["shard_manifest_json"])),
            str(row["note"]), str(row["created_at"]),
        )

    def _row_to_receipt(self, row: sqlite3.Row, replay: bool = False) -> BatchReceipt:
        return BatchReceipt(
            str(row["batch_id"]), str(row["rule_epoch"]), str(row["payload_digest"]),
            tuple(str(s) for s in json.loads(row["shard_ids_json"])),
            int(row["active_count"]), int(row["checkpoint_version"]),
            str(row["status"]), str(row["created_at"]), replay,
        )

    def ensure_rule_version(self, config: RankerRuleConfig, switch_active: bool = False) -> tuple[RuleVersionRecord, CheckpointSnapshot]:
        """注册规则代次；首次初始化或显式换版时写入基准检查点。"""
        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute("SELECT * FROM rule_versions WHERE rule_epoch = ?", (config.rule_epoch,)).fetchone()
                if existing is None:
                    cur.execute(
                        "INSERT INTO rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (config.rule_epoch, config.description, config.learning_rate, config.l2_reg,
                         config.max_grad_norm, json.dumps(list(config.initial_weights)), config.initial_bias, now),
                    )
                    existing = cur.execute("SELECT * FROM rule_versions WHERE rule_epoch = ?", (config.rule_epoch,)).fetchone()

                head = cur.execute("SELECT * FROM state_head WHERE id = 1").fetchone()
                if head is None:
                    cur.execute("INSERT INTO state_head VALUES (1, 1, ?)", (config.rule_epoch,))
                    cur.execute(
                        "INSERT INTO weight_checkpoints VALUES (1, ?, ?, ?, 0, '0', NULL, '[]', 'initial_rule_checkpoint', ?)",
                        (config.rule_epoch, existing["initial_weights_json"], float(existing["initial_bias"]), now),
                    )
                elif switch_active and head["active_rule_epoch"] != config.rule_epoch:
                    old_ver = int(head["version"])
                    new_ver = old_ver + 1
                    cur.execute("UPDATE state_head SET version = ?, active_rule_epoch = ? WHERE id = 1 AND version = ?", (new_ver, config.rule_epoch, old_ver))
                    cur.execute(
                        "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, 0, '0', ?, '[]', 'rule_epoch_switch', ?)",
                        (new_ver, config.rule_epoch, existing["initial_weights_json"], float(existing["initial_bias"]), old_ver, now),
                    )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            return self._row_to_rule(existing), self.get_latest_checkpoint()

    def get_rule_version(self, rule_epoch: str) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
            return None if row is None else self._row_to_rule(row)

    def list_rule_versions(self) -> list[RuleVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rule_versions ORDER BY created_at ASC, rule_epoch ASC").fetchall()
            return [self._row_to_rule(r) for r in rows]

    def get_latest_checkpoint(self) -> CheckpointSnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM weight_checkpoints ORDER BY checkpoint_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("尚未初始化任何精排权重检查点")
            return self._row_to_ckpt(row)

    def get_checkpoint(self, version: int) -> CheckpointSnapshot | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (version,)).fetchone()
            return None if row is None else self._row_to_ckpt(row)

    def check_idempotency(self, batch_id: str, payload_digest: str) -> BatchReceipt | None:
        """检查 batch_id 是否已提交：摘要一致返回幂等回执，摘要变更抛出冲突异常。"""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            if str(row["payload_digest"]) != payload_digest:
                raise IdempotencyConflictError(f"批次 {batch_id} 幂等摘要冲突")
            return self._row_to_receipt(row, replay=True)

    def commit_batch_checkpoint(
        self,
        batch_id: str,
        payload_digest: str,
        updated_weights: RankerWeights,
        shard_deltas: Sequence[ShardGradientDelta],
        active_count: int,
        expected_version: int | None = None,
        note: str = "micro_batch_commit",
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        """事务内执行幂等去重、乐观锁版本校验、分片账本落盘与检查点推进。"""
        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                dup = cur.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
                if dup is not None:
                    if str(dup["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(f"批次 {batch_id} 幂等摘要冲突")
                    ck = cur.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (int(dup["checkpoint_version"]),)).fetchone()
                    cur.execute("COMMIT;")
                    return self._row_to_receipt(dup, replay=True), self._row_to_ckpt(ck)

                head = cur.execute("SELECT * FROM state_head WHERE id = 1").fetchone()
                if head is None:
                    raise RuntimeError("状态头未初始化")
                cur_ver = int(head["version"])
                if expected_version is not None and expected_version != cur_ver:
                    raise StateConflictError(f"乐观锁冲突：期望版本 {expected_version}，当前版本 {cur_ver}")
                if str(head["active_rule_epoch"]) != updated_weights.rule_epoch:
                    raise StateConflictError(f"规则代次冲突：{head['active_rule_epoch']} != {updated_weights.rule_epoch}")

                new_ver = cur_ver + 1
                if cur.execute("UPDATE state_head SET version = ? WHERE id = 1 AND version = ?", (new_ver, cur_ver)).rowcount != 1:
                    raise StateConflictError("并发检查点更新冲突")

                shard_ids = sorted({d.shard_id for d in shard_deltas})
                total_w_int = sum(d.weight_sum_int for d in shard_deltas)
                for delta in sorted(shard_deltas, key=lambda d: d.shard_id):
                    cur.execute(
                        "INSERT INTO shard_ledger (shard_id, batch_id, rule_epoch, grad_sums_json, bias_grad_str, weight_sum_str, active_count, status, retracted_reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', '', ?)",
                        (delta.shard_id, batch_id, delta.rule_epoch, json.dumps([str(v) for v in delta.grad_sums_int]),
                         str(delta.bias_grad_int), str(delta.weight_sum_int), delta.active_count, now),
                    )
                manifest = [str(r["shard_id"]) for r in cur.execute(
                    "SELECT DISTINCT shard_id FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE' ORDER BY shard_id ASC",
                    (updated_weights.rule_epoch,),
                ).fetchall()]
                cur.execute(
                    "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (new_ver, updated_weights.rule_epoch, json.dumps(list(updated_weights.weights)), updated_weights.bias,
                     updated_weights.step_count, str(total_w_int), cur_ver, json.dumps(manifest), note, now),
                )
                cur.execute(
                    "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                    (batch_id, updated_weights.rule_epoch, payload_digest, json.dumps(shard_ids), active_count, new_ver, now),
                )
                rec = cur.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
                ck = cur.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (new_ver,)).fetchone()
                cur.execute("COMMIT;")
                return self._row_to_receipt(rec, replay=False), self._row_to_ckpt(ck)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def retract_shard(self, shard_id: str, reason: str = "late_hazard_retraction") -> RetractionResult:
        """撤回指定片区分片，基于剩余有效分片账本确定性重放生成回滚检查点。"""
        now = _utc_now()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                head = cur.execute("SELECT * FROM state_head WHERE id = 1").fetchone()
                cur_ver, active_epoch = int(head["version"]), str(head["active_rule_epoch"])
                targets = cur.execute(
                    "SELECT batch_id FROM shard_ledger WHERE shard_id = ? AND rule_epoch = ? AND status = 'ACTIVE' ORDER BY ledger_seq ASC",
                    (shard_id, active_epoch),
                ).fetchall()
                if not targets:
                    raise ShardNotFoundError(f"当前代次 {active_epoch} 不存在有效分片：{shard_id}")

                retracted_batches = tuple(str(r["batch_id"]) for r in targets)
                cur.execute(
                    "UPDATE shard_ledger SET status = 'RETRACTED', retracted_reason = ? WHERE shard_id = ? AND rule_epoch = ? AND status = 'ACTIVE'",
                    (reason, shard_id, active_epoch),
                )
                rule = self._row_to_rule(cur.execute("SELECT * FROM rule_versions WHERE rule_epoch = ?", (active_epoch,)).fetchone())
                rule_cfg = RankerRuleConfig(rule.rule_epoch, rule.learning_rate, rule.l2_reg, rule.max_grad_norm, rule.initial_weights, rule.initial_bias, rule.description)
                rem_rows = cur.execute(
                    "SELECT shard_id, batch_id, grad_sums_json, bias_grad_str, weight_sum_str, active_count FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE' ORDER BY ledger_seq ASC",
                    (active_epoch,),
                ).fetchall()

                replay_ranker = ApiaryRouteRanker(config=rule_cfg)
                by_batch: dict[str, list[ShardGradientDelta]] = {}
                remaining_shards: set[str] = set()
                total_w_int = 0
                for row in rem_rows:
                    bid, sid = str(row["batch_id"]), str(row["shard_id"])
                    remaining_shards.add(sid)
                    delta = ShardGradientDelta(
                        sid, active_epoch, tuple(int(v) for v in json.loads(row["grad_sums_json"])),
                        int(row["bias_grad_str"]), int(row["weight_sum_str"]), int(row["active_count"]),
                    )
                    total_w_int += delta.weight_sum_int
                    by_batch.setdefault(bid, []).append(delta)
                for batch_deltas in by_batch.values():
                    replay_ranker.apply_accumulated_step(external_accum=replay_ranker.merge_shard_deltas(batch_deltas, rule_epoch=active_epoch))

                rolled = replay_ranker.weights
                new_ver = cur_ver + 1
                manifest = sorted(remaining_shards)
                cur.execute("UPDATE state_head SET version = ? WHERE id = 1 AND version = ?", (new_ver, cur_ver))
                cur.execute(
                    "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (new_ver, active_epoch, json.dumps(list(rolled.weights)), rolled.bias, rolled.step_count,
                     str(total_w_int), cur_ver, json.dumps(manifest), f"retract_shard:{shard_id}", now),
                )
                ck = cur.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (new_ver,)).fetchone()
                cur.execute("COMMIT;")
                return RetractionResult(shard_id, active_epoch, retracted_batches, tuple(manifest), self._row_to_ckpt(ck))
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def get_state_overview(self) -> dict[str, object]:
        """返回状态库完整诊断概览。"""
        with self._lock:
            latest = self.get_latest_checkpoint()
            active_sh = self._conn.execute("SELECT COUNT(DISTINCT shard_id) FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE'", (latest.rule_epoch,)).fetchone()[0]
            ret_sh = self._conn.execute("SELECT COUNT(DISTINCT shard_id) FROM shard_ledger WHERE rule_epoch = ? AND status = 'RETRACTED'", (latest.rule_epoch,)).fetchone()[0]
            rec_rows = self._conn.execute("SELECT * FROM batch_receipts ORDER BY checkpoint_version DESC LIMIT 10").fetchall()
            return {
                "active_rule_epoch": latest.rule_epoch,
                "latest_checkpoint": latest.to_dict(),
                "rule_versions": [r.to_dict() for r in self.list_rule_versions()],
                "active_shard_count": int(active_sh),
                "retracted_shard_count": int(ret_sh),
                "recent_receipts": [self._row_to_receipt(r).to_dict() for r in rec_rows],
            }
