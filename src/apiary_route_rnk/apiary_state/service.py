"""SQLite WAL 持久化检查点、批次幂等去重、乐观锁并发校验与分片撤回回滚服务。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Sequence

from ..bloom_ingest import BloomIngestEngine, RouteCandidate, load_flora_windows
from ..nectar_norm import NectarNormalizer, NormProfile
from ..pesticide_gate import PesticideSafetyGate, load_safety_thresholds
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

_BASE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS state_head (id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL, active_rule_epoch TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rule_versions (rule_epoch TEXT PRIMARY KEY, description TEXT NOT NULL, learning_rate REAL NOT NULL, l2_reg REAL NOT NULL, max_grad_norm REAL NOT NULL, initial_weights_json TEXT NOT NULL, initial_bias REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS weight_checkpoints (checkpoint_version INTEGER PRIMARY KEY, rule_epoch TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, total_weight_int TEXT NOT NULL, parent_version INTEGER, shard_manifest_json TEXT NOT NULL, note TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, rule_epoch TEXT NOT NULL, payload_digest TEXT NOT NULL, shard_ids_json TEXT NOT NULL, active_count INTEGER NOT NULL, checkpoint_version INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shard_ledger (ledger_seq INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, grad_sums_json TEXT NOT NULL, bias_grad_str TEXT NOT NULL, weight_sum_str TEXT NOT NULL, active_count INTEGER NOT NULL, status TEXT NOT NULL, retracted_reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, UNIQUE (shard_id, batch_id));
CREATE TABLE IF NOT EXISTS batch_payloads (batch_id TEXT PRIMARY KEY, rule_epoch TEXT NOT NULL, commit_seq INTEGER NOT NULL, candidates_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS norm_profiles (rule_epoch TEXT PRIMARY KEY, centers_json TEXT NOT NULL, scales_json TEXT NOT NULL, zero_var_json TEXT NOT NULL, sample_count INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS batch_boards (batch_id TEXT PRIMARY KEY, rule_epoch TEXT NOT NULL, checkpoint_version INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, ranked_json TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "config"


class ApiaryStateStore:
    """基于 SQLite WAL 的单机高可靠放蜂精排状态库。"""

    def __init__(self, db_path: str = ":memory:", config_dir: str | Path | None = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        cfg_root = Path(config_dir) if config_dir is not None else _default_config_dir()
        self._replay_ingest = BloomIngestEngine(windows=load_flora_windows(cfg_root / "flora_windows.json"))
        self._replay_normalizer = NectarNormalizer()
        self._replay_gate = PesticideSafetyGate(threshold=load_safety_thresholds(cfg_root / "forage_limits.json"))
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(_BASE_SCHEMA_SQL)
            self._migrate_schema(cur)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate_schema(self, cur: sqlite3.Cursor) -> None:
        """为旧版本数据库补齐撤回重放所需的列，保持向后兼容。"""
        ckpt_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(weight_checkpoints)").fetchall()}
        if "valid" not in ckpt_cols:
            cur.execute("ALTER TABLE weight_checkpoints ADD COLUMN valid INTEGER NOT NULL DEFAULT 1")
        receipt_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(batch_receipts)").fetchall()}
        if "commit_seq" not in receipt_cols:
            cur.execute("ALTER TABLE batch_receipts ADD COLUMN commit_seq INTEGER NOT NULL DEFAULT 0")

    def _row_to_rule(self, row: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(
            str(row["rule_epoch"]), str(row["description"]), float(row["learning_rate"]),
            float(row["l2_reg"]), float(row["max_grad_norm"]),
            tuple(float(v) for v in json.loads(row["initial_weights_json"])),
            float(row["initial_bias"]), str(row["created_at"]),
        )

    def _row_to_ckpt(self, row: sqlite3.Row) -> CheckpointSnapshot:
        keys = row.keys()
        valid = bool(row["valid"]) if "valid" in keys else True
        return CheckpointSnapshot(
            int(row["checkpoint_version"]), str(row["rule_epoch"]),
            tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), int(row["step_count"]), int(row["total_weight_int"]),
            None if row["parent_version"] is None else int(row["parent_version"]),
            tuple(str(s) for s in json.loads(row["shard_manifest_json"])),
            str(row["note"]), str(row["created_at"]), valid,
        )

    def _row_to_receipt(self, row: sqlite3.Row, replay: bool = False) -> BatchReceipt:
        keys = row.keys()
        commit_seq = int(row["commit_seq"]) if "commit_seq" in keys else 0
        return BatchReceipt(
            str(row["batch_id"]), str(row["rule_epoch"]), str(row["payload_digest"]),
            tuple(str(s) for s in json.loads(row["shard_ids_json"])),
            int(row["active_count"]), int(row["checkpoint_version"]),
            str(row["status"]), str(row["created_at"]), replay, commit_seq,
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
                        "INSERT INTO weight_checkpoints (checkpoint_version, rule_epoch, weights_json, bias, step_count, total_weight_int, parent_version, shard_manifest_json, note, created_at, valid) VALUES (1, ?, ?, ?, 0, '0', NULL, '[]', 'initial_rule_checkpoint', ?, 1)",
                        (config.rule_epoch, existing["initial_weights_json"], float(existing["initial_bias"]), now),
                    )
                elif switch_active and head["active_rule_epoch"] != config.rule_epoch:
                    old_ver = int(head["version"])
                    new_ver = old_ver + 1
                    cur.execute("UPDATE state_head SET version = ?, active_rule_epoch = ? WHERE id = 1 AND version = ?", (new_ver, config.rule_epoch, old_ver))
                    cur.execute(
                        "INSERT INTO weight_checkpoints (checkpoint_version, rule_epoch, weights_json, bias, step_count, total_weight_int, parent_version, shard_manifest_json, note, created_at, valid) VALUES (?, ?, ?, ?, 0, '0', ?, '[]', 'rule_epoch_switch', ?, 1)",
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
        candidates: Sequence[RouteCandidate] | None = None,
        profile: NormProfile | None = None,
        board: Any | None = None,
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        """事务内执行幂等去重、乐观锁版本校验、分片账本落盘与检查点推进。

        `candidates` 为规范化后的原始候选负载，用于撤回后按恢复权重确定性重放；
        `board` 为该批次入库时签发的路线榜（可 JSON 序列化），供撤回后判定是否仍可复用。
        """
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

                seq_row = cur.execute("SELECT COALESCE(MAX(commit_seq), 0) + 1 AS n FROM batch_payloads").fetchone()
                commit_seq = int(seq_row["n"])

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
                    "INSERT INTO weight_checkpoints (checkpoint_version, rule_epoch, weights_json, bias, step_count, total_weight_int, parent_version, shard_manifest_json, note, created_at, valid) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (new_ver, updated_weights.rule_epoch, json.dumps(list(updated_weights.weights)), updated_weights.bias,
                     updated_weights.step_count, str(total_w_int), cur_ver, json.dumps(manifest), note, now),
                )
                cur.execute(
                    "INSERT INTO batch_receipts (batch_id, rule_epoch, payload_digest, shard_ids_json, active_count, checkpoint_version, status, created_at, commit_seq) VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)",
                    (batch_id, updated_weights.rule_epoch, payload_digest, json.dumps(shard_ids), active_count, new_ver, now, commit_seq),
                )
                if candidates is not None:
                    cur.execute(
                        "INSERT OR REPLACE INTO batch_payloads (batch_id, rule_epoch, commit_seq, candidates_json) VALUES (?, ?, ?, ?)",
                        (batch_id, updated_weights.rule_epoch, commit_seq,
                         json.dumps([c.to_dict() for c in sorted(candidates, key=lambda c: c.canonical_key())], ensure_ascii=False, sort_keys=True)),
                    )
                if profile is not None:
                    self._upsert_profile(cur, profile)
                if board is not None:
                    cur.execute(
                        "INSERT OR REPLACE INTO batch_boards (batch_id, rule_epoch, checkpoint_version, weights_json, bias, step_count, ranked_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (batch_id, updated_weights.rule_epoch, new_ver, json.dumps(list(updated_weights.weights)),
                         updated_weights.bias, updated_weights.step_count,
                         json.dumps(board, ensure_ascii=False, sort_keys=True), now),
                    )
                rec = cur.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
                ck = cur.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (new_ver,)).fetchone()
                cur.execute("COMMIT;")
                return self._row_to_receipt(rec, replay=False), self._row_to_ckpt(ck)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def _upsert_profile(self, cur: sqlite3.Cursor, profile: NormProfile) -> None:
        cur.execute(
            "INSERT OR REPLACE INTO norm_profiles (rule_epoch, centers_json, scales_json, zero_var_json, sample_count) VALUES (?, ?, ?, ?, ?)",
            (profile.rule_epoch, json.dumps(list(profile.centers)), json.dumps(list(profile.scales)),
             json.dumps(list(profile.zero_var_fields)), profile.sample_count),
        )

    def get_norm_profile(self, rule_epoch: str) -> NormProfile | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM norm_profiles WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
            if row is None:
                return None
            return NormProfile(
                str(row["rule_epoch"]), tuple(float(v) for v in json.loads(row["centers_json"])),
                tuple(float(v) for v in json.loads(row["scales_json"])),
                tuple(str(v) for v in json.loads(row["zero_var_json"])), int(row["sample_count"]),
            )

    def get_batch_payload(self, batch_id: str) -> tuple[str, int, list[RouteCandidate]] | None:
        """读取写入时的规范化候选负载，返回 (rule_epoch, commit_seq, candidates)。"""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_payloads WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            cands = [RouteCandidate.from_dict(item, default_epoch=str(row["rule_epoch"])) for item in json.loads(row["candidates_json"])]
            return str(row["rule_epoch"]), int(row["commit_seq"]), cands

    def get_batch_board(self, batch_id: str) -> dict[str, Any] | None:
        """读取批次入库时签发的路线榜快照。"""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_boards WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            return {
                "batch_id": str(row["batch_id"]),
                "rule_epoch": str(row["rule_epoch"]),
                "checkpoint_version": int(row["checkpoint_version"]),
                "weights": [float(v) for v in json.loads(row["weights_json"])],
                "bias": float(row["bias"]),
                "step_count": int(row["step_count"]),
                "ranked_routes": json.loads(row["ranked_json"]),
            }

    def list_valid_batch_ids(self, rule_epoch: str) -> list[str]:
        """列出仍持有数据依据（未撤回、且所属分片仍活跃）的批次，按提交顺序排列。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT batch_id FROM batch_receipts WHERE rule_epoch = ? AND status = 'COMMITTED' ORDER BY commit_seq ASC, created_at ASC",
                (rule_epoch,),
            ).fetchall()
            return [str(r["batch_id"]) for r in rows]

    def retract_shard(self, shard_id: str, reason: str = "late_hazard_retraction") -> RetractionResult:
        """撤回指定片区分片，按恢复权重对其后幸存批次做确定性内容重放，重建检查点与路线榜。

        单纯删除分片账本再用幸存分片的旧梯度回放并不等价于“从未收到该分片”：
        污染分片之后的梯度是在被污染的权重轨迹上计算的，一旦删除其前驱便会失准。
        因此这里从规则初始权重出发，按提交顺序对尚存有效负载的批次逐批重新累积步进，
        使恢复后的权重与路线榜与从未摄入被撤回数据时严格一致。失去依据的路线榜与
        回执一并标记为 STALE，不能再对外签发。
        """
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

                # 失效检查点：撤回点之后的所有检查点都建立在对被污染数据的既有假设上。
                invalidated_versions = tuple(
                    int(r["checkpoint_version"]) for r in cur.execute(
                        "SELECT checkpoint_version FROM weight_checkpoints WHERE rule_epoch = ? AND checkpoint_version > ? ORDER BY checkpoint_version ASC",
                        (active_epoch, cur_ver),
                    ).fetchall()
                )
                cur.execute("UPDATE weight_checkpoints SET valid = 0 WHERE rule_epoch = ? AND checkpoint_version > ?", (active_epoch, cur_ver))

                # 按提交顺序读取仍有效负载，执行确定性内容重放。
                receipts = {
                    str(r["batch_id"]): r for r in cur.execute(
                        "SELECT * FROM batch_receipts WHERE rule_epoch = ?", (active_epoch,),
                    ).fetchall()
                }
                survivor_rows = [r for r in cur.execute(
                    "SELECT p.batch_id, p.commit_seq, p.candidates_json FROM batch_payloads p WHERE p.rule_epoch = ? ORDER BY p.commit_seq ASC",
                    (active_epoch,),
                ).fetchall() if str(r["batch_id"]) in receipts and str(receipts[str(r["batch_id"])]["status"]) == "COMMITTED"]

                remaining_shards = {
                    str(r["shard_id"]) for r in cur.execute(
                        "SELECT DISTINCT shard_id FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE'",
                        (active_epoch,),
                    ).fetchall()
                }
                retracted_shards = {
                    str(r["shard_id"]) for r in cur.execute(
                        "SELECT DISTINCT shard_id FROM shard_ledger WHERE rule_epoch = ? AND status = 'RETRACTED'",
                        (active_epoch,),
                    ).fetchall()
                }

                replay_ranker = ApiaryRouteRanker(config=rule_cfg)
                replayed: list[str] = []
                total_w_int = 0
                last_ckpt: int | None = None

                def _record_checkpoint(updated: RankerWeights, note: str) -> int:
                    nonlocal last_ckpt
                    ver = int(cur.execute("SELECT COALESCE(MAX(checkpoint_version), 0) + 1 AS n FROM weight_checkpoints").fetchone()["n"])
                    cur.execute(
                        "INSERT INTO weight_checkpoints (checkpoint_version, rule_epoch, weights_json, bias, step_count, total_weight_int, parent_version, shard_manifest_json, note, created_at, valid) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                        (ver, active_epoch, json.dumps(list(updated.weights)), updated.bias, updated.step_count,
                         str(total_w_int), last_ckpt, json.dumps(sorted(remaining_shards)), note, now),
                    )
                    last_ckpt = ver
                    return ver

                for row in survivor_rows:
                    bid = str(row["batch_id"])
                    cands = [RouteCandidate.from_dict(item, default_epoch=active_epoch) for item in json.loads(row["candidates_json"])]
                    # 剔除所有被撤回分片的候选记录（含本次及此前批次）；若无剩余有效分片则整体失效。
                    kept = [c for c in cands if c.shard_id not in retracted_shards]
                    if not kept and cands:
                        cur.execute("UPDATE batch_receipts SET status = 'STALE' WHERE batch_id = ?", (bid,))
                        cur.execute("DELETE FROM batch_boards WHERE batch_id = ?", (bid,))
                        continue
                    frame = self._replay_ingest.ingest_batch(bid, active_epoch, kept)
                    profile = self._replay_normalizer.get_profile(active_epoch) or self._replay_normalizer.fit_profile(active_epoch, frame.slots, register=True)
                    self._upsert_profile(cur, profile)
                    gate_rep = self._replay_gate.evaluate_batch(
                        active_epoch, self._replay_normalizer.transform_frame(frame, profile=profile).rows,
                    )
                    active_items = gate_rep.active_items
                    step = max(1, len(active_items)) if active_items else 1
                    for idx in range(0, len(active_items), step):
                        replay_ranker.accumulate_micro_batch(active_items[idx: idx + step])
                    updated, _, _, deltas = replay_ranker.apply_accumulated_step()
                    total_w_int += sum(d.weight_sum_int for d in deltas)
                    ranked = replay_ranker.score_candidates(active_items, weights=updated)
                    ver = _record_checkpoint(updated, f"replay_after_retract:{shard_id}")
                    cur.execute("UPDATE batch_receipts SET checkpoint_version = ? WHERE batch_id = ?", (ver, bid))
                    cur.execute(
                        "UPDATE batch_boards SET checkpoint_version = ?, weights_json = ?, bias = ?, step_count = ?, ranked_json = ?, created_at = ? WHERE batch_id = ?",
                        (ver, json.dumps(list(updated.weights)), updated.bias, updated.step_count,
                         json.dumps([r.to_dict() for r in ranked], ensure_ascii=False, sort_keys=True), now, bid),
                    )
                    replayed.append(bid)

                # 旧版本数据库可能未持久化负载：退回分片账本合并（仅对未受污染轨迹成立）。
                if not survivor_rows:
                    by_batch: dict[str, list[ShardGradientDelta]] = {}
                    for r in cur.execute(
                        "SELECT shard_id, batch_id, grad_sums_json, bias_grad_str, weight_sum_str, active_count FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE' ORDER BY ledger_seq ASC",
                        (active_epoch,),
                    ).fetchall():
                        delta = ShardGradientDelta(
                            str(r["shard_id"]), active_epoch, tuple(int(v) for v in json.loads(r["grad_sums_json"])),
                            int(r["bias_grad_str"]), int(r["weight_sum_str"]), int(r["active_count"]),
                        )
                        total_w_int += delta.weight_sum_int
                        by_batch.setdefault(str(r["batch_id"]), []).append(delta)
                    for bid in sorted(by_batch, key=lambda b: int(receipts[b]["commit_seq"]) if b in receipts else 0):
                        updated, _, _, _ = replay_ranker.apply_accumulated_step(
                            external_accum=replay_ranker.merge_shard_deltas(by_batch[bid], rule_epoch=active_epoch),
                        )
                        ver = _record_checkpoint(updated, f"replay_after_retract:{shard_id}")
                        cur.execute("UPDATE batch_receipts SET checkpoint_version = ? WHERE batch_id = ?", (ver, bid))
                        replayed.append(bid)

                # 失去数据依据的批次：路线榜与回执标记 STALE，不能再对外签发旧榜。
                for bid, r in receipts.items():
                    if str(r["status"]) != "COMMITTED" or bid in replayed:
                        continue
                    cur.execute("UPDATE batch_receipts SET status = 'STALE' WHERE batch_id = ?", (bid,))
                    cur.execute("DELETE FROM batch_boards WHERE batch_id = ?", (bid,))

                rolled = replay_ranker.weights
                new_ver = int(cur.execute("SELECT COALESCE(MAX(checkpoint_version), 0) + 1 AS n FROM weight_checkpoints").fetchone()["n"])
                manifest = sorted(remaining_shards)
                cur.execute("UPDATE state_head SET version = ? WHERE id = 1 AND version = ?", (new_ver, cur_ver))
                cur.execute(
                    "INSERT INTO weight_checkpoints (checkpoint_version, rule_epoch, weights_json, bias, step_count, total_weight_int, parent_version, shard_manifest_json, note, created_at, valid) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (new_ver, active_epoch, json.dumps(list(rolled.weights)), rolled.bias, rolled.step_count,
                     str(total_w_int), last_ckpt, json.dumps(manifest), f"retract_shard:{shard_id}", now),
                )
                ck = cur.execute("SELECT * FROM weight_checkpoints WHERE checkpoint_version = ?", (new_ver,)).fetchone()
                cur.execute("COMMIT;")
                return RetractionResult(
                    shard_id, active_epoch, retracted_batches, tuple(manifest), self._row_to_ckpt(ck),
                    tuple(replayed), invalidated_versions,
                )
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def get_state_overview(self) -> dict[str, object]:
        """返回状态库完整诊断概览。"""
        with self._lock:
            latest = self.get_latest_checkpoint()
            active_sh = self._conn.execute("SELECT COUNT(DISTINCT shard_id) FROM shard_ledger WHERE rule_epoch = ? AND status = 'ACTIVE'", (latest.rule_epoch,)).fetchone()[0]
            ret_sh = self._conn.execute("SELECT COUNT(DISTINCT shard_id) FROM shard_ledger WHERE rule_epoch = ? AND status = 'RETRACTED'", (latest.rule_epoch,)).fetchone()[0]
            rec_rows = self._conn.execute("SELECT * FROM batch_receipts ORDER BY commit_seq DESC, checkpoint_version DESC LIMIT 10").fetchall()
            stale_cnt = self._conn.execute("SELECT COUNT(*) FROM batch_receipts WHERE rule_epoch = ? AND status = 'STALE'", (latest.rule_epoch,)).fetchone()[0]
            return {
                "active_rule_epoch": latest.rule_epoch,
                "latest_checkpoint": latest.to_dict(),
                "rule_versions": [r.to_dict() for r in self.list_rule_versions()],
                "active_shard_count": int(active_sh),
                "retracted_shard_count": int(ret_sh),
                "stale_receipt_count": int(stale_cnt),
                "recent_receipts": [self._row_to_receipt(r).to_dict() for r in rec_rows],
            }
