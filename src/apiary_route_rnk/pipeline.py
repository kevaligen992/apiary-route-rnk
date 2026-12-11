"""串联七个独立业务子包的放蜂路线精排与状态编排管线。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from .apiary_state import (
    ApiaryStateStore,
    IdempotencyConflictError,
    RetractedBatchError,
    RetractionResult,
    ShardNotFoundError,
    StateConflictError,
)
from .bloom_ingest import BloomIngestEngine, RouteCandidate, load_flora_windows
from .forage_parity import ForageParityAuditor
from .hive_reducer import DeterministicHiveReducer
from .nectar_norm import NectarNormalizer
from .pesticide_gate import PesticideSafetyGate, load_safety_thresholds
from .route_ranker import (
    ApiaryRouteRanker,
    EpochMismatchError,
    RankerRuleConfig,
    RankerWeights,
    load_ranker_config,
)


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def compute_payload_digest(rule_epoch: str, candidates: Sequence[RouteCandidate]) -> str:
    """按规范键排序计算批次负载 SHA-256 摘要，使乱序重放仍命中幂等去重。"""
    canonical_rows = [cand.to_dict() for cand in sorted(candidates, key=lambda c: c.canonical_key())]
    serialized = json.dumps({"rule_epoch": rule_epoch, "candidates": canonical_rows}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class ApiaryRankingPipeline:
    """放蜂路线优选微批梯度累积、等价对账与检查点持久化统一编排入口。"""

    def __init__(self, db_path: str = ":memory:", config_dir: str | Path | None = None) -> None:
        cfg_root = Path(config_dir) if config_dir is not None else _default_config_dir()
        self.ingest = BloomIngestEngine(windows=load_flora_windows(cfg_root / "flora_windows.json"))
        self.normalizer = NectarNormalizer()
        self.gate = PesticideSafetyGate(threshold=load_safety_thresholds(cfg_root / "forage_limits.json"))
        self.reducer = DeterministicHiveReducer()
        self.auditor = ForageParityAuditor()
        self.store = ApiaryStateStore(db_path=db_path, config_dir=cfg_root)
        # 串行化「读活跃权重 → 计算微批梯度 → 落盘检查点」与「撤回重放」，
        # 避免并发提交与撤回交错导致新批次基于已撤回的权重轨迹入账。
        self._op_lock = threading.RLock()

        default_rule = load_ranker_config(cfg_root / "forage_limits.json")
        _, ckpt = self.store.ensure_rule_version(default_rule, switch_active=False)
        active_rule = self.store.get_rule_version(ckpt.rule_epoch)
        rule_cfg = RankerRuleConfig(
            active_rule.rule_epoch, active_rule.learning_rate, active_rule.l2_reg,
            active_rule.max_grad_norm, active_rule.initial_weights, active_rule.initial_bias, active_rule.description,
        )
        self.ranker = ApiaryRouteRanker(config=rule_cfg, initial_state=RankerWeights(ckpt.rule_epoch, ckpt.weights, ckpt.bias, ckpt.step_count))

    def close(self) -> None:
        self.store.close()

    def register_and_switch_rule(self, config: RankerRuleConfig) -> dict[str, Any]:
        """注册新放蜂规则代次并强制切换、清空旧代次挂起梯度。"""
        with self._op_lock:
            discarded = self.ranker.switch_rule_epoch(config, reset_weights=True)
            rule_rec, ckpt = self.store.ensure_rule_version(config, switch_active=True)
            self.ranker.restore_weights(RankerWeights(ckpt.rule_epoch, ckpt.weights, ckpt.bias, ckpt.step_count), flush_pending=True)
            self.normalizer.clear_profile(ckpt.rule_epoch)
            return {
                "rule_epoch": rule_rec.rule_epoch,
                "checkpoint_version": ckpt.checkpoint_version,
                "discarded_pending_micro_batches": discarded,
                "weights": list(ckpt.weights),
                "bias": ckpt.bias,
            }

    def process_rank_batch(
        self,
        batch_id: str,
        candidates: Sequence[RouteCandidate],
        rule_epoch: str | None = None,
        micro_batch_size: int = 4,
        expected_version: int | None = None,
        verify_parity: bool = True,
    ) -> dict[str, Any]:
        """端到端执行接入、归一化、安全裁决、微批梯度累积、持久化与重排对账。"""
        target_epoch = rule_epoch or self.ranker.weights.rule_epoch
        if target_epoch != self.ranker.weights.rule_epoch:
            raise EpochMismatchError(f"请求规则代次 {target_epoch} 与活跃代次 {self.ranker.weights.rule_epoch} 不一致")
        if not batch_id or not batch_id.strip() or micro_batch_size <= 0:
            raise ValueError("batch_id 不能为空且 micro_batch_size 必须为正整数")
        with self._op_lock:
            return self._process_rank_batch_locked(batch_id, candidates, target_epoch, micro_batch_size, expected_version, verify_parity)

    def _process_rank_batch_locked(
        self,
        batch_id: str,
        candidates: Sequence[RouteCandidate],
        target_epoch: str,
        micro_batch_size: int,
        expected_version: int | None,
        verify_parity: bool,
    ) -> dict[str, Any]:
        digest = compute_payload_digest(target_epoch, candidates)
        existing_receipt = self.store.check_idempotency(batch_id, digest)

        frame = self.ingest.ingest_batch(batch_id, target_epoch, candidates)
        profile = self.normalizer.get_profile(target_epoch) or self.normalizer.fit_profile(target_epoch, frame.slots, register=True)
        gate_rep = self.gate.evaluate_batch(target_epoch, self.normalizer.transform_frame(frame, profile=profile).rows)
        active_items = gate_rep.active_items

        if existing_receipt is not None:
            if not existing_receipt.is_valid:
                raise RetractedBatchError(
                    f"批次 {batch_id} 的数据已被撤回，既有路线榜已失去依据，需以新 batch_id 重送"
                )
            board = self.store.get_batch_board(batch_id)
            if board is None:
                ckpt = self.store.get_checkpoint(existing_receipt.checkpoint_version) or self.store.get_latest_checkpoint()
                replay_w = RankerWeights(ckpt.rule_epoch, ckpt.weights, ckpt.bias, ckpt.step_count)
                return {
                    "batch_id": batch_id, "rule_epoch": target_epoch, "checkpoint_version": ckpt.checkpoint_version,
                    "idempotent_replay": True, "active_count": existing_receipt.active_count,
                    "masked_count": len(frame.masked_slots), "blocked_count": gate_rep.blocked_count,
                    "rare_preserved_count": gate_rep.rare_preserved_count, "weights": list(ckpt.weights),
                    "bias": ckpt.bias, "ranked_routes": [r.to_dict() for r in self.ranker.score_candidates(active_items, weights=replay_w)],
                    "parity_summary": {"passed": True, "replayed": True},
                }
            return {
                "batch_id": batch_id, "rule_epoch": target_epoch, "checkpoint_version": board["checkpoint_version"],
                "idempotent_replay": True, "active_count": existing_receipt.active_count,
                "masked_count": len(frame.masked_slots), "blocked_count": gate_rep.blocked_count,
                "rare_preserved_count": gate_rep.rare_preserved_count, "weights": board["weights"],
                "bias": board["bias"], "ranked_routes": board["ranked_routes"],
                "parity_summary": {"passed": True, "replayed": True},
            }

        base_weights = self.ranker.weights
        pre_ranked = self.ranker.score_candidates(active_items, weights=base_weights)

        stage_ranker = ApiaryRouteRanker(config=self.ranker.config, initial_state=base_weights)
        for idx in range(0, len(active_items), micro_batch_size):
            stage_ranker.accumulate_micro_batch(active_items[idx : idx + micro_batch_size])
        updated_weights, grad_norm, clipped, shard_deltas = stage_ranker.apply_accumulated_step()

        post_ranked = self.ranker.score_candidates(active_items, weights=updated_weights)
        snap = self.reducer.reduce_gated_rows(target_epoch, gate_rep.items)
        feat_metrics, label_metric = self.reducer.summarize_snapshot(snap)
        receipt, ckpt = self.store.commit_batch_checkpoint(
            batch_id, digest, updated_weights, shard_deltas, len(active_items), expected_version=expected_version,
            candidates=candidates, profile=profile, board=[r.to_dict() for r in post_ranked],
        )
        self.ranker.restore_weights(updated_weights, flush_pending=True)

        parity_summary: dict[str, Any] = {"order_comparison": self.auditor.compare_rankings(pre_ranked, post_ranked, top_k=5).to_dict()}
        if verify_parity and active_items:
            parity_summary["five_way"] = self.auditor.verify_five_way_parity(
                self.ranker.config, active_items, base_weights=base_weights, micro_batch_size=micro_batch_size,
            ).to_dict()

        return {
            "batch_id": receipt.batch_id, "rule_epoch": target_epoch, "checkpoint_version": ckpt.checkpoint_version,
            "idempotent_replay": False, "active_count": len(active_items), "masked_count": len(frame.masked_slots),
            "blocked_count": gate_rep.blocked_count, "rare_preserved_count": gate_rep.rare_preserved_count,
            "applied_grad_norm": round(grad_norm, 9), "grad_clipped": clipped,
            "weights": list(updated_weights.weights), "bias": updated_weights.bias,
            "reduction_summary": snap.to_summary_dict(feat_metrics, label_metric),
            "ranked_routes": [r.to_dict() for r in post_ranked], "parity_summary": parity_summary,
        }

    def retract_shard(self, shard_id: str, reason: str = "late_hazard_retraction") -> RetractionResult:
        """撤回指定片区分片并同步回滚内存精排权重与归一化档案。"""
        with self._op_lock:
            result = self.store.retract_shard(shard_id, reason=reason)
            ck = result.new_checkpoint
            self.ranker.restore_weights(RankerWeights(ck.rule_epoch, ck.weights, ck.bias, ck.step_count), flush_pending=True)
            # 归一化档案必须按存活数据重新拟合，否则后续批次的特征缩放仍沿袭被撤回样本的均值方差。
            self.normalizer.clear_profile(ck.rule_epoch)
            profile = self.store.get_norm_profile(ck.rule_epoch)
            if profile is not None:
                self.normalizer.register_profile(profile)
            return result

    def health_summary(self) -> dict[str, Any]:
        ckpt = self.store.get_latest_checkpoint()
        return {"status": "ok", "rule_epoch": ckpt.rule_epoch, "checkpoint_version": ckpt.checkpoint_version, "step_count": ckpt.step_count}

    def state_overview(self) -> dict[str, Any]:
        return self.store.get_state_overview()


__all__ = [
    "ApiaryRankingPipeline",
    "EpochMismatchError",
    "IdempotencyConflictError",
    "RetractedBatchError",
    "ShardNotFoundError",
    "StateConflictError",
    "compute_payload_digest",
]
