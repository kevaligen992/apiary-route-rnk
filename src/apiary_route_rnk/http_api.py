"""基于标准库 ThreadingHTTPServer 的放蜂点位优选 HTTP JSON 服务。"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .apiary_state import IdempotencyConflictError, RetractedBatchError, ShardNotFoundError, StateConflictError
from .bloom_ingest import RouteCandidate
from .pipeline import ApiaryRankingPipeline
from .route_ranker import EpochMismatchError, RankerRuleConfig

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务健康检查与当前检查点版本"},
    {"method": "GET", "path": "/routes", "summary": "已注册业务 HTTP 路由清单"},
    {"method": "POST", "path": "/apiary/routes/rank", "summary": "提交花期候选批次并执行微批梯度更新与精排"},
    {"method": "GET", "path": "/apiary/state", "summary": "查询当前规则代次、权重检查点与分片账本"},
    {"method": "POST", "path": "/apiary/shards/retract", "summary": "撤回污染或迟到片区分片并触发回滚重放"},
    {"method": "POST", "path": "/apiary/rules", "summary": "注册并切换放蜂规则代次（换版清空旧梯度）"},
)


class ApiaryHTTPServer(ThreadingHTTPServer):
    """携带编排管线引用的多线程 HTTP 服务器。"""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: ApiaryRankingPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, ApiaryRequestHandler)


class ApiaryRequestHandler(BaseHTTPRequestHandler):
    """放蜂路线精排 JSON API 处理器。"""

    server: ApiaryHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        if length > 5 * 1024 * 1024:
            raise ValueError("请求体超过 5MB 上限")
        parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON 请求体必须为对象")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.server.pipeline.health_summary())
            elif path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            elif path == "/apiary/state":
                self._send_json(HTTPStatus.OK, self.server.pipeline.state_overview())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": f"未知路径：{path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
            if path == "/apiary/routes/rank":
                self._handle_rank(body)
            elif path == "/apiary/shards/retract":
                self._handle_retract(body)
            elif path == "/apiary/rules":
                self._handle_rules(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": f"未知路径：{path}"})
        except (StateConflictError, IdempotencyConflictError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)})
        except ShardNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "shard_not_found", "message": str(exc)})
        except (EpochMismatchError, ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})

    def _handle_rank(self, body: dict[str, Any]) -> None:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("缺少必填字段 batch_id")
        active_epoch = str(body.get("rule_epoch") or self.server.pipeline.ranker.weights.rule_epoch)
        raw_cands = body.get("candidates")
        if not isinstance(raw_cands, list):
            raise ValueError("candidates 必须为数组")
        candidates = [RouteCandidate.from_dict(item, default_epoch=active_epoch) for item in raw_cands]
        exp_ver = None if body.get("expected_version") is None else int(body["expected_version"])
        result = self.server.pipeline.process_rank_batch(
            batch_id, candidates, rule_epoch=active_epoch,
            micro_batch_size=int(body.get("micro_batch_size", 4)),
            expected_version=exp_ver, verify_parity=bool(body.get("verify_parity", True)),
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id", "")).strip()
        if not shard_id:
            raise ValueError("缺少必填字段 shard_id")
        reason = str(body.get("reason", "api_retraction")).strip() or "api_retraction"
        self._send_json(HTTPStatus.OK, self.server.pipeline.retract_shard(shard_id=shard_id, reason=reason).to_dict())

    def _handle_rules(self, body: dict[str, Any]) -> None:
        rule_epoch = str(body.get("rule_epoch", "")).strip()
        if not rule_epoch:
            raise ValueError("缺少必填字段 rule_epoch")
        base_cfg = self.server.pipeline.ranker.config
        raw_w = body.get("initial_weights")
        weights = tuple(float(v) for v in raw_w) if isinstance(raw_w, list) else base_cfg.initial_weights
        cfg = RankerRuleConfig(
            rule_epoch=rule_epoch, learning_rate=float(body.get("learning_rate", base_cfg.learning_rate)),
            l2_reg=float(body.get("l2_reg", base_cfg.l2_reg)), max_grad_norm=float(body.get("max_grad_norm", base_cfg.max_grad_norm)),
            initial_weights=weights, initial_bias=float(body.get("initial_bias", base_cfg.initial_bias)),
            description=str(body.get("description", f"规则代次 {rule_epoch}")),
        )
        self._send_json(HTTPStatus.CREATED, self.server.pipeline.register_and_switch_rule(cfg))


def create_server(host: str = "127.0.0.1", port: int = 8080, db_path: str = ":memory:", pipeline: ApiaryRankingPipeline | None = None) -> ApiaryHTTPServer:
    """构建并返回就绪的 ThreadingHTTPServer 实例。"""
    return ApiaryHTTPServer((host, port), pipeline if pipeline is not None else ApiaryRankingPipeline(db_path=db_path))


def serve_forever(host: str = "0.0.0.0", port: int = 8080, db_path: str = "/tmp/apiary_state.sqlite3") -> None:
    """启动常驻 HTTP 服务直到收到中断信号。"""
    server = create_server(host=host, port=port, db_path=db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.pipeline.close()
