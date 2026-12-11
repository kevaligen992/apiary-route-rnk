# 接口与数据契约规范（SPEC）

## 1. 核心数据契约

### 1.1 候选点位记录（`RouteCandidate`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `site_code` | `str` | 放蜂点位唯一编码，空串视为填充槽位 |
| `shard_id` | `str` | 上报片区分片标识 |
| `rule_epoch` | `str` | 规则代次标识（如 `2026-spring-v1`） |
| `flora_code` | `str` | 蜜源植物编码，对应 `config/flora_windows.json` |
| `bloom_day` | `int` | 观测日序（`1..366`） |
| `sequence_no` | `int` | 片区内单调序号，用于规范键排序 |
| `hive_count` | `int` | 计划投放蜂箱数，`<= 0` 视为空槽位 |
| `nectar_yield_kg` | `float \| None` | 预计单箱泌蜜量（kg） |
| `accumulated_temp_c` | `float \| None` | 有效积温（摄氏度日） |
| `sunshine_hours` | `float \| None` | 窗口日照时数 |
| `transfer_distance_km` | `float \| None` | 转场运输里程（km） |
| `colony_density` | `float \| None` | 周边蜂群承载密度（箱/平方公里） |
| `altitude_m` | `float \| None` | 点位海拔（m） |
| `pesticide_ppm` | `float` | 农残巡检浓度（ppm） |
| `min_temp_c` | `float` | 花期最低气温（摄氏度） |
| `forage_label` | `float` | 历史或目标放蜂收益标签（`0.0..1.0`） |
| `is_padding` | `bool` | 是否为固定批次补齐的空蜂箱填充位 |
| `is_rare_monofloral` | `bool` | 是否为稀有单花蜜源 |

### 1.2 六维归一化特征顺序

所有向量与权重固定按以下索引顺序排列：

`[0] nectar_yield_kg`, `[1] accumulated_temp_c`, `[2] sunshine_hours`, `[3] transfer_distance_km`, `[4] colony_density`, `[5] altitude_m`。

### 1.3 五态等价验收标准

对同一有效候选集合执行以下五种拓扑：

1. `single_record`：微批大小为 `1` 逐条累积后步进；
2. `micro_batch`：微批大小为 `k`（如 `4` 或 `7`）分批累积后步进；
3. `full_batch`：整批一次性累积后步进；
4. `shuffled_order`：随机置乱记录顺序后分批累积步进；
5. `sharded_split`：按片区拆分独立归约后合并统计与梯度再步进。

契约要求五态产出的权重最大绝对误差 `max_weight_diff <= 1e-12`、候选得分最大绝对误差 `max_score_diff <= 1e-12`，且输出 `site_code` 排序序列完全一致。

## 2. CLI 命令行规范

入口命令：`python3 -m apiary_route_rnk <subcommand> [options]`

* `demo`：加载内置花期与限制配置，构造含填充槽、缺失哨兵、农残超标、倒春寒与高海拔稀有蜜源的真实样例，运行端到端精排并输出 JSON 摘要与五态等价校验结果。
* `bench --routes <N> --batch-size <B>`：生成 `N` 条确定性放蜂点位记录，以微批大小 `B` 运行完整链路，输出 JSON（含 `routes`, `batch_size`, `elapsed_ms`, `throughput_routes_per_sec`, `p95_ms`, `peak_kb`, `parity_ok`）。
* `fault-replay`：依次回放（1）农残与倒春寒分片降权及高海拔稀有蜜源保留、（2）规则换版梯度清零与跨版拒绝、（3）幂等重复提交、乐观锁冲突与迟到分片撤回回滚，输出每项断言状态。
* `serve --host <HOST> --port <PORT> --db <SQLITE_PATH>`：启动多线程 HTTP 服务。

## 3. HTTP JSON 接口规范

* `GET /healthz` -> `200 OK`
  ```json
  {"status": "ok", "rule_epoch": "2026-spring-v1", "checkpoint_version": 1}
  ```
* `GET /routes` -> `200 OK`：返回支持路由列表与方法说明。
* `POST /apiary/routes/rank` -> `200 OK`（重复幂等请求返回 `idempotent_replay: true`；版本冲突返回 `409`；参数或代次错误返回 `400`）
  请求体字段：`batch_id`, `rule_epoch`, `micro_batch_size`（可选）, `expected_version`（可选）, `candidates`（列表）。
  响应体字段：`batch_id`, `rule_epoch`, `checkpoint_version`, `idempotent_replay`, `active_count`, `masked_count`, `weights`, `bias`, `ranked_routes`, `parity_summary`。
* `GET /apiary/state` -> `200 OK`：返回当前检查点、所有规则代次、活跃/已撤回分片数与最近回执。
* `POST /apiary/shards/retract` -> `200 OK`（未知或已撤回分片返回 `404`；重发已失去依据的批次返回 `409`）
  请求体字段：`shard_id`, `reason`（可选）。
  响应体字段：`shard_id`, `rule_epoch`, `retracted_batches`, `remaining_active_shards`, `new_checkpoint_version`, `weights`, `bias`, `step_count`, `replayed_batches`, `invalidated_checkpoint_versions`。
  撤回后系统按存活原始负载确定性重放，幸存批次返回按恢复权重重算的榜单；完全失去依据的批次回执标记 `STALE`，重发时 `POST /apiary/routes/rank` 返回 `409 Conflict`。
* `POST /apiary/rules` -> `201 Created`
  请求体字段：`rule_epoch`, `description`, `learning_rate`, `l2_reg`, `max_grad_norm`, `initial_weights`（可选）, `initial_bias`（可选）。

## 4. 配置文件契约

* `config/flora_windows.json`：定义 `windows` 数组，每项包含 `flora_code`, `species_name`, `region_code`, `bloom_start_day`, `bloom_end_day`, `peak_nectar_kg`, `is_rare_monofloral`。
* `config/forage_limits.json`：定义 `safety_thresholds` 与 `ranker_defaults` 两段参数。

## 5. 二期契约扩展预留

1. **多花期串联路线接口**（规划）：新增 `POST /apiary/routes/itinerary` 接收起止日期与车辆半径约束，输出有序花期转场日程。
2. **区域容量配额同步**（规划）：在 `RouteCandidate` 预留可扩展属性字典以承载实时蜂箱预约占用率，供重排阶段动态调节。
