> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 蜂场蜜源花期转场放蜂点位路线优选引擎（`apiary_route_rnk`）

面向跨省转场养蜂调度的纯 Python 3.11 精排与微批梯度累积对账服务。输入多片区蜜源花期物候观测、气象积温日照、农残喷洒巡检与蜂场转场候选路线批次，输出确定性放蜂点位精排序列、版本隔离微批权重检查点及五态等价对账报告。

## 本机快速验证与 CLI 探测

本项目零第三方依赖，仅依赖 Python 3.11 标准库，直接在本机运行测试与命令行探测：

```bash
# 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机已安装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 运行端到端花期转场优选与五态等价演示
PYTHONPATH=src python3 -m apiary_route_rnk demo

# 运行 O(N) 吞吐、P95 延迟与内存峰值基准
PYTHONPATH=src python3 -m apiary_route_rnk bench --routes 600 --batch-size 16

# 运行故障回放（农残污染分片、规则换版隔离、迟到分片撤回回滚）
PYTHONPATH=src python3 -m apiary_route_rnk fault-replay

# 启动本机 HTTP 服务（默认端口 8080，SQLite WAL 持久化）
PYTHONPATH=src python3 -m apiary_route_rnk serve --host 127.0.0.1 --port 8080 --db /tmp/apiary_state.sqlite3
```

## 子系统划分与数据流

项目采用 `src/apiary_route_rnk/` 单向无环（DAG）七子包架构，模块间仅通过公开 `contracts` / `service` 契约衔接：

1. `bloom_ingest`：花期物候批次接入、时间窗边界裁剪、空蜂箱填充位掩码隔离、规范键生成与微批切分。
2. `nectar_norm`：按规则代次锁定的六维蜜源特征缩放、缺失哨兵隔离、极端尺度（`1e120` / `1e-120`）稳健压缩与零方差保护。
3. `pesticide_gate`：农残漂移超标与倒春寒冻害分片降权/隔离裁决，同时保留高海拔稀有单花蜜源长尾点位。
4. `hive_reducer`：规范排序配合定点整数（`10^15` 精度）累加与锚点平移中心二阶矩归约，保证单条、微批、合批、乱序与分片切分五态严格一致并抵御大偏移量抵消。
5. `route_ranker`：规则代次锁定的转场点位精排模型、微批正则化梯度累积、换版强制清零、梯度范数裁剪与确定性平分排序。
6. `apiary_state`：基于 SQLite WAL 的规则版本表、批次幂等去重回执、精排权重检查点、乐观锁并发校验与迟到分片撤回重放回滚。
7. `forage_parity`：批前/批后候选排序一致率与残差对账、五态等价校验器以及 `tracemalloc` 吞吐/内存基准。

详细架构与契约定义参见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口一览

启动 `serve` 后提供以下 JSON 接口：

| 方法与路径 | 用途 |
| --- | --- |
| `GET /healthz` | 服务存活与当前检查点版本探针 |
| `GET /routes` | 查询所有已注册 HTTP 路径与业务说明 |
| `POST /apiary/routes/rank` | 提交花期候选批次，执行幂等微批梯度更新与点位精排 |
| `GET /apiary/state` | 读取当前规则代次、最新权重检查点、分片账本与回执摘要 |
| `POST /apiary/shards/retract` | 按 `shard_id` 撤回迟到或污染片区分片并触发确定性重放回滚 |
| `POST /apiary/rules` | 注册并切换放蜂精排规则代次，清空上一代次未提交梯度 |

## 可选容器部署

如需使用单容器方式拉起 HTTP 服务（映射宿主机 `18563` 端口至容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18563/healthz
```
