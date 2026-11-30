# Batched LoRA Classifier

多部门共用一个底座分类模型，每批数据逐条指定自己的 LoRA 适配器。底座权重进程内只加载一份，适配器按需加载并受一个**全局可配置驻留上限**约束。NumPy 线性分类器 + 至少三份本地适配器权重。

## 快速开始

```bash
docker compose up --build
# 打开 http://localhost:8000/docs
```

Compose 会构建镜像并以 `ADAPTER_RESIDENCY_CAPACITY=2`、`ADAPTER_LOAD_DELAY_MS=250` 启动。
打开 `/docs` 后可以先跑 `POST /predict`，再调 `GET /adapters` 观察槽位占用。

本地（不用 Docker）：

```bash
python -m pip install -r requirements.txt
ARTIFACT_DIR=./artifacts ADAPTER_DIR=./artifacts/adapters \
ADAPTER_RESIDENCY_CAPACITY=2 ADAPTER_LOAD_DELAY_MS=250 \
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/predict` | 一批逐行推理，每条带 `adapter`；按输入顺序返回 `index` |
| GET | `/adapters` | 当前驻留/加载中的适配器、pin 数、等待数、统计 |
| GET | `/health` | 底座维度、可见适配器文件、驻留上限 |
| GET | `/docs`, `/openapi.json` | Swagger UI / 机器可读 schema |

请求示例：

```json
{
  "batch_id": "daily-risk-run-42",
  "return_probabilities": true,
  "items": [
    {"adapter": "finance",   "features": [0.1,-0.2,0.3,0.4,-0.5,0.6,0.7,-0.8], "external_id": "r0"},
    {"adapter": "logistics", "features": [0.2,0.1,-0.3,0.5,0.2,-0.1,0.4,0.3],  "external_id": "r1"},
    {"adapter": "support",   "features": [0.3,-0.1,0.2,0.1,0.4,-0.6,0.1,0.2],  "external_id": "r2"},
    {"adapter": "risk",      "features": [0.25,0.05,0.15,-0.35,0.45,0.05,-0.2,0.1], "external_id": "r3"}
  ]
}
```

响应里每行有 `index / adapter / label / label_name / logits`（可选 `probabilities`），
并附带 `timing`（等槽位耗时 vs 计算耗时）和批后 `residency` 快照。
本批用了 4 个不同适配器而驻留上限是 2，依然一次跑完且顺序与结果同逐条推理一致。

## 模型与适配器

`tools/build_artifacts.py` 可确定性地重建全部产物：

- `artifacts/base_weight.npz` — 底座 `weight (8,4)` + `bias (4,)`，`artifacts/model.json` 为标签。
- `artifacts/adapters/{finance,logistics,support,risk}.npz` — 每份 `a (8,3)`、`b (3,4)`，rank 3；
  有效权重 `W_base + a @ b`。伴随 `.json` 记录元数据。
- `artifacts/adapters/broken.npz` — 故意损坏的文件，用于演练加载失败返回批次错误。

LoRA 语义：`W_eff = W_base + A·B`，logits `= x·W_eff + b`，`argmax` 即标签。全程 NumPy。

## 驻留与并发语义

`app/adapters.py` 的 `AdapterStore` 是唯一持有适配器权重的地方：

- **进程内单份**：`_resident` 以适配器名为键，同名只存一份；并发请求同名时只有一次加载，
  其余请求 `await asyncio.shield(同一个 task)`，所以单个请求取消不会连带取消别人的加载。
- **全局共享上限**：所有并发批共用一个 `capacity`。`occupied = resident + loading`。
- **加载中也占名额**：开始加载前先 `_reserved_slots += 1`，而不是等加载完成。
- **加载失败归还名额**：`_fail()` 里释放预留并 `notify_all()`，抛 `AdapterLoadError` → 整批 503。
- **正在用的不能淘汰**：只有 `pins == 0` 且没有等待者的条目才会被 LRU 淘汰。
- **等名额不挡命中**：等待用 `Condition.wait()`（会放锁），需要新槽位的请求在等待时，
  只用到已驻留适配器的请求可以直接 pin 成功返回，不会排在它后面。
- **超限批次也能跑完**：`Predictor.predict_batch` 逐行 `async with store.lease(...)`，
  算完这一行立即释放 pin，下一行可以复用或淘汰槽位，因此一批可用适配器数不受上限限制，
  结果与逐条推理逐字节一致（测试用 `np.array_equal` 校验）。

`/adapters` 的 `resident[].pins` 可看到正在被使用的适配器，`in_use` 是其布尔形式；
`waiting` 是被阻塞在某个加载上的请求数；`stats` 有命中/未命中/加载/失败/淘汰计数。

## 配置

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `ADAPTER_RESIDENCY_CAPACITY` | `2` | 共享驻留上限（resident + loading） |
| `ADAPTER_LOAD_DELAY_MS` | `0`（Compose 里 `250`） | 人为加载延迟，便于在 `/adapters` 观察 loading 占槽 |
| `ARTIFACT_DIR` | `/app/artifacts` | 底座目录 |
| `ADAPTER_DIR` | `/app/artifacts/adapters` | 适配器目录 |
| `HOST_PORT` | `8000` | Compose 暴露端口 |

## 测试

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

覆盖：超限批次顺序与数值一致、并发批共用上限且峰值不超、同一适配器只加载一次、
加载中占槽、失败归还名额并整批 503、损坏适配器、在用适配器不被淘汰、LRU 淘汰、
等待者不阻塞命中、`/docs` 与 OpenAPI 可用。

## 目录

```
app/
  main.py        FastAPI 应用与路由
  adapters.py    AdapterStore：驻留/加载/pin/淘汰
  service.py     Predictor：逐行租约 + 推理
  model.py       NumPy 线性分类器 + LoRA delta
  artifacts.py   底座与适配器文件加载、发现
  schemas.py     Pydantic 请求/响应模型
artifacts/       底座权重 + 4 份适配器 + 1 份损坏适配器
tools/build_artifacts.py  确定性重建产物
tests/           pytest 用例
Dockerfile, docker-compose.yml
```
