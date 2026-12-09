# GB10 单卡 Qwen4-35B-A3B 零损耗实时热更新与首轮闭环自进化（RSI）实验记录

> **案例说明**：本实验记录源自 [`LiveInfer`](https://github.com/liuhao-labs/LiveInfer) 热更架构在旗舰自研推理引擎 [`liuhao-labs/gb10infer`](https://github.com/liuhao-labs/gb10infer) 上的真实 35B MoE 生产级验证。实验完成后，原始热更控制器与控制面已抽象解耦为引擎无关的通用包 [`src/liveinfer/`](../../src/liveinfer/)（通过约 80 行 [`GB10InferAdapter`](../../src/liveinfer/adapters/gb10infer_adapter.py) 接入 `gb10infer`，可直接复用于任意 Python / PyTorch / Triton 推理引擎）。下方全部实测数据保持原始测量值不变。

日期：2026-12-09  
模型：`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（快照 `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1`）  
环境：单卡 NVIDIA GB10 SM121（128 GiB UMA，vLLM ARM64 CUDA 容器隔离实例，单卡配置 `max_model_len=4096`、`max_seqs=2`、`cache_pages=256`、`mtp_depth=4`、`mtp_w4a16=True`、`cuda_graphs=True`）。

---

## 1. 目标与架构设计：零热路径损耗的 RSI 热更执行层

在推理引擎的自进化（Recursive Self-Improvement, RSI）闭环中，传统“改一行代码 → 重启服务 → 重载 24 GiB 权重与打包 INT4”的冷启动周期长达 **43–65 秒**，严重限制单位时间内的假设验证密度。同时，如果在模型热路径引入代理对象、钩子或锁，又会污染推理吞吐基准。

为此，我们在 `gb10infer` 上实现了**状态与逻辑严格解耦、推理热路径 0 代理/0 锁**的实时热更新控制面：

### 核心文件
- **`src/gb10infer/hotreload.py`**：`HotReloadController` 核心控制器。
  - **AST 顶层依赖 DAG**：通过解析 `gb10infer` 各模块顶层 import 构建最小无环拓扑序（函数体内延迟 import 运行时动态解析 `sys.modules`，不产生虚假环），自动计算最小受影响闭包（例如修改 `qwen4_ops.py` 仅按 `qwen4_ops → qwen4` 顺序重载）。
  - **三级 Action Ladder**：
    - **Rung 0**：源码哈希与动态配置均未变化，直接 no-op。
    - **Rung 1**：`engine.py` 或动态配置（`budget`、`chunk`、`adaptive_mtp`、`suffix_draft_tokens`、`_profile` 等），**不清空 CUDA Graph**。
    - **Rung 2**：kernel / 层 / 模型模块（`ops`、`qwen4_ops`、`moe`、`nvfp4*`、`model`、`qwen4`、`cache`）或影响图结构的配置（`depth`、`draft_vocab_prefix`）。安全同步 GPU、清空全部 CUDA Graph（`graphs` / `_greedy_graphs` / `_draft_tail_graphs`）与私有 memory pool、执行 `gc.collect()` + `torch.cuda.empty_cache()` 并重建 pool，通过 BFS 遍历活跃对象并原地执行 `obj.__class__ = new_cls`（保持所有 `isinstance()` 检查有效），**23.7 GiB GPU 权重与 KV/PLE 缓存 100% 驻留显存不动**。
    - **Pinned**：`server`、`protocol`、`hotreload`、`tokenization`、`expert_parallel` 明确拒绝热更并提示冷启（避免跨 HTTP 边界类型错配或破坏长连接/RDMA 句柄）。
  - **原子提交与自动回滚**：按 `compile → 隔离 exec → 类/__slots__ 兼容预检 → commit → 可选冒烟/golden token 校验` 顺序执行；任意阶段报错自动原子恢复旧模块、旧类指针与旧配置，且冒烟推理前后自动保存/恢复 `engine.metrics` 与 `_next_id`。
- **`src/gb10infer/server.py`**：新增 `GET /control/status`、`POST /control/apply`、`POST /control/rollback`。
  - 只读状态与 `dry_run` 查询即时响应；变更请求进入 `pending_controls` 队列，等待在途请求自然排空期间将新到达的推理请求暂存至 `deferred_adds`，热更完成后立即继续调度（不丢请求、不向 `engine.step()` 注入任何锁或分支）。
- **`tools/rsi_ctrl.py`**：零第三方依赖控制 CLI（`status` / `check` / `apply` / `rollback`）。
- **`tests/test_hotreload.py`**：涵盖真实包 DAG 校验、Rung 0/1/2、权重零拷贝指针验证、5 类故障注入自动回滚、动态配置校验、HTTP 并发排水与 CLI 端到端测试（在 GB10 容器实跑 **5/5 PASS**，`1.24–1.27 s`）。

---

## 2. 第一阶段实验：热更基础设施验证与零损耗基准

在单卡 GB10 真实加载 `Qwen4-35B-A3B-W4A16-FP8PLE`（模型加载后显存 `allocated = 23,651.78 MiB`，`reserved = 23,812.0 MiB`），验证热更延迟、零性能损耗、在线故障自动回滚与连续重载显存稳定性。

### 2.1 热更耗时 vs 冷启动（`embed` 与 `layers[0].moe.experts.gate_up` 指针全程不变）

| 操作 | 总耗时 | 阶段拆解 (`prepare / swap / 8-tok verify`) | 清空 Graph 数 | 重绑对象数 | 相对冷启加速 |
|---|---:|---|---:|---:|---:|
| 冷启动加载（温页缓存 / 冷页缓存） | `42.69 s` / `64.77 s` | safetensors 读取 + INT4 打包 + 缓存分配 | — | — | `1×` |
| Rung 1 热更（改 `engine.py` 增加指标） | **`250.81 ms`** | `3.81 ms / 0.00 ms / 218.20 ms` | `0` | `1` | **`170× – 258×`** |
| Rung 2 热更（改 `qwen4_ops.py` Triton `_branch_norm`） | **`510.88 ms`**（首次 64-tok 重录 `1067.07 ms`） | `9.14 ms / 166.77 ms / 309.23 ms` | `24` | `139` | **`84× – 127×`** |
| Rung 2 稳态中位（连续 10 次压测） | **`377.25 ms`** | 含 8-token 真实 35B 前向校验 | `11` | `139` | **`113× – 172×`** |
| 动态配置切换 / 内存回滚（`adaptive_mtp`） | **`154.38 ms` / `0.03 ms`** | 不清空 CUDA Graph | `0` | `0` | — |
| Rung 2 内存回滚至 Gen 0 | **`160.79 ms`** | 恢复旧模块与类指针并清图 | `7` | `139` | **`265× – 403×`** |

### 2.2 零性能损耗 A/B 验证（256-token 贪心解码 × 3 次，全部 100% Bit-Exact）

| 阶段 | 中位吞吐 (tok/s) | 3 次实测 (tok/s) | 相对 Gen 0 差异 | 256-tok 一致性 |
|---|---:|---|---:|---|
| 纯 `Engine.generate()`（挂载热更控制器前） | `61.19` | `61.20 / 61.05 / 61.19` | 基准 | 100% |
| HTTP Gen 0（挂载控制面，未热更） | `61.03` | `61.04 / 60.98 / 61.03` | `0.00%` | 100% |
| HTTP Gen 1（Rung 1 热更 `engine.py` 后） | `61.01` | `60.93 / 61.02 / 61.01` | `-0.03%` | 100% |
| HTTP Gen 2（Rung 2 重编 Triton kernel 后） | `60.92` | `60.85 / 60.92 / 60.92` | `-0.18%` | 100% |
| HTTP Post-10（连续 10 次 Rung 2 重载 + 回滚后） | `60.97` | `60.90 / 60.97 / 60.97` | `-0.10%` | 100% |
| 纯 `Engine.generate()`（全套压测结束后） | `60.89` | `60.87 / 60.96 / 60.89` | `-0.49%`（连续满载热波动范围内） | 100% |

### 2.3 在线故障注入自动回滚（全部返回 HTTP `422`，零停机、输出保持 Golden Bit-Exact）

| 故障类型 | 注入位置 | 拦截阶段 | 响应耗时 | 服务存活与 Parity |
|---|---|---|---:|---|
| `SyntaxError` | `qwen4_ops.py` 非法函数签名 | `prepare`（AST/编译阶段） | `22.28 ms` | 存活，64-tok 100% 一致 |
| `RuntimeError` | `HyperConnection.mix` 抛异常 | `verify`（8-tok 冒烟） | `360.51 ms` | 自动回滚，64-tok 100% 一致 |
| 静默数值破坏 | `HyperConnection.mix` 返回 `mixed * 0.0` | `verify`（`expected_tokens` parity gate） | `459.20 ms` | 自动回滚，64-tok 100% 一致 |

### 2.4 连续 10 次 Rung-2 热更 + CUDA Graph 重录显存泄漏压测

每次迭代修改 `qwen4_ops.py` → `POST /control/apply` 清空全部 CUDA Graph 与私有 pool → 执行 `2×64` token 推理重新捕获稳态图 → 读取 `torch.cuda.memory_allocated` / `memory_reserved`：

| 迭代 | `apply_ms` | `graphs_cleared` | `allocated_mib` | `reserved_mib` |
|---|---:|---:|---:|---:|
| 压测前（Gen 0 稳态） | — | — | `23748.51` | `23950.0` |
| Iter 1 | `395.37 ms` | `10` | `23748.57` | `23950.0` |
| Iter 2 | `377.12 ms` | `11` | `23748.57` | `23950.0` |
| Iter 3 – Iter 9 | `375.47 – 378.84 ms` | `11` | `23748.57` | `23950.0` |
| Iter 10 | `378.81 ms` | `11` | `23748.57` | `23950.0` |
| **Iter 1 → Iter 10 净漂移** | 中位 **`377.25 ms`** | — | **`0.00 MiB`** | **`0.00 MiB`** |

---

## 3. 第二阶段实验：首轮常驻热态闭环自进化（RSI）

启动单个常驻服务 `gb10-rsi-live`（仅冷启一次），全程通过热更控制面完成性能剖析、假设提出、在线代码变异、严格门禁校验与保留/回滚决策。

### 3.1 评测基准与门禁标准
- **3 类多样化提示词**（贪心解码 `temperature=0`、`ignore_eos=True`）：
  - `systems`（CUDA Graphs 与投机解码原理解析）：`256 tokens × 3 trials`
  - `code`（O(1) LRU Cache Python 实现）：`256 tokens × 1 trial`
  - `math`（FlashAttention Online Softmax 推导）：`256 tokens × 1 trial`
- **硬性门禁**：
  1. `apply` 阶段必须通过 `[1, 2, 3, 4]` 8-token golden 校验；
  2. 全量评测阶段必须通过 **768/768 tokens（3 类提示词全部输出）100% Bit-Exact**，且 `target_steps = 565`、`draft_accept_rate = 0.3219` 严格不变（杜绝因输出漂移改变草稿接受率而制造虚假提速）。

### 3.2 Gen 0 实时 `[PROFILE]` 瓶颈拆解
通过 `POST /control/apply` 动态切换 `config={"_profile": True}`（Rung 1，不重录图）采样稳态 `seqs=1, toks=5` 单步耗时：

```text
[PROFILE n=50 seqs=1 toks=5] target=27.92ms lm=4.36ms d_init=0.76ms d_tail=3.25ms
```

- **`target = 27.92 ms`（76.9%）**：40 层中每步存在 78 次分离的 `combine` + `branch_norm` DRAM 往返、40 层单卡 MoE 串行执行 `shared_gate + shared_expert` 与 `router + MarlinExperts`、40 层 PyTorch 8 连发路由小 kernel、40 层 `vllm.moe_align_block_size` + `_sort_expert_tokens`、以及 40 次分离的 `.sum(dim=1)` + `merge_shared`。
- **`lm = 4.36 ms`（12.0%）**：BF16 `[248320, 2048]` 权重 1.017 GB，已达 GB10 实测带宽物理上限（~233 GB/s），仅可减少外围捕图启动开销。
- **`d_init = 0.76 ms`（2.1%）+ `d_tail = 3.25 ms`（9.0%）**：单卡路径未启用 `fast_unroll`（`propose_unrolled_parallel` 此前仅限 `tp2`），导致每步产生 4 次阻塞 GPU→CPU 回读、3 次独立 `Batch` H2D 上传与 4 次 eager `propose()` 启动。

### 3.3 全量 12 次在线演化轨迹（0 次冷启）

| 轮次 | 代际 | 候选改动 | 热更 / 回滚耗时 | 768-tok Parity | 聚合 tok/s | Systems (P1) | Code (P2) | Math (P3) | `target / d_tail` (ms) | 决策与工程发现 |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| Gen 0 | 0 | 初始基线 | — | 768/768 | `61.56` | `58.69` | `69.66` | `63.59` | `27.92 / 3.25` | 基线 |
| Cand 1 | 1 | 单卡开启 unrolled draft CUDA Graph + `greedy_and_logits` 捕图 + 零拷贝 `cond` slice (`engine.py`, `qwen4.py`) | `786.6 ms` | **768/768** | `62.66` | `59.32` | `71.76` | `65.48` | `27.98 / 2.95` | **KEEP**（`d_tail -0.30 ms`，`+1.79%`） |
| Cand 2 | 2 | 融合 `_combine_and_branch_norm`（漏 `enable_fp_fusion=False`） | `573.1 ms` | FAIL (`code@1`) | — | — | — | — | `27.78 / 2.95` | **REJECT → 修补**（FMA 导致 BF16 1-ULP 偏差） |
| Cand 2b | 3 | `_combine_and_branch_norm` 补齐 `enable_fp_fusion=False` (`qwen4_ops.py`, `qwen4.py`) | `564.2 ms` | **768/768** | `62.66` | `59.30` | `71.89` | `65.43` | `27.72 / 2.96` | **KEEP**（恢复 bit-exact，`target -0.26 ms`） |
| Cand 3 | 4 | `_fused_moe_router_256` (`tl.exp`) + 单 CTA `_fast_align_experts_64` | `3.31 s`（首编） | FAIL (`code@83`) | — | `60.70` | — | — | `27.10 / 2.90` | **REJECT → 诊断**（Systems 256/256 一致且 `+3.4%`，`code@83` 偏移） |
| Cand 3b | 5 | `_fused_moe_router_256` 换 `libdevice.exp` + `enable_fp_fusion=False` | `545.5 ms` | FAIL (`code@83`) | — | `60.63` | — | — | `27.06 / 2.91` | **REJECT → 消融**（微测证实 10k 样本中专家集合 `0/10,000` 差、概率 `0/80,000` 差，仅等值 BF16 logit 在 PyTorch `topk` 中 tie-break 序不同导致 `.sum()` 1-ULP） |
| Cand 3c | 6 | 消融仅留纯整数单 CTA `_fast_align_experts_64` (`moe.py`) | `402.5 ms` | **768/768** | `62.74` | `59.37` | `71.88` | `65.53` | `27.74 / 2.95` | **KEEP**（纯整数 0 误差） |
| Cand 4A | 7 | 单卡 CUDA Graph 内启用双流并发重叠 `shared_expert \|\| MarlinExperts` (`moe.py`) | `3.26 s`（首编） | **768/768** | `62.93` | `59.60` | `71.92` | `65.70` | `27.70 / 2.97` | **KEEP**（`+2.23%`） |
| **Cand 4B** | **8** | **提前在 `router` 前派发 `shared_gate + shared_expert` 到副流 + 融合 `_sum_topk8_merge_shared`** (`moe.py`) | `3.29 s`（首编） | **768/768** | **`64.90`** | **`61.43`** | **`74.39`** | **`67.82`** | **`26.58 / 2.92`** | **KEEP（最大单跳：`target -1.12 ms`，累计 `+5.43%`）** |
| Cand 5A | 9 (rb) | 四算子超级融合 `_moe_merge_combine_and_norm`（20 CTA） | `651.7 ms` / 回滚 `168.4 ms` | 768/768 | `64.81` | `61.28` | `74.43` | `67.67` | `26.75 / 2.94` | **ROLLBACK**（4 个 branch CTA 重复累加 8 路专家反而慢 `0.17 ms`） |
| Cand 6A | 9 (rb) | `ops.py` 30 层 GDN `delta_warps=8` + `_pick_best_candidate`（7 模块重载） | `1.74 s` / 回滚 `160.9 ms` | 768/768 | `64.77` | `61.28` | `73.98` | `67.76` | `26.75 / 2.92` | **ROLLBACK**（`value_tile=32` 8 warps 降低 SM 占用率） |
| Cand 7 | 9 (rb) | 代数 $Z$-相消：BF16 `topk(8)` + 单 warp `_renorm_top8` | `3.34 s` / 回滚 `163.6 ms` | FAIL (`code@83`) | — | — | — | — | `26.27 / 2.90` | **ROLLBACK**（10k 微测 `0/80,000` id 差、`1/80,000` prob 1-ULP 差；严格门禁下回滚） |
| **Cand 7B** | **9** | **保留 `softmax+topk(8)`，将后续 5 算子融为精确 `_post_topk8`（省 176 次启动）+ 单卡 `draft_mix` 融合** (`moe.py`, `qwen4.py`) | `3.33 s`（首编） | **768/768** | **`65.35`** | **`61.85`** | **`74.86`** | **`68.34`** | **`26.55 / 2.78–2.90`** | **KEEP（累计 `+6.16%`）** |
| **Cand 8** | **10** | **`F.softmax(..., dtype=torch.float32)`（再省 44 次 `.float()` cast）+ `ops.py` `_pick_best_candidate`** | **`480.3 ms`** | **768/768** | **`65.09`** | **`61.59`** | **`74.70`** | **`68.15`** | **`26.41 / 2.89`** | **KEEP（全量 7 模块重载仅 `0.48 s`，`target` 最低 `26.41 ms`）** |

### 3.4 同卡热态配对 A/B 验证（消除温漂）

在不重启容器的前提下，在同一张热态 GB10 上依次执行 `Evolved (A1) → 160.81 ms 回滚至 Gen 0 → Baseline (B1) → 419.28 ms 重新热更至 Evolved → Evolved (A2)`，随后将 6 项胜出改动干净回写本地仓库并做最终回写验证：

| 测试项 | 代际 | 聚合吞吐 (tok/s) | Systems P1 (3×256) | Code P2 (256) | Math P3 (256) | 768-tok Bit-Exact | 显存 (`alloc / res` MiB) |
|---|---|---:|---:|---:|---:|---|---|
| 配对 **A1**（Evolved） | Gen 10 | **`65.25`** | `61.64` (`61.64/61.69/61.64`) | `74.83` | `68.48` | **768/768** | `23756.00 / 24010.0` |
| 配对 **B1**（热回滚 Gen 0） | Gen 0 | **`61.96`** | `58.65` (`58.69/58.54/58.65`) | `71.10` | `64.69` | **768/768** | `23749.44 / 23952.0` |
| 配对 **A2**（热重载 Evolved） | Gen 1 | **`65.09`** | `61.59` (`61.59/61.58/61.59`) | `74.52` | `68.10` | **768/768** | `23755.87 / 24000.0` |
| **最终干净回写验证** | Gen 2 | **`65.30`** | `61.85` (`61.93/61.79/61.85`) | `74.66` | `68.16` | **768/768** | `23755.87 / 24000.0` |
| **配对净提升 (`avg(A1,A2)` vs `B1`)** | — | **`+5.18%`** (`+3.21 tok/s`) | **`+5.06%`** (`+2.97 tok/s`) | **`+5.03%`** (`+3.58 tok/s`) | **`+5.56%`** (`+3.60 tok/s`) | **100% 一致** | 零泄漏 |

### 3.5 同口径冻结 ShareGPT 8 题基准对比（RSI 进化版 `gb10infer` vs vLLM）

使用与 [`gb10infer` 基准报告](https://github.com/liuhao-labs/gb10infer) 完全一致的冻结 8 题 ShareGPT 工作负载（`inputs.json` SHA-256 `097efbde010472f7926aa17a4cb004d74e627f6e1d2e167aeee2b689bc5b9058`，输入长度 `[39, 52, 33, 38, 390, 103, 414, 55]` 共 `1,124` tokens，贪心解码 `256` output tokens，`ignore_eos=True`，`chunk=256`，`token_budget=512`，`mtp_depth=4`，`mtp_w4a16=True`）在单卡 GB10 实测：

| 引擎与配置 | 硬件 | C1 吞吐 (t/s) | C1 TTFT (ms) | C1 跨波次确定性 | C8 吞吐 (t/s) | C8 TTFT (ms) | 相对 RSI 单卡 `gb10infer` (C1) |
|---|---|---:|---:|---|---:|---:|---|
| **vLLM 单机** (`dec04-arm64`) | 单卡 GB10 | `41.58` | `138.5` | — | `170.46` | `360.3` | RSI 单卡快 **`+60.5%` (1.61×)** |
| **vLLM 最新主线** (`vllm@main` Dec 8, MTP-4) | 单卡 GB10 | `47.89 – 48.01` | — | — | — | — | RSI 单卡快 **`+39.4%` (1.39×)** |
| **vLLM 最新主线** (`vllm@main` Dec 8, MTP-3 最佳) | 单卡 GB10 | `56.11` | — | — | — | — | RSI 单卡快 **`+19.0%` (1.19×)** |
| `gb10infer` 单机原版基线 (`single`) | 单卡 GB10 | `61.18` | `77.3` | 8/8 | `196.06` (峰 `207.1`) | `279.0` | RSI 单卡快 **`+9.10%` (+5.57 t/s)** |
| **vLLM 双机 TP=2 + EP** (`mp`, 双路 200G) | **双机** 2×GB10 | `61.77` | `101.8` | 0/8 | `253.25` | `296.1` | 单卡反超 **`+8.06%`** |
| **vLLM 双机 TP=2** (`mp`, 双路 200G) | **双机** 2×GB10 | `63.08` | `113.1` | 0/8 | `248.57` | `287.5` | 单卡反超 **`+5.82%`** |
| **`gb10infer` 单机 RSI 进化版（含热更控制面）** | **单卡 GB10** | **`66.75`** (`66.78 / 66.73`) | **`70.98`** | **8/8** (`steps 876/876`) | 干净波 **`191.3 – 206.8`**（注¹） | 干净波 **`248.8`**（注¹） | **基准（显存 `24,597 MiB`）** |
| `gb10infer` 双机 V4.4 (`off`, 供参考) | **双机** 2×GB10 | `104.06` (峰 `105.83`) | `49.2` | 8/8 | `336.89` (峰 `361.43`) | `186.3` | 比双机 vLLM 快 `+65% ~ +68%` |

> 注¹：C8 连续 4 波实测为 `[173.33, 206.80, 43.30, 191.33] t/s`，其中第 3 波遭遇同卡常驻在线服务突发抢占（单波 TTFT 飙升至 `37,627 ms`）；未受抢占波次峰值 **`206.80 t/s`**、TTFT **`248.84 ms`**（显著快于单机 vLLM 的 `170.46 t/s` / `360.3 ms` 与原单卡 `gb10infer` 的 `279.0 ms`）。

### 3.6 工程形态对比：RSI 进化版 `gb10infer` vs vLLM / RSInfer

| 维度 | `gb10infer` + 热更 RSI（本项目） | 原版 vLLM | RSInfer（基于 vLLM） |
|---|---|---|---|
| **单卡 Qwen4-35B-A3B C1 吞吐** | **`66.75 tok/s`**（TTFT `71.0 ms`） | `41.58`（`dec04`） / `56.11`（`main` MTP-3） | 底层仍受限于 vLLM 单卡速度 |
| **单次代码变异生效延迟** | Rung 1 **`0.25 s`** / Rung 2 **`0.38–0.51 s`** | 冷启 **`43–65 s`**（需重载权重） | ~`2–5 s`（需维护 vLLM 多进程/引擎封装） |
| **热路径运行时开销** | **0 代理 / 0 锁（实测差异 `-0.03% ~ -0.18%`）** | 无热更 | 依赖外部控制面与引擎重启/权重缓存桥接 |
| **CUDA Graph 连续重载显存泄漏** | 连续 10 次 Rung-2 **`0.00 MiB`** 漂移 | 不支持原地热更 | 需处理 vLLM graph pool 生命周期 |
| **故障回滚与确定性门禁** | 自动回滚（`22–459 ms`）、C1 **8/8** 100% 确定性 | C1 0/8 确定性（双机） | 支持回滚，但受限于 vLLM 非确定性 |

---

## 4. 已回写源码清单与日常使用

### 已落地优化文件
1. `src/gb10infer/hotreload.py`：零热路径损耗热更引擎（AST 顶层 DAG、Rung 0/1/2、原子 staging/rebind/rollback、CUDA Graph 池安全重建、冒烟与 parity gate）。
2. `src/gb10infer/server.py`：`/control/status`、`/control/apply`、`/control/rollback` 与无丢包排水调度。
3. `tools/rsi_ctrl.py`：热更控制面 CLI。
4. `tests/test_hotreload.py`：5 组单元测试、故障注入与 HTTP 排水集成测试（5/5 PASS）。
5. `src/gb10infer/engine.py`、`qwen4.py`、`qwen4_ops.py`、`moe.py`、`ops.py`：本轮 RSI 胜出的 6 项严格 bit-exact 单卡优化（单卡 unrolled draft + greedy 捕图、`combine_and_branch_norm` + `draft_mix` 融合、单 CTA `_fast_align_experts_64`、提前双流并发 MoE + `_sum_topk8_merge_shared`、精确 `_post_topk8` + `F.softmax(..., dtype=float32)`、`_pick_best_candidate`）。

### 日常热更驱动命令
```bash
# 1. 启动常驻推理服务（支持实时热更，无额外开关、零稳态开销）
python3 -m gb10infer serve --model /model --max-model-len 4096 --max-seqs 2 \
  --cache-pages 256 --mtp-depth 4 --mtp-w4a16 --host 0.0.0.0 --port 18347

# 2. 预演变更计划 / 执行热更（带 bit-exact 门禁）/ 毫秒级内存回滚
python3 tools/rsi_ctrl.py --url http://127.0.0.1:18347 status
python3 tools/rsi_ctrl.py --url http://127.0.0.1:18347 check
python3 tools/rsi_ctrl.py --url http://127.0.0.1:18347 apply --intent "optimize kernel" --verify-tokens 8 --expected-tokens 5,6,363,2,9,10,4838,1665
python3 tools/rsi_ctrl.py --url http://127.0.0.1:18347 apply --set _profile=true
python3 tools/rsi_ctrl.py --url http://127.0.0.1:18347 rollback
```

---

## 5. 后续可扩展方向

1. **TP=2 双机同步热更**：在分布式 RDMA/NCCL 控制面增加 `CMD_RELOAD` / `CMD_ROLLBACK` 广播，Rank 0/1 同步清图与重绑，将多卡多机（2×GB10）也纳入秒级热更自进化闭环。
2. **Rung 3 CUDA C++ 扩展热更**：为 `rdma_allreduce.cu` 与 `fast_bf16` 扩展接入带版本号的 `.so` 增量编译 + `dlopen` 切换，实现 C++/CUDA 与 Python/Triton 的全栈免重启演化。
3. **自动搜索代理接入**：基于 `rsi_ctrl.py`（非 2xx 自动返回非零退出码）接入自动化假设生成与多目标评测脚本（吞吐 / TTFT / 显存 / bit-exact 门禁），实现无人值守过夜进化。
