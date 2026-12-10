<div align="center">

# LiveInfer

**零热路径损耗、亚秒级实时热更新推理运行时与大模型推理引擎自进化（RSI）优化框架**

[English](README.md) | [简体中文](README_CN.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Case Study](https://img.shields.io/badge/35B_%E5%AE%9E%E6%B5%8B%E6%A1%88%E4%BE%8B-66.75_tok%2Fs_(1.61x_vLLM)-brightgreen.svg)](docs/case-studies/gb10-qwen4-35b-rsi.md)

</div>

---

**LiveInfer** 能够将任意常驻 Python / PyTorch / Triton / CUDA Graph 大模型推理引擎，无缝升级为**亚秒级可实时热更新的自进化（Recursive Self-Improvement, RSI）运行时**。数十 GB 模型权重与 KV Cache 100% 驻留显存不动，调度器、模型层与 Triton Kernel 修改仅需 **250–510 ms** 即可在线生效——全程**热路径 0 代理、0 锁**、连续 10 次 CUDA Graph 重建 **`0.00 MiB` 显存漂移**、语法/崩溃/数值漂移故障**毫秒级 HTTP `422` 自动回滚**，并内置面向六大优化维度的通用 **Agent Skill**。

> **与 [`liuhao-labs/gb10infer`](https://github.com/liuhao-labs/gb10infer) 的定位边界：**
> `gb10infer` 是独立的高性能推理引擎；**LiveInfer** 则是完全解耦、引擎无关的热更新运行时与 RSI 优化框架（**不包含任何重复的 `gb10infer` 模型或算子代码**）。`gb10infer` 仅通过约 80 行的参考适配器 [`GB10InferAdapter`](src/liveinfer/adapters/gb10infer_adapter.py) 接入 LiveInfer，并作为下方的 35B 真实生产级基准案例展示。

---

## 为什么需要 LiveInfer？

无论是工程师手动调优，还是让 Coding Agent 自主优化大模型推理引擎，最大的迭代瓶颈都是**冷启动等待**：每改一行算子或调度代码，都要杀进程、重新读取 24+ GiB 权重、重打包量化张量并重建 KV Cache，单次耗时 **43–65 秒**。跑 100 轮优化假设，光是等重启就要浪费 **71–108 分钟**。

LiveInfer 在**不触碰推理热路径一丁点开销**的前提下彻底消灭冷启等待：

| 核心指标（实测 35B MoE，24 GiB 常驻显存权重） | 传统冷重启开发 / 进化 | **LiveInfer 实时热更运行时** | 加速比 / 核心优势 |
|---|---:|---:|---|
| **调度器 / 引擎逻辑修改（Rung 1）** | `42.69 – 64.77 s` | **`250.81 ms`**（清图数 `0`） | **快 `170× – 258×`** |
| **Triton Kernel / 模型层修改（Rung 2）** | `42.69 – 64.77 s` | **`377 – 511 ms`**（含清图重建） | **快 `84× – 172×`** |
| **内存回滚（Rung 1 / Rung 2）** | `42.69 – 64.77 s` | **`0.03 ms` / `160.8 ms`** | **快 `265× – 403×`** |
| **100 轮优化迭代累计等待时间** | **~71 – 108 分钟** | **~40 – 60 秒** | **节省 >98.5% 等待时间** |
| **稳态推理热路径开销** | `0%`（无热更） | **`-0.03% ~ -0.18%`**（噪声区间） | **0 代理、0 锁、0 热路径分支** |
| **连续 10 次 CUDA Graph 重建显存漂移** | 不支持 | **`0.00 MiB`**（稳态 `23,748.57 MiB`） | **零显存泄漏** |
| **故障补丁恢复（语法 / 崩溃 / 数值漂移）** | 服务崩溃 / 手动回退重启 | **HTTP `422` 自动回滚（`22–459 ms`）** | **零停机，保持 Golden 一致性** |

---

## 核心架构

LiveInfer 将**长生命周期显存状态**（权重、KV/PLE 缓存、常驻张量）与**可变执行逻辑**（调度器、模型类、Triton 算子）严格解耦，`engine.step()` 内部不引入任何包装或锁：

```text
  Agent / 开发者 / liveinfer-ctrl CLI
        │  GET /control/status  |  POST /control/apply  |  POST /control/rollback
        ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ LiveWorker（无丢包自然排水循环）                                          │
  │  • 稳态推理以原生速度运行（step() 零锁、零代理对象）                      │
  │  • 收到热更指令后自然排空在途请求，暂存新到达请求，切换完成即刻恢复调度   │
  └───────────────────────────────┬───────────────────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ HotReloadController（引擎无关核心控制器）                                 │
  │  1. AST 顶层依赖 DAG → 自动计算最小拓扑重载闭包（忽略延迟 import）        │
  │  2. 三级 Action Ladder：                                                  │
  │     • Rung 0：源码哈希与动态配置均无变化 → 零开销 no-op                   │
  │     • Rung 1：仅改调度器 / 动态配置 → 保留全部 CUDA Graph，不重建图       │
  │     • Rung 2：改算子 / 模型层 → 同步 GPU、清空 Graph 与私有 Pool、        │
  │               BFS 遍历活跃实例原地 `obj.__class__ = new_cls` 重绑         │
  │     • Pinned：HTTP 服务 / 协议 / 分布式句柄明确拒绝热更并提示冷启         │
  │  3. 原子 Staging → `__slots__` 兼容预检 → 提交 → 冒烟与 Parity 门禁       │
  │     → 任意阶段报错或输出 token 偏离即刻原子回滚（返回 HTTP 422）          │
  └───────────────────────────────┬───────────────────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ EngineAdapter 协议（每个推理引擎仅需 ~20–80 行适配代码）                  │
  │  • VLLMAdapter（原生支持 vLLM V1：CudaGraphManager / CUDAGraphWrapper）   │
  │  • GenericPyTorchAdapter（任意自研 PyTorch / Triton 推理引擎通用接入）    │
  │  • GB10InferAdapter（liuhao-labs/gb10infer 旗舰参考适配器）               │
  │  • GPU 模型权重与 KV Cache 指针全程 100% 驻留显存不变                     │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## 3 秒快速体验（无需 GPU）

克隆仓库即可在 CPU 或 GPU 上运行内置的完整热更演示引擎：

```bash
git clone https://github.com/liuhao-labs/LiveInfer.git
cd LiveInfer
PYTHONPATH=src:examples python3 examples/toy_live_engine/run_demo.py
```

实测运行输出（依次展示 Rung 1 热更、Rung 2 重绑与权重指针不变、HTTP `422` 语法错误自动回滚，以及瞬间回滚至 Gen 0）：

```text
[Gen 0] golden=[26, 26, 26, 26], weight_ptr=0x2eda4010000
[Rung 1] applied gen=1 in 3.82ms (graphs_cleared=0, tokens=[126, 126, 126, 126])
[Rung 2] applied gen=2 in 40.81ms (order=['toy_live_engine.ops', 'toy_live_engine.model', 'toy_live_engine.engine'], rebound=2, same_weight_ptr=True)
[Fault Injection] HTTP 422 auto-rolled-back in 1.3ms (phase=prepare)
[Rollback -> Gen 0] restored in 22.32ms, tokens=[26, 26, 26, 26] == golden

LiveInfer demo completed cleanly!
```

运行全部单元测试与端到端集成测试（涵盖 AST DAG、vLLM 按需扫描与主动重捕图、Rung 0/1/2、5 类故障注入、HTTP 并发排水、CLI 与 Skill 评测脚本）：

```bash
PYTHONPATH=src:examples:. python3 -m unittest -v tests.test_liveinfer tests.test_vllm_adapter
# Ran 8 tests — OK
```

---

## 15 行代码接入你自己的推理引擎

安装后（`pip install -e .`），使用 `make_generic_adapter` + `make_live_server` 即可为任意 Python / PyTorch / Triton 引擎挂载零损耗热更控制面：

```python
from pathlib import Path
from liveinfer import ConfigSpec, make_generic_adapter, make_live_server
import my_engine

engine = my_engine.Engine(model_path="/path/to/weights")

adapter = make_generic_adapter(
    engine,
    package_name="my_engine",
    source_root=Path(my_engine.__file__).resolve().parent,
    rung1=("engine", "scheduler"),
    rung2=("ops", "kernels", "model", "cache"),
    pinned=("server", "protocol", "tokenizer"),
    live_config={
        "chunk_size": ConfigSpec(int, lambda v, cfg, e: v >= 32),
        "_profile": ConfigSpec(bool, lambda v, cfg, e: True),
    },
)

server = make_live_server(adapter, host="127.0.0.1", port=18347)
server.serve_forever()
```

通过零依赖控制面 CLI（`liveinfer-ctrl` 或 `python3 -m liveinfer.cli`）驱动在线演进：

```bash
# 查看当前代际、改动模块列表与在途请求数
liveinfer-ctrl --url http://127.0.0.1:18347 status
liveinfer-ctrl --url http://127.0.0.1:18347 check

# 原子热更并启用 bit-exact golden token 门禁（不通过自动回滚并返回非零退出码）
liveinfer-ctrl --url http://127.0.0.1:18347 apply \
  --intent "fuse residual norm kernel" \
  --verify-tokens 8 --expected-tokens 5,6,363,2,9,10,4838,1665

# 动态开启运行时性能剖析（Rung 1，不清空 CUDA Graph）
liveinfer-ctrl --url http://127.0.0.1:18347 apply --set _profile=true

# 毫秒级内存回滚至上一代或任意指定代际
liveinfer-ctrl --url http://127.0.0.1:18347 rollback
liveinfer-ctrl --url http://127.0.0.1:18347 rollback --generation 0
```

如需自定义 CUDA Graph pool 回收或隐藏冒烟校验对监控指标的影响，可继承 `DefaultPyTorchAdapter`——完整生产示例见 [`GB10InferAdapter`](src/liveinfer/adapters/gb10infer_adapter.py)（约 80 行）。

---

## 原生支持 vLLM V1（`VLLMAdapter` & `VLLMLiveEngine`）

LiveInfer 内置原生 [`VLLMAdapter`](src/liveinfer/adapters/vllm_adapter.py) 与 [`VLLMLiveEngine`](src/liveinfer/adapters/vllm_adapter.py)，可直接将 **vLLM V1**（`VLLM_ENABLE_V1_MULTIPROCESSING=0`）升级为亚秒级进程内热更新运行时：

- **按需极速扫描（`< 1 ms`）**：自动遍历当前加载模型的 `nn.Module` 树与 MRO 基类（`Scheduler` / `AsyncScheduler`、`Sampler`、当前模型及各 Layer 模块），无需全盘扫描 vLLM 的 2,000+ 无关源文件。
- **零泄漏 CUDA Graph 清图与主动重捕**：同时兼容 vLLM 0.24+ `ModelCudaGraphManager` 与经典 `CUDAGraphWrapper`；自动失效 `@support_torch_compile` / `torch._dynamo` 缓存，清理 PyTorch 按 Stream 缓存的 `32 MiB` cuBLASLt workspace，并在类重绑后自动调用 `runner.capture_model()` 主动重建图。

使用内置脚本 [`examples/vllm_live_server.py`](examples/vllm_live_server.py) 一键启动支持热更的 vLLM V1 服务：

```bash
python3 examples/vllm_live_server.py \
  --model /path/to/Qwen3-1.7B \
  --port 18347 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.4
```

或在 Python 中直接包装 `vllm.LLM`：

```python
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # 必须在 import vllm 前设置

from vllm import LLM
from liveinfer import VLLMAdapter, VLLMLiveEngine, make_live_server

llm = LLM(
    model="/path/to/Qwen3-1.7B",
    compilation_config={"mode": 0, "cudagraph_mode": "FULL", "cudagraph_capture_sizes": [1, 2, 4, 8]},
)
adapter = VLLMAdapter(VLLMLiveEngine(llm))
make_live_server(adapter, host="127.0.0.1", port=18347).serve_forever()
```

**vLLM V1 真机 GPU 实测（`vLLM 0.24.0`，`Qwen3-1.7B`，`CUDAGraphMode.FULL`，NVIDIA GB10）：**

| 操作（`embed_tokens.weight` 显存指针全程不变） | 实测耗时 | 清图 / 重捕数 | 重绑对象数 | 显存漂移 / 验证结果 |
|---|---:|---:|---:|---|
| 冷启动加载（`vllm.LLM` + FULL CUDA Graphs） | `33.39 s` | — | — | 基准（`1×`） |
| **Rung 1**（改 `scheduler.py` → `async_scheduler.py`） | **`230.79 ms`** | `0 / 0` | `1` | **快 `145×`**，Golden 100% 一致 |
| **Rung 2 × 10**（连续 10 次改 `qwen3.py` 重载重捕） | **中位 `292.88 ms`**（`291.9–296.2`） | `3 / 3` | `58` | **快 `114×`**，**`0.00 MiB` 漂移**（恒定 `11,655.9 MiB`） |
| **故障注入**（`SyntaxError` / 静默清零 Parity 门禁） | **`20.43 ms` / `362.18 ms`** | 自动恢复 | 自动恢复 | **HTTP `422` 自动回滚**，零停机 |
| **内存回滚 → Gen 0** | **`81.32 ms`** | `3 / 3` | `59` | **快 `411×`**，Golden Token 完全恢复 |

> **vLLM 适配边界说明**：进程内热更需开启 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。建议热调阶段配合 `compilation_config={"mode": 0, "cudagraph_mode": "FULL"}` 或 `--enforce-eager` 以获得亚秒级 Rung-2 重载速度（开启完整 `torch.compile` 时亦可自动通过 `torch._dynamo.reset()` 生效，但需等待 Inductor 重编译）。预编译 C++/CUDA `.so` 扩展（如 `vllm._C`、FlashAttention C++）仍需冷启替换。

---

## 35B 旗舰生产级验证案例（`gb10infer` + LiveInfer vs. vLLM）

我们将 LiveInfer 架构挂载到自研推理引擎 [`liuhao-labs/gb10infer`](https://github.com/liuhao-labs/gb10infer) 上，在单卡 **NVIDIA GB10（SM121，128 GiB UMA）** 真实加载 **`Qwen4-35B-A3B-W4A16-FP8PLE`**（`23.7 GiB` 权重常驻显存），完成了**首轮常驻热态闭环自进化（RSI）**：全程 **12 次在线演进、0 次冷重启**，在严格的 **768/768 tokens 100% Bit-Exact** 与固定 `target_steps=565` 门禁下自动筛选出 6 项胜出优化。

完整实验记录与逐轮消融日志见：[`docs/case-studies/gb10-qwen4-35b-rsi.md`](docs/case-studies/gb10-qwen4-35b-rsi.md)。

### 1. 35B 真机零损耗、零泄漏与故障自动回滚实测

- **零热路径开销**（256-tok 贪心 × 3，100% Bit-Exact）：
  纯 `Engine.generate()` **`61.19`** → HTTP Gen 0 **`61.03`** → Gen 1（Rung 1）**`61.01`**（`-0.03%`）→ Gen 2（Rung 2 重编 Triton）**`60.92`**（`-0.18%`）→ 连续 10 次重载后 **`60.97 tok/s`**（`-0.10%`）。
- **零显存泄漏**：连续 10 次修改 Triton 算子 + 清空全部 CUDA Graph 与私有 pool + 重新捕获，显存稳定锁死在 **`23,748.57 MiB` allocated / `23,950.0 MiB` reserved**（**`0.00 MiB`** 净漂移，稳态中位热更耗时 **`377.25 ms`**）。
- **在线故障注入自动回滚**（全部返回 HTTP `422`、零停机、64-tok 输出 100% 一致）：
  - `SyntaxError`（非法 Triton 签名）→ `prepare` 阶段拦截，耗时 **`22.28 ms`**
  - `RuntimeError`（`HyperConnection.mix` 运行时抛异常）→ `verify` 阶段拦截自动回滚，耗时 **`360.51 ms`**
  - 静默数值破坏（`mixed * 0.0`）→ `expected_tokens` parity 门禁拦截自动回滚，耗时 **`459.20 ms`**

### 2. 自进化提速与同口径 vLLM 对比

首轮 12 次在线迭代沉淀的 6 项严格 Bit-Exact 优化（单卡 unrolled draft + greedy 捕图、`combine_and_branch_norm` + `draft_mix` 融合与 `enable_fp_fusion=False`、纯整数单 CTA `_fast_align_experts_64`、提前双流并发 `shared_expert || MarlinExperts` + `_sum_topk8_merge_shared`、精确 `_post_topk8` + `F.softmax(..., dtype=float32)`、`_pick_best_candidate`）带来显著净提速：

- **同卡热态配对 A/B 验证**（Systems + Code + Math 共 1,280 tok，A1/B1/A2 之间零重启热切换，768/768 Bit-Exact）：
  `61.96 tok/s`（Gen 0）→ **`65.25 / 65.09 tok/s`**（配对净提升 **`+5.18%`**；干净回写实测 **`65.30 tok/s`**）。
- **同口径冻结 8 题 ShareGPT 基准**（`inputs.json` SHA-256 `097efbde...`，256 贪心 token，`ignore_eos=True`）：

| 引擎与配置 | 硬件 | C1 吞吐 (tok/s) | C1 TTFT (ms) | 跨波次确定性 | C8 吞吐 (tok/s) | C8 TTFT (ms) | RSI 单卡进化版相对对比 (C1) |
|---|---|---:|---:|---|---:|---:|---|
| **vLLM 单机** (`dec04-arm64`) | 单卡 GB10 | `41.58` | `138.5` | — | `170.46` | `360.3` | **快 `+60.5%`（1.61×）** |
| **vLLM 最新主线** (`vllm@main`, MTP-4) | 单卡 GB10 | `47.89 – 48.01` | — | — | — | — | **快 `+39.4%`（1.39×）** |
| **vLLM 最新主线** (`vllm@main`, MTP-3 最佳) | 单卡 GB10 | `56.11` | — | — | — | — | **快 `+19.0%`（1.19×）** |
| `gb10infer` 单机原版基线 (`single`) | 单卡 GB10 | `61.18` | `77.3` | 8/8 | `196.06`（峰 `207.1`） | `279.0` | **自进化提升 `+9.10%`（+5.57 t/s）** |
| **vLLM 双机 TP=2 + EP**（双路 200G RoCEv2） | **双机 2×GB10** | `61.77` | `101.8` | 0/8 | `253.25` | `296.1` | **单卡反超双机 vLLM `+8.06%`** |
| **vLLM 双机 TP=2**（双路 200G RoCEv2） | **双机 2×GB10** | `63.08` | `113.1` | 0/8 | `248.57` | `287.5` | **单卡反超双机 vLLM `+5.82%`** |
| **`gb10infer` + LiveInfer RSI 进化版** | **单卡 GB10** | **`66.75`** (`66.78 / 66.73`) | **`70.98`** | **8/8**（`steps 876/876`） | 干净波 **`191.3 – 206.8`**¹ | 干净波 **`248.8`**¹ | **基准（显存 `24,597 MiB`）** |

<sub>¹ C8 连续 4 波实测 `[173.33, 206.80, 43.30, 191.33] tok/s`，第 3 波遭遇同卡后台服务突发抢占（TTFT `37,627 ms`）；未受抢占波次峰值 `206.80 tok/s`、TTFT `248.84 ms`。</sub>

### 3. 与 vLLM 现有重载机制及 RSInfer 的本质区别

常见疑问：*“vLLM 不是也支持热更吗？”*——vLLM 原生支持的是**「权重热更」**与**「跨重启权重常驻」**，而 LiveInfer 解决的是面向算子调优与 Agent 自进化的**「进程内代码与算子亚秒级热更」**，两者定位完全互补：

| 维度 | **LiveInfer** | vLLM `reload_weights` / Sleep Mode | vLLM `preload`（`--load-format ipc_cache`） | RSInfer（绑定 vLLM） |
|---|---|---|---|---|
| **更新对象** | **进程内原地换调度 / 模型层 / Triton 算子** | **模型权重 / LoRA**（代码与计算图不变） | 通过**重启进程**更新代码 | 依赖 vLLM Worker 封装桥接 |
| **是否需要杀进程** | **否**（权重与 KV Cache 全程驻留显存） | 否（原地覆写权重显存地址） | **是**（靠 CUDA IPC 省掉读盘，但仍重走初始化/KV 探测/图捕获） | 依赖多进程引擎桥接 |
| **改调度代码清 CUDA Graph？** | **否（Rung 1 清图数 `0`，`~250 ms`）** | 不适用 | 是（重启后整套重录） | 依赖 Worker 生命周期 |
| **改算子代码生效延迟** | **`0.38 – 0.51 s`**（Rung 2，连续 10 次 `0.00 MiB` 漂移） | 不支持 | 数秒 ~ 数十秒（完整重启流程） | ~`2 – 5 s` |
| **热路径运行时开销** | **0 代理、0 锁（`-0.03% ~ -0.18%`）** | 无 | 无 | 需经过控制面与多进程封装 |
| **一致性门禁与自动回滚** | **内置原子 Staging + HTTP `422` 自动回滚（`22–459 ms`）** | 无 | 改坏代码直接进程崩溃退出 | 受限于底层引擎非确定性 |
| **引擎通用性** | **完全引擎无关**（通过 `EngineAdapter` 适配任意引擎） | 仅 vLLM | 仅 vLLM | 仅 vLLM |

---

## 内置多目标通用优化 Agent Skill（`skills/infer-rsi-optimizer/`）

LiveInfer 随库提供开箱即用的跨引擎 **Agent Skill**（[`skills/infer-rsi-optimizer/SKILL.md`](skills/infer-rsi-optimizer/SKILL.md)），让任意 Coding Agent 按照严谨的“先剖析、单变量假设、严门禁、热态配对 A/B、不达标秒回滚”工程闭环，自主优化**六大目标维度**：

1. **C1 单流解码延迟**（显存带宽、Kernel 启动开销、CUDA Graph、多流重叠）
2. **C8+ 高并发连续批处理吞吐**（算力/调度饱和、Token Budget、Padding 压缩）
3. **Prefill 首字延迟（TTFT）与长上下文**（Chunked Prefill、Attention 算子、Prefix Cache）
4. **显存占用与 KV Cache 容量**（激活峰值、量化压缩、分页碎片）
5. **多卡 / 多机分布式（TP / EP / PP）**（集合通信融合、计算通信重叠、Dispatch/Combine）
6. **投机解码 / MTP**（草稿图展开、接受率不变量守护、自适应深度）

同时内置零第三方依赖的评测脚本 [`rsi_eval.py`](skills/infer-rsi-optimizer/scripts/rsi_eval.py)，原生支持热态配对 A/B（`A1 → rollback → B1 → apply → A2`）、严格 Parity 与 `target_steps` 门禁，可无缝配合 LiveInfer、`gb10infer`、`vLLM` 与 `SGLang` 使用。详细接入方式见 [`skills/README.md`](skills/README.md)。

---

## 仓库目录结构

```text
LiveInfer/
├── src/liveinfer/
│   ├── adapter.py                      # ConfigSpec、ReloadPolicy、EngineAdapter 协议与 DefaultPyTorchAdapter
│   ├── dag.py                          # AST 顶层依赖 DAG 与最小拓扑重载闭包计算
│   ├── controller.py                   # HotReloadController：Rung 0/1/2、原子 Staging、__class__ 重绑与回滚
│   ├── http_control.py                 # 无丢包 LiveWorker 与兼容 OpenAI 的 HTTP 服务 + /control/*
│   ├── cli.py                          # `liveinfer-ctrl` 零依赖控制面 CLI
│   └── adapters/
│       ├── vllm_adapter.py             # 原生 vLLM V1 适配器（VLLMAdapter + VLLMLiveEngine，0.00 MiB 漂移）
│       ├── generic_torch_adapter.py    # 一行代码接入任意 PyTorch / Triton 引擎的工厂适配器
│       └── gb10infer_adapter.py        # 约 80 行旗舰参考适配器（对接 liuhao-labs/gb10infer）
├── examples/
│   ├── toy_live_engine/                # 3 秒可运行演示引擎（CPU/GPU、Rung 1/2、422 自动回滚、Gen 0 恢复）
│   └── vllm_live_server.py             # 开箱即用的 vLLM V1 热更新 HTTP 服务启动脚本
├── skills/infer-rsi-optimizer/         # 六维通用推理优化 Agent Skill + 优化手册 + rsi_eval.py
├── docs/case-studies/                  # GB10 Qwen4-35B-A3B 零损耗热更与闭环 RSI 完整实验报告
└── tests/
    ├── test_liveinfer.py               # 核心 DAG、Rung 0/1/2、故障注入、HTTP 排水与 CLI 测试套件
    └── test_vllm_adapter.py            # 按需扫描、MRO 策略、主动重捕图与 VLLMAdapter 测试套件（8/8 PASS）
```

---

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。
