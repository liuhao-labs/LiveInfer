<div align="center">

# LiveInfer

**Zero-Overhead, Sub-Second Live Hot-Reload Runtime & Recursive Self-Improvement (RSI) Framework for LLM Inference Engines**

[English](README.md) | [简体中文](README_CN.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Case Study](https://img.shields.io/badge/35B_Case_Study-66.75_tok%2Fs_(1.61x_vLLM)-brightgreen.svg)](docs/case-studies/gb10-qwen4-35b-rsi.md)

</div>

---

**LiveInfer** turns any resident Python / PyTorch / Triton / CUDA-Graph LLM inference engine into a **sub-second live-evolvable runtime**. Keep multi-dozen-gigabyte weights and KV caches resident in GPU memory while hot-swapping schedulers, layers, and Triton kernels in **250–510 ms**—with **zero hot-path proxies**, **zero locks**, **0.00 MiB VRAM drift**, **automatic HTTP 422 rollback on syntax/runtime/parity faults**, and a bundled **multi-objective Agent Skill** for autonomous optimization.

> **Relationship to [`liuhao-labs/gb10infer`](https://github.com/liuhao-labs/gb10infer):**
> `gb10infer` is our standalone high-performance inference engine. **LiveInfer** is the completely decoupled, engine-agnostic hot-reload runtime & RSI optimization framework (zero duplicated model/kernel code). `gb10infer` plugs into LiveInfer via an ~80-line [`GB10InferAdapter`](src/liveinfer/adapters/gb10infer_adapter.py) and serves as our flagship 35B production benchmark below.

---

## Why LiveInfer?

Iterating on an LLM inference engine—whether by an engineer or an autonomous coding agent—normally hits a brutal wall: **every 1-line kernel or scheduler edit costs 40–65+ seconds** to tear down the process, reload 24+ GiB weights, repack quantized tensors, and reallocate KV caches. Over 100 optimization hypotheses, you waste **71–108 minutes** staring at cold boots.

LiveInfer breaks that wall without touching your engine's hot path:

| Metric (Measured on 35B MoE, 24 GiB Resident Weights) | Traditional Cold Restart | **LiveInfer Runtime** | Speedup / Advantage |
|---|---:|---:|---|
| **Scheduler / Engine Logic Edit (Rung 1)** | `42.69 – 64.77 s` | **`250.81 ms`** (`0` graphs cleared) | **`170× – 258×` faster** |
| **Triton Kernel / Layer Edit (Rung 2)** | `42.69 – 64.77 s` | **`377 – 511 ms`** (full graph rebuild) | **`84× – 172×` faster** |
| **In-Memory Rollback (Rung 1 / Rung 2)** | `42.69 – 64.77 s` | **`0.03 ms` / `160.8 ms`** | **`265× – 403×` faster** |
| **100 Optimization Iterations Wait Time** | **~71 – 108 min** | **~40 – 60 sec** | **>98.5% wait time saved** |
| **Steady-State Inference Overhead** | `0%` (no hot-reload) | **`-0.03% ~ -0.18%`** (noise floor) | **Zero proxies, zero locks** |
| **VRAM Drift (10 Consecutive Graph Rebuilds)** | N/A | **`0.00 MiB`** (`23,748.57 MiB` flat) | **Zero CUDA memory leak** |
| **Bad Patch Recovery (Syntax / Crash / Parity)** | Service crash / manual revert | **HTTP `422` auto-rollback (`22–459 ms`)** | **Zero downtime, golden parity kept** |

---

## Architecture

LiveInfer strictly separates **long-lived state** (GPU weights, KV/PLE caches, live tensors) from **mutable execution logic** (schedulers, model classes, Triton kernels) and introduces **zero indirection** into `engine.step()`:

```text
  Agent / Developer / liveinfer-ctrl CLI
        │  GET /control/status  |  POST /control/apply  |  POST /control/rollback
        ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ LiveWorker (Zero-Drop Draining Loop)                                      │
  │  • Active inference runs at native speed (0 locks, 0 proxies on step())   │
  │  • Control mutations drain in-flight requests while deferring new ones    │
  └───────────────────────────────┬───────────────────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ HotReloadController (Engine-Agnostic Core)                                │
  │  1. AST Top-Level Dependency DAG  → minimal topological reload closure    │
  │  2. 3-Rung Action Ladder:                                                 │
  │     • Rung 0: No-op (source hashes & live config unchanged)               │
  │     • Rung 1: Scheduler / live config → keep all CUDA Graphs intact       │
  │     • Rung 2: Kernels / layers → sync GPU, clear graphs & private pools,  │
  │               rebind live objects via `obj.__class__ = new_cls`           │
  │     • Pinned: Server / protocol / RDMA handles rejected explicitly        │
  │  3. Atomic Staging → `__slots__` Check → Commit → Smoke & Parity Gate     │
  │     → Any error or token mismatch triggers instant atomic rollback (422)  │
  └───────────────────────────────┬───────────────────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ EngineAdapter Protocol (~20–80 LOC per engine)                            │
  │  • VLLMAdapter (native vLLM V1: CudaGraphManager / CUDAGraphWrapper)      │
  │  • GenericPyTorchAdapter (any custom PyTorch/Triton engine)               │
  │  • GB10InferAdapter (flagship reference for liuhao-labs/gb10infer)        │
  │  • Resident GPU Weights & KV Caches remain 100% untouched in VRAM         │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## 3-Second Quickstart (No GPU Required)

Clone and run the self-contained toy inference engine demo (runs on CPU or GPU):

```bash
git clone https://github.com/liuhao-labs/LiveInfer.git
cd LiveInfer
PYTHONPATH=src:examples python3 examples/toy_live_engine/run_demo.py
```

Observed output demonstrating Rung 1, Rung 2 with invariant weight memory pointer, HTTP `422` syntax-fault auto-rollback, and instant Gen 0 restore:

```text
[Gen 0] golden=[26, 26, 26, 26], weight_ptr=0x2eda4010000
[Rung 1] applied gen=1 in 3.82ms (graphs_cleared=0, tokens=[126, 126, 126, 126])
[Rung 2] applied gen=2 in 40.81ms (order=['toy_live_engine.ops', 'toy_live_engine.model', 'toy_live_engine.engine'], rebound=2, same_weight_ptr=True)
[Fault Injection] HTTP 422 auto-rolled-back in 1.3ms (phase=prepare)
[Rollback -> Gen 0] restored in 22.32ms, tokens=[26, 26, 26, 26] == golden

LiveInfer demo completed cleanly!
```

Run the full test suite (AST DAG, scoped vLLM discovery, Rung 0/1/2, eager CUDA Graph recapture, 5 fault-injection classes, HTTP draining, CLI, and Skill evaluator):

```bash
PYTHONPATH=src:examples:. python3 -m unittest -v tests.test_liveinfer tests.test_vllm_adapter
# Ran 8 tests — OK
```

---

## Plug LiveInfer Into Your Own Engine (~15 Lines)

Install in editable mode (`pip install -e .`) and wrap any Python / PyTorch / Triton engine with `make_generic_adapter` + `make_live_server`:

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

Drive hot-reloads from the CLI (`liveinfer-ctrl` or `python3 -m liveinfer.cli`)—no restart needed:

```bash
# Inspect live generation, dirty modules, and in-flight requests
liveinfer-ctrl --url http://127.0.0.1:18347 status
liveinfer-ctrl --url http://127.0.0.1:18347 check

# Apply code edits atomically with a bit-exact golden token parity gate
liveinfer-ctrl --url http://127.0.0.1:18347 apply \
  --intent "fuse residual norm kernel" \
  --verify-tokens 8 --expected-tokens 5,6,363,2,9,10,4838,1665

# Toggle live runtime profiling (Rung 1, zero CUDA Graph reset)
liveinfer-ctrl --url http://127.0.0.1:18347 apply --set _profile=true

# Instant in-memory rollback to previous or any earlier generation
liveinfer-ctrl --url http://127.0.0.1:18347 rollback
liveinfer-ctrl --url http://127.0.0.1:18347 rollback --generation 0
```

For engines with custom CUDA Graph pools or custom telemetry counters, subclass `DefaultPyTorchAdapter`—see [`GB10InferAdapter`](src/liveinfer/adapters/gb10infer_adapter.py) (~80 LOC) as a complete production template.

---

## Native vLLM V1 Support (`VLLMAdapter` & `VLLMLiveEngine`)

LiveInfer includes a native [`VLLMAdapter`](src/liveinfer/adapters/vllm_adapter.py) + [`VLLMLiveEngine`](src/liveinfer/adapters/vllm_adapter.py) that attaches sub-second in-process hot-reloading directly to **vLLM V1** (`VLLM_ENABLE_V1_MULTIPROCESSING=0`):

- **Scoped Auto-Discovery (`< 1 ms`)**: Walks the live model's `nn.Module` hierarchy and MRO base classes (`Scheduler` / `AsyncScheduler`, `Sampler`, loaded model + layer modules) without globbing vLLM's 2,000+ unrelated source files.
- **Zero-Leak CUDA Graph Teardown & Eager Recapture**: Supports both vLLM 0.24+ `ModelCudaGraphManager` and `CUDAGraphWrapper`, resets `@support_torch_compile` / `torch._dynamo` caches when compiled, clears PyTorch's per-stream cuBLASLt workspace cache (`32 MiB/stream` on fresh `graph_capture()` streams), and eagerly runs `runner.capture_model()` after class rebinding.

Launch any local or HuggingFace model with the bundled [`examples/vllm_live_server.py`](examples/vllm_live_server.py):

```bash
python3 examples/vllm_live_server.py \
  --model /path/to/Qwen3-1.7B \
  --port 18347 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.4
```

Or wrap `vllm.LLM` directly in Python:

```python
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # must be set before importing vllm

from vllm import LLM
from liveinfer import VLLMAdapter, VLLMLiveEngine, make_live_server

llm = LLM(
    model="/path/to/Qwen3-1.7B",
    compilation_config={"mode": 0, "cudagraph_mode": "FULL", "cudagraph_capture_sizes": [1, 2, 4, 8]},
)
adapter = VLLMAdapter(VLLMLiveEngine(llm))
make_live_server(adapter, host="127.0.0.1", port=18347).serve_forever()
```

**Real GPU Verification (`vLLM 0.24.0`, `Qwen3-1.7B`, `CUDAGraphMode.FULL`, NVIDIA GB10):**

| Operation (Resident `embed_tokens.weight` Pointer Invariant) | Latency | Graphs Cleared / Recaptured | Objects Rebound | VRAM Drift / Outcome |
|---|---:|---:|---:|---|
| Cold Boot (`vllm.LLM` + FULL CUDA Graphs) | `33.39 s` | — | — | Baseline (`1×`) |
| **Rung 1** (edit `scheduler.py` → `async_scheduler.py`) | **`230.79 ms`** | `0 / 0` | `1` | **`145×` faster**, golden bit-exact |
| **Rung 2 × 10** (edit `qwen3.py` × 10 consecutive reloads) | **`292.88 ms` median** (`291.9–296.2`) | `3 / 3` | `58` | **`114×` faster**, **`0.00 MiB` VRAM drift** (`11,655.9 MiB` flat) |
| **Fault Injection** (`SyntaxError` / silent zeroing parity gate) | **`20.43 ms` / `362.18 ms`** | auto-restored | auto-restored | **HTTP `422` auto-rollback**, zero downtime |
| **In-Memory Rollback → Gen 0** | **`81.32 ms`** | `3 / 3` | `59` | **`411×` faster**, golden tokens restored |

> **Scope note for vLLM**: In-process hot-reload requires `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Use `compilation_config={"mode": 0, "cudagraph_mode": "FULL"}` or `--enforce-eager` for sub-second Rung-2 reloads (full TorchInductor mode works via `torch._dynamo.reset()` but incurs Inductor recompile time). Precompiled C++/CUDA `.so` kernels (`vllm._C`, FlashAttention C++) remain cold-restart only.

---

## Flagship 35B Production Case Study (`gb10infer` + LiveInfer vs. vLLM)

We attached the LiveInfer runtime to [`liuhao-labs/gb10infer`](https://github.com/liuhao-labs/gb10infer) serving **`Qwen4-35B-A3B-W4A16-FP8PLE`** (`23.7 GiB` resident in VRAM) on a single **NVIDIA GB10 (SM121, 128 GiB UMA)** and ran **Round-1 closed-loop autonomous RSI**: **12 live kernel & scheduler iterations, 0 cold restarts**, under a strict **768/768 bit-exact token parity** and fixed `target_steps=565` gate.

Full experiment trace and ablation log: [`docs/case-studies/gb10-qwen4-35b-rsi.md`](docs/case-studies/gb10-qwen4-35b-rsi.md).

### 1. Zero-Overhead & Zero-Leak Runtime Verification (35B Live Model)

- **Zero Hot-Path Overhead** (256-tok greedy × 3, 100% bit-exact):
  Vanilla `Engine.generate()` **`61.19`** → HTTP Gen 0 **`61.03`** → Gen 1 (Rung 1) **`61.01`** (`-0.03%`) → Gen 2 (Rung 2 Triton recompile) **`60.92`** (`-0.18%`) → Post-10 reloads **`60.97 tok/s`** (`-0.10%`).
- **Zero VRAM Leak**: 10 consecutive Rung-2 Triton edits + full CUDA Graph pool clears & recaptures held steady at **`23,748.57 MiB` allocated / `23,950.0 MiB` reserved** (**`0.00 MiB`** drift, `377.25 ms` median apply).
- **Live Fault Injection Auto-Rollback** (all returned HTTP `422`, 0 downtime, 64-tok golden parity intact):
  - `SyntaxError` in Triton module → caught at `prepare` in **`22.28 ms`**
  - `RuntimeError` inside `HyperConnection.mix` → caught at `verify` and auto-rolled back in **`360.51 ms`**
  - Silent numerical corruption (`mixed * 0.0`) → caught by `expected_tokens` parity gate and auto-rolled back in **`459.20 ms`**

### 2. Self-Evolution Speedup & Head-to-Head vs. vLLM

Six bit-exact optimizations emerged across 12 live iterations (`unrolled draft CUDA Graph + greedy capture`, `combine_and_branch_norm` + `draft_mix` fusion with `enable_fp_fusion=False`, single-CTA pure-integer `_fast_align_experts_64`, early dual-stream `shared_expert || MarlinExperts` overlap + `_sum_topk8_merge_shared`, exact `_post_topk8` + `F.softmax(..., dtype=float32)`, and `_pick_best_candidate`):

- **Paired Warm-GPU A/B** (Systems + Code + Math, 1,280 tok, 768/768 bit-exact, zero restart between A1/B1/A2):
  `61.96 tok/s` (Gen 0) → **`65.25 / 65.09 tok/s`** (**`+5.18%`** paired; clean backport **`65.30 tok/s`**).
- **Frozen 8-Prompt ShareGPT Benchmark** (`inputs.json` SHA-256 `097efbde...`, 256 greedy tokens, `ignore_eos=True`):

| Engine & Configuration | Hardware | C1 Decode (tok/s) | C1 TTFT (ms) | Cross-Wave Determinism | C8 Throughput (tok/s) | C8 TTFT (ms) | Single-Node Evolved `gb10infer` vs. Row (C1) |
|---|---|---:|---:|---|---:|---:|---|
| **vLLM Single-Node** (`dec04-arm64`) | 1× GB10 | `41.58` | `138.5` | — | `170.46` | `360.3` | **`+60.5%` (1.61× faster)** |
| **vLLM Main** (`vllm@main`, MTP-4) | 1× GB10 | `47.89 – 48.01` | — | — | — | — | **`+39.4%` (1.39× faster)** |
| **vLLM Main** (`vllm@main`, MTP-3 best) | 1× GB10 | `56.11` | — | — | — | — | **`+19.0%` (1.19× faster)** |
| `gb10infer` Baseline (`single`) | 1× GB10 | `61.18` | `77.3` | 8/8 | `196.06` (peak `207.1`) | `279.0` | **`+9.10%` (+5.57 tok/s)** |
| **vLLM Dual-Node TP=2 + EP** (2×200G RoCEv2) | **2× GB10** | `61.77` | `101.8` | 0/8 | `253.25` | `296.1` | **1× GB10 beats 2× vLLM by `+8.06%`** |
| **vLLM Dual-Node TP=2** (2×200G RoCEv2) | **2× GB10** | `63.08` | `113.1` | 0/8 | `248.57` | `287.5` | **1× GB10 beats 2× vLLM by `+5.82%`** |
| **`gb10infer` + LiveInfer RSI (Evolved)** | **1× GB10** | **`66.75`** (`66.78 / 66.73`) | **`70.98`** | **8/8** (`steps 876/876`) | Clean waves **`191.3 – 206.8`**¹ | Clean **`248.8`**¹ | **Baseline (`24,597 MiB` VRAM)** |

<sub>¹ Across 4 consecutive C8 waves (`[173.33, 206.80, 43.30, 191.33] tok/s`), Wave 3 hit a shared-host background preemption (`37,627 ms` TTFT); uncontended waves peaked at `206.80 tok/s` and `248.84 ms` TTFT.</sub>

### 3. How LiveInfer Differs from vLLM Reload Mechanisms & RSInfer

A common question is *"Doesn't vLLM already support reloading?"* — yes, for **weights** and **weight-cached restarts**, which solve different problems from **in-process code/kernel hot-reload**:

| Dimension | **LiveInfer** | vLLM `reload_weights` / Sleep Mode | vLLM `preload` (`--load-format ipc_cache`) | RSInfer (vLLM-coupled) |
|---|---|---|---|---|
| **What Gets Updated** | **In-process scheduler, model layers & Triton kernels** | **Model weights / LoRA** (code & graph stay fixed) | Engine code via **full process restart** | Engine mutations via vLLM worker wrappers |
| **Process Restart Required?** | **No** (weights & KV cache stay resident in VRAM) | No (in-place weight overwrite) | **Yes** (skips disk read via CUDA IPC, still re-runs init/KV profiling/graph capture) | Coupled to vLLM multi-process bridge |
| **Scheduler Edit Clears CUDA Graphs?** | **No (Rung 1: `0` graphs cleared, `~250 ms`)** | N/A | Yes (full graph recapture on restart) | Depends on worker lifecycle |
| **Kernel / Layer Edit Latency** | **`0.38 – 0.51 s`** (Rung 2, `0.00 MiB` leak over 10×) | Not supported | Seconds to tens of seconds (cold engine init) | ~`2 – 5 s` |
| **Hot-Path Runtime Cost** | **0 proxies, 0 locks (`-0.03% ~ -0.18%`)** | None | None | Control bridge / worker serialization |
| **Parity Gate & Auto-Rollback** | **Built-in atomic staging + HTTP `422` rollback (`22–459 ms`)** | None | Process crashes on bad patch | Limited by engine nondeterminism |
| **Engine Scope** | **Engine-agnostic** (any Python/PyTorch/Triton engine via `EngineAdapter`) | vLLM only | vLLM only | vLLM only |

---

## Bundled Multi-Objective Agent Skill (`skills/infer-rsi-optimizer/`)

LiveInfer ships with a portable, battle-tested **Agent Skill** ([`skills/infer-rsi-optimizer/SKILL.md`](skills/infer-rsi-optimizer/SKILL.md)) that teaches any coding agent how to optimize inference engines systematically—not just single-stream speed, but across **6 optimization axes**:

1. **C1 Single-Stream Decode** (DRAM bandwidth, launch overhead, CUDA Graphs, stream overlap)
2. **C8+ Continuous Batching Throughput** (compute/scheduler saturation, token budgets, padding)
3. **Prefill TTFT & Long Context** (chunked prefill, attention kernels, prefix caching)
4. **VRAM Footprint & KV Capacity** (activation peaks, quantization, paging fragmentation)
5. **Distributed TP / EP / PP** (collective fusion, compute-comm overlap, dispatch/combine)
6. **Speculative / MTP Decoding** (draft unrolling, accept-rate invariants, adaptive depth)

It includes [`rsi_eval.py`](skills/infer-rsi-optimizer/scripts/rsi_eval.py) for zero-dependency paired A/B evaluation (`A1 → rollback → B1 → apply → A2`), strict parity & step-count gating, and telemetry collection—working identically with LiveInfer, `gb10infer`, `vLLM`, and `SGLang`. See [`skills/README.md`](skills/README.md) for setup instructions.

---

## Repository Layout

```text
LiveInfer/
├── src/liveinfer/
│   ├── adapter.py                      # ConfigSpec, ReloadPolicy, EngineAdapter Protocol, DefaultPyTorchAdapter
│   ├── dag.py                          # AST top-level dependency DAG & minimal topological reload closure
│   ├── controller.py                   # HotReloadController: Rung 0/1/2, atomic staging, __class__ rebinding, rollback
│   ├── http_control.py                 # Zero-drop LiveWorker & OpenAI-compatible HTTP server + /control/*
│   ├── cli.py                          # `liveinfer-ctrl` zero-dependency control plane CLI
│   └── adapters/
│       ├── vllm_adapter.py             # Native vLLM V1 adapter (VLLMAdapter + VLLMLiveEngine, 0.00 MiB leak)
│       ├── generic_torch_adapter.py    # 1-call adapter factory for any PyTorch/Triton engine
│       └── gb10infer_adapter.py        # ~80-LOC flagship reference adapter for liuhao-labs/gb10infer
├── examples/
│   ├── toy_live_engine/                # 3-second runnable demo (CPU/GPU, Rung 1/2, 422 rollback, Gen 0 restore)
│   └── vllm_live_server.py             # Ready-to-run live hot-reloadable vLLM V1 HTTP server
├── skills/infer-rsi-optimizer/         # Multi-objective Agent Skill + optimization playbook + rsi_eval.py
├── docs/case-studies/                  # Full GB10 Qwen4-35B-A3B live hot-reload & RSI benchmark report
└── tests/
    ├── test_liveinfer.py               # Core DAG, Rung 0/1/2, fault-injection, HTTP drain & CLI suite
    └── test_vllm_adapter.py            # Scoped discovery, MRO policy, eager recapture & VLLMAdapter suite (8/8 PASS)
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
