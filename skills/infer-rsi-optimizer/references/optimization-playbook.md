# Multi-Axis GPU & LLM Inference Optimization Playbook

A first-principles guide to diagnosing bottlenecks and crafting high-yield optimizations across **all six inference performance axes**, plus strict numerical-parity rules and documented anti-patterns.

---

## 1. Universal Profiling & Roofline Triage

Never optimize blindly. Before touching code, classify the workload's dominant bottleneck using two quick calculations:

### A. Physical Hardware Floors
- **Memory-bandwidth floor**: `HBM_floor_ms = total_bytes_moved / practical_HBM_BW`
  - Example (GB10, 273 GB/s peak, ~235 GB/s practical): BF16 `lm_head` `[248320, 2048]` = `1.017 GB` → `4.33 ms` floor. Measured `4.34 ms` = **99.8% saturated** (don't try to tune the GEMM math; only capture outer graph overhead or change precision if explicitly authorized).
- **Compute floor**: `Compute_floor_ms = total_FLOPs / practical_TC_TFLOPS`
  - Dominant during long prefill (`n >= 512`) or very large decode batch (`C32–C128`).
- **Communication floor**: `Comm_floor_ms = payload_bytes / link_BW + num_collectives * link_latency_us / 1000`
  - Dominant in multi-GPU TP/EP without NVLink (e.g., 80–160 AllReduces/step over RoCEv2/PCIe).
- **Launch / CPU / Serialization gap**: `Observed_ms - max(HBM_floor_ms, Compute_floor_ms, Comm_floor_ms)`
  - Whenever observed time is materially above the physical floor, look for: Python overhead, eager launches outside CUDA Graph, host-device syncs (`item()`, `.tolist()`, blocking copies), tiny fragmented kernels (`× 40–80 layers`), or independent work serialized on one stream.

### B. Profiling Tools & Hot-Path Code Audit
1. **Environment sanity first**: check `free -h`, `nvidia-smi`, `docker ps`, page-cache residency, and (for multi-GPU) physical RDMA/NVLink bandwidth (`ib_write_bw` / loopback) before attributing slowness to kernels. Watch for outlier waves (`min_wave < 0.85 * max_wave` or huge TTFT spikes) caused by neighbor GPU contention or mid-wave CUDA Graph captures.
2. **Stage-level** (fastest, `<1%` overhead): engine `_profile` toggle (`target / lm / d_init / d_tail`) or `torch.cuda.Event(enable_timing=True)` pairs around attention, MoE, norm, LM head, draft. Re-profile after every major KEEP as Amdahl's Law shifts the remaining bottleneck.
3. **Line-by-line hot-path source trace**: read the actual forward/scheduler/kernel code end-to-end; count per-step kernel launches, intermediate buffer allocations, blocking H2D/D2H transfers, and **diff sibling fast paths vs slow paths** (e.g., TP=2 vs single-node, prefill vs decode).
4. **Op-level**: `torch.profiler.profile(activities=[CPU, CUDA])` on 5–10 steady-state decode steps or 1 prefill chunk (look for CPU gaps between CUDA kernels, top-10 self CUDA time ops, and launch count per step).
5. **Kernel/Hardware-level**: `nsys profile` (timeline bubbles, stream overlap, sync points) and `ncu` (DRAM read/write bytes, L2 hit rate, SM occupancy, register spills, Tensor Core utilization).

---

## 2. Six-Axis Optimization Matrix

Pick patterns matching the **measured bottleneck** for the user's actual objective:

### Axis 1 — Single-Request Decode Latency (`C1` tok/s & TPOT)
*Usually bandwidth-bound + launch-overhead-bound + serialization-bound.*
- **Full CUDA Graph coverage**: capture not just target forward, but also `greedy_and_logits` and the entire unrolled speculative draft tail (`draft_depth` steps → 1 CUDA Graph + 1 GPU→CPU readback + 1 batched H2D metadata upload).
- **Zero-copy slicing**: avoid `index_select(0, H2D_upload(indices))` when `indices` is contiguous (`0..n-1` or `a..b`).
- **Early dual-stream concurrency inside CUDA Graph**: fork a persistent side stream via `Event.record` / `wait_event` **before** `router` so `shared_gate + shared_expert` executes concurrently with `router + softmax + topk + align + routed_experts`.
- **Single-CTA small-batch kernels**: replace multi-kernel libraries designed for large batches (e.g., `vllm.moe_align_block_size` + sort) with a single-CTA register-sort Triton kernel when `n_pairs <= 64`.
- **Epilogue & adjacent elementwise fusion**:
  - Fuse `routed.sum(dim=1)` + `merge_shared` (`_sum_topk8_merge_shared`).
  - Fuse `residual combine` + next layer's `RMSNorm` (`_combine_and_branch_norm`, plus `draft_mix.norm`).
  - Replace `x.float().softmax(-1)` with PyTorch fused `F.softmax(x, dim=-1, dtype=torch.float32)`; fuse post-`topk` renorm + cast into 1 warp (`_post_topk8`); fuse `argmax + gather + cast` (`_pick_best_candidate`).

### Axis 2 — High-Concurrency Serving Throughput (`C8–C64`)
*Transitions from bandwidth-bound toward compute/tile-efficiency & scheduler-bound.*
- **Eliminate mid-wave CUDA Graph captures**: pad variable ragged decode/draft shapes into fixed bucket sizes using a permanent scratch KV page (`draft_pad`), preventing `100–500 ms` mid-wave capture stalls.
- **Tile & warp retuning for larger `M`**: optimal `block_size` / `value_tile` / `num_warps` at `C1` (`M=5`) often under-utilizes SMs or over-splits at `C8–C32` (`M=40–160`). Dispatch tile/warp configs by `(batch.size, uniform)` and benchmark both `C1` and `C8+`.
- **Continuous batching & chunked prefill tuning**: align `chunk_size` and `token_budget` so prefill chunks do not starve active decode waves (watching P95 TPOT and C8 TTFT simultaneously).
- **Async host-device transfers**: pinned pre-allocated host readback buffers (`host_ids`) and non-blocking metadata uploads (`async_upload`) to keep Python scheduling overlapped with GPU execution.
- **Attention split-KV tuning**: skip empty KV splits when sequence lengths are ragged (`skip_empty_splits=True`), and cap split count at high batch size so SM occupancy stays balanced without excessive merge overhead.

### Axis 3 — Prefill & Long-Context TTFT (`2k–64k+` Tokens)
*Compute-bound (GEMMs) or quadratic-attention / staging-bound.*
- **Eliminate DRAM KV staging**: replace gather-to-FP32-DRAM + `torch.bmm` with a fused Triton paged attention kernel (online FP32 softmax + BF16 Tensor Core `tl.dot`, `BLOCK_S=32`, `num_stages=2–3`). Real result: `175.5 ms → 3.76 ms` (**46.7×**) on QSA `>2048`.
- **Use Tensor Core chunked recurrences for linear attention (GDN/Mamba/GLA)**: switch pure prefill (`n >= 64, not has_trials`) from token-by-token recurrence to chunked Tensor Core kernels (e.g., FLA `chunk_gated_delta_rule`), carefully verifying state layout (`[H, V, K]` vs `[H, K, V]`).
- **Incremental auxiliary caches**: cache pooled/rotated index keys across prefill chunks (`index_group_keys` + `index_group_done`) instead of recomputing prefix groups every chunk.
- **Align `chunk_size` with `token_budget`**: halving the number of prefill chunks halves the number of times MoE/FFN weights are streamed from HBM during long prefill (real result on 4,111-tok prompt: `1,297 ms → 971 ms`).
- **Warm file-backed embedding tables (PLE)**: sequential multi-threaded `os.readv` into Linux page cache beats `madvise(MADV_WILLNEED)` and eliminates QD=1 NVMe page-fault stalls during prefill & decode.

### Axis 4 — Memory / Peak VRAM & Context Capacity
*Crucial on unified-memory / memory-constrained devices (e.g., 128 GB UMA, 24–80 GB GPUs).*
- **Share CUDA Graph memory pools by execution phase**: reuse `_target_pool` / `_draft_pool` / `_greedy_pool` / `_draft_tail_pool` across mutually exclusive shapes instead of letting every captured graph allocate a private pool.
- **Explicit pool teardown on graph reset**: synchronize → clear all graph dicts & warmed sets → null pool handles → `gc.collect()` → `torch.cuda.empty_cache()` → allocate fresh pool handles (prevents silent pool leaks across reloads).
- **Eliminate transient FP32 clones**: fuse casts into kernels (`F.softmax(..., dtype=float32)`, in-kernel `.to(tl.float32)`) and avoid materializing full `[N, vocab]` FP32 tensors when greedy-only.
- **Quantization trade-off rule (Tier C, only when authorized)**: check actual **bytes per weight** including scales (`INT4 group-32` = `0.5625 B/w`, identical to `NVFP4 group-16`!) before switching formats. Compressing BF16 (`2.0 B/w`) linear projections to `W4A16` (`0.5625 B/w`) yields a true `3.5×` bandwidth/memory reduction, whereas compressing already-INT4 experts to `W4A4` saves 0 weight bytes and can hurt small-batch tile efficiency.

### Axis 5 — Distributed & Multi-GPU Scaling (`TP / EP / PP / RDMA`)
- **TP vs EP for fine-grained MoE at low concurrency**: sharding every expert's intermediate dimension (`TP`) gives **zero load imbalance** across ranks at `C1–C8`, dramatically beating expert-parallel (`EP`) when 256-choose-8 routing is skewed.
- **Fuse collective epilogues**: fuse AllReduce with `HyperConnection.combine`, next-layer `branch_norm`, or `sum_topk8 + merge_shared` to cut round-trips and kernel launches across all layers.
- **Compact control plane & zero-copy transport**: replace JSON/TCPStore per-step broadcasts (`~500 µs`) with compact binary RDMA/SHM control messages (`~2 µs`); on UMA without GPUDirect RDMA, `cudaHostAllocMapped` + `ibv_reg_mr` bypasses NCCL host bounce copies (`5–13×` lower latency).
- **Vocab-parallel greedy LM head**: exchange only `(max_val_f32, global_idx_i32)` (`8 bytes/row`) across ranks instead of full vocab logits (`500 KB/row`).

### Axis 6 — Speculative Decoding & Algorithmic Efficiency
- **Verify net step economics**: drafting depth `d` only wins if `E[accepted_tokens(d)] / (target_ms(d+1) + draft_ms(d))` exceeds baseline. Always measure **end-to-end wall-clock tok/s**, never raw acceptance rate.
- **Adaptive draft depth & history suffix drafting**: dynamically reduce `draft_depth` when recent acceptance is low (`adaptive_mtp`), or append zero-cost history n-gram matches (`suffix_draft_tokens`) on repetitive code/structured text.
- **Compact draft vocabulary shortlist**: score a quantized/BF16 top-K prefix shortlist plus verifier-selected tail representatives instead of full `248k`-vocab BF16 draft LM head.

---

## 3. Bit-Exact Kernel Fusion Checklist (Tier A Mandatory)

When fusing or rewriting Triton/CUDA kernels under Tier A (`strict` bit-exact), write a standalone `.py` micro-test file (never pipe `@triton.jit` through `python3 -` stdin — Triton's `inspect.getsourcelines` requires a real file on disk!), run it on `10,000` random BF16 rows against the reference, and verify all 5 rules:

1. **Control FMA explicitly (`enable_fp_fusion=False`)**: Triton/PTXAS fuses `a * b + c` into `fma.rn.f32` by default, shifting 1 ULP vs separate PyTorch `mul` + `add`.
2. **Preserve intermediate BF16 truncation boundaries**: cast `.to(tl.bfloat16).to(tl.float32)` at every point where the unfused pipeline stored and reloaded a BF16 tensor.
3. **Use exact IEEE math primitives**: `tl.extra.cuda.libdevice.exp(x)` instead of `tl.exp(x)` (`ex2.approx.f32`), and `tl.div_rn(a, b)` instead of `/` (`div.approx.f32`).
4. **Respect BF16 equal-value tie-breaking**: BF16 has only 7 mantissa bits, so ties in `topk` / `argmax` happen frequently. Swapping two equal-logit experts changes non-associative reduction order by 1 ULP. When exact PyTorch parity is required, keep `topk` and fuse around it (`F.softmax(..., dtype=float32)` + `_post_topk8`).
5. **Check integer/index invariants**: verify edge cases (`n=1`, `n=max_batch`, non-contiguous strides, duplicate indices, padding fill values) in the micro-test before live reload.

---

## 4. Documented Anti-Patterns (Empirical Failures to Avoid)

| Anti-Pattern | Trap | Observed Reality | Rule |
|---|---|---|---|
| **Replicated fan-out mega-fusion** (e.g., 4 branch CTAs each re-summing 8 routed experts) | Saves 1 kernel launch + small intermediate write | Regressed `+0.17 ms/step` due to `4×` redundant L2/ALU reduction work | Never replicate a shared reduction across fan-out CTAs unless launch savings exceed replicated work |
| **Blindly raising `num_warps`** on high-register tiles (`[32, 128]` FP32 GDN state) | Looks cleaner for register pressure | Regressed `-0.13 tok/s` by halving CTA occupancy per SM | Always A/B benchmark warp/tile configs; roll back if slower |
| **Trusting tok/s when greedy tokens drifted** | Candidate looked `+2.0 tok/s` faster | **Fake win**: 1-ULP drift flipped token 1 and changed `target_steps` `565 → 544` (higher draft accept on different text) | Always require `all_exact == true` AND `target_steps == baseline` for Tier A |
| **W4A4 dynamic activation quant on sparse small-batch MoE** | Higher peak FP4 Tensor Core TFLOPS | Regressed `-6.1% ~ -6.7%`: same `0.5625 B/weight` as INT4 W4A16, 3.5–6.6% CUTLASS tile utilization, and lower MTP accept rate | Verify weight bytes, tile fill rate, and MTP acceptance before quantizing activations |
| **Single-shape microbenchmarking without E2E check** | One isolated batch-32 kernel ran `6.5%` faster | Full serving throughput dropped due to layout/sync overhead elsewhere | Micro-test for correctness, but make Keep/Rollback decisions ONLY on end-to-end serving metrics |
