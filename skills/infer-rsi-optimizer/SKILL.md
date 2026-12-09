---
name: infer-rsi-optimizer
description: >-
  First-principles Recursive Self-Improvement (RSI) and optimization runbook for
  LLM inference frameworks (gb10infer, vLLM, SGLang, and custom PyTorch/Triton/CUDA
  engines). Supports multi-objective optimization across single-request latency (C1),
  high-concurrency throughput (C8+), prefill/long-context TTFT, VRAM footprint,
  multi-GPU communication (TP/EP/RDMA), and speculative decoding, with live hot-reload
  acceleration when available and strict correctness gating.
---

# LLM Inference Engine RSI Optimization Skill

This skill equips an agent to systematically profile, hypothesize, implement, verify, and evolve an LLM inference engine along **any user-specified optimization objective** without introducing silent accuracy drift, hidden regressions, or hot-path overhead.

---

## Step 0 — Define the Optimization Contract (Before Touching Code)

Never jump into editing kernels blindly. Explicitly establish four parameters from the user's request (ask only if genuinely ambiguous):

1. **Primary Objective & Guardrails (What "Better" Means)**
   Pick the target axis (or Pareto combination) and explicitly list what must NOT regress:
   - **Low-latency decode (`C1`)**: maximize `output_tok_s`, minimize `tpot_ms` (guardrail: TTFT, VRAM).
   - **Batched serving throughput (`C8–C64`)**: maximize aggregate `output_tok_s` under target concurrency (guardrail: C1 latency, P95 TTFT, OOM headroom).
   - **Prefill / Long-Context TTFT**: minimize `ttft_ms` / maximize `prefill_tok_s` at target prompt length (`2k–64k+`) (guardrail: decode speed).
   - **Memory / Capacity**: minimize peak `vram_mib` / maximize `max_seqs` or context length (guardrail: throughput drop within budget).
   - **Multi-GPU / Distributed Scaling (`TP / EP / PP`)**: maximize scaling efficiency & minimize collective latency (guardrail: determinism, memory).
   - **Speculative / Algorithmic Efficiency**: maximize `tokens_per_step` and net wall-clock tok/s (never optimize acceptance rate alone if draft cost exceeds the saved verifier time).

2. **Correctness & Verification Tier (Never Silently Downgrade)**
   - **Tier A — Strict Bit-Exact** *(default for all lossless kernel, fusion, scheduling, graph, and systems optimizations)*:
     100% identical greedy token IDs across all eval prompts AND identical `target_steps` / `draft_accept_rate` (prevents speculative-decoding fake wins where a 1-ULP drift changes text to a higher-acceptance sequence).
   - **Tier B — Numerical Equivalence** *(when legitimate floating-point re-association is unavoidable, e.g., cross-rank AllReduce, FlashAttention/FLA tiling)*:
     Cross-wave determinism (`N/N`), teacher-forced logit agreement / top-1 match rate (`>= 95–99%`), and zero task-score drop on math/code checks.
   - **Tier C — Quality-Bounded Approximation** *(ONLY when the user explicitly authorizes lossy quantization, KV compression, or approximate attention)*:
     Frozen quality benchmark + explicit tolerance bound agreed upfront.

3. **Execution & Reload Path**
   - **Hot-Reload Fast Path** *(preferred whenever server exposes `/control/apply`, e.g., `gb10infer`)*:
     Keep weights resident in VRAM; apply Python/Triton edits in `0.25–0.5s` via [hotreload-protocol.md](./references/hotreload-protocol.md).
   - **Rebuild / Restart Path** *(for pinned infra, CUDA C++ `.cu` extensions, or external engines like vLLM/SGLang)*:
     Use an isolated scratch copy/container, rebuild cleanly, and run the exact same evaluation harness.

4. **Safety & Isolation Boundaries**
   - Always work in an isolated copy (e.g., `/tmp/<exp_dir>`) and dedicated port; set `PYTHONDONTWRITEBYTECODE=1` in containers.
   - Never touch production services, neighbor GPUs, or read-only production mounts. Check `free -h` / `nvidia-smi` / `docker ps` before allocating GPU memory.

---

## The 6-Step Closed-Loop RSI Workflow

### Step 1 — Environment Check, Baseline, Profile & Hot-Path Code Trace
1. **Verify hardware & environment health first**:
   - Check `free -h`, `nvidia-smi`, `docker ps` (and RDMA/link bandwidth for multi-GPU) so you never mistake a broken link, cold page cache, or neighbor-GPU contention for a code bottleneck.
2. **Capture a clean multi-metric baseline** using a workload matching the target objective (`--workload <json>` or built-in suite, `--concurrency 1`, `8`, or `1,8`, `--stream` for real TTFT/TPOT, `--warmup-waves 2` so two-stage `warm → capture → replay` CUDA Graphs are fully captured before timing):
   ```bash
   python3 skills/infer-rsi-optimizer/scripts/rsi_eval.py baseline \
     --url http://127.0.0.1:18347 \
     --concurrency 1,8 --warmup-waves 2 --waves 2 --stream \
     --golden /tmp/rsi_exp/golden.json \
     --label gen0_baseline --profile --container <container_name>
   ```
   - Save an atomic baseline source snapshot (`cp -r /tmp/rsi_exp/src /tmp/rsi_exp/best_src`) and start a live **Iteration Ledger** (hypothesis, reload ms, parity, primary + guardrail metrics, Keep/Rollback, root cause).
   - If `wave_variance_warning` fires (any wave `< 85%` of peak or abnormal TTFT spike), check neighbor GPU activity or uncaptured graph buckets before accepting the baseline.
3. **Profile + Roofline + Line-by-Line Hot-Path Audit**:
   - Measure per-phase time (`target / lm / d_init / d_tail` or prefill vs decode, CUDA events, `torch.profiler`, `nsys`/`ncu`) and compute physical hardware floors (`HBM_floor`, `Compute_floor`, `Comm_floor`).
   - **Read the actual hot-path source files end-to-end** (scheduler, model forward, attention/linear-attn, MoE, norm/epilogue, cache/batching):
     - Count exact per-step kernel launches, intermediate tensor allocations, H2D/D2H syncs, and redundant DRAM round-trips.
     - **Diff sibling fast paths vs slow paths** (e.g., TP=2 vs single-node, prefill vs decode, CUDA-graphed vs eager branches) — missing fast-path parity across modes is often the highest-ROI win!

### Step 2 — Generate & Dynamically Re-Rank Hypotheses
Consult [references/optimization-playbook.md](./references/optimization-playbook.md) for the **6-Axis Bottleneck → Diagnosis → Fix Matrix** and documented anti-patterns.

Rank 3–5 concrete hypotheses by `(expected improvement on primary objective) / (risk & complexity)`. Keep each hypothesis atomic (one logical mechanism per iteration). **After every major KEEP, re-read the updated `[PROFILE]` breakdown and re-rank remaining bottlenecks** — Amdahl's Law shifts what dominates next!

### Step 3 — Unit / Micro-Test Before Touching the Live Server
- **New Triton / CUDA kernels**: write a standalone `.py` file (e.g., `/tmp/rsi_exp/_micro_test.py` — note `@triton.jit` cannot inspect source from stdin `python3 -`!) and execute it inside the runtime container (`docker exec <container> python3 /project/_micro_test.py`) on `10,000` random BF16 rows or exact production shapes against the unfused reference. For Tier A, require `max_err == 0.0` and `0` mismatches. Check every item in the **Bit-Exact Kernel Checklist** in [optimization-playbook.md](./references/optimization-playbook.md).
- **Scheduling / batching / caching / memory changes**: run targeted unit tests covering boundary cases (empty batch, ragged lengths, page boundaries, cancellation, EOS/ignore_eos) before live evaluation.

### Step 4 — Apply Candidate (Hot-Reload or Isolated Restart)
- **Hot-Reload Fast Path**:
  1. Keep `.gen0` backups of edited files.
  2. Preview exact rung, AST reload order, and object rebind count:
     `python3 -m liveinfer.cli --url <URL> check`
  3. Apply with smoke parity gate (Tier A passes `--expected-tokens`):
     `python3 -m liveinfer.cli --url <URL> apply --intent "<hypothesis>" --verify-tokens 8 --expected-tokens "<ids>"`
- **Restart / C++ Rebuild Path**:
  1. Compile any C++/CUDA extension into `/tmp` or versioned build dir.
  2. Restart the isolated test server and verify `/health` + quick smoke completion before running full eval.

### Step 5 — Evaluate, Diagnose, and Keep / Ablate / Rollback
Run [scripts/rsi_eval.py](./scripts/rsi_eval.py) with the exact same `--concurrency`, `--workload`, `--stream`, and `--tokens` flags as baseline:
```bash
python3 skills/infer-rsi-optimizer/scripts/rsi_eval.py eval \
  --url http://127.0.0.1:18347 \
  --concurrency 1,8 --stream \
  --golden /tmp/rsi_exp/golden.json \
  --parity-mode strict \
  --label candN_name --profile --container <container_name>
```

Apply the decision rubric strictly (and append the result to your Iteration Ledger):
- **KEEP** when:
  1. Correctness gate passes for the active Tier (Tier A: `all_exact == true` AND `target_steps` unchanged), AND
  2. Primary objective improves measurably beyond run-to-run noise (with no `wave_variance_warning` contamination), AND
  3. No guardrail metric (secondary concurrency, TTFT, VRAM stability) suffers an unacceptable regression.
  - Immediately update your atomic disk checkpoint (`rm -rf /tmp/rsi_exp/best_src && cp -r /tmp/rsi_exp/src /tmp/rsi_exp/best_src`), re-inspect `[PROFILE]`, and re-rank the next bottleneck.
- **ABLATE / FIX** when a fast candidate fails parity or contains multiple coupled edits:
  - Run a 2-second standalone micro-diagnosis script inside the container to pinpoint the exact cause (e.g., `enable_fp_fusion=False`, `libdevice.exp`, `tl.div_rn`, BF16 tie-break order vs set difference), or split coupled edits into single-variable ablations so you keep the clean winning piece and discard/fix the drifting piece.
- **ROLLBACK IMMEDIATELY** when neutral, slower, leaking VRAM, or failing correctness:
  - Hot-reload: `python3 -m liveinfer.cli --url <URL> rollback --generation <last_good>` **and atomically restore disk from your checkpoint** (`cp -r /tmp/rsi_exp/best_src/* /tmp/rsi_exp/src/`), then verify `status` shows `pending_changed_modules: []`.
  - Non-hot-reload: restore from `best_src` / `git checkout` in scratch workspace.
  - Record *why* it failed (root cause + measured numbers) in the Iteration Ledger so later iterations never repeat dead ends.

### Step 6 — Paired A/B Verification, Clean Backport & Documentation
1. **Eliminate thermal drift & neighbor-GPU noise**:
   - On hot-reload servers, run `paired-ab` (`Evolved A1 → rollback Gen 0 → Baseline B1 → re-apply → Evolved A2`) on the exact same warm GPU:
     ```bash
     python3 skills/infer-rsi-optimizer/scripts/rsi_eval.py paired-ab \
       --url http://127.0.0.1:18347 \
       --concurrency 1,8 --stream \
       --golden /tmp/rsi_exp/golden.json --profile --container <container_name>
     ```
   - On non-hot-reload engines, alternate Baseline / Candidate runs under identical warm conditions and discard any wave visibly stalled by neighbor GPU contention (note it transparently).
2. **Clean backport**: port only verified winning changes into the real repo; strip dead experimental kernels and temporary markers.
3. **Final verification & cleanup**: re-run unit tests + one final clean evaluation on the backported code, remove temporary containers and `/tmp/<exp_dir>`, and write a concise experiment report under `docs/research/` recording every kept AND rejected candidate with exact observed numbers.

---

## Bundled Resources
- [scripts/rsi_eval.py](./scripts/rsi_eval.py) — General stdlib evaluator (`baseline`, `eval`, `paired-ab`) supporting multi-concurrency (`--concurrency 1,8`), streaming TTFT/TPOT (`--stream`), custom workloads (`--workload`), configurable parity modes (`strict`/`deterministic`/`off`), and automatic graceful fallback for servers without `/control/*` (vLLM, SGLang, etc.).
- [references/optimization-playbook.md](./references/optimization-playbook.md) — 6-axis bottleneck diagnosis & optimization matrix, profiling recipes, Bit-Exact Kernel Checklist, and documented anti-patterns.
- [references/hotreload-protocol.md](./references/hotreload-protocol.md) — Live hot-reload Action Ladder, AST DAG, HTTP/CLI contract, and rollback hygiene.
