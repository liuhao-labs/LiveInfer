# Live Hot-Reload Control Plane Protocol (`LiveInfer`)

Operational reference for `src/liveinfer/controller.py`, `src/liveinfer/http_control.py`, and `liveinfer-ctrl` (`python3 -m liveinfer.cli`).

---

## 1. Action Ladder & Module Classification

`HotReloadController` separates long-lived GPU state (weights, KV/GDN/QSA caches, PLE mmap shards, RDMA communicators) from hot-reloadable Python/Triton modules using a top-level AST dependency DAG:

| Rung | Triggered Modules / Config Keys | CUDA Graph Action | Typical Latency (35B Qwen4 on GB10) |
|---|---|---|---|
| **Rung 0** | No file SHA-256 or live-config changes | None (no-op) | `< 1 ms` |
| **Rung 1** | `engine.py`; live configs: `budget`, `chunk`, `adaptive_mtp`, `suffix_draft_tokens`, `_profile` | **Preserved (`graphs_cleared = 0`)** | `~4 ms` (`~250 ms` w/ 8-tok verify) |
| **Rung 2** | `ops.py`, `qwen4_ops.py`, `moe.py`, `nvfp4*.py`, `model.py`, `qwen4.py`, `cache.py`; configs: `depth`, `draft_vocab_prefix` | Sync GPU → clear all graph dicts & warmed sets → release & recreate private graph pools → rebind `obj.__class__` | `~380–510 ms` (cached Triton); `~1.5–3.3 s` (cold Triton JIT); **0 weight reload** |
| **Pinned** | `__init__`, `__main__`, `hotreload`, `protocol`, `server`, `tokenization`, `expert_parallel` | **Rejected (HTTP 400)** — requires cold restart | N/A |

### AST Reload Blast Radius Examples
- Edit `engine.py` → reloads `["gb10infer.engine"]` (Rung 1).
- Edit `qwen4.py` → reloads `["gb10infer.qwen4"]` (Rung 2).
- Edit `qwen4_ops.py` → reloads `["gb10infer.qwen4_ops", "gb10infer.qwen4"]` (Rung 2).
- Edit `moe.py` → reloads `["gb10infer.moe", "gb10infer.qwen4"]` (Rung 2).
- Edit `ops.py` → reloads `["gb10infer.ops", "gb10infer.cache", "gb10infer.model", "gb10infer.engine", "gb10infer.moe", "gb10infer.qwen4_ops", "gb10infer.qwen4"]` (Rung 2, full topological order).

---

## 2. HTTP Control Plane & CLI Quick Reference

All mutating operations drain in-flight inference requests gracefully on the worker thread and buffer arriving requests in `deferred_adds` (zero dropped requests, zero locks inside `engine.step()`).

| Endpoint | Method | CLI Equivalent | HTTP Status Semantics |
|---|---|---|---|
| `/control/status` | `GET` | `liveinfer-ctrl --url URL status` | `200`: generation, identity SHA, pending disk edits, live_config, `in_flight`, VRAM |
| `/control/apply` (`dry_run: true`) | `POST` | `liveinfer-ctrl --url URL check` | `200`: planned rung, `reload_order`, `rebind_count`, `recapture_graphs` |
| `/control/apply` | `POST` | `liveinfer-ctrl --url URL apply [--intent ...] [--set K=V] [--verify-tokens 8] [--expected-tokens ...]` | `200`: `applied` / `noop`; **`422`**: `rolled_back` (with `phase`, `error`, `traceback`); `400`: invalid config or pinned module |
| `/control/rollback` | `POST` | `liveinfer-ctrl --url URL rollback [--generation N]` | `200`: restored generation, `restored_modules`, `rebound_objects`, `elapsed_ms` (~`0.03 ms` Rung 1, ~`160 ms` Rung 2) |

---

## 3. Atomic Rollback & Disk Synchronization Discipline

### Automatic Failure Recovery (HTTP `422`)
1. `phase="prepare"`: `SyntaxError`, `ImportError`, or top-level runtime error — `sys.modules` restored untouched; CUDA Graphs **not** cleared.
2. `phase="validate"`: Live object's class was deleted or its `__slots__` layout changed — `sys.modules` restored; zero live instances mutated.
3. `phase="verify"`: Post-commit 8-token smoke run raised a runtime exception OR diverged from `expected_tokens` — modules, `obj.__class__` pointers, live config, and graph pools all restored cleanly; `engine.metrics` and `_next_id` unpolluted.

### Critical Rule After Explicit Rollback (Atomic Checkpoint Discipline)
`POST /control/rollback` restores **in-memory** modules and classes instantly (~160 ms) — it intentionally does **not** overwrite files on disk.
Never rely on fragile manual reverse-patching when rejecting a candidate:
1. After **every KEEP** (including Gen 0 baseline), refresh an atomic disk checkpoint:
   ```bash
   rm -rf /tmp/<exp_dir>/best_src && cp -r /tmp/<exp_dir>/src /tmp/<exp_dir>/best_src
   ```
2. Whenever you reject a candidate via `rollback`, atomically restore disk from that checkpoint:
   ```bash
   cp -r /tmp/<exp_dir>/best_src/* /tmp/<exp_dir>/src/
   ```
3. Verify `liveinfer-ctrl status` shows `pending_changed_modules: []` before starting the next candidate mutation.

---

## 4. Safe Container Launch & Cleanup Checklist

1. **Always isolate**: copy `src/`, `tests/`, `tools/` to `/tmp/<exp_dir>` and bind-mount `/tmp/<exp_dir>:/project` read-write (never touch live production mounts).
2. **Always set `-e PYTHONDONTWRITEBYTECODE=1`**: prevents root-owned `__pycache__/*.pyc` files from polluting `/tmp/<exp_dir>` on the host.
3. **Never touch neighbor/production services**: check `free -h` and `docker ps` before launching; size `--max-seqs` and `--cache-pages` comfortably within available RAM (e.g., `~25 GiB` for single-node Qwen4-35B-A3B).
4. **Verify VRAM stability**: confirm `status.vram.allocated_mib` and `reserved_mib` stay flat across repeated Rung-2 reloads (`0.00 MiB` drift once steady-state graph buckets stabilize).
5. **Clean exit**: always `docker rm -f <temp_container>` and `rm -rf /tmp/<exp_dir>` after backporting and running unit tests (`python3 -m unittest -v tests/test_hotreload.py`).
