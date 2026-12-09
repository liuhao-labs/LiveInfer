#!/usr/bin/env python3
"""General multi-objective evaluator for LLM inference RSI loops (gb10infer, vLLM, SGLang, etc.).

Supports:
  - Arbitrary concurrency sweeps (--concurrency 1,8) with 1 warmup wave + N timed waves
  - Streaming (--stream) for true median/P95 TTFT & TPOT, or non-streaming batch timing
  - Custom JSON workloads (--workload inputs.json / prompt lists) or built-in Systems/Code/Math suite
  - Configurable parity tiers (--parity-mode strict | deterministic | off)
  - Graceful fallback on servers without /control/* or JSON /metrics (e.g. stock vLLM / SGLang)
  - Paired warm-GPU A/B mode (paired-ab: Evolved A1 -> Rollback Gen 0 -> Baseline B1 -> Re-apply -> A2)
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
import urllib.error
import urllib.request


DEFAULT_TASKS = [
    {
        "key": "systems",
        "prompt": (
            "Explain how CUDA Graphs eliminate CPU launch overhead in autoregressive LLM decoding, "
            "and list three practical caveats when combining CUDA Graphs with speculative decoding."
        ),
    },
    {
        "key": "code",
        "prompt": (
            "Write a clean, self-contained Python implementation of an O(1) LRU cache using a doubly "
            "linked list and hash map, including full type hints and edge-case comments."
        ),
    },
    {
        "key": "math",
        "prompt": (
            "Derive the online softmax rescaling update used in FlashAttention step by step, "
            "showing why the running max and denominator yield the exact same output as standard softmax."
        ),
    },
]

HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (95 * len(ordered) + 99) // 100 - 1
    return ordered[min(idx, len(ordered) - 1)]


def http_json(base: str, path: str, method: str = "GET", payload: dict | None = None,
              timeout: float = 240.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base.rstrip('/')}{path}", data=data, headers=headers, method=method)
    try:
        with HTTP_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": {"message": raw}}
        return err.code, body


def try_get_json(base: str, path: str, timeout: float = 10.0) -> dict | None:
    try:
        code, body = http_json(base, path, method="GET", timeout=timeout)
        return body if code == 200 and isinstance(body, dict) else None
    except Exception:
        return None


def wait_ready(base: str, model_override: str | None, timeout_s: float = 180.0) -> str:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            models = try_get_json(base, "/v1/models", timeout=5.0)
            if models and models.get("data"):
                return model_override or models["data"][0]["id"]
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"server at {base} did not become ready within {timeout_s}s")


def load_workload(path: Path | None) -> list[dict]:
    if path is None:
        return [dict(t) for t in DEFAULT_TASKS]
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["prompts"] if isinstance(raw, dict) and "prompts" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"unsupported workload JSON in {path}")
    tasks: list[dict] = []
    for i, item in enumerate(items):
        if isinstance(item, dict):
            key = str(item.get("key", f"task_{i}"))
            if "ids" in item:
                tasks.append({"key": key, "prompt": item["ids"]})
            elif "prompt" in item:
                tasks.append({"key": key, "prompt": item["prompt"]})
            else:
                raise ValueError(f"workload item {i} missing 'ids' or 'prompt'")
        elif isinstance(item, (str, list)):
            tasks.append({"key": f"task_{i}", "prompt": item})
        else:
            raise ValueError(f"unsupported workload item type at {i}: {type(item).__name__}")
    return tasks


def expand_wave_tasks(tasks: list[dict], concurrency: int) -> list[dict]:
    """Ensure every concurrency wave has at least `concurrency` tasks."""
    if len(tasks) >= concurrency:
        return tasks
    expanded = []
    for i in range(concurrency):
        src = tasks[i % len(tasks)]
        expanded.append({"key": f"{src['key']}#{i}", "prompt": src["prompt"], "base_key": src["key"]})
    return expanded


def request_completion(base: str, model: str, prompt, max_tokens: int, *,
                       stream: bool, want_token_ids: bool, timeout: float) -> dict:
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    if want_token_ids:
        payload["return_token_ids"] = True
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        f"{base.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    if not stream:
        try:
            with HTTP_OPENER.open(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            # Retry once without return_token_ids on servers (e.g. vanilla vLLM) that reject custom fields.
            if err.code == 400 and want_token_ids:
                return request_completion(base, model, prompt, max_tokens,
                                          stream=False, want_token_ids=False, timeout=timeout)
            raise RuntimeError(f"HTTP {err.code}: {err.read().decode('utf-8', errors='replace')}")
        elapsed = time.perf_counter() - start
        ch = body["choices"][0]
        usage = body.get("usage") or {}
        ids = ch.get("token_ids")
        text = ch.get("text", "")
        out_n = usage.get("completion_tokens", len(ids) if ids is not None else max_tokens)
        in_n = usage.get("prompt_tokens", len(prompt) if isinstance(prompt, list) else 0)
        return {
            "output_tokens": out_n,
            "prompt_tokens": in_n,
            "elapsed_s": elapsed,
            "ttft_ms": None,
            "tpot_ms": None,
            "token_ids": ids,
            "text": text,
        }

    first_t = None
    last_t = None
    ids: list[int] = []
    pieces: list[str] = []
    usage = None
    done = False
    try:
        with HTTP_OPENER.open(req, timeout=timeout) as resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                ev = json.loads(data)
                if ev.get("error"):
                    raise RuntimeError(f"stream error: {ev['error']}")
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or ():
                    ts = ch.get("token_ids") or []
                    txt = ch.get("text") or ""
                    if ts or txt:
                        now = time.perf_counter()
                        if first_t is None:
                            first_t = now
                        last_t = now
                    if ts:
                        ids.extend(ts)
                    if txt:
                        pieces.append(txt)
    except urllib.error.HTTPError as err:
        if err.code == 400 and want_token_ids:
            return request_completion(base, model, prompt, max_tokens,
                                      stream=True, want_token_ids=False, timeout=timeout)
        raise RuntimeError(f"HTTP {err.code}: {err.read().decode('utf-8', errors='replace')}")

    elapsed = time.perf_counter() - start
    if not done:
        raise RuntimeError("incomplete SSE stream (missing [DONE])")
    out_n = (usage or {}).get("completion_tokens", len(ids) if ids else max_tokens)
    in_n = (usage or {}).get("prompt_tokens", len(prompt) if isinstance(prompt, list) else 0)
    ttft_ms = (first_t - start) * 1000.0 if first_t is not None else elapsed * 1000.0
    tpot_ms = ((last_t - first_t) * 1000.0 / max(1, out_n - 1)) if (first_t and last_t and out_n > 1) else 0.0
    return {
        "output_tokens": out_n,
        "prompt_tokens": in_n,
        "elapsed_s": elapsed,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "token_ids": ids if want_token_ids and ids else None,
        "text": "".join(pieces),
    }


def _output_fingerprint(row: dict) -> tuple[str, object]:
    if row["token_ids"] is not None:
        return "token_ids", row["token_ids"]
    return "text", row["text"]


def _digest(kind: str, val) -> str:
    return hashlib.sha256(json.dumps([kind, val], separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def run_wave(base: str, model: str, tasks: list[dict], concurrency: int, max_tokens: int, *,
             stream: bool, timeout: float) -> dict:
    m0 = try_get_json(base, "/metrics")
    wave_tasks = expand_wave_tasks(tasks, concurrency)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        t0 = time.perf_counter()
        rows = list(pool.map(
            lambda t: request_completion(base, model, t["prompt"], max_tokens,
                                         stream=stream, want_token_ids=True, timeout=timeout),
            wave_tasks,
        ))
        wall_s = time.perf_counter() - t0
    m1 = try_get_json(base, "/metrics")

    out_toks = sum(r["output_tokens"] for r in rows)
    in_toks = sum(r["prompt_tokens"] for r in rows)
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
    outputs = {t["key"]: _output_fingerprint(r) for t, r in zip(wave_tasks, rows)}

    metrics_delta = {}
    if m0 is not None and m1 is not None:
        c0 = Counter({k: v for k, v in m0.items() if isinstance(v, (int, float))})
        c1 = Counter({k: v for k, v in m1.items() if isinstance(v, (int, float))})
        metrics_delta = {k: c1[k] - c0[k] for k in set(c0) | set(c1) if c1[k] - c0[k] != 0}

    return {
        "wall_s": round(wall_s, 4),
        "requests": len(rows),
        "prompt_tokens": in_toks,
        "output_tokens": out_toks,
        "output_tok_s": round(out_toks / max(1e-9, wall_s), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "ttft_p95_ms": round(p95(ttfts), 2) if ttfts else None,
        "tpot_p50_ms": round(statistics.median(tpots), 3) if tpots else None,
        "metrics_delta": metrics_delta,
        "outputs": outputs,
    }


def capture_profile_lines(base: str, model: str, tasks: list[dict], container: str | None,
                          max_tokens: int, timeout: float) -> list[str]:
    if not container:
        return []
    code, _ = http_json(base, "/control/apply", method="POST",
                        payload={"config": {"_profile": True}, "verify": False})
    if code != 200:
        return []
    try:
        request_completion(base, model, tasks[0]["prompt"], max_tokens,
                           stream=False, want_token_ids=True, timeout=timeout)
    finally:
        http_json(base, "/control/rollback", method="POST", payload={})
    proc = subprocess.run(["docker", "logs", "--tail", "40", container], capture_output=True, text=True)
    lines = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "[PROFILE" in ln]
    return lines[-3:]


def compare_outputs(cur_outputs: dict[str, tuple[str, object]],
                    ref_outputs: dict[str, list]) -> dict:
    mismatches = {}
    for key, (kind, val) in cur_outputs.items():
        if key not in ref_outputs:
            continue
        ref_kind, ref_val = ref_outputs[key]
        if kind == ref_kind and val == ref_val:
            continue
        if isinstance(val, list) and isinstance(ref_val, list):
            idx = next((i for i, (a, b) in enumerate(zip(val, ref_val)) if a != b), min(len(val), len(ref_val)))
            got = val[idx] if idx < len(val) else "<eof>"
            exp = ref_val[idx] if idx < len(ref_val) else "<eof>"
            mismatches[key] = f"mismatch@{idx}: got {got} expected {exp}"
        else:
            mismatches[key] = f"digest {_digest(kind, val)} != {_digest(ref_kind, ref_val)}"
    return {"exact": not mismatches, "mismatches": mismatches}


def evaluate(base: str, model: str, label: str, tasks: list[dict], concurrencies: list[int],
             warmup_waves: int, waves: int, max_tokens: int, golden_path: Path, *,
             save_golden: bool, stream: bool, parity_mode: str,
             do_profile: bool, container: str | None, timeout: float) -> dict:
    ctrl_status = try_get_json(base, "/control/status")
    has_ctrl = ctrl_status is not None

    golden_in = None
    if not save_golden and golden_path.is_file():
        golden_in = json.loads(golden_path.read_text(encoding="utf-8"))

    by_c: dict[str, dict] = {}
    golden_store: dict = {"concurrencies": {}}
    all_strict_exact = True
    all_deterministic = True

    for cc in concurrencies:
        # Warm up all CUDA Graph buckets (default 2 waves for 2-stage warm -> capture -> replay engines).
        for _ in range(warmup_waves):
            run_wave(base, model, tasks, cc, max_tokens, stream=stream, timeout=timeout)
        measured = [run_wave(base, model, tasks, cc, max_tokens, stream=stream, timeout=timeout) for _ in range(waves)]

        total_out = sum(w["output_tokens"] for w in measured)
        total_wall = sum(w["wall_s"] for w in measured)
        wave_tps = [w["output_tok_s"] for w in measured]
        min_tps, max_tps = min(wave_tps), max(wave_tps)
        wave_var_warn = len(wave_tps) >= 2 and max_tps > 0 and (min_tps / max_tps) < 0.85
        ttft_p50s = [w["ttft_p50_ms"] for w in measured if w["ttft_p50_ms"] is not None]
        ttft_p95s = [w["ttft_p95_ms"] for w in measured if w["ttft_p95_ms"] is not None]
        tpot_p50s = [w["tpot_p50_ms"] for w in measured if w["tpot_p50_ms"] is not None]

        # Cross-wave determinism check.
        ref_w0 = measured[0]["outputs"]
        det_ok = sum(
            1 for k in ref_w0 if all(w["outputs"][k] == ref_w0[k] for w in measured[1:])
        )
        det_str = f"{det_ok}/{len(ref_w0)}"
        if det_ok != len(ref_w0):
            all_deterministic = False

        # Aggregate optional engine counters (steps, speculative draft acceptance).
        steps_list = [w["metrics_delta"].get("target_steps") for w in measured if "target_steps" in w["metrics_delta"]]
        total_steps = sum(steps_list) if steps_list else None
        acc = sum(w["metrics_delta"].get("accepted_draft_tokens", 0) for w in measured)
        ver = sum(w["metrics_delta"].get("verified_draft_tokens", 0) for w in measured)
        prop = sum(w["metrics_delta"].get("proposed_draft_tokens", 0) for w in measured)
        denom = ver if ver > 0 else prop
        accept_rate = round(acc / denom, 4) if denom > 0 else None

        c_key = f"c{cc}"
        if save_golden:
            golden_store["concurrencies"][c_key] = {
                "outputs": {k: [kind, val] for k, (kind, val) in ref_w0.items()},
                "baseline_target_steps": total_steps,
                "baseline_draft_accept_rate": accept_rate,
            }
            parity_info = {"exact": True, "mismatches": {}, "target_steps_match": True}
        elif golden_in and c_key in golden_in.get("concurrencies", {}):
            g_c = golden_in["concurrencies"][c_key]
            cmp_res = compare_outputs(ref_w0, g_c["outputs"])
            exp_steps = g_c.get("baseline_target_steps")
            steps_match = True if (exp_steps is None or total_steps is None) else (total_steps == exp_steps)
            parity_info = {**cmp_res, "target_steps_match": steps_match}
            if not cmp_res["exact"] or not steps_match:
                all_strict_exact = False
        else:
            parity_info = {"exact": None, "mismatches": {}, "target_steps_match": None}

        by_c[c_key] = {
            "concurrency": cc,
            "warmup_waves": warmup_waves,
            "waves": waves,
            "mean_output_tok_s": round(total_out / max(1e-9, total_wall), 2),
            "median_output_tok_s": round(statistics.median(wave_tps), 2),
            "peak_output_tok_s": max_tps,
            "wave_tok_s": wave_tps,
            "wave_variance_warning": wave_var_warn,
            "ttft_p50_ms": round(statistics.median(ttft_p50s), 2) if ttft_p50s else None,
            "ttft_p95_ms": round(max(ttft_p95s), 2) if ttft_p95s else None,
            "tpot_p50_ms": round(statistics.median(tpot_p50s), 3) if tpot_p50s else None,
            "cross_wave_determinism": det_str,
            "target_steps": total_steps,
            "tok_per_step": round(total_out / total_steps, 3) if total_steps else None,
            "draft_accept_rate": accept_rate,
            "parity": parity_info,
        }

    # Capture 8-token smoke golden on [1, 2, 3, 4] for hot-reload verify gate.
    verify8 = None
    try:
        v8_row = request_completion(base, model, [1, 2, 3, 4], 8, stream=False, want_token_ids=True, timeout=timeout)
        verify8 = v8_row["token_ids"]
    except Exception:
        verify8 = None

    if save_golden:
        golden_store["verify8"] = verify8
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(golden_store, indent=2), encoding="utf-8")

    ctrl_after = try_get_json(base, "/control/status") if has_ctrl else None
    prof_lines = capture_profile_lines(base, model, tasks, container, max_tokens, timeout) if (do_profile and has_ctrl) else []

    if parity_mode == "strict":
        gate_passed = all_strict_exact and all_deterministic
    elif parity_mode == "deterministic":
        gate_passed = all_deterministic
    else:
        gate_passed = True

    res = {
        "label": label,
        "model": model,
        "control_plane": has_ctrl,
        "generation": ctrl_after["generation"] if ctrl_after else None,
        "identity": ctrl_after["identity"] if ctrl_after else None,
        "vram": ctrl_after["vram"] if ctrl_after else None,
        "parity_mode": parity_mode,
        "all_exact": all_strict_exact,
        "all_deterministic": all_deterministic,
        "gate_passed": gate_passed,
        "results": by_c,
    }
    if prof_lines:
        res["profile"] = prof_lines
    return res


def run_paired_ab(args, model: str, tasks: list[dict], concurrencies: list[int]) -> dict:
    if try_get_json(args.url, "/control/status") is None:
        raise RuntimeError("paired-ab requires a hot-reload control plane (/control/status)")
    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    v8 = golden.get("verify8")

    a1 = evaluate(args.url, model, "paired_A1_evolved", tasks, concurrencies, args.warmup_waves, args.waves, args.tokens,
                  args.golden, save_golden=False, stream=args.stream, parity_mode=args.parity_mode,
                  do_profile=args.profile, container=args.container, timeout=args.timeout)

    c_rb, rb = http_json(args.url, "/control/rollback", method="POST", payload={"generation": 0})
    if c_rb != 200:
        raise RuntimeError(f"rollback to gen 0 failed: HTTP {c_rb} {rb}")

    b1 = evaluate(args.url, model, "paired_B1_baseline", tasks, concurrencies, args.warmup_waves, args.waves, args.tokens,
                  args.golden, save_golden=False, stream=args.stream, parity_mode=args.parity_mode,
                  do_profile=args.profile, container=args.container, timeout=args.timeout)

    apply_payload: dict = {"intent": "paired A2: re-apply evolved candidate", "verify": bool(v8)}
    if v8:
        apply_payload["verify_tokens"] = len(v8)
        apply_payload["expected_tokens"] = v8
    c_ap, ap = http_json(args.url, "/control/apply", method="POST", payload=apply_payload)
    if c_ap != 200 or ap.get("status") != "applied":
        raise RuntimeError(f"re-apply evolved failed: HTTP {c_ap} {ap}")

    a2 = evaluate(args.url, model, "paired_A2_evolved", tasks, concurrencies, args.warmup_waves, args.waves, args.tokens,
                  args.golden, save_golden=False, stream=args.stream, parity_mode=args.parity_mode,
                  do_profile=args.profile, container=args.container, timeout=args.timeout)

    deltas = {}
    for cc in concurrencies:
        ck = f"c{cc}"
        avg_a_tps = (a1["results"][ck]["mean_output_tok_s"] + a2["results"][ck]["mean_output_tok_s"]) / 2.0
        b_tps = b1["results"][ck]["mean_output_tok_s"]
        entry = {
            "evolved_avg_tok_s": round(avg_a_tps, 2),
            "baseline_tok_s": b_tps,
            "tps_gain_pct": round((avg_a_tps - b_tps) / max(1e-9, b_tps) * 100.0, 2),
        }
        if a1["results"][ck]["ttft_p50_ms"] is not None and b1["results"][ck]["ttft_p50_ms"] is not None:
            avg_a_ttft = (a1["results"][ck]["ttft_p50_ms"] + a2["results"][ck]["ttft_p50_ms"]) / 2.0
            b_ttft = b1["results"][ck]["ttft_p50_ms"]
            entry["evolved_avg_ttft_ms"] = round(avg_a_ttft, 2)
            entry["baseline_ttft_ms"] = b_ttft
            entry["ttft_change_pct"] = round((avg_a_ttft - b_ttft) / max(1e-9, b_ttft) * 100.0, 2)
        deltas[ck] = entry

    gate_passed = a1["gate_passed"] and b1["gate_passed"] and a2["gate_passed"]
    return {
        "summary": {
            "gate_passed": gate_passed,
            "rollback_to_gen0_ms": rb.get("elapsed_ms"),
            "reapply_evolved_ms": ap.get("elapsed_ms"),
            "deltas": deltas,
        },
        "A1": a1,
        "B1": b1,
        "A2": a2,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="General multi-objective evaluator for LLM inference RSI loops.")
    ap.add_argument("mode", choices=("baseline", "eval", "paired-ab"))
    ap.add_argument("--url", default="http://127.0.0.1:18347", help="Server base URL")
    ap.add_argument("--model", default=None, help="Served model name (auto-detected from /v1/models if omitted)")
    ap.add_argument("--workload", type=Path, default=None, help="Path to custom workload JSON (default: built-in 3-prompt suite)")
    ap.add_argument("--concurrency", default="1", help="Comma-separated concurrency levels, e.g. '1' or '1,8'")
    ap.add_argument("--warmup-waves", type=int, default=2,
                    help="Discarded warmup waves per concurrency before timing (default: 2 for warm->capture->replay graphs)")
    ap.add_argument("--waves", type=int, default=2, help="Measured waves per concurrency after warmup (default: 2)")
    ap.add_argument("--tokens", type=int, default=256, help="Output tokens per prompt (default: 256)")
    ap.add_argument("--stream", action="store_true", help="Use SSE streaming to measure real TTFT and TPOT")
    ap.add_argument("--parity-mode", choices=("strict", "deterministic", "off"), default="strict",
                    help="Gate policy: strict (Tier A bit-exact), deterministic (Tier B), or off (Tier C)")
    ap.add_argument("--golden", type=Path, default=Path("/tmp/gb10infer_rsi/golden.json"), help="Golden reference path")
    ap.add_argument("--label", default="candidate", help="Label recorded in JSON output")
    ap.add_argument("--container", default=None, help="Docker container name for capturing [PROFILE] logs")
    ap.add_argument("--profile", action="store_true", help="Toggle live _profile=True to capture phase timings")
    ap.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP timeout in seconds")
    args = ap.parse_args(argv)

    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if not concurrencies or any(c < 1 for c in concurrencies):
        ap.error("--concurrency must contain positive integers")
    tasks = load_workload(args.workload)
    model = wait_ready(args.url, args.model, timeout_s=args.timeout)

    if args.mode == "paired-ab":
        res = run_paired_ab(args, model, tasks, concurrencies)
        passed = res["summary"]["gate_passed"]
    else:
        res = evaluate(
            args.url, model, args.label, tasks, concurrencies, args.warmup_waves, args.waves, args.tokens,
            args.golden, save_golden=(args.mode == "baseline"), stream=args.stream,
            parity_mode=args.parity_mode, do_profile=args.profile,
            container=args.container, timeout=args.timeout,
        )
        passed = res["gate_passed"]

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
