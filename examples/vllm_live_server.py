#!/usr/bin/env python3
"""Launch a live hot-reloadable vLLM V1 OpenAI-compatible HTTP server with LiveInfer.

Example:
    python3 examples/vllm_live_server.py \
        --model /path/to/Qwen3-1.7B \
        --port 18347 \
        --max-model-len 2048 \
        --gpu-memory-utilization 0.4

Then drive live code mutations without restarting vLLM or reloading GPU weights:
    liveinfer-ctrl --url http://127.0.0.1:18347 status
    liveinfer-ctrl --url http://127.0.0.1:18347 check
    liveinfer-ctrl --url http://127.0.0.1:18347 apply --intent "optimize model forward" --verify-tokens 8
    liveinfer-ctrl --url http://127.0.0.1:18347 rollback
"""

from __future__ import annotations

import argparse
import os
import sys

# Must be set BEFORE importing `vllm` so EngineCore & GPUModelRunner live in-process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve vLLM V1 with LiveInfer sub-second hot-reload control plane")
    p.add_argument("--model", required=True, help="HuggingFace repo id or local checkpoint directory")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18347)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA Graphs (fastest ~50-150ms Rung-2 reloads, lower steady-state throughput)",
    )
    p.add_argument(
        "--cudagraph-sizes",
        default="1,2,4,8",
        help="Comma-separated batch sizes for FULL CUDA Graph capture when not in eager mode",
    )
    p.add_argument(
        "--enable-torch-compile",
        action="store_true",
        help="Keep vLLM default torch.compile mode (slower Rung-2 reloads due to Inductor recompile)",
    )
    p.add_argument(
        "--extra-rung2",
        default="",
        help="Optional comma-separated extra vllm.* module names to watch under Rung 2",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from vllm import LLM
    from liveinfer import VLLMAdapter, VLLMLiveEngine, make_live_server

    llm_kwargs: dict = {
        "model": args.model,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
    }
    if not args.enforce_eager and not args.enable_torch_compile:
        sizes = [int(x.strip()) for x in args.cudagraph_sizes.split(",") if x.strip()]
        llm_kwargs["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": sizes,
        }

    llm = LLM(**llm_kwargs)
    live_engine = VLLMLiveEngine(llm)
    extra_r2 = tuple(x.strip() for x in args.extra_rung2.split(",") if x.strip())
    adapter = VLLMAdapter(live_engine, extra_rung2=extra_r2)

    print(
        f"[LiveInfer+vLLM] model={live_engine.model_name} "
        f"rung1={len(adapter.policy.rung1_modules)} rung2={len(adapter.policy.rung2_modules)} "
        f"listening on http://{args.host}:{args.port}",
        flush=True,
    )
    server = make_live_server(adapter, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LiveInfer+vLLM] shutting down...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
