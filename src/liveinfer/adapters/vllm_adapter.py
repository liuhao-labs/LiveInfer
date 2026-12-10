"""Native vLLM V1 adapter & live-engine facade for LiveInfer.

Enables sub-second in-process hot-reloading of vLLM V1 schedulers, samplers,
model forward code, and Triton/PyTorch layers without restarting the process or
reloading resident GPU weights.

Requirements for in-process hot-reload on vLLM V1:
  - Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before initializing `vllm.LLM` or
    `vllm.v1.engine.llm_engine.LLMEngine` so `EngineCore` and `GPUModelRunner`
    live inside the same process (`InprocClient`).
  - For fastest Rung-2 kernel/model reloads (~0.2-1.5s), launch vLLM with
    `compilation_config={"mode": 0, "cudagraph_mode": "FULL"}` (native CUDA Graphs,
    zero TorchInductor recompile wait) or `enforce_eager=True`. Full `torch.compile`
    modes are also supported via automatic `torch._dynamo.reset()` invalidation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gc
from pathlib import Path
import sys
from typing import Any
import uuid

import torch

from ..adapter import ConfigSpec, DefaultPyTorchAdapter, ReloadPolicy


_DEFAULT_VLLM_PINNED: frozenset[str] = frozenset({
    "vllm",
    "vllm.__init__",
    "vllm.entrypoints",
    "vllm.v1.engine.llm_engine",
    "vllm.v1.engine.core",
    "vllm.v1.engine.core_client",
    "vllm.v1.executor.uniproc_executor",
    "vllm.v1.executor.multiproc_executor",
    "vllm.v1.worker.gpu_worker",
    "vllm.v1.worker.gpu.worker",
    "vllm.v1.worker.gpu.cudagraph_utils",
    "vllm.v1.worker.worker_base",
    "vllm.compilation.cuda_graph",
    "vllm.compilation.decorators",
    "vllm.compilation.wrapper",
    "vllm.platforms.cuda",
})

_DEFAULT_VLLM_SKIP_ATTRS: frozenset[str] = frozenset({
    "graphs",
    "cudagraph_manager",
    "concrete_cudagraph_entries",
    "cudagraph_dispatcher",
    "encoder_cudagraph_manager",
    "graph_pool",
    "kv_caches",
    "cross_layers_kv_cache",
    "encoder_cache",
    "tokenizer",
    "_tokenizer",
    "renderer",
    "mm_registry",
    "vllm_config",
    "model_config",
    "cache_config",
    "scheduler_config",
    "parallel_config",
    "compilation_config",
    "observability_config",
    "load_config",
    "lora_config",
    "speculative_config",
    "input_batch",
    "stat_logger",
    "logger_manager",
})


@dataclass
class VLLMStepEvent:
    """Delta token event emitted by `VLLMLiveEngine.step()` for `LiveWorker`."""

    request_id: int
    token_ids: list[int]
    finish_reason: str | None = None


@dataclass
class VLLMComponents:
    """Resolved live vLLM V1 runtime objects for in-process hot-reload."""

    llm_engine: Any
    engine_core: Any
    scheduler: Any
    worker: Any
    model_runner: Any
    wrapped_model: Any
    unwrapped_model: Any
    sampler: Any
    output_processor: Any


def _unwrap_vllm_model(model: Any) -> Any:
    """Unwrap CUDAGraphWrapper (or similar) to obtain the underlying `nn.Module`."""
    cur = model
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        unwrap = getattr(cur, "unwrap", None)
        if callable(unwrap):
            nxt = unwrap()
            if nxt is not None and nxt is not cur:
                cur = nxt
                continue
        runnable = getattr(cur, "runnable", None)
        if runnable is not None and runnable is not cur and not isinstance(cur, torch.nn.Module):
            cur = runnable
            continue
        break
    return cur


def extract_vllm_components(engine: Any) -> VLLMComponents:
    """Resolve live `LLMEngine`, `EngineCore`, `Scheduler`, `GPUModelRunner`, and `model`.

    Accepts a `vllm.LLM`, `vllm.v1.engine.llm_engine.LLMEngine`, or `VLLMLiveEngine`.
    Raises `RuntimeError` if vLLM V1 is running with an out-of-process `EngineCore`.
    """
    llm_engine = getattr(engine, "llm_engine", engine)
    core_client = getattr(llm_engine, "engine_core", None)
    if core_client is None:
        raise RuntimeError(
            "Could not locate `engine_core` on the provided vLLM engine. "
            "Pass a vLLM V1 `LLM`, `LLMEngine`, or `VLLMLiveEngine` instance."
        )

    engine_core = getattr(core_client, "engine_core", core_client)
    model_executor = getattr(engine_core, "model_executor", None)
    if model_executor is None:
        raise RuntimeError(
            "vLLM V1 is running with an out-of-process EngineCore client "
            f"({type(core_client).__name__}), so live GPU objects are not accessible in-process. "
            "Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before creating `vllm.LLM` / `LLMEngine`."
        )

    driver_worker = getattr(model_executor, "driver_worker", None)
    worker = getattr(driver_worker, "worker", driver_worker)
    model_runner = getattr(worker, "model_runner", None)
    if model_runner is None:
        raise RuntimeError(
            f"Could not locate `model_runner` on vLLM worker ({type(worker).__name__}). "
            "Ensure single-process UniProcExecutor is active (`VLLM_ENABLE_V1_MULTIPROCESSING=0`)."
        )

    wrapped_model = getattr(model_runner, "model", None)
    if wrapped_model is None and hasattr(model_runner, "get_model"):
        wrapped_model = model_runner.get_model()
    unwrapped_model = _unwrap_vllm_model(wrapped_model)

    return VLLMComponents(
        llm_engine=llm_engine,
        engine_core=engine_core,
        scheduler=getattr(engine_core, "scheduler", None),
        worker=worker,
        model_runner=model_runner,
        wrapped_model=wrapped_model,
        unwrapped_model=unwrapped_model,
        sampler=getattr(model_runner, "sampler", None),
        output_processor=getattr(llm_engine, "output_processor", None),
    )


def _qualify_vllm(names: tuple[str, ...] | list[str], package_name: str = "vllm") -> set[str]:
    prefix = f"{package_name}."
    return {
        n if (n == package_name or n.startswith(prefix)) else f"{prefix}{n}"
        for n in names
    }


def build_vllm_policy(
    engine: Any,
    *,
    package_name: str = "vllm",
    extra_rung1: tuple[str, ...] = (),
    extra_rung2: tuple[str, ...] = (),
    extra_pinned: tuple[str, ...] = (),
    live_config: dict[str, ConfigSpec] | None = None,
) -> ReloadPolicy:
    """Auto-discover a scoped 3-rung ReloadPolicy for a live vLLM V1 engine.

    Automatically inspects the loaded model's `nn.Module` hierarchy so any vLLM model
    architecture (Qwen3, Qwen3.5, Llama, DeepSeek, Mistral, etc.) is discovered without
    scanning vLLM's 2,000+ unrelated source files.
    """
    comps = extract_vllm_components(engine)
    prefix = f"{package_name}."

    pinned: set[str] = set(_DEFAULT_VLLM_PINNED) | _qualify_vllm(extra_pinned, package_name)
    rung1: set[str] = _qualify_vllm(extra_rung1, package_name)
    rung2: set[str] = _qualify_vllm(extra_rung2, package_name)

    def _add_mro_modules(obj: Any, bucket: set[str]) -> None:
        if obj is None:
            return
        for cls in type(obj).__mro__:
            mod = cls.__module__
            if mod.startswith(prefix):
                bucket.add(mod)

    for obj in (comps.scheduler, comps.sampler, comps.output_processor):
        _add_mro_modules(obj, rung1)

    _add_mro_modules(comps.model_runner, rung2)

    if comps.unwrapped_model is not None:
        _add_mro_modules(comps.unwrapped_model, rung2)
        modules_iter = getattr(comps.unwrapped_model, "modules", None)
        if callable(modules_iter):
            for sub in modules_iter():
                _add_mro_modules(sub, rung2)

    # Pinned takes precedence over reloadable; Rung 2 takes precedence over Rung 1.
    rung2 -= pinned
    rung1 -= pinned
    rung1 -= rung2

    return ReloadPolicy(
        package_name=package_name,
        rung1_modules=frozenset(rung1),
        rung2_modules=frozenset(rung2),
        pinned_modules=frozenset(pinned),
        live_config=dict(live_config or {}),
        skip_attr_names=_DEFAULT_VLLM_SKIP_ATTRS,
        scoped_discovery=True,
    )


class VLLMLiveEngine:
    """Zero-overhead facade adapting vLLM V1 `LLM`/`LLMEngine` to `LiveInfer`'s `LiveWorker`.

    Allows mounting vLLM directly onto `liveinfer.make_live_server(adapter)` to serve
    `/v1/completions`, `/metrics`, and `/control/{status,apply,rollback}` with zero-drop
    draining and `liveinfer-ctrl` / `rsi_eval.py` compatibility.
    """

    def __init__(self, vllm_engine: Any):
        self.raw_engine = vllm_engine
        self.llm_engine = getattr(vllm_engine, "llm_engine", vllm_engine)
        model_cfg = getattr(self.llm_engine, "model_config", None)
        sched_cfg = getattr(getattr(self.llm_engine, "vllm_config", None), "scheduler_config", None)
        self.model_name = str(getattr(model_cfg, "model", "vllm"))
        self.max_seqs = int(getattr(sched_cfg, "max_num_seqs", 64))
        self.metrics: Counter = Counter()
        self._next_id = 1
        self._id_to_str: dict[int, str] = {}
        self._str_to_id: dict[str, int] = {}
        self._emitted_lens: dict[str, int] = {}

    @property
    def has_unfinished(self) -> bool:
        return bool(self.llm_engine.has_unfinished_requests())

    def _get_tokenizer(self) -> Any:
        get_tok = getattr(self.llm_engine, "get_tokenizer", None)
        if callable(get_tok):
            return get_tok()
        return getattr(self.llm_engine, "tokenizer", None)

    def encode(self, text: str) -> list[int]:
        tok = self._get_tokenizer()
        if tok is None:
            raise RuntimeError("vLLM tokenizer unavailable")
        return list(tok.encode(text))

    def decode(self, token_ids: list[int]) -> str:
        tok = self._get_tokenizer()
        if tok is None:
            return ",".join(map(str, token_ids))
        return str(tok.decode(token_ids))

    def _build_sampling_params(self, max_tokens: int, temperature: float, ignore_eos: bool) -> Any:
        from vllm import SamplingParams

        return SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )

    def _normalize_prompt(self, prompt: Any) -> Any:
        if isinstance(prompt, list):
            return {"prompt_token_ids": [int(t) for t in prompt]}
        return prompt

    def add_request(
        self,
        prompt: Any,
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        ignore_eos: bool = False,
    ) -> int:
        req_int = self._next_id
        self._next_id += 1
        req_str = f"liveinfer-{req_int}"
        params = self._build_sampling_params(max_tokens, temperature, ignore_eos)
        self.llm_engine.add_request(req_str, self._normalize_prompt(prompt), params)
        self._id_to_str[req_int] = req_str
        self._str_to_id[req_str] = req_int
        self._emitted_lens[req_str] = 0
        return req_int

    def cancel(self, request_id: int) -> None:
        req_str = self._id_to_str.pop(request_id, None)
        if req_str is not None:
            self._str_to_id.pop(req_str, None)
            self._emitted_lens.pop(req_str, None)
            abort = getattr(self.llm_engine, "abort_request", None)
            if callable(abort):
                abort([req_str])

    def step(self) -> list[VLLMStepEvent]:
        outputs = self.llm_engine.step()
        self.metrics["steps"] += 1
        events: list[VLLMStepEvent] = []
        for out in outputs:
            req_str = out.request_id
            req_int = self._str_to_id.get(req_str)
            if req_int is None or not out.outputs:
                continue
            comp = out.outputs[0]
            all_ids = list(comp.token_ids)
            prev = self._emitted_lens.get(req_str, 0)
            delta = all_ids[prev:]
            self._emitted_lens[req_str] = len(all_ids)
            self.metrics["decode_tokens"] += len(delta)
            finish_reason = comp.finish_reason if getattr(out, "finished", False) else None
            if finish_reason:
                self._id_to_str.pop(req_int, None)
                self._str_to_id.pop(req_str, None)
                self._emitted_lens.pop(req_str, None)
            if delta or finish_reason:
                events.append(VLLMStepEvent(request_id=req_int, token_ids=delta, finish_reason=finish_reason))
        return events

    def generate(
        self,
        prompts: list[Any],
        *,
        max_tokens: int = 16,
        temperature: float = 0.0,
        ignore_eos: bool = True,
    ) -> list[list[int]]:
        rids = [
            self.add_request(p, max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos)
            for p in prompts
        ]
        collected: dict[int, list[int]] = {r: [] for r in rids}
        remaining = set(rids)
        while remaining and self.has_unfinished:
            for ev in self.step():
                if ev.request_id in collected:
                    collected[ev.request_id].extend(ev.token_ids)
                    if ev.finish_reason:
                        remaining.discard(ev.request_id)
        return [collected[r] for r in rids]


def _reset_torch_compile_wrappers(model: Any) -> bool:
    """Invalidate `@support_torch_compile` caches on live model modules if compiled."""
    was_compiled = False
    modules_iter = getattr(model, "modules", None)
    if not callable(modules_iter):
        return False
    for sub in modules_iter():
        if getattr(sub, "compiled", False) or getattr(sub, "aot_compiled_fn", None) is not None:
            was_compiled = True
            if hasattr(sub, "compiled"):
                sub.compiled = False
            if hasattr(sub, "aot_compiled_fn"):
                sub.aot_compiled_fn = None
            if hasattr(sub, "was_aot_compile_fn_loaded_from_disk"):
                sub.was_aot_compile_fn_loaded_from_disk = False
            if hasattr(sub, "first_compile"):
                sub.first_compile = True
            codes = getattr(sub, "compiled_codes", None)
            if isinstance(codes, list):
                codes.clear()
    if was_compiled:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    return was_compiled


class VLLMAdapter(DefaultPyTorchAdapter):
    """EngineAdapter connecting LiveInfer to a live in-process vLLM V1 engine.

    Handles:
      - Automatic scoped discovery of the loaded model's modules + scheduler/sampler/runner
        (avoids globbing vLLM's 2,000+ source files).
      - Leak-free teardown of all `CUDAGraphWrapper` instances & global graph pool reset.
      - Automatic invalidation of `@support_torch_compile` / `torch._dynamo` caches when present.
      - Eager post-rebind CUDA Graph recapture via `GPUModelRunner.capture_model()`.
      - Telemetry-invisible deterministic smoke & golden-token parity verification.
    """

    def __init__(
        self,
        engine: Any,
        *,
        source_root: str | Path | None = None,
        policy: ReloadPolicy | None = None,
        package_name: str = "vllm",
        extra_rung1: tuple[str, ...] = (),
        extra_rung2: tuple[str, ...] = (),
        extra_pinned: tuple[str, ...] = (),
        live_config: dict[str, ConfigSpec] | None = None,
        auto_recapture: bool = True,
    ):
        self.components = extract_vllm_components(engine)
        self.auto_recapture = auto_recapture
        if source_root is None:
            import vllm

            source_root = Path(vllm.__file__).resolve().parent
        resolved_policy = policy or build_vllm_policy(
            engine,
            package_name=package_name,
            extra_rung1=extra_rung1,
            extra_rung2=extra_rung2,
            extra_pinned=extra_pinned,
            live_config=live_config,
        )
        super().__init__(engine, resolved_policy, source_root)

    def has_unfinished(self) -> bool:
        fn = getattr(self.components.llm_engine, "has_unfinished_requests", None)
        if callable(fn):
            return bool(fn())
        return bool(getattr(self.engine, "has_unfinished", False))

    def device(self) -> torch.device | None:
        dev = getattr(self.components.model_runner, "device", None)
        if isinstance(dev, str):
            return torch.device(dev)
        if isinstance(dev, torch.device):
            return dev
        if self.components.unwrapped_model is not None and hasattr(self.components.unwrapped_model, "parameters"):
            for p in self.components.unwrapped_model.parameters():
                return p.device
        return None

    def rebind_roots(self) -> list[Any]:
        roots = [
            self.components.engine_core,
            self.components.scheduler,
            self.components.model_runner,
            self.components.unwrapped_model,
            self.components.sampler,
            self.components.output_processor,
        ]
        return [r for r in roots if r is not None]

    def _get_cudagraph_wrappers(self) -> list[Any]:
        wrappers: list[Any] = []
        seen: set[int] = set()
        cg_mod = sys.modules.get("vllm.compilation.cuda_graph")
        if cg_mod is not None:
            wrapper_cls = getattr(cg_mod, "CUDAGraphWrapper", None)
            all_inst = getattr(wrapper_cls, "_all_instances", ()) if wrapper_cls is not None else ()
            for inst in list(all_inst):
                if id(inst) not in seen:
                    seen.add(id(inst))
                    wrappers.append(inst)
        wm = self.components.wrapped_model
        if wm is not None and hasattr(wm, "concrete_cudagraph_entries") and id(wm) not in seen:
            wrappers.append(wm)
        return wrappers

    def _is_cudagraph_enabled(self) -> bool:
        runner = self.components.model_runner
        cg_mgr = getattr(runner, "cudagraph_manager", None)
        if cg_mgr is not None:
            needs = getattr(cg_mgr, "needs_capture", None)
            if callable(needs):
                return bool(needs())
            cg_mode = getattr(cg_mgr, "cudagraph_mode", None)
            if cg_mode is not None:
                return getattr(cg_mode, "name", str(cg_mode)).upper() != "NONE"
        comp_cfg = getattr(runner, "compilation_config", None)
        cg_mode = getattr(comp_cfg, "cudagraph_mode", None)
        if cg_mode is None:
            return False
        mode_name = getattr(cg_mode, "name", str(cg_mode))
        return mode_name.upper() != "NONE"

    def clear_cuda_graphs(self) -> int:
        dev = self.device()
        if dev is not None and dev.type == "cuda":
            torch.cuda.synchronize(dev)

        cleared = 0
        runner = self.components.model_runner

        # 1. vLLM 0.24+ GPUModelRunner.cudagraph_manager (ModelCudaGraphManager)
        cg_mgr = getattr(runner, "cudagraph_manager", None)
        if cg_mgr is not None:
            graphs = getattr(cg_mgr, "graphs", None)
            if isinstance(graphs, dict):
                cleared += len(graphs)
                for g in list(graphs.values()):
                    reset_fn = getattr(g, "reset", None)
                    if callable(reset_fn):
                        reset_fn()
                graphs.clear()
            if hasattr(cg_mgr, "_graphs_captured"):
                cg_mgr._graphs_captured = False
            if hasattr(cg_mgr, "hidden_states"):
                cg_mgr.hidden_states = None
            aux = getattr(cg_mgr, "aux_hidden_states", None)
            if isinstance(aux, list):
                aux.clear()
            if hasattr(cg_mgr, "intermediate_tensors"):
                cg_mgr.intermediate_tensors = None
            bcg = getattr(cg_mgr, "breakable_cg_runner", None)
            if bcg is not None and hasattr(bcg, "clear_graphs"):
                bcg.clear_graphs()

        # 2. Classic vLLM V1 CUDAGraphWrapper instances (FULL / PIECEWISE)
        wrappers = self._get_cudagraph_wrappers()
        for inst in wrappers:
            entries = getattr(inst, "concrete_cudagraph_entries", None)
            if isinstance(entries, dict):
                cleared += len(entries)
                for entry in list(entries.values()):
                    cg = getattr(entry, "cudagraph", None)
                    reset_fn = getattr(cg, "reset", None)
                    if callable(reset_fn):
                        reset_fn()
            clear_fn = getattr(inst, "clear_graphs", None)
            if callable(clear_fn):
                clear_fn()
            elif isinstance(entries, dict):
                entries.clear()

        enc_mgr = getattr(runner, "encoder_cudagraph_manager", None)
        if enc_mgr is not None and hasattr(enc_mgr, "clear"):
            enc_mgr.clear()

        if self.components.unwrapped_model is not None:
            _reset_torch_compile_wrappers(self.components.unwrapped_model)

        # vLLM's `graph_capture()` allocates a fresh CUDA stream per capture call;
        # clear PyTorch's per-stream cuBLASLt workspace cache (32 MiB/stream) to
        # guarantee 0.00 MiB VRAM drift across repeated Rung-2 recaptures.
        if dev is not None and dev.type == "cuda":
            clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
            if callable(clear_cublas):
                clear_cublas()

        gc.collect()
        if dev is not None and dev.type == "cuda":
            torch.cuda.empty_cache()

        return cleared

    def recapture_cuda_graphs(self) -> int:
        if not self.auto_recapture or not self._is_cudagraph_enabled():
            return 0
        runner = self.components.model_runner
        capture_fn = getattr(runner, "capture_model", None)
        if not callable(capture_fn):
            return 0
        capture_fn()
        captured = 0
        cg_mgr = getattr(runner, "cudagraph_manager", None)
        if cg_mgr is not None and isinstance(getattr(cg_mgr, "graphs", None), dict):
            captured += len(cg_mgr.graphs)
        for inst in self._get_cudagraph_wrappers():
            entries = getattr(inst, "concrete_cudagraph_entries", None)
            if isinstance(entries, dict):
                captured += len(entries)
        return captured

    def run_smoke_verify(
        self,
        verify_prompt: list[int] | str | None,
        verify_tokens: int,
        expected_tokens: list[int] | None,
    ) -> list[int]:
        prompt = [1, 2, 3, 4] if verify_prompt is None else verify_prompt
        if self._smoke_fn is not None:
            out = list(self._smoke_fn(self.engine, prompt, verify_tokens))
        else:
            from vllm import SamplingParams

            llm_engine = self.components.llm_engine
            req_id = f"__liveinfer_smoke_{uuid.uuid4().hex[:8]}"
            norm_prompt = {"prompt_token_ids": [int(t) for t in prompt]} if isinstance(prompt, list) else prompt
            params = SamplingParams(max_tokens=verify_tokens, temperature=0.0, ignore_eos=True)
            prev_metrics = Counter(self.engine.metrics) if hasattr(self.engine, "metrics") else None
            out = []
            try:
                llm_engine.add_request(req_id, norm_prompt, params)
                while llm_engine.has_unfinished_requests():
                    for req_out in llm_engine.step():
                        if req_out.request_id == req_id and req_out.outputs:
                            out = list(req_out.outputs[0].token_ids)
                            if getattr(req_out, "finished", False):
                                break
            finally:
                if prev_metrics is not None and hasattr(self.engine, "metrics"):
                    self.engine.metrics = prev_metrics

        if len(out) != verify_tokens:
            raise RuntimeError(f"smoke verify produced {len(out)} tokens, expected {verify_tokens}")
        if expected_tokens is not None and out != expected_tokens:
            raise RuntimeError(
                f"smoke verify output parity mismatch: got {out[:16]}, expected {expected_tokens[:16]}"
            )
        return out
