"""Engine adapter protocol and policy primitives for LiveInfer."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class ConfigSpec:
    """Validation specification for a live-mutable runtime attribute."""

    value_type: type
    validator: Callable[[Any, dict[str, Any], Any], bool]
    requires_graph_reset: bool = False


@dataclass(frozen=True)
class ReloadPolicy:
    """Action Ladder classification for an inference engine's Python package.

    Attributes:
        package_name: Top-level Python package name (e.g. "myengine", "gb10infer").
        rung1_modules: Full module names safe to hot-reload without clearing CUDA Graphs.
        rung2_modules: Full module names requiring CUDA Graph teardown & pool rebuild.
        pinned_modules: Full module names holding process/network/IPC state (cold restart only).
        cycle_priority: Optional deterministic tie-break ordering if top-level import cycles exist.
        live_config: Mapping of live-mutable engine attribute name -> ConfigSpec.
        skip_attr_names: Instance attribute names skipped during BFS object-rebind discovery.
        scoped_discovery: When True, resolve only `reloadable_modules | pinned_modules` directly
            instead of recursively globbing the entire package tree (recommended for large engines
            such as vLLM with 2,000+ Python files).
    """

    package_name: str
    rung1_modules: frozenset[str] = frozenset()
    rung2_modules: frozenset[str] = frozenset()
    pinned_modules: frozenset[str] = frozenset()
    cycle_priority: dict[str, int] = field(default_factory=dict)
    live_config: dict[str, ConfigSpec] = field(default_factory=dict)
    skip_attr_names: frozenset[str] = frozenset({
        "graphs", "_greedy_graphs", "_draft_tail_graphs", "_tokenizer", "tokenizer",
        "expert_parallel", "parallel",
    })
    scoped_discovery: bool = False

    @property
    def reloadable_modules(self) -> frozenset[str]:
        return self.rung1_modules | self.rung2_modules


@runtime_checkable
class EngineAdapter(Protocol):
    """Minimal contract connecting any Python/Triton/CUDA inference engine to LiveInfer."""

    engine: Any
    policy: ReloadPolicy
    source_root: Path

    def has_unfinished(self) -> bool:
        """Return True while inference requests are actively executing."""
        ...

    def device(self) -> torch.device | None:
        """Return the primary torch.device (or None for CPU-only engines)."""
        ...

    def clear_cuda_graphs(self) -> int:
        """Safely release captured CUDA Graphs and recreate private graph pools without touching weights."""
        ...

    def recapture_cuda_graphs(self) -> int:
        """Optionally re-capture CUDA Graphs eagerly after class rebinding (returns count or 0 for lazy engines)."""
        ...

    def rebind_roots(self) -> list[Any]:
        """Return root live objects traversed during BFS class rebinding."""
        ...

    def snapshot_live_config(self) -> dict[str, Any]:
        """Return current values of all live-mutable config attributes."""
        ...

    def apply_live_config(self, updates: dict[str, Any]) -> None:
        """Apply validated live-config attribute mutations."""
        ...

    def run_smoke_verify(
        self,
        verify_prompt: list[int] | str | None,
        verify_tokens: int,
        expected_tokens: list[int] | None,
    ) -> list[int]:
        """Run a short deterministic generation to validate post-commit health & parity."""
        ...


class DefaultPyTorchAdapter:
    """Generic EngineAdapter for PyTorch/Triton engines following standard runner/graph conventions.

    Works out-of-the-box for engines exposing:
      - `engine.has_unfinished` (bool property, optional — defaults to False)
      - `engine.device` (torch.device, optional)
      - `engine.runner` with optional `graphs`/`warmed` dicts & `_*_pool` handles
      - `engine.generate(prompts, max_tokens=...)` or custom `smoke_fn`
    """

    def __init__(
        self,
        engine: Any,
        policy: ReloadPolicy,
        source_root: str | Path,
        *,
        smoke_fn: Callable[[Any, list[int] | str | None, int], list[int]] | None = None,
        graph_dict_attrs: tuple[str, ...] = ("graphs", "_greedy_graphs", "_draft_tail_graphs"),
        warmed_set_attrs: tuple[str, ...] = ("warmed", "_greedy_warmed", "_draft_tail_warmed"),
        pool_attrs: tuple[str, ...] = ("_target_pool", "_draft_pool", "_greedy_pool", "_draft_tail_pool"),
    ):
        self.engine = engine
        self.policy = policy
        self.source_root = Path(source_root).resolve()
        self._smoke_fn = smoke_fn
        self._graph_dict_attrs = graph_dict_attrs
        self._warmed_set_attrs = warmed_set_attrs
        self._pool_attrs = pool_attrs

    def has_unfinished(self) -> bool:
        return bool(getattr(self.engine, "has_unfinished", False))

    def device(self) -> torch.device | None:
        dev = getattr(self.engine, "device", None)
        if isinstance(dev, str):
            return torch.device(dev)
        return dev

    def clear_cuda_graphs(self) -> int:
        runner = getattr(self.engine, "runner", self.engine)
        if runner is None:
            return 0
        dev = self.device()
        if dev is not None and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        cleared = 0
        for attr in self._graph_dict_attrs:
            gdict = getattr(runner, attr, None)
            if isinstance(gdict, dict):
                cleared += len(gdict)
                gdict.clear()
        for attr in self._warmed_set_attrs:
            wset = getattr(runner, attr, None)
            if isinstance(wset, set):
                wset.clear()
        graph_mode = bool(getattr(runner, "graph_mode", False))
        present_pools = [a for a in self._pool_attrs if hasattr(runner, a)]
        for attr in present_pools:
            setattr(runner, attr, None)
        gc.collect()
        if dev is not None and dev.type == "cuda":
            torch.cuda.empty_cache()
            if graph_mode:
                with torch.cuda.device(dev):
                    for attr in present_pools:
                        setattr(runner, attr, torch.cuda.graph_pool_handle())
        return cleared

    def recapture_cuda_graphs(self) -> int:
        """Default no-op for lazy-capture engines (override for eager-capture runtimes like vLLM)."""
        return 0

    def rebind_roots(self) -> list[Any]:
        """Default BFS root for live object class rebinding."""
        return [self.engine]

    def snapshot_live_config(self) -> dict[str, Any]:
        return {k: getattr(self.engine, k) for k in self.policy.live_config if hasattr(self.engine, k)}

    def apply_live_config(self, updates: dict[str, Any]) -> None:
        for k, v in updates.items():
            setattr(self.engine, k, v)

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
            out = list(self.engine.generate([prompt], max_tokens=verify_tokens)[0])
        if len(out) != verify_tokens:
            raise RuntimeError(f"smoke verify produced {len(out)} tokens, expected {verify_tokens}")
        if expected_tokens is not None and out != expected_tokens:
            raise RuntimeError(
                f"smoke verify output parity mismatch: got {out[:16]}, expected {expected_tokens[:16]}"
            )
        return out
