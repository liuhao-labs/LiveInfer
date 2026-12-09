"""Reusable template adapter for plugging any custom Python/PyTorch/Triton engine into LiveInfer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..adapter import ConfigSpec, DefaultPyTorchAdapter, ReloadPolicy


def build_generic_policy(
    package_name: str,
    *,
    rung1: tuple[str, ...] = ("engine", "scheduler"),
    rung2: tuple[str, ...] = ("ops", "kernels", "layers", "model", "cache"),
    pinned: tuple[str, ...] = ("__init__", "__main__", "server", "protocol", "tokenizer"),
    live_config: dict[str, ConfigSpec] | None = None,
) -> ReloadPolicy:
    """Build a standard 3-rung ReloadPolicy for any custom inference engine package."""
    def _qual(names: tuple[str, ...]) -> frozenset[str]:
        return frozenset(n if n.startswith(f"{package_name}.") or n == package_name else f"{package_name}.{n}" for n in names)

    return ReloadPolicy(
        package_name=package_name,
        rung1_modules=_qual(rung1),
        rung2_modules=_qual(rung2),
        pinned_modules=_qual(pinned) | {package_name},
        live_config=dict(live_config or {}),
    )


def make_generic_adapter(
    engine: Any,
    package_name: str,
    source_root: str | Path,
    *,
    rung1: tuple[str, ...] = ("engine", "scheduler"),
    rung2: tuple[str, ...] = ("ops", "kernels", "layers", "model", "cache"),
    pinned: tuple[str, ...] = ("__init__", "__main__", "server", "protocol", "tokenizer"),
    live_config: dict[str, ConfigSpec] | None = None,
    smoke_fn: Callable[[Any, list[int] | str | None, int], list[int]] | None = None,
) -> DefaultPyTorchAdapter:
    """Attach LiveInfer hot-reload to any Python/PyTorch/Triton inference engine in one call."""
    policy = build_generic_policy(
        package_name, rung1=rung1, rung2=rung2, pinned=pinned, live_config=live_config
    )
    return DefaultPyTorchAdapter(engine, policy, source_root, smoke_fn=smoke_fn)
