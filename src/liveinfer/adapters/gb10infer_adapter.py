"""Flagship reference adapter connecting LiveInfer to liuhao-labs/gb10infer (~80 LOC, 0 hot-path edits)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..adapter import ConfigSpec, DefaultPyTorchAdapter, ReloadPolicy


def build_gb10infer_policy() -> ReloadPolicy:
    """Action Ladder & live-config policy for gb10infer (Qwen4-35B-A3B / Qwen3.5-9B)."""
    return ReloadPolicy(
        package_name="gb10infer",
        rung1_modules=frozenset({"gb10infer.engine"}),
        rung2_modules=frozenset({
            "gb10infer.ops",
            "gb10infer.qwen4_ops",
            "gb10infer.moe",
            "gb10infer.nvfp4",
            "gb10infer.nvfp4_decode",
            "gb10infer.nvfp4_moe",
            "gb10infer.nvfp4_routing",
            "gb10infer.model",
            "gb10infer.qwen4",
            "gb10infer.cache",
        }),
        pinned_modules=frozenset({
            "gb10infer",
            "gb10infer.__init__",
            "gb10infer.__main__",
            "gb10infer.hotreload",
            "gb10infer.protocol",
            "gb10infer.server",
            "gb10infer.tokenization",
            "gb10infer.expert_parallel",
        }),
        cycle_priority={
            "gb10infer.ops": 0,
            "gb10infer.cache": 1,
            "gb10infer.nvfp4_routing": 2,
            "gb10infer.nvfp4_decode": 3,
            "gb10infer.nvfp4": 4,
            "gb10infer.nvfp4_moe": 5,
            "gb10infer.moe": 6,
            "gb10infer.model": 7,
            "gb10infer.qwen4_ops": 8,
            "gb10infer.qwen4": 9,
            "gb10infer.engine": 10,
        },
        live_config={
            "budget": ConfigSpec(int, lambda v, cfg, e: v >= 1),
            "chunk": ConfigSpec(int, lambda v, cfg, e: v >= 1),
            "depth": ConfigSpec(
                int,
                lambda v, cfg, e: 0 <= v <= 4 and (v == 0 or hasattr(e.runner, "draft_layers")),
                requires_graph_reset=True,
            ),
            "adaptive_mtp": ConfigSpec(bool, lambda v, cfg, e: (not v) or cfg.get("depth", 0) >= 3),
            "draft_vocab_prefix": ConfigSpec(
                int,
                lambda v, cfg, e: (
                    0 <= v < getattr(e.runner, "vocab_size", 248320)
                    and (v == 0 or cfg.get("depth", 0) > 0)
                    and (not getattr(e.runner, "tp2", False) or v in (0, getattr(e.runner, "draft_head_size", 0)))
                ),
                requires_graph_reset=True,
            ),
            "suffix_draft_tokens": ConfigSpec(int, lambda v, cfg, e: 0 <= v <= 8 and (v == 0 or cfg.get("depth", 0) > 0)),
            "_profile": ConfigSpec(bool, lambda v, cfg, e: True),
        },
    )


class GB10InferAdapter(DefaultPyTorchAdapter):
    """EngineAdapter for `gb10infer.Engine` with telemetry-invisible smoke verification."""

    def __init__(self, engine: Any, *, source_root: str | Path | None = None):
        if source_root is None:
            import gb10infer

            source_root = Path(gb10infer.__file__).resolve().parent
        super().__init__(engine, build_gb10infer_policy(), source_root)

    def run_smoke_verify(
        self,
        verify_prompt: list[int] | str | None,
        verify_tokens: int,
        expected_tokens: list[int] | None,
    ) -> list[int]:
        from gb10infer.protocol import SamplingParams

        prompt = [1, 2, 3, 4] if verify_prompt is None else verify_prompt
        params = SamplingParams(max_new_tokens=verify_tokens, temperature=0.0, ignore_eos=True)
        prev_metrics = Counter(self.engine.metrics) if hasattr(self.engine, "metrics") else None
        prev_next_id = getattr(self.engine, "_next_id", None)
        try:
            out = self.engine.generate([prompt], params)[0]
        finally:
            if prev_metrics is not None:
                self.engine.metrics = prev_metrics
            if prev_next_id is not None:
                self.engine._next_id = prev_next_id
        if len(out) != verify_tokens:
            raise RuntimeError(f"smoke verify produced {len(out)} tokens, expected {verify_tokens}")
        if expected_tokens is not None and out != expected_tokens:
            raise RuntimeError(
                f"smoke verify output parity mismatch: got {out[:16]}, expected {expected_tokens[:16]}"
            )
        return out
