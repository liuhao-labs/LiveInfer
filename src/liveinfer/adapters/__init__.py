"""Reference EngineAdapters showing how to plug any inference engine into LiveInfer."""

from .gb10infer_adapter import GB10InferAdapter, build_gb10infer_policy
from .generic_torch_adapter import build_generic_policy, make_generic_adapter

__all__ = [
    "GB10InferAdapter",
    "build_gb10infer_policy",
    "build_generic_policy",
    "make_generic_adapter",
]
