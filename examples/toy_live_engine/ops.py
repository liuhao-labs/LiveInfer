"""Simulated kernel layer (Rung 2 — reloading clears graphs and cascades to model/engine)."""

import torch

SCALE = 1.0


def linear_step(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x @ weight) * SCALE
