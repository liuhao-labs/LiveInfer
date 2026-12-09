"""Simulated model runner holding resident GPU/CPU weights and captured graph cache."""

import torch

from . import ops


class ToyRunner:
    def __init__(self, vocab_size: int = 32, hidden: int = 16, device: str = "cpu"):
        torch.manual_seed(42)
        self.device = torch.device(device)
        # Simulated resident weights (never reloaded or copied during hot-reload!)
        self.weight = torch.randn((hidden, hidden), device=self.device)
        self.head = torch.randn((hidden, vocab_size), device=self.device)
        self.graph_mode = True
        self.graphs: dict = {"decode_b1": object()}
        self.warmed: set = {"decode_b1"}
        self._target_pool = None

    def next_token(self, step_idx: int) -> int:
        x = torch.full((1, self.weight.shape[0]), float(step_idx + 1), device=self.device)
        h = ops.linear_step(x, self.weight)
        logits = h @ self.head
        return int(logits.argmax(dim=-1).item())
