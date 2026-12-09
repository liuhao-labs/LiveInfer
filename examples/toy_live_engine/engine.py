"""Minimal continuous-batching engine (Rung 1 — edits reload without clearing CUDA Graphs)."""

from collections import Counter
from dataclasses import dataclass
import time

import torch

from .model import ToyRunner


@dataclass
class StepEvent:
    request_id: int
    token_ids: list[int]
    finish_reason: str | None = None


class ToyEngine:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.model_name = "toy-live-engine"
        self.max_seqs = 4
        self.budget = 512
        self._profile = False
        self.runner = ToyRunner(device=device)
        self.metrics: Counter = Counter()
        self._next_id = 0
        self.active: dict[int, dict] = {}
        self.closed = False

    @property
    def has_unfinished(self) -> bool:
        return bool(self.active)

    def _step_delay(self) -> float:
        return 0.0

    def _token_offset(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 32 for c in text] or [1]

    def decode(self, ids: list[int]) -> str:
        return ",".join(str(i) for i in ids)

    def add_request(self, prompt, *, max_tokens: int = 8, temperature: float = 0.0, ignore_eos: bool = False) -> int:
        rid = self._next_id
        self._next_id += 1
        self.active[rid] = {"prompt": list(prompt), "max_tokens": max_tokens, "done": 0}
        return rid

    def cancel(self, rid: int) -> None:
        self.active.pop(rid, None)

    def step(self) -> list[StepEvent]:
        delay = self._step_delay()
        if delay > 0:
            time.sleep(delay)
        events: list[StepEvent] = []
        finished: list[int] = []
        for rid, st in list(self.active.items()):
            tok = self.runner.next_token(st["done"]) + self._token_offset()
            st["done"] += 1
            done = st["done"] >= st["max_tokens"]
            events.append(StepEvent(rid, [tok], "length" if done else None))
            self.metrics["output_tokens"] += 1
            if done:
                finished.append(rid)
        for rid in finished:
            self.active.pop(rid, None)
        self.metrics["target_steps"] += 1
        return events

    def generate(self, prompts, *, max_tokens: int = 8) -> list[list[int]]:
        reqs = {self.add_request(p, max_tokens=max_tokens): [] for p in prompts}
        try:
            while self.has_unfinished:
                for ev in self.step():
                    reqs[ev.request_id].extend(ev.token_ids)
        finally:
            for rid in list(reqs):
                self.cancel(rid)
        return list(reqs.values())
