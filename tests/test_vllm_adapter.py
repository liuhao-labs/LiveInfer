"""CPU-runnable unit & integration tests for LiveInfer's VLLMAdapter, VLLMLiveEngine, and scoped DAG discovery."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import types
import unittest
import urllib.error
import urllib.request

import torch

from liveinfer import (
    HotReloadController,
    VLLMAdapter,
    VLLMLiveEngine,
    build_vllm_policy,
    discover_package_files,
    extract_vllm_components,
    make_live_server,
)


def _req_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if data is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class _FakeCUDAGraph:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeCudaGraphManager:
    def __init__(self) -> None:
        self.cudagraph_mode = types.SimpleNamespace(name="FULL")
        self.graphs: dict[int, _FakeCUDAGraph] = {1: _FakeCUDAGraph(), 2: _FakeCUDAGraph()}
        self._graphs_captured = True
        self.hidden_states = torch.zeros(2, 4)
        self.aux_hidden_states = [torch.zeros(2, 4)]
        self.intermediate_tensors = object()

    def needs_capture(self) -> bool:
        return True


class VLLMAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.pkg_name = "fake_vllm_pkg"
        self.pkg_root = Path(self.tmpdir.name) / self.pkg_name
        (self.pkg_root / "v1" / "core" / "sched").mkdir(parents=True)
        (self.pkg_root / "model_executor" / "models").mkdir(parents=True)
        (self.pkg_root / "unused_bloat").mkdir(parents=True)

        (self.pkg_root / "__init__.py").write_text("", encoding="utf-8")
        (self.pkg_root / "v1" / "__init__.py").write_text("", encoding="utf-8")
        (self.pkg_root / "v1" / "core" / "__init__.py").write_text("", encoding="utf-8")
        (self.pkg_root / "v1" / "core" / "sched" / "__init__.py").write_text("", encoding="utf-8")
        (self.pkg_root / "model_executor" / "__init__.py").write_text("", encoding="utf-8")
        (self.pkg_root / "model_executor" / "models" / "__init__.py").write_text("", encoding="utf-8")

        # Create 25 unrelated bloat files that scoped_discovery MUST NOT scan.
        for i in range(25):
            (self.pkg_root / "unused_bloat" / f"ignored_{i}.py").write_text(
                "def broken_unscanned(:\n", encoding="utf-8"
            )

        (self.pkg_root / "v1" / "core" / "sched" / "scheduler.py").write_text(
            "class BaseScheduler:\n"
            "    def tick(self):\n"
            "        self.ticks = getattr(self, 'ticks', 0) + 1\n"
            "        return 1\n",
            encoding="utf-8",
        )
        (self.pkg_root / "v1" / "core" / "sched" / "async_scheduler.py").write_text(
            f"from {self.pkg_name}.v1.core.sched.scheduler import BaseScheduler\n"
            "class AsyncScheduler(BaseScheduler):\n"
            "    def step_bias(self):\n"
            "        return self.tick() - 1\n",
            encoding="utf-8",
        )
        (self.pkg_root / "model_executor" / "models" / "mini_qwen.py").write_text(
            "import torch\n"
            "class MiniLayer(torch.nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.weight = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))\n"
            "    def forward(self, x):\n"
            "        return x + 1\n"
            "class MiniQwen(torch.nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.layer = MiniLayer()\n"
            "    def forward(self, tok: int) -> int:\n"
            "        return int(self.layer(tok)) + 10\n",
            encoding="utf-8",
        )

        sys.path.insert(0, self.tmpdir.name)
        self._sched_mod = importlib.import_module(f"{self.pkg_name}.v1.core.sched.async_scheduler")
        self._model_mod = importlib.import_module(f"{self.pkg_name}.model_executor.models.mini_qwen")

    def tearDown(self) -> None:
        if self.tmpdir.name in sys.path:
            sys.path.remove(self.tmpdir.name)
        for m in list(sys.modules):
            if m == self.pkg_name or m.startswith(f"{self.pkg_name}."):
                sys.modules.pop(m, None)
        self.tmpdir.cleanup()

    def _make_fake_vllm_engine(self):
        scheduler = self._sched_mod.AsyncScheduler()
        model = self._model_mod.MiniQwen()
        cg_mgr = _FakeCudaGraphManager()

        class FakeModelRunner:
            def __init__(self):
                self.device = torch.device("cpu")
                self.model = model
                self.sampler = None
                self.cudagraph_manager = cg_mgr
                self.capture_calls = 0

            def capture_model(self):
                self.capture_calls += 1
                self.cudagraph_manager.graphs = {1: _FakeCUDAGraph(), 2: _FakeCUDAGraph()}
                self.cudagraph_manager._graphs_captured = True
                return 0

        runner = FakeModelRunner()
        worker = types.SimpleNamespace(model_runner=runner)
        driver_worker = types.SimpleNamespace(worker=worker)
        model_executor = types.SimpleNamespace(driver_worker=driver_worker)
        engine_core = types.SimpleNamespace(scheduler=scheduler, model_executor=model_executor)
        inproc_client = types.SimpleNamespace(engine_core=engine_core)

        class FakeLLMEngine:
            def __init__(self):
                self.engine_core = inproc_client
                self.model_config = types.SimpleNamespace(model="fake-qwen")
                self.vllm_config = types.SimpleNamespace(
                    scheduler_config=types.SimpleNamespace(max_num_seqs=8)
                )
                self._reqs: dict[str, tuple[list[int], int, list[int]]] = {}

            def has_unfinished_requests(self) -> bool:
                return bool(self._reqs)

            def add_request(self, req_id: str, prompt, params) -> None:
                ids = prompt["prompt_token_ids"] if isinstance(prompt, dict) else [1, 2, 3, 4]
                self._reqs[req_id] = (list(ids), int(params.max_tokens), [])

            def abort_request(self, req_ids: list[str]) -> None:
                for rid in req_ids:
                    self._reqs.pop(rid, None)

            def step(self):
                outs = []
                for rid in list(self._reqs):
                    prompt_ids, max_toks, gen = self._reqs[rid]
                    bias = scheduler.step_bias()
                    nxt = model(prompt_ids[-1] + len(gen)) + bias
                    gen.append(nxt)
                    done = len(gen) >= max_toks
                    if done:
                        del self._reqs[rid]
                    outs.append(
                        types.SimpleNamespace(
                            request_id=rid,
                            finished=done,
                            outputs=[
                                types.SimpleNamespace(
                                    token_ids=list(gen),
                                    finish_reason=("length" if done else None),
                                )
                            ],
                        )
                    )
                return outs

        class FakeLiveEngine(VLLMLiveEngine):
            def _build_sampling_params(self, max_tokens: int, temperature: float, ignore_eos: bool):
                return types.SimpleNamespace(
                    max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos
                )

        return FakeLiveEngine(FakeLLMEngine()), runner, model

    def test_extract_rejects_out_of_process_mp_client(self) -> None:
        mp_client = types.SimpleNamespace()  # No `.engine_core` / `.model_executor`
        fake_llm = types.SimpleNamespace(llm_engine=types.SimpleNamespace(engine_core=mp_client))
        with self.assertRaises(RuntimeError) as ctx:
            extract_vllm_components(fake_llm)
        self.assertIn("VLLM_ENABLE_V1_MULTIPROCESSING=0", str(ctx.exception))

    def test_scoped_discovery_and_mro_policy(self) -> None:
        live, _runner, _model = self._make_fake_vllm_engine()
        policy = build_vllm_policy(live, package_name=self.pkg_name)
        self.assertTrue(policy.scoped_discovery)
        # MRO must include both subclass and base class scheduler modules in Rung 1.
        self.assertIn(f"{self.pkg_name}.v1.core.sched.scheduler", policy.rung1_modules)
        self.assertIn(f"{self.pkg_name}.v1.core.sched.async_scheduler", policy.rung1_modules)
        # Model module discovered in Rung 2.
        self.assertIn(f"{self.pkg_name}.model_executor.models.mini_qwen", policy.rung2_modules)

        # Scoped discovery must ignore all 25 broken files under unused_bloat/.
        files = discover_package_files(
            self.pkg_root,
            self.pkg_name,
            only_modules=policy.reloadable_modules | policy.pinned_modules,
        )
        self.assertFalse(any("unused_bloat" in m for m in files))
        self.assertIn(f"{self.pkg_name}.model_executor.models.mini_qwen", files)

    def test_rung1_rung2_eager_recapture_fault_and_rollback(self) -> None:
        live, runner, model = self._make_fake_vllm_engine()
        weight_ptr = model.layer.weight.data_ptr()

        def smoke_fn(eng, prompt, n_toks):
            return eng.generate([prompt], max_tokens=n_toks)[0]

        policy = build_vllm_policy(live, package_name=self.pkg_name)
        adapter = VLLMAdapter(live, source_root=self.pkg_root, policy=policy)
        adapter._smoke_fn = smoke_fn

        golden = smoke_fn(live, [1, 2, 3, 4], 4)
        self.assertEqual(golden, [15, 16, 17, 18])

        server = make_live_server(adapter, host="127.0.0.1", port=0)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # 1. Rung 1: edit base scheduler -> topological reload -> async_scheduler, 0 graphs cleared/recaptured
            sched_p = self.pkg_root / "v1" / "core" / "sched" / "scheduler.py"
            sched_p.write_text(
                "class BaseScheduler:\n"
                "    def tick(self):\n"
                "        self.ticks = getattr(self, 'ticks', 0) + 1\n"
                "        return 101\n",
                encoding="utf-8",
            )
            code, r1 = _req_json(f"{base}/control/apply", {"intent": "rung1 base sched", "verify_tokens": 4})
            self.assertEqual(code, 200, r1)
            self.assertEqual(r1["rung"], 1)
            self.assertEqual(r1["graphs_cleared"], 0)
            self.assertEqual(r1["graphs_recaptured"], 0)
            self.assertEqual(runner.capture_calls, 0)
            self.assertEqual(
                r1["reload_order"],
                [
                    f"{self.pkg_name}.v1.core.sched.scheduler",
                    f"{self.pkg_name}.v1.core.sched.async_scheduler",
                ],
            )
            self.assertEqual(r1["verified_tokens"], [115, 116, 117, 118])

            # 2. Rung 2: edit model -> clears 2 graphs, rebinds 2 nn.Modules, recaptures 2 graphs, weight_ptr unchanged!
            model_p = self.pkg_root / "model_executor" / "models" / "mini_qwen.py"
            orig_model_src = model_p.read_text(encoding="utf-8")
            model_p.write_text(orig_model_src.replace("+ 10", "+ 20"), encoding="utf-8")
            old_graphs = list(runner.cudagraph_manager.graphs.values())
            code, r2 = _req_json(f"{base}/control/apply", {"intent": "rung2 model", "verify_tokens": 4})
            self.assertEqual(code, 200, r2)
            self.assertEqual(r2["rung"], 2)
            self.assertEqual(r2["graphs_cleared"], 2)
            self.assertEqual(r2["graphs_recaptured"], 2)
            self.assertEqual(runner.capture_calls, 1)
            self.assertTrue(all(g.reset_calls == 1 for g in old_graphs))
            self.assertEqual(r2["rebound_objects"], 2)
            self.assertEqual(model.layer.weight.data_ptr(), weight_ptr)
            self.assertEqual(r2["verified_tokens"], [125, 126, 127, 128])

            # 3. Parity fault -> HTTP 422 auto-rollback + eager graph restore
            model_p.write_text(orig_model_src.replace("+ 10", "+ 999"), encoding="utf-8")
            code, bad = _req_json(
                f"{base}/control/apply",
                {"intent": "parity fault", "verify_tokens": 4, "expected_tokens": [125, 126, 127, 128]},
            )
            self.assertEqual(code, 422, bad)
            self.assertEqual(bad["phase"], "verify")
            # Capture called once for failed apply + once for restore!
            self.assertEqual(runner.capture_calls, 3)

            # 4. Rollback -> Gen 0 restores original golden tokens + recaptures graphs
            code, rb = _req_json(f"{base}/control/rollback", {"generation": 0})
            self.assertEqual(code, 200, rb)
            self.assertEqual(rb["generation"], 0)
            self.assertEqual(rb["graphs_cleared"], 2)
            self.assertEqual(rb["graphs_recaptured"], 2)
            self.assertEqual(runner.capture_calls, 4)
            self.assertEqual(model.layer.weight.data_ptr(), weight_ptr)

            code, out = _req_json(
                f"{base}/v1/completions",
                {"prompt": [1, 2, 3, 4], "max_tokens": 4, "return_token_ids": True},
            )
            self.assertEqual(code, 200)
            self.assertEqual(out["choices"][0]["token_ids"], golden)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
