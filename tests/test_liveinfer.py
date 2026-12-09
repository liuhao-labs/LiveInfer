"""Unit, fault-injection, HTTP draining, CLI, and evaluator tests for LiveInfer."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from liveinfer import (
    ConfigSpec,
    HotReloadController,
    build_dependency_dag,
    compute_reload_order,
    discover_package_files,
    make_live_server,
)
from liveinfer.adapters import build_gb10infer_policy, build_generic_policy, make_generic_adapter


REPO_ROOT = Path(__file__).resolve().parent.parent
TOY_SRC = REPO_ROOT / "examples" / "toy_live_engine"
EVAL_SCRIPT = REPO_ROOT / "skills" / "infer-rsi-optimizer" / "scripts" / "rsi_eval.py"


def _http(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class DagAndPolicyTests(unittest.TestCase):
    def test_toy_package_ast_dag_and_topological_order(self):
        policy = build_generic_policy("toy_live_engine", rung1=("engine",), rung2=("ops", "model"), pinned=("__init__",))
        files = discover_package_files(TOY_SRC, "toy_live_engine")
        deps_of, rdeps_of = build_dependency_dag(files, policy)
        loaded = set(deps_of.keys())

        self.assertEqual(compute_reload_order({"toy_live_engine.engine"}, deps_of, rdeps_of, loaded, policy),
                         ["toy_live_engine.engine"])
        self.assertEqual(compute_reload_order({"toy_live_engine.ops"}, deps_of, rdeps_of, loaded, policy),
                         ["toy_live_engine.ops", "toy_live_engine.model", "toy_live_engine.engine"])

    def test_gb10infer_reference_policy_invariants(self):
        p = build_gb10infer_policy()
        self.assertFalse(p.pinned_modules & p.reloadable_modules)
        self.assertIn("gb10infer.protocol", p.pinned_modules)
        self.assertIn("gb10infer.engine", p.rung1_modules)
        self.assertIn("gb10infer.qwen4_ops", p.rung2_modules)


class LiveInferEndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.pkg_dir = self.tmp_root / "toy_live_engine"
        shutil.copytree(TOY_SRC, self.pkg_dir, ignore=shutil.ignore_patterns("__pycache__", "run_demo.py"))
        self._orig_path = list(sys.path)
        self._saved_mods = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k == "toy_live_engine" or k.startswith("toy_live_engine.")
        }
        sys.path.insert(0, str(self.tmp_root))
        from toy_live_engine.engine import ToyEngine

        self.engine = ToyEngine(device="cpu")
        self.orig_weight_ptr = self.engine.runner.weight.data_ptr()
        self.adapter = make_generic_adapter(
            self.engine,
            package_name="toy_live_engine",
            source_root=self.pkg_dir,
            rung1=("engine",),
            rung2=("ops", "model"),
            pinned=("__init__",),
            live_config={
                "budget": ConfigSpec(int, lambda v, cfg, e: v >= 1),
                "_profile": ConfigSpec(bool, lambda v, cfg, e: True),
            },
        )
        self.ctrl = HotReloadController(self.adapter)

    def tearDown(self):
        for k in list(sys.modules):
            if k == "toy_live_engine" or k.startswith("toy_live_engine."):
                sys.modules.pop(k, None)
        sys.modules.update(self._saved_mods)
        sys.path[:] = self._orig_path
        self._tmp.cleanup()

    def test_rung0_rung1_rung2_rebind_and_rollback(self):
        golden = self.engine.generate([[1, 2]], max_tokens=4)[0]

        # Rung 0: no-op
        r0 = self.ctrl.apply()
        self.assertEqual(r0["status"], "noop")
        self.assertEqual(r0["rung"], 0)

        # Rung 1: engine.py edit (0 graphs cleared)
        eng_p = self.pkg_dir / "engine.py"
        eng_p.write_text(eng_p.read_text(encoding="utf-8").replace("def _token_offset(self) -> int:\n        return 0",
                                                                   "def _token_offset(self) -> int:\n        return 100"),
                         encoding="utf-8")
        r1 = self.ctrl.apply(intent="rung1 offset", verify=True, verify_tokens=4)
        self.assertEqual(r1["status"], "applied")
        self.assertEqual(r1["rung"], 1)
        self.assertEqual(r1["graphs_cleared"], 0)
        self.assertEqual(r1["verified_tokens"], [t + 100 for t in golden])
        self.assertEqual(self.engine.runner.weight.data_ptr(), self.orig_weight_ptr)

        # Rung 2: ops.py edit cascades ops -> model -> engine, clears graph, preserves weight pointer!
        ops_p = self.pkg_dir / "ops.py"
        ops_p.write_text(ops_p.read_text(encoding="utf-8").replace("SCALE = 1.0", "SCALE = -1.0"), encoding="utf-8")
        r2 = self.ctrl.apply(intent="rung2 flip scale", verify=True, verify_tokens=4)
        self.assertEqual(r2["status"], "applied")
        self.assertEqual(r2["rung"], 2)
        self.assertEqual(r2["graphs_cleared"], 1)
        self.assertEqual(r2["reload_order"], ["toy_live_engine.ops", "toy_live_engine.model", "toy_live_engine.engine"])
        self.assertIsInstance(self.engine.runner, sys.modules["toy_live_engine.model"].ToyRunner)
        self.assertEqual(self.engine.runner.weight.data_ptr(), self.orig_weight_ptr)

        # Instant rollback gen 2 -> gen 1 -> gen 0
        rb1 = self.ctrl.rollback()
        self.assertEqual(rb1["generation"], 1)
        self.assertEqual(self.engine.generate([[1, 2]], max_tokens=4)[0], [t + 100 for t in golden])

        rb0 = self.ctrl.rollback(0)
        self.assertEqual(rb0["generation"], 0)
        self.assertEqual(self.engine.generate([[1, 2]], max_tokens=4)[0], golden)

    def test_fault_injection_auto_rollbacks_and_live_config(self):
        golden = self.engine.generate([[1, 2, 3, 4]], max_tokens=4)[0]
        ops_p = self.pkg_dir / "ops.py"
        orig_ops = ops_p.read_text(encoding="utf-8")
        model_p = self.pkg_dir / "model.py"
        orig_model = model_p.read_text(encoding="utf-8")

        # (a) SyntaxError -> prepare rollback
        ops_p.write_text("def broken(:\n", encoding="utf-8")
        r_syn = self.ctrl.apply(verify=True)
        self.assertEqual(r_syn["status"], "rolled_back")
        self.assertEqual(r_syn["phase"], "prepare")
        self.assertEqual(len(self.engine.runner.graphs), 1)

        # (b) ImportError -> prepare rollback
        ops_p.write_text("import nonexistent_liveinfer_pkg_xyz\n", encoding="utf-8")
        r_imp = self.ctrl.apply(verify=True)
        self.assertEqual(r_imp["status"], "rolled_back")
        self.assertEqual(r_imp["phase"], "prepare")
        ops_p.write_text(orig_ops, encoding="utf-8")

        # (c) __slots__ incompatibility -> validate rollback
        model_p.write_text("from . import ops\nclass ToyRunner:\n    __slots__ = ('weight',)\n", encoding="utf-8")
        r_val = self.ctrl.apply(verify=True)
        self.assertEqual(r_val["status"], "rolled_back")
        self.assertEqual(r_val["phase"], "validate")
        model_p.write_text(orig_model, encoding="utf-8")

        # (d) Runtime exception during smoke verify -> verify rollback
        ops_p.write_text("import torch\ndef linear_step(x, w):\n    raise RuntimeError('kernel boom')\n", encoding="utf-8")
        r_rt = self.ctrl.apply(verify=True, verify_tokens=4)
        self.assertEqual(r_rt["status"], "rolled_back")
        self.assertEqual(r_rt["phase"], "verify")
        self.assertEqual(self.engine.generate([[1, 2, 3, 4]], max_tokens=4)[0], golden)

        # (e) Golden parity mismatch -> verify rollback
        ops_p.write_text(orig_ops.replace("SCALE = 1.0", "SCALE = -1.0"), encoding="utf-8")
        r_par = self.ctrl.apply(verify=True, verify_tokens=4, expected_tokens=golden)
        self.assertEqual(r_par["status"], "rolled_back")
        self.assertEqual(r_par["phase"], "verify")
        self.assertIn("parity mismatch", r_par["error"])
        self.assertEqual(self.engine.generate([[1, 2, 3, 4]], max_tokens=4)[0], golden)
        ops_p.write_text(orig_ops, encoding="utf-8")

        # Live config updates + validation
        rc = self.ctrl.apply(config={"budget": 1024, "_profile": True}, verify=True)
        self.assertEqual(rc["status"], "applied")
        self.assertEqual(rc["rung"], 1)
        self.assertEqual(self.engine.budget, 1024)
        self.assertTrue(self.engine._profile)
        with self.assertRaises(TypeError):
            self.ctrl.apply(config={"budget": True})
        with self.assertRaises(ValueError):
            self.ctrl.apply(config={"budget": 0})

    def test_http_drain_cli_and_skill_evaluator(self):
        eng_p = self.pkg_dir / "engine.py"
        base_eng = eng_p.read_text(encoding="utf-8").replace(
            "def _step_delay(self) -> float:\n        return 0.0",
            "def _step_delay(self) -> float:\n        return 0.02",
        )
        eng_p.write_text(base_eng, encoding="utf-8")
        self.ctrl.apply(verify=False)

        server = make_live_server(self.adapter, "127.0.0.1", 0)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        try:
            # Verify concurrent in-flight draining + zero-drop deferred request
            results: dict[str, tuple[int, dict]] = {}

            def req(name: str, n: int):
                results[name] = _http(f"{base}/v1/completions", "POST",
                                      {"prompt": [1, 2], "max_tokens": n, "return_token_ids": True})

            t1 = threading.Thread(target=req, args=("r1", 6))
            t1.start()
            time.sleep(0.03)
            c_st, st = _http(f"{base}/control/status")
            self.assertEqual(c_st, 200)
            self.assertEqual(st["in_flight"], 1)

            # Speed up _step_delay 0.02 -> 0.004 while req1 is running (zero token change!)
            eng_p.write_text(base_eng.replace("return 0.02", "return 0.004"), encoding="utf-8")
            ta = threading.Thread(target=lambda: results.__setitem__(
                "apply", _http(f"{base}/control/apply", "POST", {"intent": "faster step", "verify": True, "verify_tokens": 3})
            ))
            ta.start()
            time.sleep(0.02)
            t2 = threading.Thread(target=req, args=("r2", 3))
            t2.start()

            t1.join(timeout=10)
            ta.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(results["r1"][0], 200)
            self.assertEqual(results["apply"][0], 200)
            self.assertEqual(results["r2"][0], 200)
            self.assertEqual(results["r1"][1]["choices"][0]["token_ids"][:3], results["r2"][1]["choices"][0]["token_ids"])

            # CLI status check
            cli_out = subprocess.run(
                [sys.executable, "-m", "liveinfer.cli", "--url", base, "status"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(cli_out.stdout)["generation"], 1)

            # Skill evaluator baseline + paired-ab end-to-end
            golden_p = self.tmp_root / "golden.json"
            ev_b = subprocess.run(
                [sys.executable, str(EVAL_SCRIPT), "baseline", "--url", base, "--concurrency", "1,2",
                 "--warmup-waves", "1", "--waves", "2", "--tokens", "4", "--stream", "--golden", str(golden_p)],
                capture_output=True, text=True, check=True,
            )
            b_json = json.loads(ev_b.stdout)
            self.assertTrue(b_json["gate_passed"])
            self.assertIsNotNone(b_json["results"]["c1"]["ttft_p50_ms"])

            ev_pab = subprocess.run(
                [sys.executable, str(EVAL_SCRIPT), "paired-ab", "--url", base, "--concurrency", "1",
                 "--warmup-waves", "1", "--waves", "2", "--tokens", "4", "--stream", "--golden", str(golden_p)],
                capture_output=True, text=True, check=True,
            )
            pab_json = json.loads(ev_pab.stdout)
            self.assertTrue(pab_json["summary"]["gate_passed"])
            self.assertGreater(pab_json["summary"]["deltas"]["c1"]["tps_gain_pct"], 50.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
