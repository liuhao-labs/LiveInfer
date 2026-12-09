#!/usr/bin/env python3
"""Interactive 3-second demonstration of LiveInfer hot-reload, fault auto-rollback, and instant rollback.

Run from the repository root:
    PYTHONPATH=src:examples python3 examples/toy_live_engine/run_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request

from liveinfer import ConfigSpec, make_live_server
from liveinfer.adapters import make_generic_adapter


def http_json(base: str, path: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def main() -> None:
    src_example = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as td:
        pkg_dir = Path(td) / "toy_live_engine"
        shutil.copytree(src_example, pkg_dir, ignore=shutil.ignore_patterns("__pycache__", "run_demo.py"))
        sys.path.insert(0, td)
        for k in list(sys.modules):
            if k == "toy_live_engine" or k.startswith("toy_live_engine."):
                sys.modules.pop(k, None)

        from toy_live_engine.engine import ToyEngine

        engine = ToyEngine(device="cpu")
        orig_weight_ptr = engine.runner.weight.data_ptr()
        adapter = make_generic_adapter(
            engine,
            package_name="toy_live_engine",
            source_root=pkg_dir,
            rung1=("engine",),
            rung2=("ops", "model"),
            pinned=("__init__",),
            live_config={
                "budget": ConfigSpec(int, lambda v, cfg, e: v >= 1),
                "_profile": ConfigSpec(bool, lambda v, cfg, e: True),
            },
        )
        server = make_live_server(adapter, "127.0.0.1", 0)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            _, r0 = http_json(base, "/v1/completions", "POST",
                              {"prompt": [1, 2], "max_tokens": 4, "return_token_ids": True})
            golden = r0["choices"][0]["token_ids"]
            print(f"[Gen 0] golden={golden}, weight_ptr={hex(orig_weight_ptr)}")

            # 1. Rung 1 live reload (edit engine.py — 0 CUDA Graphs cleared)
            eng_file = pkg_dir / "engine.py"
            eng_orig = eng_file.read_text(encoding="utf-8")
            eng_file.write_text(eng_orig.replace("return 0\n", "return 100\n", 1), encoding="utf-8")
            c1, a1 = http_json(base, "/control/apply", "POST",
                               {"intent": "rung1: bump token offset", "verify": True, "verify_tokens": 4})
            assert c1 == 200 and a1["rung"] == 1 and a1["graphs_cleared"] == 0
            print(f"[Rung 1] applied gen={a1['generation']} in {a1['elapsed_ms']}ms "
                  f"(graphs_cleared={a1['graphs_cleared']}, tokens={a1['verified_tokens']})")

            # 2. Rung 2 live reload (edit ops.py -> cascades ops -> model -> engine, clears graphs, 0 weight copy!)
            ops_file = pkg_dir / "ops.py"
            ops_orig = ops_file.read_text(encoding="utf-8")
            ops_file.write_text(ops_orig.replace("SCALE = 1.0", "SCALE = -1.0"), encoding="utf-8")
            c2, a2 = http_json(base, "/control/apply", "POST",
                               {"intent": "rung2: flip kernel sign", "verify": True, "verify_tokens": 4})
            assert c2 == 200 and a2["rung"] == 2 and a2["graphs_cleared"] == 1
            assert engine.runner.weight.data_ptr() == orig_weight_ptr
            print(f"[Rung 2] applied gen={a2['generation']} in {a2['elapsed_ms']}ms "
                  f"(order={a2['reload_order']}, rebound={a2['rebound_objects']}, same_weight_ptr=True)")

            # 3. Fault injection -> automatic HTTP 422 rollback (zero downtime!)
            ops_file.write_text("def broken(:\n", encoding="utf-8")
            cf, af = http_json(base, "/control/apply", "POST", {"verify": True})
            assert cf == 422 and af["status"] == "rolled_back" and af["phase"] == "prepare"
            print(f"[Fault Injection] HTTP {cf} auto-rolled-back in {af['elapsed_ms']}ms (phase={af['phase']})")

            # 4. Instant rollback back to Gen 0
            crb, rb = http_json(base, "/control/rollback", "POST", {"generation": 0})
            _, r_end = http_json(base, "/v1/completions", "POST",
                                 {"prompt": [1, 2], "max_tokens": 4, "return_token_ids": True})
            assert crb == 200 and r_end["choices"][0]["token_ids"] == golden
            assert engine.runner.weight.data_ptr() == orig_weight_ptr
            print(f"[Rollback -> Gen 0] restored in {rb['elapsed_ms']}ms, tokens={r_end['choices'][0]['token_ids']} == golden")
            print("\nLiveInfer demo completed cleanly!")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
