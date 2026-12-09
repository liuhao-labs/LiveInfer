"""Zero-drop draining Worker and OpenAI-compatible HTTP server with LiveInfer control plane."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Empty, Queue
from threading import Lock, Thread
import time
import uuid
from typing import Any

from .adapter import EngineAdapter
from .controller import HotReloadController


@dataclass(eq=False)
class InferenceTask:
    prompt: Any
    max_tokens: int
    temperature: float = 0.0
    ignore_eos: bool = False
    events: Queue = field(default_factory=Queue)
    request_id: int | None = None


@dataclass(eq=False)
class ControlCommand:
    op: str
    payload: dict
    reply: Queue = field(default_factory=Queue)


class LiveWorker:
    """Single-owner continuous-batching worker with zero-drop hot-reload draining."""

    def __init__(self, adapter: EngineAdapter):
        self.adapter = adapter
        self.engine = adapter.engine
        self.controller = HotReloadController(adapter)
        self.commands: Queue = Queue()
        self._lock = Lock()
        self._closing = False
        self.thread = Thread(target=self._run, name="liveinfer-worker", daemon=True)
        self.thread.start()

    def _admit(self, task: InferenceTask, live: dict[int, InferenceTask]) -> None:
        try:
            task.request_id = self.engine.add_request(
                task.prompt,
                max_tokens=task.max_tokens,
                temperature=task.temperature,
                ignore_eos=task.ignore_eos,
            )
            live[task.request_id] = task
            task.events.put("admitted")
        except (ValueError, TypeError, OverflowError) as err:
            task.events.put(err)

    def _exec_control(self, ctrl: ControlCommand, in_flight: int) -> None:
        try:
            if ctrl.op == "status":
                res = self.controller.status()
                res["in_flight"] = in_flight
                ctrl.reply.put((200, res))
            elif ctrl.op == "apply":
                res = self.controller.apply(**ctrl.payload)
                code = 422 if res.get("status") == "rolled_back" else 200
                ctrl.reply.put((code, res))
            elif ctrl.op == "rollback":
                res = self.controller.rollback(target_generation=ctrl.payload.get("generation"))
                ctrl.reply.put((200, res))
            else:
                ctrl.reply.put((400, {"error": {"message": f"unknown control op: {ctrl.op}"}}))
        except (ValueError, TypeError) as err:
            ctrl.reply.put((400, {"error": {"message": str(err)}}))
        except Exception as err:
            ctrl.reply.put((500, {"error": {"message": f"{type(err).__name__}: {err}"}}))

    def _run(self) -> None:
        live: dict[int, InferenceTask] = {}
        pending_controls: deque[ControlCommand] = deque()
        deferred_adds: deque[InferenceTask] = deque()
        max_poll = max(16, 2 * int(getattr(self.engine, "max_seqs", 8)))
        while True:
            for i in range(max_poll):
                try:
                    cmd, item = self.commands.get(
                        block=(i == 0 and not self.adapter.has_unfinished() and not pending_controls)
                    )
                except Empty:
                    break
                if cmd == "close":
                    for rid, t in live.items():
                        self.engine.cancel(rid)
                        t.events.put(RuntimeError("server is shutting down"))
                    while deferred_adds:
                        deferred_adds.popleft().events.put(RuntimeError("server is shutting down"))
                    while pending_controls:
                        pending_controls.popleft().reply.put((503, {"error": {"message": "server is shutting down"}}))
                    return
                if cmd == "add":
                    if pending_controls:
                        deferred_adds.append(item)
                    else:
                        self._admit(item, live)
                elif cmd == "cancel":
                    if item.request_id in live:
                        self.engine.cancel(item.request_id)
                        del live[item.request_id]
                    elif item in deferred_adds:
                        deferred_adds.remove(item)
                elif cmd == "control":
                    if item.op == "status" or (item.op == "apply" and item.payload.get("dry_run")):
                        self._exec_control(item, len(live))
                    else:
                        pending_controls.append(item)

            if pending_controls and not self.adapter.has_unfinished():
                while pending_controls:
                    self._exec_control(pending_controls.popleft(), 0)
                while deferred_adds:
                    self._admit(deferred_adds.popleft(), live)

            if self.adapter.has_unfinished():
                try:
                    for ev in self.engine.step():
                        live[ev.request_id].events.put(ev)
                        if ev.finish_reason:
                            del live[ev.request_id]
                except Exception as err:
                    for t in live.values():
                        t.events.put(err)
                    live.clear()

    def submit(self, task: InferenceTask) -> None:
        with self._lock:
            if self._closing:
                raise RuntimeError("server is shutting down")
            self.commands.put(("add", task))

    def control(self, op: str, payload: dict | None = None) -> tuple[int, dict]:
        req = ControlCommand(op, dict(payload or {}))
        with self._lock:
            if self._closing:
                raise RuntimeError("server is shutting down")
            self.commands.put(("control", req))
        return req.reply.get()

    def close(self) -> None:
        with self._lock:
            if not self._closing:
                self._closing = True
                self.commands.put(("close", None))
        self.thread.join()


def make_live_server(adapter: EngineAdapter, host: str = "127.0.0.1", port: int = 18347) -> ThreadingHTTPServer:
    """Create an OpenAI-compatible HTTP server backed by `LiveWorker` + `/control/*` endpoints."""
    engine = adapter.engine
    model_name = getattr(engine, "model_name", adapter.policy.package_name)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            super().log_message(fmt, *args)

        def send_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_optional(self) -> dict:
            size = int(self.headers.get("Content-Length", 0))
            if size == 0:
                return {}
            if not 0 < size <= 8 * 1024**2:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("expected JSON object")
            return body

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            elif self.path == "/metrics":
                self.send_json(200, dict(getattr(engine, "metrics", {})))
            elif self.path == "/control/status":
                try:
                    code, res = worker.control("status")
                    self.send_json(code, res)
                except RuntimeError as err:
                    self.send_json(503, {"error": {"message": str(err)}})
            else:
                self.send_json(404, {"error": {"message": "unknown endpoint"}})

        def do_POST(self) -> None:
            if self.path == "/control/apply":
                try:
                    body = self._read_json_optional()
                    allowed = {
                        "modules", "config", "intent", "dry_run", "force",
                        "verify", "verify_prompt", "verify_tokens", "expected_tokens",
                    }
                    unknown = set(body) - allowed
                    if unknown:
                        raise ValueError(f"unsupported control/apply fields: {sorted(unknown)}")
                    code, res = worker.control("apply", body)
                    return self.send_json(code, res)
                except (ValueError, TypeError, json.JSONDecodeError) as err:
                    return self.send_json(400, {"error": {"message": str(err)}})
                except RuntimeError as err:
                    return self.send_json(503, {"error": {"message": str(err)}})
            if self.path == "/control/rollback":
                try:
                    body = self._read_json_optional()
                    unknown = set(body) - {"generation"}
                    if unknown:
                        raise ValueError(f"unsupported control/rollback fields: {sorted(unknown)}")
                    code, res = worker.control("rollback", body)
                    return self.send_json(code, res)
                except (ValueError, TypeError, json.JSONDecodeError) as err:
                    return self.send_json(400, {"error": {"message": str(err)}})
                except RuntimeError as err:
                    return self.send_json(503, {"error": {"message": str(err)}})
            if self.path != "/v1/completions":
                return self.send_json(404, {"error": {"message": "unknown endpoint"}})

            try:
                body = self._read_json_optional()
                prompt = body["prompt"]
                if isinstance(prompt, str) and hasattr(engine, "encode"):
                    prompt = engine.encode(prompt)
                max_tokens = int(body.get("max_tokens", 32))
                temperature = float(body.get("temperature", 0.0))
                ignore_eos = bool(body.get("ignore_eos", False))
                streaming = bool(body.get("stream", False))
                return_ids = bool(body.get("return_token_ids", False))
                task = InferenceTask(prompt=prompt, max_tokens=max_tokens,
                                     temperature=temperature, ignore_eos=ignore_eos)
                worker.submit(task)
                admitted = task.events.get()
                if isinstance(admitted, Exception):
                    raise admitted
            except (KeyError, ValueError, TypeError, OverflowError, json.JSONDecodeError) as err:
                return self.send_json(400, {"error": {"message": str(err)}})
            except RuntimeError as err:
                return self.send_json(503, {"error": {"message": str(err)}})

            base = {"id": "cmpl-" + uuid.uuid4().hex, "model": model_name, "created": int(time.time())}
            ids: list[int] = []
            finish_reason = None
            try:
                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                while True:
                    ev = task.events.get()
                    if isinstance(ev, Exception):
                        if not streaming:
                            self.send_json(500, {"error": {"message": str(ev)}})
                        return
                    ids.extend(ev.token_ids)
                    finish_reason = ev.finish_reason
                    if streaming:
                        txt = engine.decode(ev.token_ids) if hasattr(engine, "decode") else ",".join(map(str, ev.token_ids))
                        ch = {"index": 0, "text": txt, "finish_reason": finish_reason}
                        if return_ids:
                            ch["token_ids"] = ev.token_ids
                        chunk = {**base, "object": "text_completion", "choices": [ch]}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    if finish_reason:
                        break
                prompt_len = len(prompt) if isinstance(prompt, list) else len(str(prompt))
                usage = {"prompt_tokens": prompt_len, "completion_tokens": len(ids), "total_tokens": prompt_len + len(ids)}
                if streaming:
                    if (body.get("stream_options") or {}).get("include_usage"):
                        u_chunk = {**base, "object": "text_completion", "choices": [], "usage": usage}
                        self.wfile.write(b"data: " + json.dumps(u_chunk).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    txt = engine.decode(ids) if hasattr(engine, "decode") else ",".join(map(str, ids))
                    ch = {"index": 0, "text": txt, "finish_reason": finish_reason}
                    if return_ids:
                        ch["token_ids"] = ids
                    self.send_json(200, {**base, "object": "text_completion", "choices": [ch], "usage": usage})
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                worker.commands.put(("cancel", task))

    class Server(ThreadingHTTPServer):
        request_queue_size = max(16, 2 * int(getattr(engine, "max_seqs", 8)))

        def server_close(self) -> None:
            super().server_close()
            if hasattr(self, "worker"):
                self.worker.close()
                del self.worker

    server = Server((host, port), Handler)
    server.worker = worker = LiveWorker(adapter)
    return server
