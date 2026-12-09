#!/usr/bin/env python3
"""LiveInfer control CLI (status / check / apply / rollback)."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


def _parse_config_items(items: list[str] | None) -> dict:
    out = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        k, raw = item.split("=", 1)
        k, raw = k.strip(), raw.strip()
        if raw.lower() == "true":
            val: object = True
        elif raw.lower() == "false":
            val = False
        else:
            try:
                val = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
        out[k] = val
    return out


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 180.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"error": {"message": raw}}
        return err.code, body


def _add_apply_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--modules", default=None, help="Comma-separated modules to reload (auto-detect if omitted)")
    p.add_argument("--set", dest="config_items", action="append", help="Live config override KEY=VALUE (repeatable)")
    p.add_argument("--intent", default="", help="Intent note recorded in reload lineage")
    p.add_argument("--force", action="store_true", help="Reload even when disk hashes match current generation")
    p.add_argument("--no-verify", action="store_true", help="Skip post-commit smoke verification")
    p.add_argument("--verify-tokens", type=int, default=4, help="Tokens to generate during smoke verification")
    p.add_argument("--expected-tokens", default=None, help="Comma-separated golden token IDs required to pass verify")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="liveinfer-ctrl", description="Control a running LiveInfer server.")
    parser.add_argument("--url", default="http://127.0.0.1:18347", help="Server base URL")
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show current generation, identity hash, pending edits, live config, and VRAM")
    p_check = sub.add_parser("check", help="Dry-run plan: Action Ladder rung, reload order, and object rebind count")
    _add_apply_flags(p_check)
    p_apply = sub.add_parser("apply", help="Atomically apply code edits and/or live config updates")
    _add_apply_flags(p_apply)
    p_rb = sub.add_parser("rollback", help="Instantly roll back in memory to a prior generation")
    p_rb.add_argument("--generation", type=int, default=None, help="Target generation (default: previous)")

    args = parser.parse_args(argv)
    base = args.url.rstrip("/")

    if args.cmd == "status":
        code, body = _http_json(f"{base}/control/status", method="GET", timeout=args.timeout)
    elif args.cmd in ("check", "apply"):
        payload: dict = {
            "dry_run": args.cmd == "check",
            "force": bool(args.force),
            "verify": not args.no_verify,
            "verify_tokens": args.verify_tokens,
        }
        if args.intent:
            payload["intent"] = args.intent
        if args.modules:
            payload["modules"] = [m.strip() for m in args.modules.split(",") if m.strip()]
        if args.config_items:
            payload["config"] = _parse_config_items(args.config_items)
        if args.expected_tokens:
            payload["expected_tokens"] = [int(t.strip()) for t in args.expected_tokens.split(",") if t.strip()]
        code, body = _http_json(f"{base}/control/apply", method="POST", payload=payload, timeout=args.timeout)
    elif args.cmd == "rollback":
        payload = {} if args.generation is None else {"generation": args.generation}
        code, body = _http_json(f"{base}/control/rollback", method="POST", payload=payload, timeout=args.timeout)
    else:
        parser.error(f"unknown command: {args.cmd}")

    print(json.dumps(body, indent=2, ensure_ascii=False))
    return 0 if 200 <= code < 300 else 1


if __name__ == "__main__":
    raise SystemExit(main())
