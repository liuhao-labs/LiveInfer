"""Zero-overhead live hot-reload controller for Python/Triton/CUDA inference engines."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import time
import traceback
import types
from typing import Any

import numpy as np
import torch

from .adapter import EngineAdapter, ReloadPolicy
from .dag import build_dependency_dag, compute_reload_order, discover_package_files

_SKIP_TRAVERSE_TYPES = (
    int, float, bool, str, bytes, bytearray, memoryview, type(None),
    torch.Tensor, torch.dtype, torch.device, torch.cuda.Stream, torch.cuda.Event,
    np.ndarray, np.generic,
    types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
    types.MethodType, type,
)


@dataclass
class ReloadSnapshot:
    """In-memory generation snapshot enabling sub-200ms rollback without weight reload."""

    generation: int
    identity: str
    intent: str
    rung: int
    timestamp: float
    file_hashes: dict[str, str]
    modules: dict[str, types.ModuleType]
    live_config: dict[str, Any]
    reloaded_modules: list[str] = field(default_factory=list)


def _hash_files(files: dict[str, Path]) -> dict[str, str]:
    return {m: hashlib.sha256(p.read_bytes()).hexdigest() for m, p in sorted(files.items()) if p.is_file()}


def _compute_identity(file_hashes: dict[str, str], live_config: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for mod_name in sorted(file_hashes):
        h.update(f"{mod_name}:{file_hashes[mod_name]}\n".encode())
    for k in sorted(live_config):
        h.update(f"{k}={live_config[k]!r}\n".encode())
    return h.hexdigest()[:16]


def _collect_rebind_targets(
    roots: Any | list[Any], target_modules: set[str], skip_attrs: frozenset[str]
) -> list[tuple[Any, type]]:
    visited: set[int] = set()
    targets: list[tuple[Any, type]] = []
    root_items = roots if isinstance(roots, list) else [roots]
    queue: deque[Any] = deque(root_items)
    while queue:
        obj = queue.popleft()
        if isinstance(obj, _SKIP_TRAVERSE_TYPES):
            continue
        oid = id(obj)
        if oid in visited:
            continue
        visited.add(oid)
        cls = type(obj)
        if cls.__module__ in target_modules:
            targets.append((obj, cls))
        if isinstance(obj, (list, tuple, set, frozenset, deque)):
            for item in obj:
                if not isinstance(item, _SKIP_TRAVERSE_TYPES):
                    queue.append(item)
            continue
        if isinstance(obj, dict):
            for val in obj.values():
                if not isinstance(val, _SKIP_TRAVERSE_TYPES):
                    queue.append(val)
            continue
        inst_dict = getattr(obj, "__dict__", None)
        if isinstance(inst_dict, dict):
            for k, val in inst_dict.items():
                if k in skip_attrs:
                    continue
                if not isinstance(val, _SKIP_TRAVERSE_TYPES):
                    queue.append(val)
    return targets


def _compatible_class(old_cls: type, new_cls: type) -> str | None:
    if not isinstance(new_cls, type):
        return f"{old_cls.__name__} in reloaded module is not a class"
    old_slots = getattr(old_cls, "__slots__", None)
    new_slots = getattr(new_cls, "__slots__", None)
    if old_slots != new_slots:
        return f"__slots__ changed for {old_cls.__name__}: {old_slots!r} -> {new_slots!r}"
    return None


def _vram_stats_mib(device: torch.device | None) -> dict[str, float]:
    if device is None or device.type != "cuda":
        return {"allocated_mib": 0.0, "reserved_mib": 0.0}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(device) / (1024**2), 2),
        "reserved_mib": round(torch.cuda.memory_reserved(device) / (1024**2), 2),
    }


def _set_parent_attr(mod_name: str, mod: types.ModuleType) -> None:
    if "." not in mod_name:
        return
    parent_name, attr = mod_name.rsplit(".", 1)
    parent = sys.modules.get(parent_name)
    if parent is not None:
        setattr(parent, attr, mod)


class HotReloadController:
    """Engine-agnostic atomic hot-reload, live-config, and rollback controller.

    During steady-state inference, zero proxies, wrappers, or locks sit on the hot path.
    """

    def __init__(self, adapter: EngineAdapter):
        self.adapter = adapter
        self.policy: ReloadPolicy = adapter.policy
        self.source_root: Path = adapter.source_root
        self.files = self._discover_files()
        self.generation = 0
        self.history: list[ReloadSnapshot] = []
        self._record_initial_snapshot()

    def _discover_files(self) -> dict[str, Path]:
        only = (
            (self.policy.reloadable_modules | self.policy.pinned_modules)
            if self.policy.scoped_discovery
            else None
        )
        return discover_package_files(self.source_root, self.policy.package_name, only_modules=only)

    def _rebind_roots(self) -> list[Any]:
        fn = getattr(self.adapter, "rebind_roots", None)
        return list(fn()) if callable(fn) else [self.adapter.engine]

    def _recapture_graphs(self) -> int:
        fn = getattr(self.adapter, "recapture_cuda_graphs", None)
        return int(fn()) if callable(fn) else 0

    def _record_initial_snapshot(self) -> None:
        hashes = _hash_files(self.files)
        live_cfg = self.adapter.snapshot_live_config()
        identity = _compute_identity(hashes, live_cfg)
        loaded = {m: sys.modules[m] for m in self.policy.reloadable_modules if m in sys.modules}
        self.history.append(
            ReloadSnapshot(
                generation=0,
                identity=identity,
                intent="initial",
                rung=0,
                timestamp=time.time(),
                file_hashes=hashes,
                modules=loaded,
                live_config=live_cfg,
            )
        )

    @property
    def current(self) -> ReloadSnapshot:
        return self.history[-1]

    def _normalize_mod(self, name: str) -> str:
        prefix = f"{self.policy.package_name}."
        return name if (name == self.policy.package_name or name.startswith(prefix)) else f"{prefix}{name}"

    def _validate_live_config(self, updates: dict[str, Any]) -> None:
        specs = self.policy.live_config
        merged = self.adapter.snapshot_live_config()
        for k, v in updates.items():
            if k not in specs:
                raise ValueError(f"unsupported live config key: {k!r}; supported: {sorted(specs)}")
            spec = specs[k]
            if spec.value_type is bool:
                if type(v) is not bool:
                    raise TypeError(f"{k} must be bool, got {type(v).__name__}")
            elif type(v) is not spec.value_type:
                raise TypeError(f"{k} must be {spec.value_type.__name__}, got {type(v).__name__}")
            merged[k] = v
        # Re-validate all present live config keys against the merged config for cross-field invariants.
        for k, val in sorted(merged.items()):
            if k in specs and not specs[k].validator(val, merged, self.adapter.engine):
                raise ValueError(f"invalid value {val!r} for live config {k!r} under merged config")

    def status(self) -> dict[str, Any]:
        cur = self.current
        self.files = self._discover_files()
        disk_hashes = _hash_files(self.files)
        pending = sorted(m for m, h in disk_hashes.items() if cur.file_hashes.get(m) != h)
        return {
            "package": self.policy.package_name,
            "generation": self.generation,
            "identity": cur.identity,
            "intent": cur.intent,
            "last_rung": cur.rung,
            "source_root": str(self.source_root),
            "pending_changed_modules": pending,
            "live_config": self.adapter.snapshot_live_config(),
            "history_depth": len(self.history),
            "vram": _vram_stats_mib(self.adapter.device()),
        }

    def plan(
        self,
        *,
        modules: list[str] | None = None,
        config: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Compute ChangeSet, Action Ladder rung, and topological reload order without mutating state."""
        self.files = self._discover_files()
        disk_hashes = _hash_files(self.files)
        cur_hashes = self.current.file_hashes

        if modules is not None:
            requested = {self._normalize_mod(m) for m in modules}
            unknown = requested - set(self.files.keys())
            if unknown:
                raise ValueError(f"unknown modules: {sorted(unknown)}")
            changed = requested
        else:
            changed = {m for m, h in disk_hashes.items() if force or cur_hashes.get(m) != h}

        pinned_hit = sorted(changed & self.policy.pinned_modules)
        if pinned_hit:
            raise ValueError(f"pinned state/infra modules require cold restart: {pinned_hit}")

        cfg_updates = dict(config or {})
        if cfg_updates:
            self._validate_live_config(cfg_updates)

        if not changed and not cfg_updates:
            return {
                "rung": 0,
                "changed_modules": [],
                "reload_order": [],
                "rebind_count": 0,
                "recapture_graphs": False,
                "config_updates": {},
                "next_identity": self.current.identity,
            }

        deps_of, rdeps_of = build_dependency_dag(self.files, self.policy)
        loaded = {m for m in self.policy.reloadable_modules if m in sys.modules}
        reload_order = compute_reload_order(changed, deps_of, rdeps_of, loaded, self.policy) if changed else []
        recapture = any(m in self.policy.rung2_modules for m in reload_order) or any(
            self.policy.live_config[k].requires_graph_reset for k in cfg_updates
        )
        rung = 2 if recapture else 1
        targets = (
            _collect_rebind_targets(self._rebind_roots(), set(reload_order), self.policy.skip_attr_names)
            if reload_order
            else []
        )

        next_hashes = dict(cur_hashes)
        for m in reload_order:
            if m in disk_hashes:
                next_hashes[m] = disk_hashes[m]
        next_cfg = self.adapter.snapshot_live_config()
        next_cfg.update(cfg_updates)
        next_identity = _compute_identity(next_hashes, next_cfg)

        return {
            "rung": rung,
            "changed_modules": sorted(changed),
            "reload_order": reload_order,
            "rebind_count": len(targets),
            "recapture_graphs": recapture,
            "config_updates": cfg_updates,
            "next_identity": next_identity,
        }

    def _stage_modules(self, reload_order: list[str]) -> tuple[dict[str, types.ModuleType], dict[str, str]]:
        if not reload_order:
            return {}, {}
        compiled: dict[str, tuple[types.CodeType, str]] = {}
        staged_hashes: dict[str, str] = {}
        for mod_name in reload_order:
            path = self.files[mod_name]
            raw = path.read_bytes()
            staged_hashes[mod_name] = hashlib.sha256(raw).hexdigest()
            code = compile(raw.decode("utf-8"), str(path), "exec")
            compiled[mod_name] = (code, str(path))

        saved_sys: dict[str, types.ModuleType | None] = {m: sys.modules.get(m) for m in reload_order}
        staged: dict[str, types.ModuleType] = {}
        try:
            for mod_name in reload_order:
                code, filepath = compiled[mod_name]
                loader = importlib.machinery.SourceFileLoader(mod_name, filepath)
                spec = importlib.util.spec_from_file_location(mod_name, filepath, loader=loader)
                mod = types.ModuleType(mod_name)
                mod.__file__ = filepath
                mod.__package__ = mod_name.rsplit(".", 1)[0] if "." in mod_name else mod_name
                mod.__loader__ = loader
                mod.__spec__ = spec
                sys.modules[mod_name] = mod
                _set_parent_attr(mod_name, mod)
                exec(code, mod.__dict__)
                staged[mod_name] = mod
        except Exception:
            for mod_name, old_mod in saved_sys.items():
                if old_mod is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = old_mod
                    _set_parent_attr(mod_name, old_mod)
            raise
        return staged, staged_hashes

    def _restore_state(
        self,
        prev_modules: dict[str, types.ModuleType | None],
        prev_classes: list[tuple[Any, type]],
        prev_config: dict[str, Any],
        recapture: bool,
    ) -> None:
        for mod_name, old_mod in prev_modules.items():
            if old_mod is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = old_mod
                _set_parent_attr(mod_name, old_mod)
        for obj, old_cls in prev_classes:
            obj.__class__ = old_cls
        if prev_config:
            self.adapter.apply_live_config(prev_config)
        if recapture:
            self.adapter.clear_cuda_graphs()
            self._recapture_graphs()

    def apply(
        self,
        *,
        modules: list[str] | None = None,
        config: dict[str, Any] | None = None,
        intent: str = "",
        dry_run: bool = False,
        force: bool = False,
        verify: bool = True,
        verify_prompt: list[int] | str | None = None,
        verify_tokens: int = 4,
        expected_tokens: list[int] | None = None,
    ) -> dict[str, Any]:
        """Atomically apply disk edits and/or live config changes to the running engine."""
        t_start = time.perf_counter()
        if not dry_run and self.adapter.has_unfinished():
            raise RuntimeError("cannot apply live update while requests are in flight; drain first")

        try:
            plan_info = self.plan(modules=modules, config=config, force=force)
        except SyntaxError as err:
            return {
                "status": "rolled_back",
                "phase": "prepare",
                "generation": self.generation,
                "identity": self.current.identity,
                "error": f"{type(err).__name__}: {err}",
                "traceback": traceback.format_exc(),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        if plan_info["rung"] == 0:
            return {
                "status": "noop",
                "generation": self.generation,
                "identity": self.current.identity,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                **plan_info,
            }
        if dry_run:
            return {
                "status": "dry_run",
                "generation": self.generation,
                "identity": self.current.identity,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                **plan_info,
            }

        reload_order: list[str] = plan_info["reload_order"]
        recapture: bool = plan_info["recapture_graphs"]
        cfg_updates: dict[str, Any] = plan_info["config_updates"]

        prev_sys: dict[str, types.ModuleType | None] = {m: sys.modules.get(m) for m in reload_order}
        rebind_targets = (
            _collect_rebind_targets(self._rebind_roots(), set(reload_order), self.policy.skip_attr_names)
            if reload_order
            else []
        )
        prev_config = self.adapter.snapshot_live_config()

        t_prep0 = time.perf_counter()
        try:
            staged_mods, staged_hashes = self._stage_modules(reload_order)
        except Exception as err:
            return {
                "status": "rolled_back",
                "phase": "prepare",
                "generation": self.generation,
                "identity": self.current.identity,
                "error": f"{type(err).__name__}: {err}",
                "traceback": traceback.format_exc(),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                **plan_info,
            }

        rebind_plan: list[tuple[Any, type, type]] = []
        compat_errors: list[str] = []
        for obj, old_cls in rebind_targets:
            new_mod = staged_mods.get(old_cls.__module__)
            if new_mod is None:
                continue
            new_cls = getattr(new_mod, old_cls.__name__, None)
            if new_cls is None:
                compat_errors.append(f"class {old_cls.__module__}.{old_cls.__name__} missing after reload")
                continue
            reason = _compatible_class(old_cls, new_cls)
            if reason is not None:
                compat_errors.append(reason)
                continue
            rebind_plan.append((obj, old_cls, new_cls))

        if compat_errors:
            self._restore_state(prev_sys, [], {}, False)
            return {
                "status": "rolled_back",
                "phase": "validate",
                "generation": self.generation,
                "identity": self.current.identity,
                "error": "; ".join(compat_errors),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                **plan_info,
            }
        prepare_ms = (time.perf_counter() - t_prep0) * 1000.0

        t_swap0 = time.perf_counter()
        graphs_cleared = 0
        graphs_recaptured = 0
        try:
            if recapture:
                graphs_cleared = self.adapter.clear_cuda_graphs()
            for obj, _old_cls, new_cls in rebind_plan:
                obj.__class__ = new_cls
            if cfg_updates:
                self.adapter.apply_live_config(cfg_updates)
            if recapture:
                graphs_recaptured = self._recapture_graphs()
        except Exception as err:
            self._restore_state(prev_sys, rebind_targets, prev_config, recapture)
            return {
                "status": "rolled_back",
                "phase": "commit",
                "generation": self.generation,
                "identity": self.current.identity,
                "error": f"{type(err).__name__}: {err}",
                "traceback": traceback.format_exc(),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                **plan_info,
            }
        swap_ms = (time.perf_counter() - t_swap0) * 1000.0

        verify_ms = 0.0
        verified_out: list[int] | None = None
        if verify:
            t_v0 = time.perf_counter()
            try:
                verified_out = self.adapter.run_smoke_verify(verify_prompt, verify_tokens, expected_tokens)
            except Exception as err:
                self._restore_state(prev_sys, rebind_targets, prev_config, recapture)
                return {
                    "status": "rolled_back",
                    "phase": "verify",
                    "generation": self.generation,
                    "identity": self.current.identity,
                    "error": f"{type(err).__name__}: {err}",
                    "traceback": traceback.format_exc(),
                    "prepare_ms": round(prepare_ms, 2),
                    "swap_ms": round(swap_ms, 2),
                    "verify_ms": round((time.perf_counter() - t_v0) * 1000.0, 2),
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "vram": _vram_stats_mib(self.adapter.device()),
                    **plan_info,
                }
            verify_ms = (time.perf_counter() - t_v0) * 1000.0

        new_hashes = dict(self.current.file_hashes)
        new_hashes.update(staged_hashes)
        new_cfg = self.adapter.snapshot_live_config()
        new_identity = _compute_identity(new_hashes, new_cfg)
        self.generation += 1
        loaded_now = dict(self.current.modules)
        loaded_now.update(staged_mods)
        self.history.append(
            ReloadSnapshot(
                generation=self.generation,
                identity=new_identity,
                intent=intent or f"apply rung {plan_info['rung']}",
                rung=plan_info["rung"],
                timestamp=time.time(),
                file_hashes=new_hashes,
                modules=loaded_now,
                live_config=new_cfg,
                reloaded_modules=reload_order,
            )
        )
        return {
            "status": "applied",
            "generation": self.generation,
            "identity": new_identity,
            "rung": plan_info["rung"],
            "changed_modules": plan_info["changed_modules"],
            "reload_order": reload_order,
            "rebound_objects": len(rebind_plan),
            "graphs_cleared": graphs_cleared,
            "graphs_recaptured": graphs_recaptured,
            "config_updates": cfg_updates,
            "verified_tokens": verified_out,
            "prepare_ms": round(prepare_ms, 2),
            "swap_ms": round(swap_ms, 2),
            "verify_ms": round(verify_ms, 2),
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "vram": _vram_stats_mib(self.adapter.device()),
        }

    def rollback(self, target_generation: int | None = None) -> dict[str, Any]:
        """Instantly roll back in memory to a prior committed generation without reloading weights."""
        t0 = time.perf_counter()
        if self.adapter.has_unfinished():
            raise RuntimeError("cannot roll back while requests are in flight; drain first")
        if len(self.history) < 2:
            return {
                "status": "noop",
                "generation": self.generation,
                "identity": self.current.identity,
                "reason": "already at initial generation",
            }
        if target_generation is None:
            target = self.history[-2]
        else:
            target = next((s for s in self.history if s.generation == target_generation), None)
            if target is None:
                raise ValueError(f"unknown generation {target_generation}")
            if target.generation == self.generation:
                return {
                    "status": "noop",
                    "generation": self.generation,
                    "identity": self.current.identity,
                }

        cur = self.current
        diff_mods = {
            m for m in (set(cur.modules) | set(target.modules))
            if cur.modules.get(m) is not target.modules.get(m)
        }
        recapture = any(m in self.policy.rung2_modules for m in diff_mods) or any(
            self.policy.live_config[k].requires_graph_reset
            and cur.live_config.get(k) != target.live_config.get(k)
            for k in self.policy.live_config
        )
        rebind_targets = (
            _collect_rebind_targets(self._rebind_roots(), diff_mods, self.policy.skip_attr_names)
            if diff_mods
            else []
        )
        graphs_cleared = self.adapter.clear_cuda_graphs() if recapture else 0

        for m in diff_mods:
            mod = target.modules.get(m)
            if mod is not None:
                sys.modules[m] = mod
                _set_parent_attr(m, mod)
        rebound = 0
        for obj, old_cls in rebind_targets:
            tmod = target.modules.get(old_cls.__module__)
            if tmod is not None:
                tcls = getattr(tmod, old_cls.__name__, None)
                if tcls is not None:
                    obj.__class__ = tcls
                    rebound += 1
        if target.live_config:
            self.adapter.apply_live_config(target.live_config)
        graphs_recaptured = self._recapture_graphs() if recapture else 0

        idx = self.history.index(target)
        self.history = self.history[: idx + 1]
        self.generation = target.generation
        return {
            "status": "rolled_back",
            "generation": self.generation,
            "identity": target.identity,
            "restored_modules": sorted(diff_mods),
            "rebound_objects": rebound,
            "graphs_cleared": graphs_cleared,
            "graphs_recaptured": graphs_recaptured,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "vram": _vram_stats_mib(self.adapter.device()),
        }
