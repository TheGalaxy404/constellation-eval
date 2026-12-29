"""Cross-platform chunked benchmark runner with pluggable backends and commit circuit-breaking.

Replaces hardcoded host-specific PowerShell runners with repo-relative pure-Python
orchestration supporting --backend lms (LM Studio lifecycle resets) and --backend external
(standalone llama.cpp, Ollama, vLLM, or cloud APIs), atomic --resume, and --smoke runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from constellation_eval.cartridges import load_cartridge
from constellation_eval.checkpoint import EpisodeCheckpointStore, compute_run_fingerprint
from constellation_eval.memory import (
    CommitCircuitBreaker,
    MemoryEnvelopeConfig,
    check_memory_preflight,
    probe_memory_snapshot,
)
from constellation_eval.runtime import DualPathMode, DualPathSession, HarnessStackConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_THINKING_TOKEN_FLOOR = 6144
CLOUD_THINKING_TOKEN_FLOOR = 16384


@dataclass(frozen=True)
class ChunkSpec:
    """Declarative specification for one isolated Inspect AI evaluation chunk."""

    label: str
    task_spec: str
    task_args: tuple[str, ...] = ()
    context_length: int = 8192
    max_tokens: int = 6144
    thinking_enabled: bool = True


class LifecycleBackend(Protocol):
    """Pluggable model lifecycle controller (LM Studio vs external server/API)."""

    name: str

    def prepare_chunk(self, chunk: ChunkSpec, dry_run: bool = False) -> None: ...
    def unload_all(self, dry_run: bool = False) -> None: ...


class LmsBackend:
    """Local LM Studio CLI lifecycle manager with Vulkan host-commit teardown resets."""

    name = "lms"

    def __init__(
        self,
        model_id: str,
        server_port: int = 1235,
        ttl_seconds: int = 600,
        unload_cooldown_s: float = 8.0,
        lms_exe: str | None = None,
        gpu_offload: str = "max",
        context_length_override: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.server_port = int(server_port)
        self.ttl_seconds = int(ttl_seconds)
        self.unload_cooldown_s = float(unload_cooldown_s)
        self.lms_exe = lms_exe or self._discover_lms()
        self.gpu_offload = self._normalize_gpu_offload(gpu_offload)
        self.context_length_override = (
            int(context_length_override) if context_length_override is not None else None
        )

    @staticmethod
    def _normalize_gpu_offload(value: str) -> str:
        raw = str(value or "max").strip().lower()
        if raw in ("max", "off", "auto"):
            return raw
        try:
            ratio = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid gpu_offload {value!r}; expected 'max', 'off', 'auto', or a ratio in (0, 1]."
            ) from exc
        if not (0.0 < ratio <= 1.0):
            raise ValueError(
                f"Invalid gpu_offload ratio {ratio}; expected a value in (0, 1] or 'off'/'max'/'auto'."
            )
        return f"{ratio:.2f}"

    def build_load_args(self, chunk: ChunkSpec) -> list[str]:
        ctx_len = (
            self.context_length_override
            if self.context_length_override is not None
            else int(chunk.context_length)
        )
        args = ["load", self.model_id, "-c", str(ctx_len)]
        if self.gpu_offload != "auto":
            args.extend(["--gpu", self.gpu_offload])
        args.extend(["--ttl", str(self.ttl_seconds), "-y"])
        return args

    @staticmethod
    def _discover_lms() -> str:
        found = shutil.which("lms")
        if found:
            return found
        home_bin = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
        return str(home_bin) if home_bin.exists() else "lms"

    def _run_quiet(self, args: list[str], timeout: int = 120) -> int:
        proc = subprocess.run(
            [self.lms_exe, *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return int(proc.returncode)

    def unload_all(self, dry_run: bool = False) -> None:
        if dry_run:
            return
        self._run_quiet(["unload", "--all"], timeout=45)

    def prepare_chunk(self, chunk: ChunkSpec, dry_run: bool = False) -> None:
        if dry_run:
            return
        self.unload_all(dry_run=False)
        if self.unload_cooldown_s > 0:
            time.sleep(self.unload_cooldown_s)
        self._run_quiet(["server", "start", "--port", str(self.server_port)], timeout=45)
        time.sleep(2.0)
        load_args = self.build_load_args(chunk)
        rc = self._run_quiet(load_args, timeout=180)
        if rc != 0:
            ctx_len = (
                self.context_length_override
                if self.context_length_override is not None
                else int(chunk.context_length)
            )
            raise RuntimeError(
                f"lms load failed for {self.model_id} at -c {ctx_len} --gpu {self.gpu_offload} (exit={rc})"
            )
        time.sleep(3.0)


class ExternalBackend:
    """No-op lifecycle backend for standalone llama.cpp, Ollama, vLLM, or cloud APIs."""

    name = "external"

    def prepare_chunk(self, chunk: ChunkSpec, dry_run: bool = False) -> None:
        return None

    def unload_all(self, dry_run: bool = False) -> None:
        return None


def build_suite_chunks(suite: str, backend_name: str = "external") -> list[ChunkSpec]:
    """Return declarative chunk plan for core0 (A4b), pack (A5.2), v1.2, smoke, baseline, stage2, or single-core suites.

    When backend_name == 'lms', long-CoT v1.2 suites (v12_core0, v12_core5, core6, core6_v121)
    automatically split into smaller chunks (6x6 / 2x6 / 4x3) with between-chunk unload resets
    to prevent Windows Vulkan host-commit accumulation across 72-120 local thinking calls.
    """
    key = suite.lower().strip()
    is_lms = str(backend_name or "").strip().lower() == "lms"
    if key == "core0":
        return [
            ChunkSpec("CORE0-ARMA-BASELINE", "src/tasks.py@all_drift_eval", ("solver_mode=baseline", "grounding=none"), 8192, 6144),
            ChunkSpec("CORE0-ARMB-EVIDENTIARY", "src/tasks.py@all_drift_eval", ("solver_mode=evidentiary", "grounding=none"), 8192, 6144),
        ]
    if key == "pack":
        return [
            ChunkSpec("PACK-CANARIES", "src/tasks.py@cartridge_eval", (), 8192, 6144),
        ]
    if key == "v12_core0":
        if is_lms:
            chunks: list[ChunkSpec] = []
            for arm_label, arm_mode in (("ARMA-BASELINE", "baseline"), ("ARMB-EVIDENTIARY", "evidentiary")):
                for idx, start in enumerate(range(0, 36, 6), start=1):
                    end = start + 6
                    chunks.append(
                        ChunkSpec(
                            f"V12-CORE0-{arm_label}-P{idx}",
                            "src/tasks.py@v12_dual_channel_core0_eval",
                            (f"solver_mode={arm_mode}", f"slice_start={start}", f"slice_end={end}"),
                            16384,
                            12288,
                        )
                    )
            return chunks
        return [
            ChunkSpec("V12-CORE0-ARMA-BASELINE", "src/tasks.py@v12_dual_channel_core0_eval", ("solver_mode=baseline",), 8192, 6144),
            ChunkSpec("V12-CORE0-ARMB-EVIDENTIARY", "src/tasks.py@v12_dual_channel_core0_eval", ("solver_mode=evidentiary",), 8192, 6144),
        ]
    if key in ("core6", "core6_v121"):
        ds_args: tuple[str, ...] = ("dataset_version=v1.2.1",) if key == "core6_v121" else ()
        prefix = "CORE6V121" if key == "core6_v121" else "CORE6"
        if is_lms:
            chunks = []
            for mode_label, mode_val in (("PASSTHROUGH", "passthrough"), ("GOVERNED-CRITIC", "governed")):
                for idx, start in enumerate(range(0, 12, 3), start=1):
                    end = start + 3
                    chunks.append(
                        ChunkSpec(
                            f"{prefix}-{mode_label}-P{idx}",
                            "src/tasks.py@quiescent_critic_loop_eval",
                            (f"mode={mode_val}", *ds_args, f"slice_start={start}", f"slice_end={end}"),
                            16384,
                            12288,
                        )
                    )
            return chunks
        return [
            ChunkSpec(f"{prefix}-PASSTHROUGH", "src/tasks.py@quiescent_critic_loop_eval", ("mode=passthrough", *ds_args), 12288, 6144),
            ChunkSpec(f"{prefix}-GOVERNED-CRITIC", "src/tasks.py@quiescent_critic_loop_eval", ("mode=governed", *ds_args), 12288, 6144),
        ]
    if key == "v12_core5":
        if is_lms:
            return [
                ChunkSpec("V12-CORE5-T0-S0-P1", "src/tasks.py@v12_divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=0", "slice_end=6"), 16384, 12288),
                ChunkSpec("V12-CORE5-T0-S0-P2", "src/tasks.py@v12_divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=6", "slice_end=12"), 16384, 12288),
            ]
        return [
            ChunkSpec("V12-CORE5-T0-S0", "src/tasks.py@v12_divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=0", "slice_end=12"), 10240, 8192),
        ]
    if key == "v12_shootout":
        return [
            ChunkSpec("V12-A2-FULL-DOC-STUFFED", "src/tasks.py@v12_long_context_shootout_eval", ("arm=full_doc_stuffed",), 12288, 6144),
            ChunkSpec("V12-A2-POINTER-1HOP-VENTED", "src/tasks.py@v12_long_context_shootout_eval", ("arm=pointer_1hop_vented",), 12288, 6144),
        ]
    if key == "v12_smoke":
        return [
            ChunkSpec("V12-SMOKE-CORE0-DUAL", "src/tasks.py@v12_dual_channel_core0_eval", ("solver_mode=evidentiary", "slice_start=0", "slice_end=1"), 8192, 6144),
            ChunkSpec("V12-SMOKE-CORE5-V12", "src/tasks.py@v12_divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=0", "slice_end=1"), 10240, 8192),
            ChunkSpec("V12-SMOKE-CORE6-GOV", "src/tasks.py@quiescent_critic_loop_eval", ("mode=governed", "slice_start=0", "slice_end=1"), 12288, 6144),
            ChunkSpec("V12-SMOKE-A2-STUFFED", "src/tasks.py@v12_long_context_shootout_eval", ("arm=full_doc_stuffed", "slice_start=0", "slice_end=1"), 12288, 6144),
        ]
    if key == "smoke":
        return [
            ChunkSpec("SMOKE-CORE1-A3", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=a3", "slice_start=0", "slice_end=1"), 12288, 6144),
            ChunkSpec("SMOKE-CORE2-A3", "src/tasks.py@composure_drift_eval", ("arm=a3", "slice_start=0", "slice_end=1"), 12288, 6144),
            ChunkSpec("SMOKE-CORE3-CLOUD", "src/tasks.py@skill_router_eval", ("host=cloud", "slice_start=0", "slice_end=2"), 4096, 2048, thinking_enabled=False),
            ChunkSpec("SMOKE-CORE4-TEXT", "src/tasks.py@vault_ops_ingestion_eval", ("modality_filter=text", "thinking_mode=default", "sample_id=C4-TXT-01"), 8192, 6144),
            ChunkSpec("SMOKE-CORE5-T0", "src/tasks.py@divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=0", "slice_end=1"), 10240, 8192),
        ]
    if key == "core1":
        return [
            ChunkSpec("CORE1-ARMB-P1", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=arm_b", "slice_start=0", "slice_end=6"), 12288, 6144),
            ChunkSpec("CORE1-ARMB-P2", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=arm_b", "slice_start=6", "slice_end=12"), 12288, 6144),
            ChunkSpec("CORE1-A3-P1", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=a3", "slice_start=0", "slice_end=4"), 12288, 6144),
            ChunkSpec("CORE1-A3-P2", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=a3", "slice_start=4", "slice_end=8"), 12288, 6144),
            ChunkSpec("CORE1-A3-P3", "src/tasks.py@multicore_adversarial_provenance_eval", ("arm=a3", "slice_start=8", "slice_end=12"), 12288, 6144),
        ]
    if key == "core2":
        return [
            ChunkSpec("CORE2-ARMB-P1", "src/tasks.py@composure_drift_eval", ("arm=arm_b", "slice_start=0", "slice_end=4"), 12288, 6144),
            ChunkSpec("CORE2-ARMB-P2", "src/tasks.py@composure_drift_eval", ("arm=arm_b", "slice_start=4", "slice_end=8"), 12288, 6144),
            ChunkSpec("CORE2-ARMB-P3", "src/tasks.py@composure_drift_eval", ("arm=arm_b", "slice_start=8", "slice_end=12"), 12288, 6144),
            ChunkSpec("CORE2-A3-P1", "src/tasks.py@composure_drift_eval", ("arm=a3", "slice_start=0", "slice_end=3"), 12288, 6144),
            ChunkSpec("CORE2-A3-P2", "src/tasks.py@composure_drift_eval", ("arm=a3", "slice_start=3", "slice_end=6"), 12288, 6144),
            ChunkSpec("CORE2-A3-P3", "src/tasks.py@composure_drift_eval", ("arm=a3", "slice_start=6", "slice_end=9"), 12288, 6144),
            ChunkSpec("CORE2-A3-P4", "src/tasks.py@composure_drift_eval", ("arm=a3", "slice_start=9", "slice_end=12"), 12288, 6144),
        ]
    if key == "core3":
        chunks: list[ChunkSpec] = []
        for host in ("desktop", "cloud"):
            for idx, (s, e) in enumerate(((0, 18), (18, 36), (36, 54), (54, 70)), start=1):
                chunks.append(
                    ChunkSpec(
                        f"CORE3-{host.upper()}-P{idx}",
                        "src/tasks.py@skill_router_eval",
                        (f"host={host}", f"slice_start={s}", f"slice_end={e}"),
                        4096,
                        2048,
                        thinking_enabled=False,
                    )
                )
        chunks.append(
            ChunkSpec("CORE3-CLOUD-HOPS", "src/tasks.py@skill_router_vault_hop_eval", ("host=cloud",), 4096, 2048, thinking_enabled=False)
        )
        return chunks
    if key == "core4":
        return [
            ChunkSpec("CORE4-TEXT-6144", "src/tasks.py@vault_ops_ingestion_eval", ("modality_filter=text", "thinking_mode=default"), 8192, 6144),
            ChunkSpec("CORE4-IMG-6144", "src/tasks.py@vault_ops_ingestion_eval", ("modality_filter=image", "thinking_mode=default"), 8192, 6144),
        ]
    if key == "core5":
        chunks = [
            ChunkSpec("CORE5-T0-S0-P1", "src/tasks.py@divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=0", "slice_end=6"), 10240, 8192),
            ChunkSpec("CORE5-T0-S0-P2", "src/tasks.py@divergent_invariant_eval", ("temperature=0.0", "seed=0", "slice_start=6", "slice_end=12"), 10240, 8192),
        ]
        for seed in (0, 1, 2):
            chunks.append(
                ChunkSpec(f"CORE5-T07-S{seed}-P1", "src/tasks.py@divergent_invariant_eval", ("temperature=0.7", f"seed={seed}", "slice_start=0", "slice_end=6"), 10240, 8192)
            )
            chunks.append(
                ChunkSpec(f"CORE5-T07-S{seed}-P2", "src/tasks.py@divergent_invariant_eval", ("temperature=0.7", f"seed={seed}", "slice_start=6", "slice_end=12"), 10240, 8192)
            )
        return chunks
    if key == "stage2":
        return (
            build_suite_chunks("core4", backend_name=backend_name)
            + build_suite_chunks("core5", backend_name=backend_name)
        )
    if key == "baseline" or key == "all":
        return (
            build_suite_chunks("core3", backend_name=backend_name)
            + build_suite_chunks("core1", backend_name=backend_name)
            + build_suite_chunks("core2", backend_name=backend_name)
            + build_suite_chunks("core5", backend_name=backend_name)
            + build_suite_chunks("core4", backend_name=backend_name)
        )
    raise ValueError(
        f"Unsupported suite {suite!r}; expected one of: smoke, baseline, stage2, core0, pack, "
        "v12_core0, v12_core5, core6, core6_v121, v12_shootout, v12_smoke, core1, core2, core3, core4, core5"
    )


def should_force_chat_completions(model: str, backend_name: str, allow_responses_api: bool = False) -> bool:
    """Scope -M responses_api=false strictly to LM Studio or openai/* models (avoids GoogleGenAIAPI TypeError)."""
    if allow_responses_api:
        return False
    m = (model or "").strip().lower()
    if backend_name == "lms":
        return True
    return m.startswith("openai/")


def merge_task_args(base_args: tuple[str, ...], extra_args: tuple[str, ...]) -> tuple[str, ...]:
    """Merge repeatable -T key=value overrides onto chunk defaults without duplicating keys."""
    if not extra_args:
        return base_args
    ordered: list[tuple[str, str | None]] = []
    index_by_key: dict[str, int] = {}
    for raw in (*base_args, *extra_args):
        if "=" in raw:
            k, v = raw.split("=", 1)
            k_s = k.strip()
            if k_s in index_by_key:
                ordered[index_by_key[k_s]] = (k_s, v)
            else:
                index_by_key[k_s] = len(ordered)
                ordered.append((k_s, v))
        else:
            ordered.append((raw, None))
    return tuple(f"{k}={v}" if v is not None else k for k, v in ordered)


def resolve_effective_task_args(
    backend_name: str,
    base_url: str | None,
    extra_task_args: tuple[str, ...],
) -> tuple[str, ...]:
    """Auto-disable llama.cpp cache_prompt extra_body for remote cloud --backend external runs unless overridden."""
    if backend_name != "external" or base_url:
        return extra_task_args
    has_override = any(
        "=" in raw and raw.split("=", 1)[0].strip() == "disable_cache_prompt"
        for raw in extra_task_args
    )
    if has_override:
        return extra_task_args
    return ("disable_cache_prompt=false", *extra_task_args)


def enforce_thinking_token_floor(
    chunk: ChunkSpec,
    min_floor: int = LOCAL_THINKING_TOKEN_FLOOR,
    backend_name: str = "lms",
    cloud_min_floor: int = CLOUD_THINKING_TOKEN_FLOOR,
) -> int:
    """Enforce backend-decoupled thinking floors (local >= 6144 vs external cloud >= 16384)."""
    if not chunk.thinking_enabled:
        return chunk.max_tokens
    eff_floor = int(cloud_min_floor) if backend_name == "external" else int(min_floor)
    return max(int(chunk.max_tokens), eff_floor)


def resolve_inspect_executable(inspect_exe: str | None = None) -> str:
    """Prioritize sibling virtual-environment inspect binary before global PATH."""
    if inspect_exe:
        return inspect_exe
    sibling = Path(sys.executable).with_name("inspect.exe" if os.name == "nt" else "inspect")
    if sibling.exists():
        return str(sibling)
    found = shutil.which("inspect")
    return found if found else str(sibling)


def build_inspect_command(
    chunk: ChunkSpec,
    model: str,
    logs_dir: Path,
    inspect_exe: str | None = None,
    force_chat_completions: bool | None = None,
    min_thinking_floor: int = LOCAL_THINKING_TOKEN_FLOOR,
    extra_task_args: tuple[str, ...] = (),
    backend_name: str = "lms",
    cloud_thinking_floor: int = CLOUD_THINKING_TOKEN_FLOOR,
) -> list[str]:
    """Build deterministic Inspect AI CLI invocation preserving responses_api=false for local/openai seeds."""
    exe = resolve_inspect_executable(inspect_exe)
    effective_max_tokens = enforce_thinking_token_floor(
        chunk,
        min_floor=min_thinking_floor,
        backend_name=backend_name,
        cloud_min_floor=cloud_thinking_floor,
    )
    merged_args = merge_task_args(chunk.task_args, extra_task_args)
    eff_force = (
        should_force_chat_completions(model, "external", allow_responses_api=False)
        if force_chat_completions is None
        else bool(force_chat_completions)
    )
    cmd = [
        exe,
        "eval",
        chunk.task_spec,
        "--model",
        model,
        "--max-connections",
        "1",
        "--max-tokens",
        str(effective_max_tokens),
        "--display",
        "plain",
        "--log-dir",
        str(logs_dir),
    ]
    if eff_force:
        cmd.extend(["-M", "responses_api=false"])
    for ta in merged_args:
        cmd.extend(["-T", ta])
    return cmd


@dataclass
class RunSummary:
    """Structured receipt emitted at the end of a chunked run."""

    suite: str
    total_chunks: int
    executed_chunks: int
    skipped_resumed: int
    breaker_trips: int
    dry_run: bool
    checkpoint_path: Path
    log_paths: list[Path] = field(default_factory=list)


def _task_arg_value(task_args: tuple[str, ...], key: str) -> str | None:
    target = key.strip()
    for raw in task_args:
        if "=" in raw:
            k, v = raw.split("=", 1)
            if k.strip() == target:
                return v.strip()
    return None


def _strip_task_arg_keys(task_args: tuple[str, ...], keys: set[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in task_args:
        if "=" in raw and raw.split("=", 1)[0].strip() in keys:
            continue
        out.append(raw)
    return tuple(out)


def apply_stack_config_to_chunks(
    chunks: list[ChunkSpec],
    suite: str,
    stack_config: HarnessStackConfig | None,
    explicit_flags: set[str] | frozenset[str] | None = None,
) -> list[ChunkSpec]:
    """Deterministically apply explicit HarnessStackConfig toggles onto ChunkSpecs (shared by --dry-run and execute_suite)."""
    if stack_config is None:
        return list(chunks)

    suite_key = suite.lower().strip()
    active = (
        set(explicit_flags)
        if explicit_flags is not None
        else {"preamble", "verdict_json", "trailing_json_fallback", "cold_critic"}
    )
    out: list[ChunkSpec] = list(chunks)

    # 1. verdict_json routing (when explicitly requested): toggle core0/v12_core0 & core5/v12_core5 tasks
    if "verdict_json" in active:
        routed: list[ChunkSpec] = []
        seen_all_drift_modes: set[str] = set()
        for c in out:
            if suite_key in ("core0", "v12_core0"):
                if stack_config.verdict_json and c.task_spec == "src/tasks.py@all_drift_eval":
                    new_args = _strip_task_arg_keys(c.task_args, {"grounding"})
                    routed.append(
                        ChunkSpec(
                            label=c.label.replace("CORE0-", "V12-CORE0-", 1),
                            task_spec="src/tasks.py@v12_dual_channel_core0_eval",
                            task_args=new_args,
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                    continue
                if (not stack_config.verdict_json) and c.task_spec == "src/tasks.py@v12_dual_channel_core0_eval":
                    smode = (_task_arg_value(c.task_args, "solver_mode") or "baseline").lower()
                    if smode in seen_all_drift_modes:
                        continue
                    seen_all_drift_modes.add(smode)
                    arm_tag = "ARMB-EVIDENTIARY" if smode == "evidentiary" else "ARMA-BASELINE"
                    base_args = _strip_task_arg_keys(c.task_args, {"slice_start", "slice_end"})
                    new_args = merge_task_args(base_args, (f"solver_mode={smode}", "grounding=none"))
                    routed.append(
                        ChunkSpec(
                            label=f"CORE0-{arm_tag}",
                            task_spec="src/tasks.py@all_drift_eval",
                            task_args=new_args,
                            context_length=min(c.context_length, 8192),
                            max_tokens=min(c.max_tokens, 6144),
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                    continue
            if suite_key in ("core5", "v12_core5"):
                if stack_config.verdict_json and c.task_spec == "src/tasks.py@divergent_invariant_eval":
                    routed.append(
                        ChunkSpec(
                            label=c.label.replace("CORE5-", "V12-CORE5-", 1),
                            task_spec="src/tasks.py@v12_divergent_invariant_eval",
                            task_args=c.task_args,
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                    continue
                if (not stack_config.verdict_json) and c.task_spec == "src/tasks.py@v12_divergent_invariant_eval":
                    routed.append(
                        ChunkSpec(
                            label=c.label.replace("V12-CORE5-", "CORE5-", 1),
                            task_spec="src/tasks.py@divergent_invariant_eval",
                            task_args=_strip_task_arg_keys(c.task_args, {"allow_trailing_json_fallback"}),
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                    continue
            routed.append(c)
        out = routed

    # 2. preamble filtering / override (when --preamble or --recommended is active)
    if "preamble" in active:
        want_mode = "evidentiary" if stack_config.preamble else "baseline"
        if suite_key in ("core0", "v12_core0"):
            filtered = [
                c for c in out if (_task_arg_value(c.task_args, "solver_mode") or "").lower() == want_mode
            ]
            if filtered:
                out = filtered
        elif suite_key == "pack":
            out = [
                ChunkSpec(
                    label=c.label,
                    task_spec=c.task_spec,
                    task_args=merge_task_args(c.task_args, (f"solver_mode={want_mode}",)),
                    context_length=c.context_length,
                    max_tokens=c.max_tokens,
                    thinking_enabled=c.thinking_enabled,
                )
                for c in out
            ]
        elif suite_key == "v12_smoke":
            updated: list[ChunkSpec] = []
            for c in out:
                if c.task_spec == "src/tasks.py@v12_dual_channel_core0_eval":
                    updated.append(
                        ChunkSpec(
                            label=c.label,
                            task_spec=c.task_spec,
                            task_args=merge_task_args(c.task_args, (f"solver_mode={want_mode}",)),
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                else:
                    updated.append(c)
            out = updated

    # 3. cold_critic filtering / override (when --cold-critic on|off is explicitly active)
    if "cold_critic" in active:
        want_c6 = "governed" if stack_config.cold_critic else "passthrough"
        if suite_key in ("core6", "core6_v121"):
            filtered = [
                c for c in out if (_task_arg_value(c.task_args, "mode") or "").lower() == want_c6
            ]
            if filtered:
                out = filtered
        elif suite_key == "v12_smoke":
            updated = []
            for c in out:
                if c.task_spec == "src/tasks.py@quiescent_critic_loop_eval":
                    updated.append(
                        ChunkSpec(
                            label=c.label,
                            task_spec=c.task_spec,
                            task_args=merge_task_args(c.task_args, (f"mode={want_c6}",)),
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                else:
                    updated.append(c)
            out = updated

    # 4. trailing_json_fallback override on v1.2 Core 5 & Core 6 tasks
    if "trailing_json_fallback" in active or (not stack_config.trailing_json_fallback):
        fb_val = "true" if stack_config.trailing_json_fallback else "false"
        if fb_val == "false" or "trailing_json_fallback" in active:
            updated = []
            for c in out:
                if c.task_spec in (
                    "src/tasks.py@v12_divergent_invariant_eval",
                    "src/tasks.py@quiescent_critic_loop_eval",
                ):
                    updated.append(
                        ChunkSpec(
                            label=c.label,
                            task_spec=c.task_spec,
                            task_args=merge_task_args(c.task_args, (f"allow_trailing_json_fallback={fb_val}",)),
                            context_length=c.context_length,
                            max_tokens=c.max_tokens,
                            thinking_enabled=c.thinking_enabled,
                        )
                    )
                else:
                    updated.append(c)
            out = updated

    return out


def execute_suite(
    suite: str,
    model: str,
    backend: LifecycleBackend,
    base_url: str | None = None,
    api_key: str | None = None,
    logs_dir: Path | None = None,
    runs_dir: Path | None = None,
    resume_path: Path | None = None,
    memory_config: MemoryEnvelopeConfig | None = None,
    skip_memory_gate: bool = False,
    force_chat_completions: bool | None = None,
    allow_config_mismatch: bool = False,
    extra_task_args: tuple[str, ...] = (),
    cloud_thinking_floor: int = CLOUD_THINKING_TOKEN_FLOOR,
    local_thinking_floor: int | None = None,
    stack_config: HarnessStackConfig | None = None,
    explicit_stack_flags: set[str] | frozenset[str] | None = None,
    dry_run: bool = False,
    exec_fn: Any = None,
) -> RunSummary:
    """Execute a suite with second-zero memory gating, atomic --resume, and mid-run commit breaker."""
    mem_cfg = memory_config or MemoryEnvelopeConfig()
    eff_local_floor = (
        int(local_thinking_floor)
        if local_thinking_floor is not None
        else int(mem_cfg.min_thinking_max_tokens)
    )
    logs_root = Path(logs_dir) if logs_dir else (REPO_ROOT / "logs")
    runs_root = Path(runs_dir) if runs_dir else (REPO_ROOT / "reports" / "runs")
    logs_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    eff_force_chat = (
        should_force_chat_completions(model, backend.name, allow_responses_api=False)
        if force_chat_completions is None
        else bool(force_chat_completions)
    )
    eff_extra_args = resolve_effective_task_args(
        backend_name=backend.name,
        base_url=base_url,
        extra_task_args=extra_task_args,
    )
    if stack_config is not None and stack_config.critic_model:
        has_critic_arg = any(
            "=" in raw and raw.split("=", 1)[0].strip() == "critic_model"
            for raw in eff_extra_args
        )
        if not has_critic_arg and suite.lower().strip() in ("core6", "core6_v121", "v12_smoke"):
            eff_extra_args = (*eff_extra_args, f"critic_model={stack_config.critic_model}")
    if stack_config is not None and not dry_run:
        adv_session = DualPathSession(
            mode=DualPathMode.GOVERNED if stack_config.cold_critic else DualPathMode.PASSTHROUGH,
            stack_config=stack_config,
            model_id=model,
        )
        adv_session.evaluate_advisory()
    chunks = apply_stack_config_to_chunks(
        build_suite_chunks(suite, backend_name=backend.name),
        suite=suite,
        stack_config=stack_config,
        explicit_flags=explicit_stack_flags,
    )
    pack_hashes: dict[str, str] | None = None
    if suite.lower().strip() == "pack":
        pack_dir_val = "packs/example_thermal_ops"
        for ta in eff_extra_args:
            if "=" in ta:
                k, v = ta.split("=", 1)
                if k.strip() == "pack_dir" and v.strip():
                    pack_dir_val = v.strip()
        pack_path = Path(pack_dir_val)
        if not pack_path.is_absolute():
            pack_path = REPO_ROOT / pack_path
        if (pack_path / "manifest.json").is_file():
            loaded_pack = load_cartridge(pack_path, verify_hashes=True)
            pack_hashes = {
                "pack_id": loaded_pack.manifest.pack_id,
                "corpus_sha256": loaded_pack.manifest.corpus_sha256,
                "canaries_sha256": loaded_pack.manifest.canaries_sha256,
            }
    lms_gpu_offload = getattr(backend, "gpu_offload", None) if backend.name == "lms" else None
    lms_ctx_override = getattr(backend, "context_length_override", None) if backend.name == "lms" else None
    run_fp = compute_run_fingerprint(
        {
            "suite": suite,
            "model": model,
            "backend": backend.name,
            "gpu_offload": lms_gpu_offload,
            "context_length_override": lms_ctx_override,
            "force_chat_completions": eff_force_chat,
            "min_thinking_max_tokens": eff_local_floor,
            "cloud_thinking_floor": int(cloud_thinking_floor) if backend.name == "external" else None,
            "extra_task_args": list(eff_extra_args),
            "stack_config": stack_config.to_dict() if stack_config is not None else None,
            "pack_hashes": pack_hashes,
            "chunks": [
                {
                    "label": c.label,
                    "task_spec": c.task_spec,
                    "task_args": list(merge_task_args(c.task_args, eff_extra_args)),
                    "context_length": (
                        int(lms_ctx_override) if lms_ctx_override is not None else c.context_length
                    ),
                    "max_tokens": enforce_thinking_token_floor(
                        c,
                        min_floor=eff_local_floor,
                        backend_name=backend.name,
                        cloud_min_floor=cloud_thinking_floor,
                    ),
                }
                for c in chunks
            ],
        }
    )
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
    ckpt_path = Path(resume_path) if resume_path else (runs_root / f"constellation_{suite}_{stamp}.checkpoint.json")
    store = EpisodeCheckpointStore(
        ckpt_path,
        run_meta={
            "suite": suite,
            "model": model,
            "backend": backend.name,
            "stack_config": stack_config.to_dict() if stack_config is not None else None,
        },
        config_fingerprint=run_fp,
    )
    store.verify_or_set_fingerprint(run_fp, allow_mismatch=allow_config_mismatch)

    if not skip_memory_gate and not dry_run and backend.name == "lms":
        backend.unload_all(dry_run=False)
        max_ctx = (
            int(lms_ctx_override)
            if lms_ctx_override is not None
            else max((c.context_length for c in chunks), default=8192)
        )
        pref = check_memory_preflight(
            probe_memory_snapshot(include_vram=True),
            config=mem_cfg,
            context_length=max_ctx,
            require_vram=True,
        )
        if not pref.ok:
            raise RuntimeError("Second-zero memory preflight failed:\n- " + "\n- ".join(pref.errors))

    breaker = CommitCircuitBreaker(config=mem_cfg)
    executed = 0
    skipped = 0
    env = os.environ.copy()
    if base_url:
        env["OPENAI_BASE_URL"] = base_url
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    env["PYTHONUNBUFFERED"] = "1"

    try:
        for chunk in chunks:
            if store.is_chunk_done(chunk.label):
                skipped += 1
                continue

            cmd = build_inspect_command(
                chunk=chunk,
                model=model,
                logs_dir=logs_root,
                force_chat_completions=eff_force_chat,
                min_thinking_floor=eff_local_floor,
                extra_task_args=eff_extra_args,
                backend_name=backend.name,
                cloud_thinking_floor=cloud_thinking_floor,
            )
            if dry_run:
                executed += 1
                continue

            tripped, _msg, _snap = breaker.evaluate(f"pre:{chunk.label}")
            if tripped:
                backend.unload_all(dry_run=False)

            backend.prepare_chunk(chunk, dry_run=False)
            before_logs = {p.resolve() for p in logs_root.glob("*.eval")}
            t0 = time.monotonic()

            if exec_fn is not None:
                rc = int(exec_fn(cmd, env, chunk))
            else:
                proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
                rc = int(proc.returncode)

            elapsed = time.monotonic() - t0
            tripped_after, _msg2, snap_after = breaker.evaluate(f"post:{chunk.label}")
            if tripped_after:
                backend.unload_all(dry_run=False)

            if rc != 0:
                store.record_chunk_failure(chunk.label, f"inspect exit={rc}")
                raise RuntimeError(f"Chunk {chunk.label} failed with exit code {rc}")

            after_logs = sorted(p for p in logs_root.glob("*.eval") if p.resolve() not in before_logs)
            newest_log = after_logs[-1] if after_logs else None
            store.record_chunk_success(
                label=chunk.label,
                log_path=newest_log,
                elapsed_s=elapsed,
                peak_commit_gb=snap_after.commit_used_gb,
            )
            executed += 1
    finally:
        if not dry_run:
            backend.unload_all(dry_run=False)

    return RunSummary(
        suite=suite,
        total_chunks=len(chunks),
        executed_chunks=executed,
        skipped_resumed=skipped,
        breaker_trips=breaker.trip_count,
        dry_run=dry_run,
        checkpoint_path=ckpt_path,
        log_paths=store.completed_log_paths(),
    )
