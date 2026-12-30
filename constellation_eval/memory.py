"""Cross-platform three-axis memory governance (Physical RAM, OS Commit, Dedicated VRAM).

Zero external dependencies: uses native Win32 GlobalMemoryStatusEx + HKLM PagingFiles
configured ceiling on Windows and /proc/meminfo on Linux to deliver sub-millisecond
second-zero pre-flight checks and mid-run commit circuit-breaking.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time host memory and GPU VRAM telemetry snapshot (GB)."""

    platform_name: str
    ram_total_gb: float | None = None
    ram_used_gb: float | None = None
    ram_free_gb: float | None = None
    commit_total_gb: float | None = None
    commit_used_gb: float | None = None
    commit_free_gb: float | None = None
    commit_max_gb: float | None = None
    pagefile_is_dynamic: bool = False
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None

    @property
    def effective_commit_total_gb(self) -> float | None:
        if self.commit_total_gb is not None and self.commit_max_gb is not None:
            return round(max(self.commit_total_gb, self.commit_max_gb), 2)
        return self.commit_max_gb if self.commit_max_gb is not None else self.commit_total_gb

    @property
    def effective_commit_free_gb(self) -> float | None:
        eff_tot = self.effective_commit_total_gb
        if eff_tot is not None and self.commit_used_gb is not None:
            return round(max(0.0, eff_tot - self.commit_used_gb), 2)
        return self.commit_free_gb

    @property
    def commit_ratio(self) -> float | None:
        eff_tot = self.effective_commit_total_gb
        if eff_tot and eff_tot > 0 and self.commit_used_gb is not None:
            return round(self.commit_used_gb / eff_tot, 4)
        return None

    def summary_line(self) -> str:
        ram_s = (
            f"RAM={self.ram_used_gb:.2f}/{self.ram_total_gb:.2f}GB (free={self.ram_free_gb:.2f}GB)"
            if self.ram_total_gb is not None and self.ram_used_gb is not None and self.ram_free_gb is not None
            else "RAM=n/a"
        )
        eff_tot = self.effective_commit_total_gb
        eff_free = self.effective_commit_free_gb
        if self.commit_total_gb is not None and self.commit_used_gb is not None and eff_free is not None:
            if eff_tot is not None and eff_tot > self.commit_total_gb + 0.05:
                dyn = ", dynamic" if self.pagefile_is_dynamic else ""
                com_s = (
                    f"COMMIT={self.commit_used_gb:.2f}/{self.commit_total_gb:.2f}GB "
                    f"(max={eff_tot:.2f}GB{dyn}, eff_free={eff_free:.2f}GB)"
                )
            else:
                com_s = f"COMMIT={self.commit_used_gb:.2f}/{self.commit_total_gb:.2f}GB (free={eff_free:.2f}GB)"
        else:
            com_s = "COMMIT=n/a"
        if self.vram_used_gb is not None:
            vram_s = (
                f"VRAM={self.vram_used_gb:.2f}/{self.vram_total_gb:.2f}GB"
                if self.vram_total_gb is not None
                else f"VRAM={self.vram_used_gb:.2f}GB"
            )
        else:
            vram_s = "VRAM=n/a"
        return f"{ram_s} | {com_s} | {vram_s}"


@dataclass(frozen=True)
class MemoryEnvelopeConfig:
    """Three-axis safety thresholds calibrated against consumer 16 GB VRAM / 32 GB RAM rigs."""

    max_idle_vram_gb: float = 1.75
    min_free_ram_gb: float = 6.0
    min_commit_headroom_gb: float | None = None
    commit_breaker_ratio: float = 0.88
    min_thinking_max_tokens: int = 6144


@dataclass
class PreflightResult:
    """Structured result of the second-zero three-axis pre-flight memory check."""

    ok: bool
    snapshot: MemorySnapshot
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def parse_windows_paging_files(
    entries: list[str] | tuple[str, ...],
    ram_total_gb: float,
    disk_free_gb_fn: Callable[[str], float | None] | None = None,
) -> tuple[float | None, bool]:
    """Compute configured maximum Windows commit ceiling (RAM + max pagefile) from PagingFiles entries.

    Handles both bounded min/max entries (e.g. 'c:\\pagefile.sys 7000 16000') and system-managed
    dynamic entries ('?:\\pagefile.sys' or 'c:\\pagefile.sys 0 0').
    """
    if not entries or ram_total_gb <= 0:
        return (None, False)

    def _default_disk_free(drive_root: str) -> float | None:
        try:
            usage = shutil.disk_usage(drive_root)
            return round(usage.free / float(1024 ** 3), 2)
        except Exception:
            return None

    free_fn = disk_free_gb_fn or _default_disk_free
    max_pf_gb = 0.0
    is_dynamic = False

    for raw in entries:
        line = str(raw or "").strip()
        if not line:
            continue
        parts = line.split()
        pf_path = parts[0]
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            min_mb = int(parts[1])
            max_mb = int(parts[2])
            if max_mb == 0:
                is_dynamic = True
                drive = pf_path[:3] if len(pf_path) >= 2 and pf_path[1] == ":" else os.environ.get("SystemDrive", "C:") + "\\"
                disk_free = free_fn(drive)
                cap_pf = max(ram_total_gb * 1.5, 16.0)
                if disk_free is not None:
                    cap_pf = min(cap_pf, max(0.0, disk_free * 0.5))
                max_pf_gb += cap_pf
            else:
                max_pf_gb += max(min_mb, max_mb) / 1024.0
        elif pf_path.startswith("?:") or len(parts) == 1:
            is_dynamic = True
            drive = os.environ.get("SystemDrive", "C:") + "\\"
            disk_free = free_fn(drive)
            cap_pf = max(ram_total_gb * 1.5, 16.0)
            if disk_free is not None:
                cap_pf = min(cap_pf, max(0.0, disk_free * 0.5))
            max_pf_gb += cap_pf

    if max_pf_gb <= 0:
        return (None, is_dynamic)
    return (round(ram_total_gb + max_pf_gb, 2), is_dynamic)


def _probe_windows_pagefile_ceiling(ram_total_gb: float | None) -> tuple[float | None, bool]:
    if ram_total_gb is None or ram_total_gb <= 0:
        return (None, False)
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management",
        ) as key:
            val, _rtype = winreg.QueryValueEx(key, "PagingFiles")
            entries = list(val) if isinstance(val, (list, tuple)) else [str(val)]
            return parse_windows_paging_files(entries, ram_total_gb=ram_total_gb)
    except Exception:
        return (None, False)


def _probe_windows_host_memory() -> tuple[
    float | None, float | None, float | None, float | None, float | None, float | None, float | None, bool
]:
    try:
        stat = _WinMemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return (None, None, None, None, None, None, None, False)
        gib = float(1024 ** 3)
        ram_tot = round(stat.ullTotalPhys / gib, 2)
        ram_free = round(stat.ullAvailPhys / gib, 2)
        ram_used = round(max(0.0, ram_tot - ram_free), 2)
        com_tot = round(stat.ullTotalPageFile / gib, 2)
        com_free = round(stat.ullAvailPageFile / gib, 2)
        com_used = round(max(0.0, com_tot - com_free), 2)
        com_max, is_dyn = _probe_windows_pagefile_ceiling(ram_tot)
        return (ram_tot, ram_used, ram_free, com_tot, com_used, com_free, com_max, is_dyn)
    except Exception:
        return (None, None, None, None, None, None, None, False)


def _probe_linux_host_memory() -> tuple[
    float | None, float | None, float | None, float | None, float | None, float | None, float | None, bool
]:
    try:
        info: dict[str, float] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[parts[0].strip()] = float(val_parts[0]) / (1024.0 * 1024.0)
        ram_tot = round(info["MemTotal"], 2) if "MemTotal" in info else None
        ram_free = round(info.get("MemAvailable", info.get("MemFree", 0.0)), 2) if ram_tot is not None else None
        ram_used = round(max(0.0, ram_tot - ram_free), 2) if ram_tot is not None and ram_free is not None else None
        com_tot = round(info["CommitLimit"], 2) if "CommitLimit" in info else None
        com_used = round(info["Committed_AS"], 2) if "Committed_AS" in info else None
        com_free = round(max(0.0, com_tot - com_used), 2) if com_tot is not None and com_used is not None else None
        return (ram_tot, ram_used, ram_free, com_tot, com_used, com_free, com_tot, False)
    except Exception:
        return (None, None, None, None, None, None, None, False)


def _probe_dedicated_vram_gb() -> tuple[float | None, float | None]:
    """Best-effort dedicated GPU VRAM probe (nvidia-smi -> Windows PDH counter)."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                first = out.splitlines()[0].split(",")
                if len(first) >= 2:
                    return (round(float(first[0].strip()) / 1024.0, 2), round(float(first[1].strip()) / 1024.0, 2))
        except Exception:
            pass

    if platform.system().lower() == "windows":
        try:
            ps_cmd = (
                "$s = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction Stop).CounterSamples; "
                "$m = ($s | Measure-Object -Property CookedValue -Maximum).Maximum; "
                "[math]::Round(($m / 1GB), 2)"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
                text=True,
                timeout=8,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return (float(out.splitlines()[-1].strip()), None)
        except Exception:
            pass
    return (None, None)


def probe_memory_snapshot(include_vram: bool = True) -> MemorySnapshot:
    """Capture a cross-platform snapshot of host RAM, OS commit headroom, and optional GPU VRAM."""
    sys_name = platform.system()
    if sys_name.lower() == "windows":
        ram_tot, ram_used, ram_free, com_tot, com_used, com_free, com_max, is_dyn = _probe_windows_host_memory()
    elif sys_name.lower() == "linux":
        ram_tot, ram_used, ram_free, com_tot, com_used, com_free, com_max, is_dyn = _probe_linux_host_memory()
    else:
        ram_tot = ram_used = ram_free = com_tot = com_used = com_free = com_max = None
        is_dyn = False
        if hasattr(os, "sysconf"):
            try:
                pages = os.sysconf("SC_PHYS_PAGES")
                psize = os.sysconf("SC_PAGE_SIZE")
                if pages > 0 and psize > 0:
                    ram_tot = round((pages * psize) / float(1024 ** 3), 2)
            except Exception:
                pass

    vram_used, vram_tot = _probe_dedicated_vram_gb() if include_vram else (None, None)
    return MemorySnapshot(
        platform_name=sys_name,
        ram_total_gb=ram_tot,
        ram_used_gb=ram_used,
        ram_free_gb=ram_free,
        commit_total_gb=com_tot,
        commit_used_gb=com_used,
        commit_free_gb=com_free,
        commit_max_gb=com_max,
        pagefile_is_dynamic=is_dyn,
        vram_used_gb=vram_used,
        vram_total_gb=vram_tot,
    )


def estimate_required_commit_headroom_gb(context_length: int) -> float:
    """Estimate conservative OS commit headroom needed for local 26B QAT Vulkan load."""
    if context_length >= 12288:
        return 21.0
    if context_length >= 10240:
        return 19.5
    if context_length >= 8192:
        return 18.0
    return 15.5


def check_memory_preflight(
    snapshot: MemorySnapshot,
    config: MemoryEnvelopeConfig | None = None,
    context_length: int = 12288,
    require_vram: bool = True,
    model_already_loaded: bool = False,
) -> PreflightResult:
    """Run the second-zero three-axis envelope gate before loading or reusing local weights.

    When `model_already_loaded=True`, skips the idle VRAM ceiling (`max_idle_vram_gb`) so
    warm-slot callers (e.g., `dodeca-mcp` reusing a loaded LM Studio checkpoint) do not
    false-abort, while continuing to enforce `min_free_ram_gb` and `min_commit_headroom_gb`.
    """
    if not isinstance(model_already_loaded, bool):
        raise TypeError(
            f"model_already_loaded must be a bool, got {type(model_already_loaded).__name__}"
        )
    cfg = config or MemoryEnvelopeConfig()
    errors: list[str] = []
    warnings: list[str] = []

    req_commit = (
        float(cfg.min_commit_headroom_gb)
        if cfg.min_commit_headroom_gb is not None
        else estimate_required_commit_headroom_gb(context_length)
    )

    eff_free = snapshot.effective_commit_free_gb
    eff_tot = snapshot.effective_commit_total_gb
    if eff_free is not None:
        if eff_free < req_commit:
            errors.append(
                f"OS commit headroom too low for -c {context_length}: effective_free={eff_free:.2f} GB "
                f"< required {req_commit:.2f} GB (configured max commit={eff_tot:.2f} GB). "
                "Close background apps, increase OS pagefile, or pass --min-commit-headroom-gb."
            )
    else:
        warnings.append("OS commit telemetry unavailable on this host; skipping commit floor gate.")

    if snapshot.ram_free_gb is not None:
        if snapshot.ram_free_gb < cfg.min_free_ram_gb:
            errors.append(
                f"Free physical RAM too low: free={snapshot.ram_free_gb:.2f} GB < floor {cfg.min_free_ram_gb:.2f} GB."
            )
    else:
        warnings.append("Physical RAM telemetry unavailable on this host.")

    if require_vram and not model_already_loaded:
        if snapshot.vram_used_gb is not None:
            if snapshot.vram_used_gb > cfg.max_idle_vram_gb:
                errors.append(
                    f"Idle dedicated VRAM too high: {snapshot.vram_used_gb:.2f} GB > ceiling {cfg.max_idle_vram_gb:.2f} GB. "
                    "Close GPU-accelerated apps/games or unload active local models first."
                )
        else:
            warnings.append("Dedicated VRAM counter unavailable; skipping idle VRAM ceiling gate.")

    return PreflightResult(ok=len(errors) == 0, snapshot=snapshot, errors=errors, warnings=warnings)


class CommitCircuitBreaker:
    """Adaptive mid-run OS commit watcher that triggers early unload/reload before OOM/TDR."""

    def __init__(
        self,
        config: MemoryEnvelopeConfig | None = None,
        probe_fn: Callable[[], MemorySnapshot] | None = None,
    ) -> None:
        self.config = config or MemoryEnvelopeConfig()
        self._probe_fn = probe_fn or (lambda: probe_memory_snapshot(include_vram=False))
        self.trip_count = 0
        self.peak_commit_gb = 0.0
        self.peak_commit_ratio = 0.0
        self.history: list[tuple[str, float | None, float | None]] = []

    def evaluate(self, label: str, snapshot: MemorySnapshot | None = None) -> tuple[bool, str, MemorySnapshot]:
        """Inspect current commit charge against configured max commit ceiling."""
        snap = snapshot or self._probe_fn()
        ratio = snap.commit_ratio
        eff_tot = snap.effective_commit_total_gb
        if snap.commit_used_gb is not None and snap.commit_used_gb > self.peak_commit_gb:
            self.peak_commit_gb = snap.commit_used_gb
        if ratio is not None and ratio > self.peak_commit_ratio:
            self.peak_commit_ratio = ratio
        self.history.append((label, snap.commit_used_gb, ratio))

        if ratio is not None and ratio >= self.config.commit_breaker_ratio:
            self.trip_count += 1
            msg = (
                f"COMMIT_CIRCUIT_BREAKER_TRIPPED at {label}: "
                f"{snap.commit_used_gb:.2f}/{eff_tot:.2f} GB ({ratio * 100:.1f}% >= "
                f"{self.config.commit_breaker_ratio * 100:.1f}%)"
            )
            return True, msg, snap
        return False, f"OK ({snap.summary_line()})", snap
