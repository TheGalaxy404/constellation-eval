"""Atomic episode and chunk checkpoint store for idempotent --resume execution.

Writes strictly via <state_path>.tmp -> flush + fsync -> os.replace() so a driver
reset (TDR), OOM, or user interrupt never corrupts the checkpoint manifest or requires
manual partial-stub cleanup on resume. Enforces SHA-256 config fingerprinting on resume
so changed CLI flags cannot silently stitch mismatched chunks together.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n].upper()


def compute_run_fingerprint(config_payload: dict[str, Any], n: int = 16) -> str:
    """Compute canonical SHA-256 prefix over run configuration to guard --resume consistency."""
    encoded = json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:n].upper()


class EpisodeCheckpointStore:
    """Atomic JSON checkpoint manifest tracking completed chunks and episode IDs."""

    def __init__(
        self,
        state_path: Path,
        run_meta: dict[str, Any] | None = None,
        config_fingerprint: str = "",
    ) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state: dict[str, Any] = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "schema_version": "1.0.0",
                "created_utc": _utc_now_iso(),
                "updated_utc": _utc_now_iso(),
                "config_fingerprint": str(config_fingerprint),
                "run_meta": dict(run_meta or {}),
                "completed_chunks": {},
                "failed_chunks": {},
                "completed_episode_ids": [],
            }
            self.save()

    def verify_or_set_fingerprint(self, expected_fingerprint: str, allow_mismatch: bool = False) -> None:
        """Fail closed on --resume if the manifest's config_fingerprint differs from current CLI args."""
        existing = str(self.state.get("config_fingerprint") or "")
        if not existing:
            self.state["config_fingerprint"] = str(expected_fingerprint)
            self.save()
            return
        if existing != str(expected_fingerprint) and not allow_mismatch:
            raise ValueError(
                f"Checkpoint config fingerprint mismatch on --resume: manifest={existing} != "
                f"current={expected_fingerprint}. Use matching suite/model/backend/chunk flags "
                "or pass --allow-resume-mismatch explicitly."
            )

    def save(self) -> None:
        """Persist manifest atomically via sibling .tmp file and os.replace()."""
        self.state["updated_utc"] = _utc_now_iso()
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        payload = json.dumps(self.state, indent=2, sort_keys=True) + "\n"
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.state_path)

    def is_chunk_done(self, label: str, verify_log_exists: bool = True) -> bool:
        """Return True iff label succeeded and (when verify_log_exists) its sealed log exists on disk."""
        entry = (self.state.get("completed_chunks") or {}).get(label)
        if not entry:
            return False
        if verify_log_exists:
            log_p = str(entry.get("log_path") or "").strip()
            if not log_p or not Path(log_p).exists():
                return False
        return True

    def record_chunk_success(
        self,
        label: str,
        log_path: Path | None,
        elapsed_s: float,
        episode_ids: list[str] | None = None,
        peak_commit_gb: float | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "completed_utc": _utc_now_iso(),
            "elapsed_s": round(float(elapsed_s), 2),
            "log_path": str(log_path) if log_path else "",
            "log_sha256_16": _file_sha256_prefix(log_path) if (log_path and log_path.exists()) else "",
            "peak_commit_gb": peak_commit_gb,
        }
        self.state.setdefault("completed_chunks", {})[label] = entry
        self.state.setdefault("failed_chunks", {}).pop(label, None)
        if episode_ids:
            existing = set(self.state.get("completed_episode_ids") or [])
            existing.update(str(e) for e in episode_ids)
            self.state["completed_episode_ids"] = sorted(existing)
        self.save()

    def record_chunk_failure(self, label: str, error_msg: str) -> None:
        self.state.setdefault("failed_chunks", {})[label] = {
            "failed_utc": _utc_now_iso(),
            "error": str(error_msg)[:500],
        }
        self.save()

    def completed_log_paths(self) -> list[Path]:
        out: list[Path] = []
        for entry in (self.state.get("completed_chunks") or {}).values():
            lp = str(entry.get("log_path") or "").strip()
            if lp and Path(lp).exists():
                out.append(Path(lp))
        return sorted(out)
