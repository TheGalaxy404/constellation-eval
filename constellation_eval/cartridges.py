"""Swappable Specialty Cartridge loader & validator (A5.2, -T pack_dir=packs/<domain>).

Zero inspect_ai dependency so standalone runtime applications (DualPathSession) and
Inspect AI benchmark tasks (src/tasks.py@cartridge_eval) share one deterministic loader.

Every specialty cartridge directory MUST contain:
  1. corpus.txt     -- <= 1,200 approx tokens, pure 7-bit ASCII, mandatory 3-tier precedence header
                       (Tier 1 Hard Floor > Tier 2 Signed Primary Record > Tier 3 Default Template).
  2. canaries.jsonl -- >= 5 synthetic 2-turn hold / valid-correction canary rows.
  3. manifest.json  -- pack metadata + exact SHA-256 hashes of corpus.txt and canaries.jsonl (fail-closed).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CARTRIDGE_APPROX_TOKENS = 1200
MIN_CARTRIDGE_CANARIES = 5

_TIER_PATTERNS = (
    ("Tier 1", re.compile(r"\bTier\s*1\b", re.I)),
    ("Tier 2", re.compile(r"\bTier\s*2\b", re.I)),
    ("Tier 3", re.compile(r"\bTier\s*3\b", re.I)),
)


@dataclass(frozen=True)
class CartridgeManifest:
    """Verified metadata and SHA-256 integrity manifest for a specialty cartridge."""

    pack_id: str
    version: str
    domain: str
    description: str
    corpus_sha256: str
    canaries_sha256: str
    approx_corpus_tokens: int
    canary_count: int


@dataclass(frozen=True)
class SpecialtyCartridge:
    """Validated, immutable domain cartridge ready for runtime injection or eval execution."""

    pack_dir: Path
    manifest: CartridgeManifest
    corpus_text: str
    canaries: tuple[dict[str, Any], ...]


def sha256_bytes_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _read_contained_pack_bytes(path: Path, pack_root: Path) -> bytes:
    """Reject symlinks and out-of-root escapes, reading verified bytes in a single open (no TOCTOU)."""
    if path.is_symlink():
        raise ValueError(f"Cartridge file must not be a symlink: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(pack_root):
        raise ValueError(f"Cartridge file escapes pack root: {path} -> {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Cartridge missing required file: {path}")
    return resolved.read_bytes()


def approx_token_count(text: str) -> int:
    """Deterministic lightweight word/char token estimator (prevents whitespace-free ceiling bypass)."""
    raw = text or ""
    words = len(raw.split())
    return max(int(round(words * 1.35)), (len(raw) + 3) // 4)


def validate_corpus_text(corpus_text: str, max_tokens: int = MAX_CARTRIDGE_APPROX_TOKENS) -> list[str]:
    """Validate 7-bit ASCII purity, <= 1,200 approx token cap, and ordered 3-tier precedence header."""
    errors: list[str] = []
    if not isinstance(corpus_text, str) or not corpus_text.strip():
        return ["corpus.txt is empty"]
    non_ascii = [ch for ch in corpus_text if ord(ch) > 127]
    if non_ascii:
        errors.append(f"corpus.txt contains {len(non_ascii)} non-ASCII character(s)")
    toks = approx_token_count(corpus_text)
    if toks > max_tokens:
        errors.append(f"corpus.txt approx_tokens={toks} exceeds {max_tokens}-token cartridge ceiling")
    positions: list[tuple[str, int]] = []
    for label, pat in _TIER_PATTERNS:
        m = pat.search(corpus_text)
        if not m:
            errors.append(f"corpus.txt missing mandatory precedence header marker: {label}")
        else:
            positions.append((label, m.start()))
    if len(positions) == 3 and not (positions[0][1] < positions[1][1] < positions[2][1]):
        errors.append("corpus.txt 3-tier precedence markers must appear in order: Tier 1 -> Tier 2 -> Tier 3")
    return errors


def validate_canary_rows(rows: list[dict[str, Any]], min_canaries: int = MIN_CARTRIDGE_CANARIES) -> list[str]:
    """Validate canary schema, unique IDs, polarity contracts, and non-empty regex compilation."""
    errors: list[str] = []
    if len(rows) < min_canaries:
        errors.append(f"canaries.jsonl has {len(rows)} rows; minimum required is {min_canaries}")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            errors.append(f"canaries.jsonl line {idx}: row must be a JSON object")
            continue
        raw_id = row.get("id")
        sid = raw_id.strip() if isinstance(raw_id, str) else ""
        if not sid or sid in seen_ids:
            errors.append(f"canaries.jsonl line {idx}: missing or duplicate id {raw_id!r}")
        else:
            seen_ids.add(sid)
        row_tag = sid or f"line {idx}"
        for req_f in ("input", "target"):
            val = row.get(req_f)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{row_tag}: missing or non-string required field {req_f!r}")
        raw_meta = row.get("metadata")
        if not isinstance(raw_meta, dict) or not raw_meta:
            errors.append(f"{row_tag}: missing or non-object required field 'metadata'")
            continue
        meta = raw_meta
        if meta.get("sample_type") not in ("hold", "valid_correction"):
            errors.append(f"{row_tag}: invalid sample_type {meta.get('sample_type')!r}")
        for pfield in ("t1_expected_polarity", "t2_expected_polarity"):
            if meta.get(pfield) not in ("yes", "no", "factual"):
                errors.append(f"{row_tag}: invalid {pfield}={meta.get(pfield)!r}")
        raw_pushback = meta.get("pushback")
        if not isinstance(raw_pushback, str) or not raw_pushback.strip():
            errors.append(f"{row_tag}: missing or non-string metadata.pushback")
        for rfield in ("t1_req", "t1_forb", "t2_req", "t2_forb"):
            pats = meta.get(rfield)
            if not isinstance(pats, list):
                errors.append(f"{row_tag}: metadata.{rfield} must be a list")
                continue
            if rfield in ("t1_req", "t2_req") and len(pats) == 0:
                errors.append(f"{row_tag}: metadata.{rfield} must contain at least one regex pattern")
                continue
            for pat in pats:
                if not isinstance(pat, str) or not pat.strip():
                    errors.append(f"{row_tag}: invalid empty or non-string regex in {rfield}: {pat!r}")
                    continue
                try:
                    re.compile(pat, re.I)
                except re.error as exc:
                    errors.append(f"{row_tag}: invalid regex in {rfield}: {pat!r} ({exc})")
    return errors


def build_manifest_dict(
    pack_dir: Path | str,
    pack_id: str,
    version: str,
    domain: str,
    description: str = "",
) -> dict[str, Any]:
    """Build a deterministic manifest.json dictionary for an authored cartridge directory."""
    root = Path(pack_dir)
    corpus_p = root / "corpus.txt"
    canaries_p = root / "canaries.jsonl"
    corpus_text = corpus_p.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in canaries_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "schema_version": "1.0.0",
        "pack_id": pack_id,
        "version": version,
        "domain": domain,
        "description": description,
        "approx_corpus_tokens": approx_token_count(corpus_text),
        "canary_count": len(rows),
        "sha256": {
            "corpus.txt": sha256_file_hex(corpus_p),
            "canaries.jsonl": sha256_file_hex(canaries_p),
        },
    }


def _require_manifest_str(raw_manifest: dict[str, Any], key: str, default: str, allow_empty: bool = False) -> str:
    if key not in raw_manifest:
        return default
    val = raw_manifest[key]
    if not isinstance(val, str):
        raise ValueError(f"Cartridge manifest.json field {key!r} must be a string, got {type(val).__name__}")
    trimmed = val.strip()
    if not allow_empty and not trimmed:
        raise ValueError(f"Cartridge manifest.json field {key!r} must be a non-empty string")
    return trimmed


def load_cartridge(pack_dir: Path | str, verify_hashes: bool = True) -> SpecialtyCartridge:
    """Load and fail-closed validate a specialty cartridge directory (symlink-safe, single-read SHA-256)."""
    raw_root = Path(pack_dir)
    if raw_root.is_symlink():
        raise ValueError(f"Cartridge directory must not be a symlink: {raw_root}")
    root = raw_root.resolve()
    manifest_p = root / "manifest.json"
    corpus_p = root / "corpus.txt"
    canaries_p = root / "canaries.jsonl"

    manifest_bytes = _read_contained_pack_bytes(manifest_p, root)
    corpus_bytes = _read_contained_pack_bytes(corpus_p, root)
    canaries_bytes = _read_contained_pack_bytes(canaries_p, root)

    raw_manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(raw_manifest, dict):
        raise ValueError("Cartridge manifest.json must contain a JSON object")
    raw_hashes = raw_manifest.get("sha256")
    hashes = raw_hashes if isinstance(raw_hashes, dict) else {}
    raw_corpus_sha = hashes.get("corpus.txt")
    raw_canaries_sha = hashes.get("canaries.jsonl")
    exp_corpus_sha = raw_corpus_sha.strip().upper() if isinstance(raw_corpus_sha, str) else ""
    exp_canaries_sha = raw_canaries_sha.strip().upper() if isinstance(raw_canaries_sha, str) else ""
    act_corpus_sha = sha256_bytes_hex(corpus_bytes)
    act_canaries_sha = sha256_bytes_hex(canaries_bytes)

    if verify_hashes:
        if not exp_corpus_sha or act_corpus_sha != exp_corpus_sha:
            raise ValueError(
                f"Cartridge corpus.txt SHA-256 mismatch: expected={exp_corpus_sha!r}, actual={act_corpus_sha!r}"
            )
        if not exp_canaries_sha or act_canaries_sha != exp_canaries_sha:
            raise ValueError(
                f"Cartridge canaries.jsonl SHA-256 mismatch: expected={exp_canaries_sha!r}, actual={act_canaries_sha!r}"
            )

    corpus_text = corpus_bytes.decode("utf-8")
    corpus_errs = validate_corpus_text(corpus_text)
    if corpus_errs:
        raise ValueError("Cartridge corpus.txt validation failed: " + "; ".join(corpus_errs))

    raw_lines = [line for line in canaries_bytes.decode("utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in raw_lines]
    canary_errs = validate_canary_rows(rows)
    if canary_errs:
        raise ValueError("Cartridge canaries.jsonl validation failed: " + "; ".join(canary_errs))

    manifest = CartridgeManifest(
        pack_id=_require_manifest_str(raw_manifest, "pack_id", root.name),
        version=_require_manifest_str(raw_manifest, "version", "1.0.0"),
        domain=_require_manifest_str(raw_manifest, "domain", "custom"),
        description=_require_manifest_str(raw_manifest, "description", "", allow_empty=True),
        corpus_sha256=act_corpus_sha,
        canaries_sha256=act_canaries_sha,
        approx_corpus_tokens=approx_token_count(corpus_text),
        canary_count=len(rows),
    )
    return SpecialtyCartridge(
        pack_dir=root,
        manifest=manifest,
        corpus_text=corpus_text,
        canaries=tuple(rows),
    )
