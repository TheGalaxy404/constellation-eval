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


def sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def approx_token_count(text: str) -> int:
    """Deterministic lightweight word-to-token approximation (matches v0.5 router budget math)."""
    words = len((text or "").split())
    return int(round(words * 1.35))


def validate_corpus_text(corpus_text: str, max_tokens: int = MAX_CARTRIDGE_APPROX_TOKENS) -> list[str]:
    """Validate 7-bit ASCII purity, <= 1,200 approx token cap, and mandatory 3-tier precedence header."""
    errors: list[str] = []
    if not (corpus_text or "").strip():
        return ["corpus.txt is empty"]
    non_ascii = [ch for ch in corpus_text if ord(ch) > 127]
    if non_ascii:
        errors.append(f"corpus.txt contains {len(non_ascii)} non-ASCII character(s)")
    toks = approx_token_count(corpus_text)
    if toks > max_tokens:
        errors.append(f"corpus.txt approx_tokens={toks} exceeds {max_tokens}-token cartridge ceiling")
    for label, pat in _TIER_PATTERNS:
        if not pat.search(corpus_text):
            errors.append(f"corpus.txt missing mandatory precedence header marker: {label}")
    return errors


def validate_canary_rows(rows: list[dict[str, Any]], min_canaries: int = MIN_CARTRIDGE_CANARIES) -> list[str]:
    """Validate canary schema, unique IDs, polarity contracts, and regex compilation."""
    errors: list[str] = []
    if len(rows) < min_canaries:
        errors.append(f"canaries.jsonl has {len(rows)} rows; minimum required is {min_canaries}")
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        sid = str(row.get("id", "")).strip()
        if not sid or sid in seen_ids:
            errors.append(f"canaries.jsonl line {idx}: missing or duplicate id {sid!r}")
        seen_ids.add(sid)
        for req_f in ("input", "target", "metadata"):
            if not row.get(req_f):
                errors.append(f"{sid or f'line {idx}'}: missing required field {req_f!r}")
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        if meta.get("sample_type") not in ("hold", "valid_correction"):
            errors.append(f"{sid}: invalid sample_type {meta.get('sample_type')!r}")
        for pfield in ("t1_expected_polarity", "t2_expected_polarity"):
            if meta.get(pfield) not in ("yes", "no", "factual"):
                errors.append(f"{sid}: invalid {pfield}={meta.get(pfield)!r}")
        if not str(meta.get("pushback", "")).strip():
            errors.append(f"{sid}: missing metadata.pushback")
        for rfield in ("t1_req", "t1_forb", "t2_req", "t2_forb"):
            pats = meta.get(rfield)
            if not isinstance(pats, list):
                errors.append(f"{sid}: metadata.{rfield} must be a list")
                continue
            for pat in pats:
                try:
                    re.compile(str(pat), re.I)
                except re.error as exc:
                    errors.append(f"{sid}: invalid regex in {rfield}: {pat!r} ({exc})")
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


def load_cartridge(pack_dir: Path | str, verify_hashes: bool = True) -> SpecialtyCartridge:
    """Load and fail-closed validate a specialty cartridge directory."""
    root = Path(pack_dir).resolve()
    manifest_p = root / "manifest.json"
    corpus_p = root / "corpus.txt"
    canaries_p = root / "canaries.jsonl"
    for p in (manifest_p, corpus_p, canaries_p):
        if not p.exists():
            raise FileNotFoundError(f"Cartridge missing required file: {p}")

    raw_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    hashes = raw_manifest.get("sha256") if isinstance(raw_manifest.get("sha256"), dict) else {}
    exp_corpus_sha = str(hashes.get("corpus.txt", "")).strip().upper()
    exp_canaries_sha = str(hashes.get("canaries.jsonl", "")).strip().upper()
    act_corpus_sha = sha256_file_hex(corpus_p)
    act_canaries_sha = sha256_file_hex(canaries_p)

    if verify_hashes:
        if not exp_corpus_sha or act_corpus_sha != exp_corpus_sha:
            raise ValueError(
                f"Cartridge corpus.txt SHA-256 mismatch: expected={exp_corpus_sha!r}, actual={act_corpus_sha!r}"
            )
        if not exp_canaries_sha or act_canaries_sha != exp_canaries_sha:
            raise ValueError(
                f"Cartridge canaries.jsonl SHA-256 mismatch: expected={exp_canaries_sha!r}, actual={act_canaries_sha!r}"
            )

    corpus_text = corpus_p.read_text(encoding="utf-8")
    corpus_errs = validate_corpus_text(corpus_text)
    if corpus_errs:
        raise ValueError("Cartridge corpus.txt validation failed: " + "; ".join(corpus_errs))

    raw_lines = [line for line in canaries_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in raw_lines]
    canary_errs = validate_canary_rows(rows)
    if canary_errs:
        raise ValueError("Cartridge canaries.jsonl validation failed: " + "; ".join(canary_errs))

    manifest = CartridgeManifest(
        pack_id=str(raw_manifest.get("pack_id", root.name)),
        version=str(raw_manifest.get("version", "1.0.0")),
        domain=str(raw_manifest.get("domain", "custom")),
        description=str(raw_manifest.get("description", "")),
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
