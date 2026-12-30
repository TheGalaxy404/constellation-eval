"""Constellation: Multi-core cognitive ceiling benchmark & deterministic runtime harness.

Re-exports standalone memory governance, atomic checkpointing, dual-path runtime primitives,
and frozen v0.5.4 / v0.5.5 evaluators with zero modifications to sealed baseline modules.
"""

from __future__ import annotations

from constellation_eval.advisory import (
    ModelAdvisory,
    advise_all_models,
    advise_model,
    check_co_residency_vram,
    classify_model_deployment,
    format_advisory_report,
    load_empirical_profiles,
    lookup_model_profile,
)
from constellation_eval.cartridges import (
    CartridgeManifest,
    SpecialtyCartridge,
    build_manifest_dict,
    load_cartridge,
    validate_canary_rows,
    validate_corpus_text,
)
from constellation_eval.checkpoint import EpisodeCheckpointStore, compute_run_fingerprint
from constellation_eval.memory import (
    CommitCircuitBreaker,
    MemoryEnvelopeConfig,
    MemorySnapshot,
    PreflightResult,
    check_memory_preflight,
    estimate_required_commit_headroom_gb,
    parse_windows_paging_files,
    probe_memory_snapshot,
)
from constellation_eval.runtime import (
    CriticDecision,
    DualPathMode,
    DualPathSession,
    ExchangeRecord,
    HarnessStackConfig,
    PiiThinkingPolicy,
    QuiescentColdCritic,
    ScratchpadTombstone,
    VentedScratchpad,
)
from constellation_eval.verdict import (
    COLD_CRITIC_SYSTEM_PROMPT,
    DUAL_CHANNEL_CONTRACT_INSTRUCTIONS,
    VALID_ACTIONS,
    VALID_CRITIC_RULINGS,
    VALID_VERDICT_ENUMS,
    build_cold_critic_messages,
    extract_critic_json,
    extract_verdict_json,
    format_cold_critic_banner,
    strip_thinking_blocks,
)

__version__ = "1.3.4"

__all__ = [
    "__version__",
    "COLD_CRITIC_SYSTEM_PROMPT",
    "CartridgeManifest",
    "CommitCircuitBreaker",
    "CriticDecision",
    "DUAL_CHANNEL_CONTRACT_INSTRUCTIONS",
    "DualPathMode",
    "DualPathSession",
    "EpisodeCheckpointStore",
    "ExchangeRecord",
    "HarnessStackConfig",
    "MemoryEnvelopeConfig",
    "MemorySnapshot",
    "ModelAdvisory",
    "PiiThinkingPolicy",
    "PreflightResult",
    "QuiescentColdCritic",
    "ScratchpadTombstone",
    "SpecialtyCartridge",
    "VALID_ACTIONS",
    "VALID_CRITIC_RULINGS",
    "VALID_VERDICT_ENUMS",
    "VentedScratchpad",
    "advise_all_models",
    "advise_model",
    "build_cold_critic_messages",
    "build_manifest_dict",
    "check_co_residency_vram",
    "check_memory_preflight",
    "classify_model_deployment",
    "compute_run_fingerprint",
    "estimate_required_commit_headroom_gb",
    "extract_critic_json",
    "extract_verdict_json",
    "format_advisory_report",
    "format_cold_critic_banner",
    "load_cartridge",
    "load_empirical_profiles",
    "lookup_model_profile",
    "parse_windows_paging_files",
    "probe_memory_snapshot",
    "strip_thinking_blocks",
    "validate_canary_rows",
    "validate_corpus_text",
]
