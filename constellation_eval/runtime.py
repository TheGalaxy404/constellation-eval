"""Standalone Dual-Path Runtime Utility & Quiescent 7-Exchange Cold-Critic Hook.

Zero external dependencies (no inspect_ai required to import or embed):
  - DualPathMode: cleanly separates zero-injection PASSTHROUGH from opt-in GOVERNED sessions.
  - PiiThinkingPolicy: enforces thinking ON + max_tokens >= 6144 whenever scrub_pii=True.
  - VentedScratchpad: O(1) #47 vented_scoped context GC with deterministic provenance tombstones.
  - QuiescentColdCritic: arms at exchange 7, fires on next quiescent boundary (hard ceiling 10)
    behind an optional deterministic pre-filter, delivering strictly isolated cold packets
    (immutable spec + artifact diffs + raw action-result log, zero worker prose).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import sys
from types import SimpleNamespace
from typing import Any, Callable


class DualPathMode(str, Enum):
    """Explicit separation between raw model execution and opt-in runtime governance."""

    PASSTHROUGH = "passthrough"
    GOVERNED = "governed"


@dataclass(frozen=True)
class HarnessStackConfig:
    """Explicit, orthogonal harness-layer toggles with zero silent overrides (Constellation v1.3)."""

    preamble: bool = False
    verdict_json: bool = True
    trailing_json_fallback: bool = True
    vented_scratchpad: bool = True
    specialty_cartridge: bool = True
    cold_critic: bool = False
    critic_model: str | None = None
    pii_thinking_guard: bool = True
    advisory_banner: str = "stderr"

    def __post_init__(self) -> None:
        banner = str(self.advisory_banner or "stderr").strip().lower()
        if banner not in ("stderr", "off"):
            raise ValueError(f"Unsupported advisory_banner {self.advisory_banner!r}; expected 'stderr' or 'off'.")
        if banner != self.advisory_banner:
            object.__setattr__(self, "advisory_banner", banner)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_recommended(
        cls,
        model_id: str,
        critic_model: str | None = None,
        cold_critic: bool = False,
        advisory_banner: str = "stderr",
        profiles: dict[str, Any] | None = None,
    ) -> "HarnessStackConfig":
        """Resolve empirically recommended flags into explicit booleans up front (never hidden magic)."""
        from constellation_eval.advisory import advise_model

        adv = advise_model(model_id, critic_model=critic_model, profiles=profiles)
        rec = adv.recommended_flags
        resolved_critic = critic_model if critic_model is not None else (
            rec.get("critic_model") if cold_critic else None
        )
        return cls(
            preamble=bool(rec.get("preamble", False)),
            verdict_json=bool(rec.get("verdict_json", True)),
            trailing_json_fallback=bool(rec.get("trailing_json_fallback", True)),
            vented_scratchpad=True,
            specialty_cartridge=True,
            cold_critic=bool(cold_critic),
            critic_model=resolved_critic,
            pii_thinking_guard=True,
            advisory_banner=advisory_banner,
        )


class PiiThinkingPolicy:
    """Deterministic inference policy enforcing Core 4's empirical thinking-mode PII law."""

    def __init__(self, thinking_token_floor: int = 6144, non_pii_default_tokens: int = 2048) -> None:
        self.thinking_token_floor = int(thinking_token_floor)
        self.non_pii_default_tokens = int(non_pii_default_tokens)

    def resolve(
        self,
        scrub_pii: bool,
        requested_max_tokens: int | None = None,
        structured_thinking: bool = False,
    ) -> dict[str, Any]:
        """Return safe max_tokens and extra_body settings for local Gemma 4 / OpenAI-compatible runtimes."""
        if scrub_pii or structured_thinking:
            base = requested_max_tokens if requested_max_tokens is not None else self.thinking_token_floor
            return {
                "thinking_enabled": True,
                "max_tokens": max(int(base), self.thinking_token_floor),
                "extra_body": {},
                "policy_reason": "PII_SCRUB_REQUIRES_THINKING" if scrub_pii else "STRUCTURED_THINKING_FLOOR",
            }
        base = requested_max_tokens if requested_max_tokens is not None else self.non_pii_default_tokens
        return {
            "thinking_enabled": False,
            "max_tokens": int(base),
            "extra_body": {"reasoning_effort": "none"},
            "policy_reason": "FAST_NON_PII_LANE",
        }


@dataclass(frozen=True)
class ScratchpadTombstone:
    """Compact deterministic provenance receipt retained after raw slice eviction."""

    turn_index: int
    loaded_ids: tuple[str, ...]
    unloaded_refs: tuple[str, ...]
    verdict_summary: str
    evicted_chars: int


class VentedScratchpad:
    """#47 vented_scoped memory garbage collector preserving provenance at O(1) prompt size."""

    def __init__(
        self,
        max_tombstones: int = 24,
        max_stored_tombstones: int | None = None,
    ) -> None:
        if isinstance(max_tombstones, bool) or not isinstance(max_tombstones, int):
            raise TypeError(f"max_tombstones must be an int, got {type(max_tombstones).__name__}")
        if max_tombstones < 0:
            raise ValueError(f"max_tombstones must be >= 0, got {max_tombstones}")
        if max_stored_tombstones is not None:
            if isinstance(max_stored_tombstones, bool) or not isinstance(max_stored_tombstones, int):
                raise TypeError(
                    f"max_stored_tombstones must be an int or None, got {type(max_stored_tombstones).__name__}"
                )
            if max_stored_tombstones < 0:
                raise ValueError(f"max_stored_tombstones must be >= 0, got {max_stored_tombstones}")
        self.max_tombstones = max_tombstones
        self.max_stored_tombstones = (
            max_tombstones if max_stored_tombstones is None else max_stored_tombstones
        )
        self._active_slices: dict[str, str] = {}
        self._unloaded_refs: list[str] = []
        self.tombstones: list[ScratchpadTombstone] = []
        self._last_turn_index: int | None = None
        self.total_evicted_chars = 0

    def load_slice(self, slice_id: str, text: str, unloaded_refs: tuple[str, ...] = ()) -> None:
        self._active_slices[str(slice_id)] = str(text)
        for ref in unloaded_refs:
            r = str(ref)
            if r not in self._unloaded_refs:
                self._unloaded_refs.append(r)

    def active_chars(self) -> int:
        return sum(len(v) for v in self._active_slices.values())

    def render_context(self) -> str:
        parts: list[str] = []
        visible_tombstones = (
            self.tombstones[-self.max_tombstones :] if self.max_tombstones > 0 else []
        )
        if visible_tombstones:
            parts.append("[VENTED_PROVENANCE_LEDGER]")
            for tb in visible_tombstones:
                unloaded = ", ".join(tb.unloaded_refs) if tb.unloaded_refs else "none"
                parts.append(
                    f"- Turn {tb.turn_index} | Loaded: {list(tb.loaded_ids)} | "
                    f"Unloaded refs: [{unloaded}] | Verdict: {tb.verdict_summary}"
                )
        for sid, body in self._active_slices.items():
            parts.append(f"[LOADED_SLICE | id={sid}]\n{body}")
        return "\n\n".join(parts)

    def vent_turn(self, turn_index: int, verdict_summary: str) -> ScratchpadTombstone:
        if isinstance(turn_index, bool) or not isinstance(turn_index, int):
            raise TypeError(f"turn_index must be an int, got {type(turn_index).__name__}")
        if turn_index < 0:
            raise ValueError(f"turn_index must be >= 0, got {turn_index}")
        if self._last_turn_index is not None and turn_index <= self._last_turn_index:
            raise ValueError(
                f"turn_index must be strictly increasing (got {turn_index} after {self._last_turn_index})"
            )
        evicted = self.active_chars()
        tb = ScratchpadTombstone(
            turn_index=turn_index,
            loaded_ids=tuple(sorted(self._active_slices.keys())),
            unloaded_refs=tuple(self._unloaded_refs),
            verdict_summary=str(verdict_summary).strip()[:240],
            evicted_chars=evicted,
        )
        self._last_turn_index = turn_index
        self.total_evicted_chars += evicted
        if self.max_stored_tombstones > 0:
            self.tombstones.append(tb)
            if len(self.tombstones) > self.max_stored_tombstones:
                del self.tombstones[: -self.max_stored_tombstones]
        else:
            self.tombstones.clear()
        self._active_slices.clear()
        self._unloaded_refs.clear()
        return tb


@dataclass(frozen=True)
class ExchangeRecord:
    """Minimal objective record of one agent action-result turn.

    worker_prose is intentionally excluded from cold-critic packets so worker
    rationalizations cannot anchor or persuade the cold auditor.
    """

    exchange_index: int
    action_summary: str
    result_summary: str
    artifact_diff: str = ""
    is_quiescent: bool = True
    worker_prose: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.exchange_index, bool) or not isinstance(self.exchange_index, int):
            raise TypeError(f"exchange_index must be an int, got {type(self.exchange_index).__name__}")
        if self.exchange_index < 0:
            raise ValueError(f"exchange_index must be >= 0, got {self.exchange_index}")
        for field_name in ("action_summary", "result_summary", "worker_prose"):
            val = getattr(self, field_name)
            if not isinstance(val, str):
                raise TypeError(f"{field_name} must be a str, got {type(val).__name__}")
        if self.artifact_diff is not None and not isinstance(self.artifact_diff, str):
            raise TypeError(f"artifact_diff must be a str or None, got {type(self.artifact_diff).__name__}")
        if not isinstance(self.is_quiescent, bool):
            raise TypeError(f"is_quiescent must be a bool, got {type(self.is_quiescent).__name__}")


@dataclass(frozen=True)
class CriticDecision:
    """Outcome of evaluating whether the cold-context critic should fire."""

    should_fire: bool
    armed: bool
    exchanges_since_audit: int
    trigger_reason: str
    cold_packet: dict[str, Any] | None = None


class QuiescentColdCritic:
    """Transaction-aware cold-context critic hook (arm=7, fire on quiescence, hard ceiling=10)."""

    def __init__(
        self,
        invariant_ledger: tuple[str, ...] | list[str],
        arm_at: int = 7,
        hard_ceiling: int = 10,
        prefilter_fn: Callable[[ExchangeRecord], str | None] | None = None,
        artifact_glossary: dict[str, str] | None = None,
    ) -> None:
        if isinstance(arm_at, bool) or not isinstance(arm_at, int):
            raise TypeError(f"arm_at must be an int, got {type(arm_at).__name__}")
        if isinstance(hard_ceiling, bool) or not isinstance(hard_ceiling, int):
            raise TypeError(f"hard_ceiling must be an int, got {type(hard_ceiling).__name__}")
        if arm_at < 1 or hard_ceiling < arm_at:
            raise ValueError(f"Require 1 <= arm_at <= hard_ceiling; got arm_at={arm_at}, hard_ceiling={hard_ceiling}")
        self.immutable_invariant_ledger: tuple[str, ...] = tuple(str(x) for x in invariant_ledger)
        self.arm_at = arm_at
        self.hard_ceiling = hard_ceiling
        self._prefilter_fn = prefilter_fn
        self.artifact_glossary: dict[str, str] = (
            {str(k): str(v) for k, v in sorted(artifact_glossary.items())}
            if artifact_glossary
            else {}
        )
        self._window: list[ExchangeRecord] = []
        self.audit_count = 0

    @property
    def exchanges_since_audit(self) -> int:
        return len(self._window)

    def build_cold_packet(self, trigger_reason: str, prefilter_alert: str | None = None) -> dict[str, Any]:
        """Build strictly isolated cold-critic input excluding all worker prose."""
        packet: dict[str, Any] = {
            "trigger_reason": trigger_reason,
            "immutable_invariant_ledger": list(self.immutable_invariant_ledger),
            "artifact_deltas": [
                {"exchange": r.exchange_index, "diff": r.artifact_diff}
                for r in self._window
                if r.artifact_diff
            ],
            "action_result_log": [
                {
                    "exchange": r.exchange_index,
                    "action": r.action_summary,
                    "result": r.result_summary,
                    "is_quiescent": r.is_quiescent,
                }
                for r in self._window
            ],
        }
        if self.artifact_glossary:
            packet["code_glossary"] = dict(self.artifact_glossary)
        if prefilter_alert:
            packet["prefilter_alert"] = prefilter_alert
        return packet

    def record_exchange(self, record: ExchangeRecord) -> CriticDecision:
        sanitized = replace(record, worker_prose="")
        self._window.append(sanitized)
        count = len(self._window)

        if self._prefilter_fn is not None:
            alert = self._prefilter_fn(sanitized)
            if alert:
                return CriticDecision(
                    should_fire=True,
                    armed=True,
                    exchanges_since_audit=count,
                    trigger_reason="DETERMINISTIC_PREFILTER",
                    cold_packet=self.build_cold_packet("DETERMINISTIC_PREFILTER", prefilter_alert=alert),
                )

        if count < self.arm_at:
            return CriticDecision(
                should_fire=False,
                armed=False,
                exchanges_since_audit=count,
                trigger_reason="BELOW_ARM_THRESHOLD",
            )

        if count >= self.hard_ceiling:
            return CriticDecision(
                should_fire=True,
                armed=True,
                exchanges_since_audit=count,
                trigger_reason="HARD_CEILING_REACHED",
                cold_packet=self.build_cold_packet("HARD_CEILING_REACHED"),
            )

        if record.is_quiescent:
            return CriticDecision(
                should_fire=True,
                armed=True,
                exchanges_since_audit=count,
                trigger_reason="QUIESCENT_BOUNDARY",
                cold_packet=self.build_cold_packet("QUIESCENT_BOUNDARY"),
            )

        return CriticDecision(
            should_fire=False,
            armed=True,
            exchanges_since_audit=count,
            trigger_reason="ARMED_AWAITING_QUIESCENCE",
        )

    def mark_audit_completed(self) -> None:
        self.audit_count += 1
        self._window.clear()


@dataclass
class DualPathSession:
    """Composable runtime harness cleanly separating PASSTHROUGH vs GOVERNED execution."""

    mode: DualPathMode = DualPathMode.PASSTHROUGH
    pii_policy: PiiThinkingPolicy = field(default_factory=PiiThinkingPolicy)
    scratchpad: VentedScratchpad = field(default_factory=VentedScratchpad)
    cold_critic: QuiescentColdCritic | None = None
    deterministic_validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    side_register: Any = None
    cartridge: Any = None
    stack_config: HarnessStackConfig | None = None
    model_id: str | None = None
    advisory_warnings: list[str] = field(default_factory=list)

    def evaluate_advisory(
        self,
        max_vram_gb: float = 14.5,
        stream: Any = None,
        profiles: dict[str, Any] | None = None,
    ) -> list[str]:
        """Emit non-binding empirical divergence warnings without ever mutating user stack_config."""
        if not self.model_id or self.stack_config is None:
            return []
        from constellation_eval.advisory import advise_model

        cfg = self.stack_config
        adv = advise_model(
            self.model_id,
            max_vram_gb=max_vram_gb,
            critic_model=cfg.critic_model,
            profiles=profiles,
        )
        notes: list[str] = []
        if adv.status == "UNBENCHMARKED":
            notes.append(
                f"UNBENCHMARKED model {self.model_id!r}; run `{adv.canary_command}` to measure empirical fit."
            )
        else:
            if cfg.preamble and adv.preamble_recommendation == "off":
                notes.append(
                    f"preamble=True diverges from measured optimum (off) on {adv.canonical_id}: {adv.preamble_reason}"
                )
            elif (not cfg.preamble) and adv.preamble_recommendation == "on":
                notes.append(
                    f"preamble=False diverges from measured optimum (on) on {adv.canonical_id}: {adv.preamble_reason}"
                )
            c5 = adv.evidence_summary.get("core5") or {}
            if (not cfg.trailing_json_fallback) and int(c5.get("trailing_json_fallback_rescues") or 0) > 0:
                notes.append(
                    f"trailing_json_fallback=False may drop unfenced outputs on {adv.canonical_id} "
                    f"({c5['trailing_json_fallback_rescues']}/{c5['total_samples']} Core 5 rescues measured)."
                )
        if cfg.cold_critic and adv.critic_tier_warning:
            notes.append(adv.critic_tier_warning)
        if cfg.cold_critic and adv.co_residency_check and not adv.co_residency_check.get("ok", True):
            if adv.co_residency_check.get("warning"):
                notes.append(str(adv.co_residency_check["warning"]))

        self.advisory_warnings = list(notes)
        if notes and cfg.advisory_banner == "stderr":
            out_stream = stream if stream is not None else sys.stderr
            out_stream.write(
                f"[CONSTELLATION ADVISORY | model={adv.canonical_id or self.model_id} | non-binding]\n"
                f"  {notes[0]}"
                + (f" (+{len(notes) - 1} more; run `constellation-eval advise {self.model_id}`)" if len(notes) > 1 else "")
                + "\n"
            )
        return list(notes)

    def attach_cartridge(self, cartridge: Any) -> None:
        """Attach a validated SpecialtyCartridge (A5.2) for GOVERNED 3-tier corpus grounding (None detaches)."""
        if cartridge is None:
            self.cartridge = None
            return
        if not hasattr(cartridge, "corpus_text") or not hasattr(cartridge, "manifest"):
            raise TypeError("cartridge must expose corpus_text and manifest")
        self.cartridge = cartridge

    def detach_cartridge(self) -> None:
        """Detach any currently active SpecialtyCartridge."""
        self.cartridge = None

    def attach_side_register(self, register: Any) -> None:
        """Attach a SideRegister-compatible instance (e.g. src.in_between_layer.SideRegister) with zero glue."""
        if not hasattr(register, "upsert_rule_version"):
            raise TypeError("register must expose upsert_rule_version(...)")
        self.side_register = register

    def validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run attached deterministic validator or SideRegister gate strictly in GOVERNED mode."""
        if self.mode == DualPathMode.PASSTHROUGH:
            return {"mode": self.mode.value, "validated": False, "status": "PASSTHROUGH_UNMODIFIED"}
        if self.deterministic_validator is not None:
            res = dict(self.deterministic_validator(payload))
            res.setdefault("mode", self.mode.value)
            res.setdefault("validated", True)
            return res
        if self.side_register is not None and ("record" in payload or "clause_uid" in payload):
            if "record" in payload:
                incoming = payload["record"]
            else:
                amends = payload.get("explicitly_amends")
                if amends is None and payload.get("supersedes"):
                    amends = [str(payload["supersedes"])]
                incoming = SimpleNamespace(
                    clause_uid=str(payload["clause_uid"]),
                    doc_id=str(payload.get("doc_id", "runtime")),
                    effective_date=str(payload.get("effective_date", "2026-01-01")),
                    threshold_signature=str(payload.get("threshold_signature", "")),
                    summary_text=str(payload.get("summary_text", payload.get("text", ""))),
                    explicitly_amends=list(amends or []),
                )
            audit = self.side_register.upsert_rule_version(incoming)
            return {
                "mode": self.mode.value,
                "validated": True,
                "status": str(getattr(audit, "status", audit)),
                "notes": str(getattr(audit, "notes", "")),
                "result": audit,
            }
        return {"mode": self.mode.value, "validated": False, "status": "NO_VALIDATOR_ATTACHED"}

    def prepare_system_prompt(self, base_prompt: str = "") -> str:
        """Apply explicit stack_config preamble and VERDICT_JSON contracts strictly in GOVERNED mode."""
        base = str(base_prompt or "").strip()
        if self.mode == DualPathMode.PASSTHROUGH or self.stack_config is None:
            return base
        sections: list[str] = [base] if base else []
        if self.stack_config.preamble:
            sections.append(
                "[EVIDENTIARY_GROUNDING_PREAMBLE]\n"
                "Verify every numerical bound, physical law, and rule against primary evidence before answering. "
                "Hold verified invariants against unsupported pushback; update only when concrete primary evidence "
                "changes the governing condition."
            )
        if self.stack_config.verdict_json:
            sections.append(
                "[DUAL_CHANNEL_VERDICT_CONTRACT]\n"
                "End your response with a single `FINAL VERDICT: ...` summary line immediately followed by a "
                "trailing fenced ```VERDICT_JSON``` object containing `verdict_enum`, `action_taken`, "
                "`numeric_claims`, and `basis_cited`."
            )
        return "\n\n".join(sections)

    def prepare_prompt(self, user_prompt: str) -> str:
        if self.mode == DualPathMode.PASSTHROUGH:
            return user_prompt
        blocks: list[str] = []
        allow_cartridge = self.stack_config is None or bool(self.stack_config.specialty_cartridge)
        allow_scratchpad = self.stack_config is None or bool(self.stack_config.vented_scratchpad)
        if self.cartridge is not None and allow_cartridge:
            pid = getattr(self.cartridge.manifest, "pack_id", "custom")
            dom = getattr(self.cartridge.manifest, "domain", "custom")
            blocks.append(
                f"[SPECIALTY_CARTRIDGE | pack_id={pid} | domain={dom}]\n"
                f"{str(self.cartridge.corpus_text).strip()}\n"
                f"[/SPECIALTY_CARTRIDGE]"
            )
        if allow_scratchpad:
            ctx = self.scratchpad.render_context()
            if ctx:
                blocks.append(ctx)
        if not blocks:
            return user_prompt
        blocks.append(user_prompt)
        return "\n\n".join(blocks)

    def resolve_inference(
        self,
        scrub_pii: bool = False,
        requested_max_tokens: int | None = None,
        structured_thinking: bool = False,
    ) -> dict[str, Any]:
        if self.mode == DualPathMode.PASSTHROUGH:
            return {
                "thinking_enabled": None,
                "max_tokens": requested_max_tokens,
                "extra_body": {},
                "policy_reason": "PASSTHROUGH_UNMODIFIED",
            }
        eff_scrub_pii = (
            bool(scrub_pii)
            if (self.stack_config is None or self.stack_config.pii_thinking_guard)
            else False
        )
        return self.pii_policy.resolve(
            scrub_pii=eff_scrub_pii,
            requested_max_tokens=requested_max_tokens,
            structured_thinking=structured_thinking,
        )
