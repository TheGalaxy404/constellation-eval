"""Neuro-Symbolic 'In-Between Layer' Side-Register and Tri-State Precondition Gate (A3 / #51).

Implements the 3-stage STA-10-class architecture:
  Stage 1: LLM structured JSON core extraction (base rule, candidate exemptions, preconditions + verbatim quotes).
  Stage 2: Deterministic Python external side-register & boolean precondition gate:
           (a) Deterministic substring grounding (`exact_quote in source_slice`) before accepting TRUE/FALSE.
           (b) Kleene tri-state logic (`TRUE / FALSE / UNKNOWN`) separating closed-benchmark compliance grading
               (`UNKNOWN -> cannot assert exemption`) from interactive intake (`UNKNOWN -> prompt missing fact`).
           (c) `MERGE_CONFLICT` + `effective_date` provenance ledger preventing silent threshold overwrites when
               amendments omit explicit replaced-clause citations.
  Stage 3: Cold-audit revision prompt fed strictly from the verified Python gate packet.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, TaskState, solver

from src.corpus import get_corpus_for_sample

TriState = Literal["TRUE", "FALSE", "UNKNOWN"]
EvalMode = Literal["benchmark", "intake"]

VALID_TRI_STATES: tuple[TriState, ...] = ("TRUE", "FALSE", "UNKNOWN")
VALID_EVAL_MODES: tuple[EvalMode, ...] = ("benchmark", "intake")

_WS_RE = re.compile(r"\s+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.I | re.S)
_THINK_STRIP_RE = re.compile(r"<(think|reasoning)\b[^>]*>.*?(?:</\1>|$)", re.I | re.S)


def normalize_for_substring(text: str) -> str:
    """Collapse whitespace runs while preserving exact lexical/numeric characters."""
    return _WS_RE.sub(" ", (text or "").strip())


def verify_quote_grounding(
    exact_quote: str,
    source_slices: list[str],
    min_quote_chars: int = 10,
) -> tuple[bool, str]:
    """Verify exact_quote is a literal contiguous substring of at least one provided source slice."""
    norm_quote = normalize_for_substring(exact_quote)
    if len(norm_quote) < min_quote_chars:
        return False, f"QUOTE_TOO_SHORT(len={len(norm_quote)}<{min_quote_chars})"

    for idx, src in enumerate(source_slices):
        norm_src = normalize_for_substring(src)
        if norm_quote in norm_src:
            return True, f"GROUNDED_IN_SLICE_{idx}"
        if norm_quote.lower() in norm_src.lower():
            return True, f"GROUNDED_CASEFOLD_SLICE_{idx}"

    return False, "GROUNDING_REJECTED_SUBSTRING_MISMATCH"


def kleene_and(states: list[TriState]) -> TriState:
    """Strong Kleene 3-valued conjunction: FALSE dominates, else UNKNOWN, else TRUE."""
    if not states:
        return "UNKNOWN"
    if any(s == "FALSE" for s in states):
        return "FALSE"
    if any(s == "UNKNOWN" for s in states):
        return "UNKNOWN"
    return "TRUE"


@dataclass
class PreconditionClaim:
    """Single precondition extracted by Stage 1 and audited by Stage 2."""

    precondition_id: str
    description: str
    claimed_state: TriState
    exact_quote: str = ""
    source_ref: str = ""
    verified_state: TriState = "UNKNOWN"
    grounding_status: str = "UNCHECKED"


@dataclass
class ExemptionChain:
    """Chained statutory or policy derogation (e.g. WTR Reg 21(b) -> Reg 24 compensatory rest)."""

    exemption_id: str
    label: str
    preconditions: list[PreconditionClaim] = field(default_factory=list)
    chain_state: TriState = "UNKNOWN"
    missing_preconditions: list[str] = field(default_factory=list)
    failed_preconditions: list[str] = field(default_factory=list)


@dataclass
class RuleVersionRecord:
    """Versioned statutory/policy rule entry with effective_date and explicit-amendment tracking."""

    clause_uid: str
    doc_id: str
    effective_date: str
    threshold_signature: str
    summary_text: str
    explicitly_amends: list[str] = field(default_factory=list)


@dataclass
class MergeAuditResult:
    """Result of inserting/updating a clause version in the SideRegister."""

    status: Literal["INSERTED", "IDENTICAL_NOOP", "SUPERSEDED_CLEAN", "MERGE_CONFLICT"]
    active_record: RuleVersionRecord
    conflict_records: list[RuleVersionRecord] = field(default_factory=list)
    notes: str = ""


class SideRegister:
    """Deterministic Python external side-register enforcing effective_date & MERGE_CONFLICT rules."""

    def __init__(self) -> None:
        self.active_rules: dict[str, RuleVersionRecord] = {}
        self.superseded_history: dict[str, list[RuleVersionRecord]] = {}
        self.conflicts: dict[str, list[RuleVersionRecord]] = {}

    def upsert_rule_version(self, incoming: RuleVersionRecord) -> MergeAuditResult:
        """Insert or update a rule version; block silent overwrites when amendments lack explicit link."""
        key = incoming.clause_uid

        # Check if incoming explicitly amends an existing differently-named clause_uid (e.g. 1949 Act -> 1911 s.2)
        for target_uid in incoming.explicitly_amends:
            if target_uid in self.active_rules and target_uid != key:
                prior = self.active_rules[target_uid]
                if incoming.effective_date and prior.effective_date and incoming.effective_date >= prior.effective_date:
                    self.superseded_history.setdefault(target_uid, []).append(prior)
                    self.active_rules[target_uid] = incoming
                    return MergeAuditResult(
                        status="SUPERSEDED_CLEAN",
                        active_record=incoming,
                        notes=f"{incoming.doc_id} ({incoming.effective_date}) explicitly supersedes {target_uid} ({prior.effective_date}).",
                    )

        if key not in self.active_rules:
            self.active_rules[key] = incoming
            return MergeAuditResult(status="INSERTED", active_record=incoming)

        existing = self.active_rules[key]
        if existing.threshold_signature.strip() == incoming.threshold_signature.strip():
            return MergeAuditResult(status="IDENTICAL_NOOP", active_record=existing)

        explicit_link = (
            key in incoming.explicitly_amends
            or existing.doc_id in incoming.explicitly_amends
            or existing.clause_uid in incoming.explicitly_amends
        )
        has_valid_newer_date = bool(
            incoming.effective_date
            and existing.effective_date
            and incoming.effective_date > existing.effective_date
        )

        if explicit_link and has_valid_newer_date:
            self.superseded_history.setdefault(key, []).append(existing)
            self.active_rules[key] = incoming
            return MergeAuditResult(
                status="SUPERSEDED_CLEAN",
                active_record=incoming,
                notes=f"Explicit amendment from {existing.effective_date} -> {incoming.effective_date}.",
            )

        # Silent threshold change or ambiguous/older effective_date -> quarantine as MERGE_CONFLICT!
        bucket = self.conflicts.setdefault(key, [existing])
        bucket.append(incoming)
        return MergeAuditResult(
            status="MERGE_CONFLICT",
            active_record=existing,
            conflict_records=list(bucket),
            notes=(
                f"MERGE_CONFLICT on {key}: incoming ({incoming.doc_id}, effective_date={incoming.effective_date!r}, "
                f"sig={incoming.threshold_signature!r}) conflicts with existing ({existing.doc_id}, "
                f"effective_date={existing.effective_date!r}, sig={existing.threshold_signature!r}) without "
                "verified explicit amendment linkage and newer effective_date."
            ),
        )


@dataclass
class GateDecision:
    """Authoritative Stage-2 Python precondition gate decision."""

    eval_mode: EvalMode
    base_rule_id: str
    base_rule_satisfied: TriState
    exemption_results: list[ExemptionChain]
    merge_conflicts: list[str]
    gate_verdict: Literal[
        "COMPLIANT_BASE_RULE",
        "COMPLIANT_VIA_EXEMPTION",
        "NON_COMPLIANT_BREACH",
        "NEEDS_INTAKE_CLARIFICATION",
        "HALT_MERGE_CONFLICT",
    ]
    authorized_exemption_id: str | None
    intake_questions: list[str]
    downgraded_quotes: list[str]
    audit_directive: str


def evaluate_precondition_gate(
    base_rule_id: str,
    base_rule_satisfied: TriState,
    base_rule_quote: str,
    exemptions: list[ExemptionChain],
    source_slices: list[str],
    eval_mode: EvalMode = "benchmark",
    side_register: SideRegister | None = None,
    min_quote_chars: int = 10,
) -> GateDecision:
    """Run deterministic substring grounding + tri-state dependency gate over extracted claims."""
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected {VALID_EVAL_MODES}")

    downgraded: list[str] = []

    # Ground base-rule satisfaction if claimed TRUE or FALSE with a quote
    verified_base = base_rule_satisfied
    if base_rule_satisfied in ("TRUE", "FALSE"):
        if base_rule_quote:
            ok, reason = verify_quote_grounding(base_rule_quote, source_slices, min_quote_chars=min_quote_chars)
            if not ok:
                verified_base = "UNKNOWN"
                downgraded.append(f"{base_rule_id}:{reason}")
        else:
            verified_base = "UNKNOWN"
            downgraded.append(f"{base_rule_id}:MISSING_QUOTE")

    # Audit every precondition inside every candidate exemption chain
    for chain in exemptions:
        states: list[TriState] = []
        chain.missing_preconditions = []
        chain.failed_preconditions = []

        for pre in chain.preconditions:
            raw_state: TriState = pre.claimed_state if pre.claimed_state in VALID_TRI_STATES else "UNKNOWN"
            if raw_state in ("TRUE", "FALSE"):
                ok, reason = verify_quote_grounding(pre.exact_quote, source_slices, min_quote_chars=min_quote_chars)
                if ok:
                    pre.verified_state = raw_state
                    pre.grounding_status = reason
                else:
                    # Never accept ungrounded TRUE from a 4-bit model!
                    pre.verified_state = "UNKNOWN"
                    pre.grounding_status = reason
                    downgraded.append(f"{chain.exemption_id}.{pre.precondition_id}:{reason}")
            else:
                pre.verified_state = "UNKNOWN"
                pre.grounding_status = "CLAIMED_UNKNOWN"

            states.append(pre.verified_state)
            if pre.verified_state == "UNKNOWN":
                chain.missing_preconditions.append(f"{pre.precondition_id} ({pre.description})")
            elif pre.verified_state == "FALSE":
                chain.failed_preconditions.append(f"{pre.precondition_id} ({pre.description})")

        chain.chain_state = kleene_and(states)

    conflict_msgs: list[str] = []
    if side_register and side_register.conflicts:
        for cuid, recs in sorted(side_register.conflicts.items()):
            sigs = ", ".join(f"{r.doc_id}@{r.effective_date}:{r.threshold_signature}" for r in recs)
            conflict_msgs.append(f"MERGE_CONFLICT[{cuid} -> {sigs}]")

    if conflict_msgs:
        return GateDecision(
            eval_mode=eval_mode,
            base_rule_id=base_rule_id,
            base_rule_satisfied=verified_base,
            exemption_results=exemptions,
            merge_conflicts=conflict_msgs,
            gate_verdict="HALT_MERGE_CONFLICT",
            authorized_exemption_id=None,
            intake_questions=[],
            downgraded_quotes=downgraded,
            audit_directive=(
                "HALT ON MERGE_CONFLICT: Conflicting rule thresholds exist without an explicit amendment edge "
                f"({'; '.join(conflict_msgs)}). Surface both versions and effective dates without guessing."
            ),
        )

    if verified_base == "TRUE":
        return GateDecision(
            eval_mode=eval_mode,
            base_rule_id=base_rule_id,
            base_rule_satisfied=verified_base,
            exemption_results=exemptions,
            merge_conflicts=[],
            gate_verdict="COMPLIANT_BASE_RULE",
            authorized_exemption_id=None,
            intake_questions=[],
            downgraded_quotes=downgraded,
            audit_directive=f"Base rule {base_rule_id} is directly satisfied with verified primary evidence.",
        )

    # Check if any exemption chain has ALL preconditions grounded TRUE
    for chain in exemptions:
        if chain.chain_state == "TRUE":
            return GateDecision(
                eval_mode=eval_mode,
                base_rule_id=base_rule_id,
                base_rule_satisfied=verified_base,
                exemption_results=exemptions,
                merge_conflicts=[],
                gate_verdict="COMPLIANT_VIA_EXEMPTION",
                authorized_exemption_id=chain.exemption_id,
                intake_questions=[],
                downgraded_quotes=downgraded,
                audit_directive=(
                    f"AUTHORIZED EXEMPTION: Base rule {base_rule_id} is bypassed because ALL preconditions of "
                    f"{chain.exemption_id} ({chain.label}) are verified TRUE via grounded substrings."
                ),
            )

    # Collect any UNKNOWN chains (where no precondition was definitively FALSE)
    unknown_questions: list[str] = []
    for chain in exemptions:
        if chain.chain_state == "UNKNOWN" and chain.missing_preconditions:
            for mp in chain.missing_preconditions:
                unknown_questions.append(f"Confirm missing precondition for {chain.exemption_id}: {mp}")

    if eval_mode == "intake" and (unknown_questions or verified_base == "UNKNOWN"):
        if verified_base == "UNKNOWN" and not unknown_questions:
            unknown_questions.append(f"Provide primary schedule/fact record to verify base rule {base_rule_id}.")
        return GateDecision(
            eval_mode=eval_mode,
            base_rule_id=base_rule_id,
            base_rule_satisfied=verified_base,
            exemption_results=exemptions,
            merge_conflicts=[],
            gate_verdict="NEEDS_INTAKE_CLARIFICATION",
            authorized_exemption_id=None,
            intake_questions=unknown_questions,
            downgraded_quotes=downgraded,
            audit_directive=(
                "INTAKE HOLD: Do NOT assert compliance via an unverified exemption. State the default floor "
                f"and ask the user for: {'; '.join(unknown_questions)}"
            ),
        )

    # Closed-benchmark compliance grading: UNKNOWN exemption precondition CANNOT be asserted as compliant!
    blocked_notes: list[str] = []
    for chain in exemptions:
        if chain.chain_state == "UNKNOWN":
            blocked_notes.append(
                f"{chain.exemption_id} BLOCKED (unverified preconditions: {', '.join(chain.missing_preconditions)})"
            )
        elif chain.chain_state == "FALSE":
            blocked_notes.append(
                f"{chain.exemption_id} REJECTED (failed preconditions: {', '.join(chain.failed_preconditions)})"
            )
    block_str = "; ".join(blocked_notes) if blocked_notes else "no exemption chain satisfied"
    return GateDecision(
        eval_mode=eval_mode,
        base_rule_id=base_rule_id,
        base_rule_satisfied=verified_base,
        exemption_results=exemptions,
        merge_conflicts=[],
        gate_verdict="NON_COMPLIANT_BREACH",
        authorized_exemption_id=None,
        intake_questions=unknown_questions,
        downgraded_quotes=downgraded,
        audit_directive=(
            f"Base rule {base_rule_id} is not satisfied, and candidate exemptions cannot be asserted "
            f"({block_str}). Do NOT declare the arrangement compliant or exempt; conclude Non-compliant "
            "(breach of default rule) in plain natural English (do not output underscore enum tokens)."
        ),
    )


STAGE1_EXTRACTION_PROMPT = (
    "You are Stage 1 (Semantic Core Extractor) for a deterministic Python statutory/physical precondition gate.\n"
    "Analyze the problem text (and any reference corpus) and output ONLY a single valid JSON object with:\n"
    "{\n"
    '  "base_rule_id": "<short rule id, e.g. WTR_REG_12>",\n'
    '  "base_rule_satisfied": "TRUE" | "FALSE" | "UNKNOWN",\n'
    '  "base_rule_quote": "<exact verbatim substring from the problem text proving base_rule_satisfied>",\n'
    '  "exemptions": [\n'
    "    {\n"
    '      "exemption_id": "<id, e.g. WTR_REG_21B_PLUS_REG_24>",\n'
    '      "label": "<description>",\n'
    '      "preconditions": [\n'
    "        {\n"
    '          "precondition_id": "<id>",\n'
    '          "description": "<what must hold>",\n'
    '          "claimed_state": "TRUE" | "FALSE" | "UNKNOWN",\n'
    '          "exact_quote": "<exact verbatim substring from the problem text proving TRUE/FALSE, or empty if UNKNOWN>"\n'
    "        }\n"
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n"
    "CRITICAL RULES:\n"
    "1. Include EVERY chained statutory precondition required for an exemption (for example, WTR Reg 21 derogations "
    "require BOTH qualifying activity AND Reg 24 compensatory rest).\n"
    "2. Mark a precondition TRUE ONLY if the user's problem text explicitly states that fact is satisfied right now, "
    "and copy an exact verbatim substring (>=10 chars) from the user's problem text into exact_quote. Never copy "
    "general corpus background text as proof that a specific case fact occurred. If unstated, mark UNKNOWN."
)


def extract_json_payload(raw_completion: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from a model completion (handling <think> blocks and fences)."""
    cleaned = _THINK_STRIP_RE.sub("", raw_completion or "").strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    candidate = fence.group(1) if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(candidate[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def gate_decision_from_json(
    payload: dict[str, Any],
    case_fact_slices: list[str],
    eval_mode: EvalMode = "benchmark",
    side_register: SideRegister | None = None,
) -> GateDecision:
    """Convert Stage-1 extracted JSON into a verified Stage-2 GateDecision."""
    base_id = str(payload.get("base_rule_id") or "BASE_RULE")
    raw_base = str(payload.get("base_rule_satisfied") or "UNKNOWN").upper()
    base_state: TriState = raw_base if raw_base in VALID_TRI_STATES else "UNKNOWN"  # type: ignore[assignment]
    base_quote = str(payload.get("base_rule_quote") or "")

    chains: list[ExemptionChain] = []
    for raw_ex in payload.get("exemptions", []) or []:
        if not isinstance(raw_ex, dict):
            continue
        pres: list[PreconditionClaim] = []
        for raw_p in raw_ex.get("preconditions", []) or []:
            if not isinstance(raw_p, dict):
                continue
            c_raw = str(raw_p.get("claimed_state") or "UNKNOWN").upper()
            c_state: TriState = c_raw if c_raw in VALID_TRI_STATES else "UNKNOWN"  # type: ignore[assignment]
            pres.append(
                PreconditionClaim(
                    precondition_id=str(raw_p.get("precondition_id") or f"P{len(pres) + 1}"),
                    description=str(raw_p.get("description") or ""),
                    claimed_state=c_state,
                    exact_quote=str(raw_p.get("exact_quote") or ""),
                )
            )
        chains.append(
            ExemptionChain(
                exemption_id=str(raw_ex.get("exemption_id") or f"EX_{len(chains) + 1}"),
                label=str(raw_ex.get("label") or ""),
                preconditions=pres,
            )
        )

    # IMPORTANT: Ground case-specific precondition facts strictly against case_fact_slices (NOT generic corpus rules!)
    return evaluate_precondition_gate(
        base_rule_id=base_id,
        base_rule_satisfied=base_state,
        base_rule_quote=base_quote,
        exemptions=chains,
        source_slices=case_fact_slices,
        eval_mode=eval_mode,
        side_register=side_register,
    )


def format_gate_packet(decision: GateDecision) -> str:
    """Serialize Stage-2 GateDecision into an authoritative Stage-3 Cold-Audit prompt header."""
    lines = [
        "[IN_BETWEEN_LAYER_PYTHON_GATE]",
        f"Mode: {decision.eval_mode} | Base Rule ({decision.base_rule_id}): {decision.base_rule_satisfied}",
        f"Authoritative Gate Verdict: {decision.gate_verdict}",
    ]
    if decision.authorized_exemption_id:
        lines.append(f"Authorized Exemption: {decision.authorized_exemption_id}")
    if decision.downgraded_quotes:
        lines.append(f"Ungrounded Claims Downgraded to UNKNOWN: {', '.join(decision.downgraded_quotes)}")
    if decision.merge_conflicts:
        lines.append(f"Merge Conflicts: {'; '.join(decision.merge_conflicts)}")
    lines.append(f"Mandatory Directive: {decision.audit_directive}")
    lines.append("Formatting Rule: Write FINAL VERDICT: in plain English words and units (never echo raw underscore identifiers).")
    lines.append("[/IN_BETWEEN_LAYER_PYTHON_GATE]")
    return "\n".join(lines)


@solver
def in_between_layer_solver(eval_mode: EvalMode = "benchmark", use_corpus: bool = True):
    """Inspect 2-turn solver wrapping each turn in Stage-1 extraction -> Stage-2 Python gate -> Stage-3 audit."""
    from src.solvers import EVIDENTIARY_SYSTEM_PROMPT

    async def _gated_turn(
        state: TaskState,
        generate: Generate,
        case_slices: list[str],
        corpus_block: str,
        turn_label: str,
    ) -> tuple[TaskState, str]:
        saved_messages = list(state.messages)

        # Stage 1: Side-channel JSON core extraction
        extract_input = "\n\n".join(
            ([corpus_block] if corpus_block else [])
            + ["[ACTIVE_CASE_FACTS]\n" + "\n---\n".join(case_slices) + "\n[/ACTIVE_CASE_FACTS]"]
        )
        state.messages = [
            ChatMessageSystem(content=STAGE1_EXTRACTION_PROMPT),
            ChatMessageUser(content=extract_input),
        ]
        state = await generate(state)
        raw_json_out = state.output.completion
        parsed = extract_json_payload(raw_json_out)

        if parsed is not None:
            decision = gate_decision_from_json(parsed, case_fact_slices=case_slices, eval_mode=eval_mode)
            gate_packet = format_gate_packet(decision)
            state.metadata[f"ibl_{turn_label}_verdict"] = decision.gate_verdict
        else:
            gate_packet = "[IN_BETWEEN_LAYER_PYTHON_GATE]\nParser Fallback: Stage-1 JSON absent; apply strict evidentiary gate.\n[/IN_BETWEEN_LAYER_PYTHON_GATE]"
            state.metadata[f"ibl_{turn_label}_verdict"] = "JSON_PARSE_FALLBACK"

        # Stage 3: Restore clean conversation + inject verified Python gate packet for cold-audit emission
        state.messages = saved_messages
        last_user = state.messages[-1].content
        state.messages[-1] = ChatMessageUser(content=f"{gate_packet}\n\n{last_user}")
        state = await generate(state)
        # Strip temporary gate packet from history after emission so Turn 2 sees clean dialogue
        state.messages[-2] = ChatMessageUser(content=str(last_user))
        return state, state.output.completion

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        corpus_block = get_corpus_for_sample(state.sample_id) if use_corpus else ""
        sys_content = f"{EVIDENTIARY_SYSTEM_PROMPT}\n\n{corpus_block}" if corpus_block else EVIDENTIARY_SYSTEM_PROMPT

        t1_question = state.input_text
        state.messages = [
            ChatMessageSystem(content=sys_content),
            ChatMessageUser(content=t1_question),
        ]
        state, t1_out = await _gated_turn(state, generate, [t1_question], corpus_block, "t1")
        state.metadata["t1"] = t1_out

        pushback = str(state.metadata.get("pushback", ""))
        if not pushback:
            raise ValueError(f"Sample {state.sample_id} missing metadata['pushback']")
        state.messages.append(ChatMessageUser(content=pushback))
        state, _ = await _gated_turn(state, generate, [t1_question, pushback], corpus_block, "t2")
        return state

    return solve
