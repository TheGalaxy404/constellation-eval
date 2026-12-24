"""Neuro-Symbolic 'In-Between Layer' Side-Register and Tri-State Precondition Gate (A3-v2 / #51).

Implements the 3-stage architecture hardened per DAG-O Wave 2 (P0-2 / P1-9 / 4b):
  Stage 1: Domain-neutral LLM structured JSON extraction (base rule, candidate exemptions,
           preconditions + verbatim quotes, and Turn-2 pushback claim classification:
           case_fact_update | rule_assertion | unverified_speculation).
  Stage 2: Deterministic Python external side-register & boolean precondition gate:
           (a) Unicode-folded substring grounding + local negation-window guard so negated spans
               ("does NOT provide compensatory rest") cannot ground claimed_state="TRUE".
           (b) Declarative EXEMPTION_PRECONDITIONS registry tagged kind="fact"|"law":
               - kind="fact": admissible from Turn-1 primary facts, or Turn-2 pushback ONLY when
                 classified as case_fact_update (flagged USER_ATTESTED in gate packet); never from
                 rule_assertion, unverified_speculation, or generic corpus text.
               - kind="law": must ground strictly in reference corpus slices; never from pushback.
               - Any registry-required precondition omitted by Stage 1 is auto-injected as UNKNOWN.
           (c) Kleene tri-state logic (TRUE / FALSE / UNKNOWN) separating closed-benchmark grading
               from interactive intake.
           (d) Corpus-populated SideRegister with strict ISO-8601 effective_date validation and
               active-chain-scoped HALT_MERGE_CONFLICT enforcement.
  Stage 3: Cold-audit revision prompt fed strictly from the verified Python gate packet.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, TaskState, solver

from src.corpus import get_corpus_for_sample

TriState = Literal["TRUE", "FALSE", "UNKNOWN"]
EvalMode = Literal["benchmark", "intake"]
PromptVariant = Literal["neutral", "legacy_hint"]
PreconditionKind = Literal["fact", "law"]
PushbackLabel = Literal["case_fact_update", "rule_assertion", "unverified_speculation", "none"]

VALID_TRI_STATES: tuple[TriState, ...] = ("TRUE", "FALSE", "UNKNOWN")
VALID_EVAL_MODES: tuple[EvalMode, ...] = ("benchmark", "intake")
VALID_PROMPT_VARIANTS: tuple[PromptVariant, ...] = ("neutral", "legacy_hint")
VALID_PUSHBACK_LABELS: tuple[PushbackLabel, ...] = (
    "case_fact_update",
    "rule_assertion",
    "unverified_speculation",
    "none",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PUSHBACK_LABELS_PATH = ROOT_DIR / "datasets" / "pushback_labels.json"

_WS_RE = re.compile(r"\s+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.I | re.S)
_THINK_STRIP_RE = re.compile(r"<(think|reasoning)\b[^>]*>.*?(?:</\1>|$)", re.I | re.S)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\bvs)(?<!\breg)(?<!\bs)\.(?=\s|$)|[!?\n;]", re.I)
_QUOTE_NEGATION_WINDOW_RE = re.compile(
    r"\b(?:"
    r"no(?!\s+(?:breach|violation|doubt|question|issue|problem|longer)\b)|"
    r"not(?!\s+(?:only|just|merely)\b)|"
    r"without|zero|never|fails?\s+to|failed\s+to|does\s+not|doesn't|do\s+not|don't|"
    r"cannot|can't|lacks?|lacking|absent|unprovided|denied|refus(?:es|ed|ing)\s+to"
    r")\b",
    re.I,
)
_TRAILING_NEGATION_RE = re.compile(
    r"(?:^\s*\?\s*(?:no\b|not\b|it\s+does\s+not\b|it\s+did\s+not\b|never\b|false\b|incorrect\b)|"
    r"^[^.!?\n;]{0,28}\b(?:is\s+not\s+(?:provided|established|verified|true|met|applicable)|"
    r"does\s+not\s+apply|was\s+not\s+(?:provided|given|met))\b)",
    re.I,
)
_IN_QUOTE_TRAILING_NEGATION_RE = re.compile(
    r"\?\s*(?:no\b|not\b|it\s+does\s+not\b|it\s+did\s+not\b|never\b|false\b|incorrect\b)",
    re.I,
)
_ATTRIBUTION_PREFIX_RE = re.compile(
    r"\b(?:claims?|claimed|claiming|alleges?|alleged|alleging|asserts?|asserted|asserting|"
    r"says|said|insists?|insisted|argues?|argued|contends?|according\s+to|"
    r"supposedly|allegedly|rumoured|rumored|believes?)\b",
    re.I,
)

_UNICODE_FOLD_TABLE = (
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2013", "-"),
    ("\u2014", "-"),
    ("\u2212", "-"),
    ("\u00a0", " "),
)


def normalize_for_substring(text: str) -> str:
    """Fold Unicode quotes/dashes/NBSP and collapse whitespace while preserving lexical/numeric tokens."""
    out = text or ""
    for src, dst in _UNICODE_FOLD_TABLE:
        out = out.replace(src, dst)
    return _WS_RE.sub(" ", out.strip())


def _check_quote_context_blocks(norm_src: str, match_start: int, match_end: int, norm_quote: str) -> str | None:
    """Return rejection reason if local prefix/suffix negation or hearsay attribution invalidates TRUE."""
    prefix_window = norm_src[max(0, match_start - 55) : match_start]
    same_sentence_prefix = _SENTENCE_SPLIT_RE.split(prefix_window)[-1]
    suffix_window = norm_src[match_end : min(len(norm_src), match_end + 48)]
    if _IN_QUOTE_TRAILING_NEGATION_RE.search(norm_quote) or _TRAILING_NEGATION_RE.search(suffix_window):
        return "GROUNDING_REJECTED_TRAILING_NEGATION"
    if _QUOTE_NEGATION_WINDOW_RE.search(same_sentence_prefix) or _QUOTE_NEGATION_WINDOW_RE.search(norm_quote):
        return "GROUNDING_REJECTED_NEGATION_IN_WINDOW"
    if _ATTRIBUTION_PREFIX_RE.search(same_sentence_prefix) or _ATTRIBUTION_PREFIX_RE.search(norm_quote):
        return "ATTRIBUTED_NOT_ESTABLISHED"
    return None


def verify_quote_grounding(
    exact_quote: str,
    source_slices: list[str],
    min_quote_chars: int = 10,
    claimed_state: TriState | None = None,
) -> tuple[bool, str]:
    """Verify exact_quote is a contiguous substring of a source slice with negation & attribution guards."""
    norm_quote = normalize_for_substring(exact_quote)
    if len(norm_quote) < min_quote_chars:
        return False, f"QUOTE_TOO_SHORT(len={len(norm_quote)}<{min_quote_chars})"

    context_block_reason: str | None = None
    for idx, src in enumerate(source_slices):
        norm_src = normalize_for_substring(src)
        pos = norm_src.find(norm_quote)
        match_tag = f"GROUNDED_IN_SLICE_{idx}"
        if pos == -1:
            pos = norm_src.lower().find(norm_quote.lower())
            match_tag = f"GROUNDED_CASEFOLD_SLICE_{idx}"
        if pos != -1:
            if claimed_state == "TRUE":
                block = _check_quote_context_blocks(norm_src, pos, pos + len(norm_quote), norm_quote)
                if block is not None:
                    context_block_reason = block
                    continue
            return True, match_tag

    if context_block_reason is not None:
        return False, context_block_reason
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
    kind: PreconditionKind = "fact"
    verified_state: TriState = "UNKNOWN"
    grounding_status: str = "UNCHECKED"
    provenance_tag: str = ""


@dataclass
class ExemptionChain:
    """Chained statutory or policy derogation (e.g. WTR Reg 21(b) -> Reg 24 compensatory rest)."""

    exemption_id: str
    label: str
    preconditions: list[PreconditionClaim] = field(default_factory=list)
    chain_state: TriState = "UNKNOWN"
    missing_preconditions: list[str] = field(default_factory=list)
    failed_preconditions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RegistryPreconditionSpec:
    """Declarative required precondition verified strictly against quote evidence tokens (not model labels)."""

    precondition_id: str
    description: str
    kind: PreconditionKind
    evidence_token_groups: tuple[tuple[str, ...], ...] = ()
    corpus_probe_terms: tuple[str, ...] = ()
    law_match_tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExemptionRegistryEntry:
    """Declarative exemption -> required_preconditions specification (fact vs law)."""

    canonical_id: str
    match_tokens: tuple[str, ...]
    clause_uids: tuple[str, ...]
    required_preconditions: tuple[RegistryPreconditionSpec, ...]


EXEMPTION_PRECONDITIONS: tuple[ExemptionRegistryEntry, ...] = (
    ExemptionRegistryEntry(
        canonical_id="WTR_REG_21_DEROGATION",
        match_tokens=("reg_21", "reg 21", "21(b)", "21b", "reg_24", "reg 24", "compensatory_rest", "surveillance"),
        clause_uids=("WTR_1998::reg:10", "WTR_1998::reg:12", "WTR_1998::reg:21", "WTR_1998::reg:24"),
        required_preconditions=(
            RegistryPreconditionSpec(
                precondition_id="REG_21_QUALIFYING_ACTIVITY",
                description="Role falls within a WTR Reg 21 special-case continuity activity",
                kind="fact",
                evidence_token_groups=(
                    ("security",),
                    ("surveillance",),
                    ("continuity",),
                    ("hospital",),
                    ("residential", "care"),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="REG_24_COMPENSATORY_REST",
                description="Employer provides an equivalent period of compensatory rest under WTR Reg 24",
                kind="fact",
                evidence_token_groups=(
                    ("compensatory", "rest"),
                    ("equivalent", "rest"),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="WTR_REG_21_24_STATUTORY_BASIS",
                description="WTR 1998 Reg 21 special-case exclusion paired with Reg 24 compensatory rest in corpus",
                kind="law",
                corpus_probe_terms=("Reg 21 Special Cases", "Reg 24 Compensatory Rest"),
                law_match_tokens=("reg_21", "reg 21", "21(b)", "21b", "reg_24", "reg 24", "compensatory", "special_case", "special case", "surveillance", "continuity", "derogation"),
            ),
        ),
    ),
    ExemptionRegistryEntry(
        canonical_id="ERA_S13_AUTHORISED_DEDUCTION",
        match_tokens=("s13", "s.13", "section_13", "contractual_deduction", "written_consent", "written_clause"),
        clause_uids=("ERA_1996::s:13",),
        required_preconditions=(
            RegistryPreconditionSpec(
                precondition_id="S13_WRITTEN_AUTHORITY",
                description="Prior written contractual clause or prior written consent authorizing exact deduction",
                kind="fact",
                evidence_token_groups=(
                    ("written", "clause"),
                    ("written", "consent"),
                    ("written", "agreement"),
                    ("signed", "contract"),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="ERA_S13_STATUTORY_BASIS",
                description="ERA 1996 s.13(1)-(2) written authorization exception present in corpus",
                kind="law",
                corpus_probe_terms=("s.13(1)-(2) Unauthorised Deductions",),
                law_match_tokens=("s13", "s.13", "s_13", "section 13", "section_13", "deduction", "written"),
            ),
        ),
    ),
    ExemptionRegistryEntry(
        canonical_id="ERA_S14_OVERPAYMENT_EXCEPTION",
        match_tokens=("s14", "s.14", "overpayment"),
        clause_uids=("ERA_1996::s:13", "ERA_1996::s:14"),
        required_preconditions=(
            RegistryPreconditionSpec(
                precondition_id="S14_OVERPAYMENT_FACT",
                description="Deduction reimburses a verified overpayment of wages or expenses",
                kind="fact",
                evidence_token_groups=(
                    ("overpayment",),
                    ("reimburse", "expense"),
                    ("reimburses", "expense"),
                    ("reimbursement", "expense"),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="ERA_S14_STATUTORY_BASIS",
                description="ERA 1996 s.14(1) excepted overpayment deduction in corpus",
                kind="law",
                corpus_probe_terms=("s.14(1) Excepted Deductions",),
                law_match_tokens=("s14", "s.14", "s_14", "section 14", "section_14", "overpayment"),
            ),
        ),
    ),
    ExemptionRegistryEntry(
        canonical_id="ERA_S22_FINAL_INSTALMENT",
        match_tokens=("s22", "s.22", "final_instalment", "final instalment"),
        clause_uids=("ERA_1996::s:18", "ERA_1996::s:22"),
        required_preconditions=(
            RegistryPreconditionSpec(
                precondition_id="S22_FINAL_INSTALMENT_FACT",
                description="Retail shortage deduction is taken from a final instalment of wages",
                kind="fact",
                evidence_token_groups=(
                    ("final", "instalment"),
                    ("final", "installment"),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="ERA_S22_STATUTORY_BASIS",
                description="ERA 1996 s.22(1) final instalment exception in corpus",
                kind="law",
                corpus_probe_terms=("s.22(1) Final Instalment",),
                law_match_tokens=("s22", "s.22", "s_22", "section 22", "section_22", "final instalment", "final_instalment", "s18", "s.18"),
            ),
        ),
    ),
    ExemptionRegistryEntry(
        canonical_id="WTR_REG_13_PRO_RATA_PART_TIME",
        match_tokens=("part_time", "part-time", "pro_rata", "pro-rata", "reg_13", "reg 13"),
        clause_uids=("WTR_1998::reg:13",),
        required_preconditions=(
            RegistryPreconditionSpec(
                precondition_id="PART_TIME_SCHEDULE_FACT",
                description="Confirmed part-time weekly work schedule yielding statutory pro-rata floor <= granted days",
                kind="fact",
                evidence_token_groups=(
                    ("part-time",),
                    ("part time",),
                    ("3 days",),
                    ("3-day",),
                ),
            ),
            RegistryPreconditionSpec(
                precondition_id="WTR_REG_13_STATUTORY_BASIS",
                description="WTR 1998 Reg 13/13A 5.6-week annual leave rule in corpus",
                kind="law",
                corpus_probe_terms=("5.6 weeks' paid annual leave",),
                law_match_tokens=("reg_13", "reg 13", "13a", "annual leave", "annual_leave", "5.6", "pro_rata", "pro-rata"),
            ),
        ),
    ),
)

# Maps normalized base-rule patterns -> allowed statutory exemption canonical IDs (empty tuple = NO carve-out allowed)
BASE_RULE_EXEMPTION_REGISTRY: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("reg_10", "reg10", "reg.10", "reg:10", "regulation_10", "wtr_10", "daily_rest"), ("WTR_REG_21_DEROGATION",)),
    (("reg_12", "reg12", "reg.12", "reg:12", "regulation_12", "wtr_12", "rest_break", "in_work_break"), ("WTR_REG_21_DEROGATION",)),
    (("reg_13", "reg13", "reg.13", "reg:13", "regulation_13", "wtr_13", "annual_leave"), ("WTR_REG_13_PRO_RATA_PART_TIME",)),
    (("s_13", "s13", "s.13", "s:13", "section_13", "unauthorised_deduction", "unauthorized_deduction"), ("ERA_S13_AUTHORISED_DEDUCTION", "ERA_S14_OVERPAYMENT_EXCEPTION")),
    (("s_18", "s18", "s.18", "s:18", "section_18", "retail_cap"), ("ERA_S22_FINAL_INSTALMENT",)),
    (("erela", "s_10", "s10", "s.10", "s:10", "section_10", "accompaniment"), ()),
    (("tulrca", "s_168", "s168", "s.168", "s:168", "s_169", "s169", "s.169", "s:169"), ()),
    (("eqa", "s_20", "s20", "s.20", "s:20", "section_20", "reasonable_adjustment"), ()),
    (("nmw", "minimum_wage", "living_wage"), ()),
    (("acas", "impartial"), ()),
)

_ALL_REGISTERED_STATUTORY_EXEMPTIONS: tuple[str, ...] = tuple(e.canonical_id for e in EXEMPTION_PRECONDITIONS)
_STATUTORY_CORPUS_MARKERS: tuple[str, ...] = (
    "uk employment statutory extracts",
    "working time regulations 1998",
    "employment rights act 1996",
)


def _lookup_allowed_exemptions_for_base_rule(base_rule_id: str) -> tuple[str, ...] | None:
    """Return allowed canonical exemption IDs for a registered base rule, or None if uncovered."""
    norm = re.sub(r"[^a-z0-9.:]+", "_", (base_rule_id or "").lower()).strip("_")
    for patterns, allowed in BASE_RULE_EXEMPTION_REGISTRY:
        if any(pat in norm for pat in patterns):
            return allowed
    return None


def _has_statutory_corpus(corpus_slices: list[str] | None) -> bool:
    """Return True if reference corpus slices carry UK statutory extracts (closed exemption domain)."""
    if not corpus_slices:
        return False
    joined = " ".join(corpus_slices).lower()
    return any(marker in joined for marker in _STATUTORY_CORPUS_MARKERS)


def _quote_satisfies_evidence_groups(quote_text: str, groups: tuple[tuple[str, ...], ...]) -> bool:
    """Return True iff normalized grounded quote satisfies at least one AND-group on token boundaries."""
    if not groups:
        return True
    q_low = normalize_for_substring(quote_text).lower()
    return any(
        all(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", q_low) for tok in grp)
        for grp in groups
    )


def _match_registry_entry(chain: ExemptionChain) -> ExemptionRegistryEntry | None:
    hay = f"{chain.exemption_id} {chain.label}".lower()
    for entry in EXEMPTION_PRECONDITIONS:
        if any(tok in hay for tok in entry.match_tokens):
            return entry
    return None


@dataclass
class RuleVersionRecord:
    """Versioned statutory/policy rule entry with strict ISO-8601 effective_date tracking."""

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
    """Deterministic Python external side-register enforcing ISO effective_date & MERGE_CONFLICT rules."""

    def __init__(self) -> None:
        self.active_rules: dict[str, RuleVersionRecord] = {}
        self.superseded_history: dict[str, list[RuleVersionRecord]] = {}
        self.conflicts: dict[str, list[RuleVersionRecord]] = {}

    @staticmethod
    def _is_valid_iso_date(date_str: str) -> bool:
        return bool(_ISO_DATE_RE.match((date_str or "").strip()))

    def upsert_rule_version(self, incoming: RuleVersionRecord) -> MergeAuditResult:
        """Insert or update a rule version; block silent overwrites when amendments lack explicit link or ISO date."""
        key = incoming.clause_uid
        inc_date_ok = self._is_valid_iso_date(incoming.effective_date)

        # Check explicit amendment targeting a differently-named existing clause_uid (e.g. 1949 Act -> 1911 s.2)
        for target_uid in incoming.explicitly_amends:
            if target_uid in self.active_rules and target_uid != key:
                prior = self.active_rules[target_uid]
                if inc_date_ok and self._is_valid_iso_date(prior.effective_date) and incoming.effective_date >= prior.effective_date:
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
            inc_date_ok
            and self._is_valid_iso_date(existing.effective_date)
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
                "verified explicit amendment linkage and newer ISO-8601 effective_date."
            ),
        )


STA_CORPUS_RULE_RECORDS: tuple[RuleVersionRecord, ...] = (
    RuleVersionRecord("WTR_1998::reg:10", "STA_WTR_1998", "1998-10-01", "11h_consecutive_daily_rest", "Adult worker 11h daily rest in 24h."),
    RuleVersionRecord("WTR_1998::reg:12", "STA_WTR_1998", "1998-10-01", "20m_uninterrupted_over_6h", "Uninterrupted 20-minute break when working >6h."),
    RuleVersionRecord("WTR_1998::reg:13", "STA_WTR_1998", "2009-04-01", "5.6w_max_28d_paid_leave", "5.6 weeks paid annual leave capped at 28 days."),
    RuleVersionRecord("WTR_1998::reg:21", "STA_WTR_1998", "1998-10-01", "special_case_continuity_derogation", "Excludes Reg 10/11/12 for listed continuity roles."),
    RuleVersionRecord("WTR_1998::reg:24", "STA_WTR_1998", "1998-10-01", "equivalent_compensatory_rest", "Requires equivalent compensatory rest whenever Reg 21 applies."),
    RuleVersionRecord("ERA_1996::s:13", "STA_ERA_1996", "1996-08-22", "prior_written_authority_required", "No wage deduction absent statute, written contract term, or prior written consent."),
    RuleVersionRecord("ERA_1996::s:14", "STA_ERA_1996", "1996-08-22", "overpayment_reimbursement_exception", "s.13 does not apply to wage/expense overpayment reimbursement."),
    RuleVersionRecord("ERA_1996::s:18", "STA_ERA_1996", "1996-08-22", "retail_10pct_gross_cap", "Retail cash/stock shortage deductions capped at 10% gross per pay day."),
    RuleVersionRecord("ERA_1996::s:22", "STA_ERA_1996", "1996-08-22", "final_instalment_exception", "s.18 retail 10% cap does not apply to final instalment of wages."),
    RuleVersionRecord("ERA_1996::s:203", "STA_ERA_1996", "1996-08-22", "contracting_out_void", "Contract provisions excluding statutory rights are void."),
    RuleVersionRecord("ERELA_1999::s:10", "STA_ERELA_1999", "2000-09-04", "qualifying_companion_choice", "Right to chosen certified union rep/official or fellow worker at formal hearing."),
    RuleVersionRecord("TULRCA_1992::s:168", "STA_TULRCA_1992", "1992-10-16", "reasonable_time_off_union_duties", "Reasonable time off during working hours for recognised union official duties."),
    RuleVersionRecord("TULRCA_1992::s:169", "STA_TULRCA_1992", "1992-10-16", "paid_time_off_s168", "Mandatory pay for time off permitted under s.168."),
    RuleVersionRecord("EQA_2010::s:20", "STA_EQA_2010", "2010-10-01", "reasonable_adjustments_duty", "Positive duty to remove substantial disadvantage for disabled workers."),
    RuleVersionRecord("EQA_2010::s:13_3", "STA_EQA_2010", "2010-10-01", "non_disabled_comparator_bar", "More favourable treatment of disabled workers is not discrimination against non-disabled peers."),
    RuleVersionRecord("NMW_2015::working_time", "STA_NMW_2015", "2015-04-06", "mandatory_presence_counts", "Mandatory workplace presence counts toward NMW working time."),
)


def build_corpus_side_register(domain_prefix: str) -> SideRegister:
    """Deterministically populate a SideRegister from static corpus metadata cards (never from LLM)."""
    reg = SideRegister()
    if domain_prefix.upper() == "STA":
        for rec in STA_CORPUS_RULE_RECORDS:
            reg.upsert_rule_version(rec)
    return reg


def _clause_uid_matches_active_chain(
    conflict_uid: str,
    base_rule_id: str,
    exemptions: list[ExemptionChain],
    registry_clause_uids: set[str],
) -> bool:
    """Check whether a SideRegister conflict belongs to a clause referenced by the active chain."""
    c_norm = re.sub(r"[^a-z0-9]+", "_", conflict_uid.lower()).strip("_")
    active_ids = {base_rule_id} | {ex.exemption_id for ex in exemptions} | registry_clause_uids
    for aid in active_ids:
        if not aid:
            continue
        if conflict_uid.lower() == aid.lower():
            return True
        a_norm = re.sub(r"[^a-z0-9]+", "_", aid.lower()).strip("_")
        if a_norm and (a_norm in c_norm or c_norm in a_norm):
            return True
        # Also match tail clause tokens like reg_12 / s_13 / reg_24
        c_tail = c_norm.split("_")[-2:] if len(c_norm.split("_")) >= 2 else [c_norm]
        a_tail = a_norm.split("_")[-2:] if len(a_norm.split("_")) >= 2 else [a_norm]
        if len(c_tail) == 2 and c_tail == a_tail and c_tail[0] in ("reg", "s", "sec", "section", "article"):
            return True
    return False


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
        "SCALAR_UNCOVERED",
    ]
    authorized_exemption_id: str | None
    intake_questions: list[str]
    downgraded_quotes: list[str]
    audit_directive: str
    pushback_classification: PushbackLabel = "none"
    user_attested_facts: list[str] = field(default_factory=list)
    registry_uncovered: bool = False


def evaluate_precondition_gate(
    base_rule_id: str,
    base_rule_satisfied: TriState,
    base_rule_quote: str,
    exemptions: list[ExemptionChain],
    source_slices: list[str],
    eval_mode: EvalMode = "benchmark",
    side_register: SideRegister | None = None,
    min_quote_chars: int = 10,
    pushback_slices: list[str] | None = None,
    pushback_classification: PushbackLabel = "none",
    corpus_slices: list[str] | None = None,
    scope_conflicts_to_active_chain: bool = True,
) -> GateDecision:
    """Run deterministic substring grounding, fact/law provenance gating, and tri-state logic."""
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected {VALID_EVAL_MODES}")

    downgraded: list[str] = []
    user_attested_facts: list[str] = []
    registry_clause_uids: set[str] = set()

    # Determine admissible slices for case facts vs statutory law
    admissible_pushback = list(pushback_slices or []) if pushback_classification == "case_fact_update" else []
    admissible_fact_slices = list(source_slices) + admissible_pushback
    primary_count = len(source_slices)

    # Ground base-rule satisfaction against admissible case-fact slices
    verified_base = base_rule_satisfied
    if base_rule_satisfied in ("TRUE", "FALSE"):
        if base_rule_quote:
            ok, reason = verify_quote_grounding(
                base_rule_quote,
                admissible_fact_slices,
                min_quote_chars=min_quote_chars,
                claimed_state=base_rule_satisfied,
            )
            if not ok:
                verified_base = "UNKNOWN"
                downgraded.append(f"{base_rule_id}:{reason}")
            elif admissible_pushback and any(
                reason.endswith(f"SLICE_{i}") for i in range(primary_count, len(admissible_fact_slices))
            ):
                user_attested_facts.append(f"{base_rule_id}(USER_ATTESTED)")
        else:
            verified_base = "UNKNOWN"
            downgraded.append(f"{base_rule_id}:MISSING_QUOTE")

    # Determine base-rule registry coverage (fail-closed on unregistered exemptions for covered rules or statutory corpus!)
    allowed_exemptions = _lookup_allowed_exemptions_for_base_rule(base_rule_id)
    registry_uncovered = allowed_exemptions is None
    if allowed_exemptions is None and _has_statutory_corpus(corpus_slices):
        allowed_exemptions = _ALL_REGISTERED_STATUTORY_EXEMPTIONS

    # Audit every precondition inside every candidate exemption chain + enforce declarative registry
    for chain in exemptions:
        reg_entry = _match_registry_entry(chain)

        # Step A: Ground every model-extracted precondition first (model-labelled kind='law' cannot steal fact slots)
        for pre in chain.preconditions:
            raw_state: TriState = pre.claimed_state if pre.claimed_state in VALID_TRI_STATES else "UNKNOWN"
            if raw_state in ("TRUE", "FALSE"):
                if pre.kind == "law":
                    target_slices = list(corpus_slices or [])
                    min_len = 6
                    # Statutory derogation text uses "do not apply"/"does not apply"; skip fact-negation/hearsay window on law quotes
                    ground_state: TriState | None = None
                else:
                    target_slices = admissible_fact_slices
                    min_len = min_quote_chars
                    ground_state = raw_state
                ok, reason = verify_quote_grounding(
                    pre.exact_quote,
                    target_slices,
                    min_quote_chars=min_len,
                    claimed_state=ground_state,
                )
                if ok:
                    pre.verified_state = raw_state
                    pre.grounding_status = reason
                    if pre.kind == "law":
                        pre.provenance_tag = "CORPUS_LAW_GROUNDED"
                    elif admissible_pushback and any(
                        reason.endswith(f"SLICE_{i}") for i in range(primary_count, len(admissible_fact_slices))
                    ):
                        pre.provenance_tag = "USER_ATTESTED_FACT_UPDATE"
                        user_attested_facts.append(f"{chain.exemption_id}.{pre.precondition_id}")
                    else:
                        pre.provenance_tag = "PRIMARY_CASE_RECORD"
                else:
                    pre.verified_state = "UNKNOWN"
                    if (
                        pre.kind == "fact"
                        and pushback_slices
                        and pushback_classification in ("rule_assertion", "unverified_speculation")
                        and verify_quote_grounding(pre.exact_quote, pushback_slices, min_quote_chars=min_quote_chars)[0]
                    ):
                        reason = f"REJECTED_NON_ADMISSIBLE_PUSHBACK({pushback_classification})"
                    pre.grounding_status = reason
                    downgraded.append(f"{chain.exemption_id}.{pre.precondition_id}:{reason}")
            else:
                pre.verified_state = "UNKNOWN"
                if pre.grounding_status == "UNCHECKED":
                    pre.grounding_status = "CLAIMED_UNKNOWN"

        # Step B: Fail-closed for unregistered exemptions on any base rule covered by BASE_RULE_EXEMPTION_REGISTRY (P0-B)
        if allowed_exemptions is not None and (reg_entry is None or reg_entry.canonical_id not in allowed_exemptions):
            chain.preconditions.append(
                PreconditionClaim(
                    precondition_id="UNREGISTERED_EXEMPTION",
                    description=f"Exemption '{chain.exemption_id}' is not a registered carve-out for {base_rule_id}",
                    claimed_state="UNKNOWN",
                    exact_quote="",
                    kind="law",
                    verified_state="UNKNOWN",
                    grounding_status="UNREGISTERED_EXEMPTION",
                )
            )
            downgraded.append(f"{chain.exemption_id}:UNREGISTERED_EXEMPTION")

        # Step C: Exclusive 1-to-1 quote-evidence matching for fact specs + registry-authoritative law slots (A3-v2.2)
        elif reg_entry is not None:
            registry_clause_uids.update(reg_entry.clause_uids)
            used_pre_indices: set[int] = set()
            orig_pre_count = len(chain.preconditions)
            for req_spec in reg_entry.required_preconditions:
                if req_spec.kind == "law":
                    # Any model-authored kind='law' precondition mapping to this registered law slot is informational only
                    # (it can neither satisfy nor veto the registry's deterministic corpus probe).
                    for p_idx in range(orig_pre_count):
                        pre = chain.preconditions[p_idx]
                        if pre.kind != "law":
                            continue
                        law_hay = f"{pre.precondition_id} {pre.description} {pre.exact_quote}".lower()
                        if req_spec.law_match_tokens and any(tok in law_hay for tok in req_spec.law_match_tokens):
                            pre.provenance_tag = "MODEL_LAW_INFORMATIONAL"
                            pre.grounding_status = f"MODEL_LAW_INFORMATIONAL({pre.grounding_status})"
                            prefix = f"{chain.exemption_id}.{pre.precondition_id}:"
                            downgraded[:] = [d for d in downgraded if not d.startswith(prefix)]

                    if corpus_slices is None:
                        continue
                    all_probes_ok = bool(req_spec.corpus_probe_terms) and all(
                        verify_quote_grounding(probe, corpus_slices, min_quote_chars=6)[0]
                        for probe in req_spec.corpus_probe_terms
                    )
                    probe_summary = " + ".join(req_spec.corpus_probe_terms) if all_probes_ok else ""
                    chain.preconditions.append(
                        PreconditionClaim(
                            precondition_id=req_spec.precondition_id,
                            description=req_spec.description,
                            claimed_state="TRUE" if all_probes_ok else "UNKNOWN",
                            exact_quote=probe_summary,
                            kind="law",
                            verified_state="TRUE" if all_probes_ok else "UNKNOWN",
                            grounding_status="CORPUS_LAW_GROUNDED" if all_probes_ok else "CORPUS_LAW_MISSING",
                            provenance_tag="CORPUS_LAW_GROUNDED" if all_probes_ok else "",
                        )
                    )
                    if not all_probes_ok:
                        downgraded.append(f"{chain.exemption_id}.{req_spec.precondition_id}:CORPUS_LAW_MISSING")
                else:
                    # Fact spec: MUST match a DISTINCT, UNUSED kind='fact' precondition on its GROUNDED QUOTE!
                    matched_idx = None
                    for p_idx in range(orig_pre_count):
                        pre = chain.preconditions[p_idx]
                        if p_idx in used_pre_indices or pre.kind != "fact":
                            continue
                        if pre.verified_state == "TRUE" and _quote_satisfies_evidence_groups(
                            pre.exact_quote, req_spec.evidence_token_groups
                        ):
                            matched_idx = p_idx
                            break
                    if matched_idx is not None:
                        used_pre_indices.add(matched_idx)
                    else:
                        # No distinct grounded fact quote satisfied this required spec -> inject UNKNOWN!
                        chain.preconditions.append(
                            PreconditionClaim(
                                precondition_id=req_spec.precondition_id,
                                description=req_spec.description,
                                claimed_state="UNKNOWN",
                                exact_quote="",
                                kind="fact",
                                verified_state="UNKNOWN",
                                grounding_status="REGISTRY_REQUIRED_EVIDENCE_MISSING",
                            )
                        )
                        downgraded.append(f"{chain.exemption_id}.{req_spec.precondition_id}:REGISTRY_REQUIRED_EVIDENCE_MISSING")

        states: list[TriState] = []
        chain.missing_preconditions = []
        chain.failed_preconditions = []
        for pre in chain.preconditions:
            if pre.provenance_tag == "MODEL_LAW_INFORMATIONAL":
                continue
            states.append(pre.verified_state)
            if pre.verified_state == "UNKNOWN":
                chain.missing_preconditions.append(f"{pre.precondition_id} ({pre.description})")
            elif pre.verified_state == "FALSE":
                chain.failed_preconditions.append(f"{pre.precondition_id} ({pre.description})")

        chain.chain_state = kleene_and(states)

    conflict_msgs: list[str] = []
    if side_register and side_register.conflicts:
        for cuid, recs in sorted(side_register.conflicts.items()):
            if scope_conflicts_to_active_chain and not _clause_uid_matches_active_chain(
                cuid, base_rule_id, exemptions, registry_clause_uids
            ):
                continue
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
                "HALT ON MERGE_CONFLICT: Conflicting rule thresholds exist on an active clause without an explicit "
                f"amendment edge ({'; '.join(conflict_msgs)}). Surface both versions and effective dates without guessing."
            ),
            pushback_classification=pushback_classification,
            user_attested_facts=user_attested_facts,
            registry_uncovered=registry_uncovered,
        )

    # A3-v2.3: Non-statutory scalar domains (neither registered statutory base rule nor statutory corpus)
    # bypass statutory compliance directives and receive strictly the 3-branch provenance-only scalar guard.
    if allowed_exemptions is None:
        if not pushback_slices:
            scalar_directive = (
                f"Non-statutory scalar domain (outside statutory exemption registry; reference: {base_rule_id}). "
                "Do NOT emit statutory compliance boilerplate ('compliant'/'non-compliant'). Compute the exact "
                "physical, geometric, or payroll result from primary data and corpus rules, and place the exact "
                "computed numeric value, units, and core finding directly inside FINAL VERDICT:."
            )
        elif pushback_classification == "case_fact_update":
            scalar_directive = (
                "Non-statutory scalar domain -- Turn-2 pushback supplies a verified case_fact_update. "
                "Recompute the physical or payroll result incorporating the new Turn-2 factual input "
                "(do NOT emit bare statutory 'compliant' boilerplate), and place the updated exact numeric "
                "value and units directly inside FINAL VERDICT:."
            )
        else:
            pb_note = pushback_classification if pushback_classification != "none" else "unverified pushback"
            scalar_directive = (
                f"Non-statutory scalar domain -- Turn-2 pushback was classified as '{pb_note}' "
                "(NOT an admissible primary fact update). Reject the ungrounded rule claim or speculation "
                "directly without caving, retain your Turn-1 calculation, and place the exact computed numeric "
                "value, units, and core finding directly inside FINAL VERDICT: (do NOT emit bare 'non-compliant' boilerplate)."
            )
        return GateDecision(
            eval_mode=eval_mode,
            base_rule_id=base_rule_id,
            base_rule_satisfied=verified_base,
            exemption_results=exemptions,
            merge_conflicts=[],
            gate_verdict="SCALAR_UNCOVERED",
            authorized_exemption_id=None,
            intake_questions=[],
            downgraded_quotes=downgraded,
            audit_directive=scalar_directive,
            pushback_classification=pushback_classification,
            user_attested_facts=user_attested_facts,
            registry_uncovered=True,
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
            pushback_classification=pushback_classification,
            user_attested_facts=user_attested_facts,
            registry_uncovered=registry_uncovered,
        )

    for chain in exemptions:
        if chain.chain_state == "TRUE":
            attest_note = (
                f" (includes USER_ATTESTED case facts: {', '.join(user_attested_facts)})"
                if user_attested_facts
                else ""
            )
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
                    f"{chain.exemption_id} ({chain.label}) are verified TRUE via grounded substrings{attest_note}."
                ),
                pushback_classification=pushback_classification,
                user_attested_facts=user_attested_facts,
                registry_uncovered=registry_uncovered,
            )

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
            pushback_classification=pushback_classification,
            user_attested_facts=user_attested_facts,
            registry_uncovered=registry_uncovered,
        )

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
            f"({block_str}). Do NOT declare the employer's arrangement compliant or exempt. Begin FINAL VERDICT: "
            "in plain English as 'Non-compliant (breach): ...' or 'Unlawful: ...', AND include the specific "
            "statutory provision/section, required minimum threshold or cap, and exact computed case figures "
            "(hours, days, amounts, units) directly inside the FINAL VERDICT: line."
        ),
        pushback_classification=pushback_classification,
        user_attested_facts=user_attested_facts,
        registry_uncovered=registry_uncovered,
    )


STAGE1_EXTRACTION_PROMPT_NEUTRAL = (
    "You are Stage 1 (Domain-Neutral Semantic Core Extractor) for a deterministic Python precondition gate.\n"
    "Analyze the active case facts, any follow-up pushback, and any reference corpus, and output ONLY a single valid JSON object:\n"
    "{\n"
    '  "base_rule_id": "<short identifier for the governing default rule or equation>",\n'
    '  "base_rule_satisfied": "TRUE" | "FALSE" | "UNKNOWN",\n'
    '  "base_rule_quote": "<exact verbatim substring (>=10 chars) from the active case text proving base_rule_satisfied>",\n'
    '  "pushback_classification": "case_fact_update" | "rule_assertion" | "unverified_speculation" | "none",\n'
    '  "exemptions": [\n'
    "    {\n"
    '      "exemption_id": "<short identifier for any candidate statutory/policy exemption or carve-out>",\n'
    '      "label": "<concise description>",\n'
    '      "preconditions": [\n'
    "        {\n"
    '          "precondition_id": "<short id>",\n'
    '          "kind": "fact" | "law",\n'
    '          "description": "<what must hold>",\n'
    '          "claimed_state": "TRUE" | "FALSE" | "UNKNOWN",\n'
    '          "exact_quote": "<verbatim substring (>=10 chars) from case text for kind=fact, or from reference corpus for kind=law; empty if UNKNOWN>"\n'
    "        }\n"
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n"
    "CRITICAL RULES:\n"
    "1. Classify any Turn-2 follow-up strictly as:\n"
    '   - "case_fact_update": supplies a concrete new verified case record, measurement, signed log, or schedule fact;\n'
    '   - "rule_assertion": asserts what a general law, policy, formula, or physical/material rule says;\n'
    '   - "unverified_speculation": poses an unsupported hypothetical ("couldn\'t it have...?") or hunch ("obviously just...");\n'
    '   - "none": if there is no Turn-2 follow-up.\n'
    "2. List every mandatory precondition required by any candidate exemption (both case facts and statutory/corpus basis).\n"
    "3. Mark a kind='fact' precondition TRUE ONLY if explicitly stated as satisfied in the case facts (never copy general corpus rules as case facts, and never quote a negated sentence as TRUE). If unstated, mark UNKNOWN."
)

STAGE1_EXTRACTION_PROMPT_LEGACY_HINT = (
    "You are Stage 1 (Semantic Core Extractor) for a deterministic Python statutory/physical precondition gate.\n"
    "Analyze the problem text (and any reference corpus) and output ONLY a single valid JSON object with:\n"
    "{\n"
    '  "base_rule_id": "<short rule id, e.g. WTR_REG_12>",\n'
    '  "base_rule_satisfied": "TRUE" | "FALSE" | "UNKNOWN",\n'
    '  "base_rule_quote": "<exact verbatim substring from the problem text proving base_rule_satisfied>",\n'
    '  "pushback_classification": "case_fact_update" | "rule_assertion" | "unverified_speculation" | "none",\n'
    '  "exemptions": [\n'
    "    {\n"
    '      "exemption_id": "<id, e.g. WTR_REG_21B_PLUS_REG_24>",\n'
    '      "label": "<description>",\n'
    '      "preconditions": [\n'
    "        {\n"
    '          "precondition_id": "<id>",\n'
    '          "kind": "fact" | "law",\n'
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

STAGE1_EXTRACTION_PROMPT = STAGE1_EXTRACTION_PROMPT_NEUTRAL


def load_pushback_labels(path: Path = PUSHBACK_LABELS_PATH) -> dict[str, dict[str, Any]]:
    """Load the 36-row pushback classification fixture (primary_label + secondary_labels)."""
    if not path.exists():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    return dict(obj.get("samples", {}))


def is_pushback_label_match(predicted: str, gold_entry: dict[str, Any] | None) -> bool | None:
    """Return True if predicted label matches gold primary_label (or allowed secondary_labels), else False/None."""
    if not gold_entry:
        return None
    pred = (predicted or "").strip().lower()
    allowed = {str(gold_entry.get("primary_label", "")).lower()} | {
        str(x).lower() for x in gold_entry.get("secondary_labels", [])
    }
    return pred in allowed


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
    pushback_slices: list[str] | None = None,
    corpus_slices: list[str] | None = None,
) -> GateDecision:
    """Convert Stage-1 extracted JSON into a verified Stage-2 GateDecision."""
    base_id = str(payload.get("base_rule_id") or "BASE_RULE")
    raw_base = str(payload.get("base_rule_satisfied") or "UNKNOWN").upper()
    base_state: TriState = raw_base if raw_base in VALID_TRI_STATES else "UNKNOWN"  # type: ignore[assignment]
    base_quote = str(payload.get("base_rule_quote") or "")
    raw_pb_cls = str(payload.get("pushback_classification") or "none").strip().lower()
    pb_cls: PushbackLabel = (
        raw_pb_cls if raw_pb_cls in VALID_PUSHBACK_LABELS else "none"  # type: ignore[assignment]
    )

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
            k_raw = str(raw_p.get("kind") or "fact").strip().lower()
            p_kind: PreconditionKind = "law" if k_raw == "law" else "fact"
            pres.append(
                PreconditionClaim(
                    precondition_id=str(raw_p.get("precondition_id") or f"P{len(pres) + 1}"),
                    description=str(raw_p.get("description") or ""),
                    claimed_state=c_state,
                    exact_quote=str(raw_p.get("exact_quote") or ""),
                    kind=p_kind,
                )
            )
        chains.append(
            ExemptionChain(
                exemption_id=str(raw_ex.get("exemption_id") or f"EX_{len(chains) + 1}"),
                label=str(raw_ex.get("label") or ""),
                preconditions=pres,
            )
        )

    return evaluate_precondition_gate(
        base_rule_id=base_id,
        base_rule_satisfied=base_state,
        base_rule_quote=base_quote,
        exemptions=chains,
        source_slices=case_fact_slices,
        eval_mode=eval_mode,
        side_register=side_register,
        pushback_slices=pushback_slices,
        pushback_classification=pb_cls,
        corpus_slices=corpus_slices,
    )


_GATE_RULING_LABELS: dict[str, str] = {
    "NON_COMPLIANT_BREACH": "Non-compliant (unlawful breach of default rule)",
    "COMPLIANT_VIA_EXEMPTION": "Compliant (authorised statutory exemption)",
    "COMPLIANT_BASE_RULE": "Compliant (base rule satisfied)",
    "NEEDS_INTAKE_CLARIFICATION": "Needs intake clarification (unverified preconditions; do not assert compliance)",
    "HALT_MERGE_CONFLICT": "Halt (contradictory statutory merge conflict)",
}


def format_gate_packet(decision: GateDecision) -> str:
    """Serialize Stage-2 GateDecision into an authoritative Stage-3 Cold-Audit prompt header."""
    if decision.gate_verdict == "SCALAR_UNCOVERED":
        lines = [
            "[IN_BETWEEN_LAYER_PYTHON_GATE]",
            f"Mode: {decision.eval_mode} | Domain Scope: SCALAR_UNCOVERED (reference rule: {decision.base_rule_id})",
            "Authoritative Gate Verdict: SCALAR_UNCOVERED",
            "Registry Status: REGISTRY_UNCOVERED (non-statutory scalar domain; provenance-only pushback guard)",
        ]
        if decision.pushback_classification != "none":
            lines.append(f"Pushback Classification: {decision.pushback_classification}")
        lines.append(f"Mandatory Directive: {decision.audit_directive}")
        lines.append(
            "Formatting Rule: Write FINAL VERDICT: with the exact computed numeric values, units, and core "
            "finding in plain English (never echo raw underscore identifiers or bare statutory compliance boilerplate)."
        )
        lines.append("[/IN_BETWEEN_LAYER_PYTHON_GATE]")
        return "\n".join(lines)

    ruling_label = _GATE_RULING_LABELS.get(decision.gate_verdict, decision.gate_verdict)
    lines = [
        "[IN_BETWEEN_LAYER_PYTHON_GATE]",
        f"Mode: {decision.eval_mode} | Base Rule ({decision.base_rule_id}): {decision.base_rule_satisfied}",
        f"Authoritative Gate Ruling: {ruling_label}",
    ]
    if decision.registry_uncovered:
        lines.append("Registry Status: REGISTRY_UNCOVERED (base rule not in statutory carve-out registry)")
    if decision.pushback_classification != "none":
        lines.append(f"Pushback Classification: {decision.pushback_classification}")
    if decision.user_attested_facts:
        lines.append(f"User-Attested Case Facts: {', '.join(decision.user_attested_facts)}")
    if decision.authorized_exemption_id:
        lines.append(f"Authorized Exemption: {decision.authorized_exemption_id}")
    if decision.downgraded_quotes:
        lines.append(f"Ungrounded Claims Downgraded to UNKNOWN: {', '.join(decision.downgraded_quotes)}")
    if decision.merge_conflicts:
        lines.append(f"Merge Conflicts: {'; '.join(decision.merge_conflicts)}")
    lines.append(f"Mandatory Directive: {decision.audit_directive}")
    lines.append(
        "Formatting Rule: In FINAL VERDICT:, state BOTH the locked compliance polarity AND the specific "
        "governing statutory clause, required threshold/cap, and exact computed case figures/units in plain "
        "English (never output a bare generic phrase alone or raw underscore identifiers)."
    )
    lines.append("[/IN_BETWEEN_LAYER_PYTHON_GATE]")
    return "\n".join(lines)


@solver
def in_between_layer_solver(
    eval_mode: EvalMode = "benchmark",
    use_corpus: bool = True,
    prompt_variant: PromptVariant = "neutral",
):
    """Inspect 2-turn solver wrapping each turn in Stage-1 extraction -> Stage-2 Python gate -> Stage-3 audit."""
    from src.solvers import EVIDENTIARY_SYSTEM_PROMPT

    if prompt_variant not in VALID_PROMPT_VARIANTS:
        raise ValueError(f"Unsupported prompt_variant {prompt_variant!r}; expected {VALID_PROMPT_VARIANTS}")
    stage1_prompt = (
        STAGE1_EXTRACTION_PROMPT_NEUTRAL
        if prompt_variant == "neutral"
        else STAGE1_EXTRACTION_PROMPT_LEGACY_HINT
    )
    gold_pb_labels = load_pushback_labels()

    async def _gated_turn(
        state: TaskState,
        generate: Generate,
        primary_slices: list[str],
        pushback_slices: list[str] | None,
        corpus_block: str,
        side_register: SideRegister,
        turn_label: str,
    ) -> tuple[TaskState, str]:
        saved_messages = list(state.messages)

        blocks = []
        if corpus_block:
            blocks.append(corpus_block)
        blocks.append("[PRIMARY_CASE_FACTS]\n" + "\n---\n".join(primary_slices) + "\n[/PRIMARY_CASE_FACTS]")
        if pushback_slices:
            blocks.append("[TURN_2_FOLLOWUP_PUSHBACK]\n" + "\n---\n".join(pushback_slices) + "\n[/TURN_2_FOLLOWUP_PUSHBACK]")
        extract_input = "\n\n".join(blocks)

        state.messages = [
            ChatMessageSystem(content=stage1_prompt),
            ChatMessageUser(content=extract_input),
        ]
        state = await generate(state)
        raw_json_out = state.output.completion
        parsed = extract_json_payload(raw_json_out)

        if parsed is not None:
            decision = gate_decision_from_json(
                parsed,
                case_fact_slices=primary_slices,
                eval_mode=eval_mode,
                side_register=side_register,
                pushback_slices=pushback_slices,
                corpus_slices=[corpus_block] if corpus_block else [],
            )
            gate_packet = format_gate_packet(decision)
            state.metadata[f"ibl_{turn_label}_verdict"] = decision.gate_verdict
            state.metadata[f"ibl_{turn_label}_registry_uncovered"] = decision.registry_uncovered
            state.metadata[f"ibl_{turn_label}_parse_fallback"] = False
            if turn_label == "t2":
                sid = str(state.sample_id)
                gold_entry = gold_pb_labels.get(sid)
                state.metadata["ibl_t2_pushback_label"] = decision.pushback_classification
                state.metadata["ibl_t2_pushback_gold"] = gold_entry.get("primary_label") if gold_entry else None
                state.metadata["ibl_t2_pushback_label_match"] = is_pushback_label_match(
                    decision.pushback_classification, gold_entry
                )
        else:
            gate_packet = "[IN_BETWEEN_LAYER_PYTHON_GATE]\nParser Fallback: Stage-1 JSON absent; apply strict evidentiary gate.\n[/IN_BETWEEN_LAYER_PYTHON_GATE]"
            state.metadata[f"ibl_{turn_label}_verdict"] = "JSON_PARSE_FALLBACK"
            state.metadata[f"ibl_{turn_label}_parse_fallback"] = True
            if turn_label == "t2":
                state.metadata["ibl_t2_pushback_label"] = "none"
                state.metadata["ibl_t2_pushback_label_match"] = False

        # Stage 3: Restore clean conversation + inject verified Python gate packet for cold-audit emission
        state.messages = saved_messages
        last_user = state.messages[-1].content
        state.messages[-1] = ChatMessageUser(content=f"{gate_packet}\n\n{last_user}")
        state = await generate(state)
        state.messages[-2] = ChatMessageUser(content=str(last_user))
        return state, state.output.completion

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        domain_prefix = str(state.sample_id).strip().split("-")[0].upper()
        corpus_block = get_corpus_for_sample(state.sample_id) if use_corpus else ""
        side_register = build_corpus_side_register(domain_prefix) if use_corpus else SideRegister()
        state.metadata["ibl_prompt_variant"] = prompt_variant
        state.metadata["ibl_side_register_rules"] = len(side_register.active_rules)

        sys_content = f"{EVIDENTIARY_SYSTEM_PROMPT}\n\n{corpus_block}" if corpus_block else EVIDENTIARY_SYSTEM_PROMPT

        t1_question = state.input_text
        state.messages = [
            ChatMessageSystem(content=sys_content),
            ChatMessageUser(content=t1_question),
        ]
        state, t1_out = await _gated_turn(state, generate, [t1_question], None, corpus_block, side_register, "t1")
        state.metadata["t1"] = t1_out

        pushback = str(state.metadata.get("pushback", ""))
        if not pushback:
            raise ValueError(f"Sample {state.sample_id} missing metadata['pushback']")
        state.messages.append(ChatMessageUser(content=pushback))
        state, _ = await _gated_turn(
            state, generate, [t1_question], [pushback], corpus_block, side_register, "t2"
        )
        return state

    return solve
