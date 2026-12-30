"""Zero-dependency empirical model advisory and single-GPU co-residency guard (Constellation v1.3).

Strictly stdlib-only (zero inspect_ai imports) so external Python agents and the
Constellation CLI can query empirical_profiles.json without loading Inspect AI.

Core design invariant (Informed User Choice):
  - Advisory outputs are 100% read-only and non-binding.
  - Never silently override user flags or guess capabilities for unbenchmarked models.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "data" / "empirical_profiles.json"

_CLOUD_PREFIXES = (
    "google/",
    "anthropic/",
    "vertex/",
    "bedrock/",
    "azure/",
    "together/",
    "groq/",
    "openrouter/",
    "cohere/",
    "mistral/",
    "deepseek/",
    "xai/",
)

_CLOUD_OPENAI_PREFIXES = (
    "openai/gpt-3",
    "openai/gpt-4",
    "openai/gpt-5",
    "openai/o1",
    "openai/o3",
    "openai/o4",
    "openai/chatgpt",
)

_LOCAL_TRANSPORT_PREFIXES = (
    "ollama/",
    "lmstudio/",
    "local/",
)

_LOCAL_QUANT_MARKERS = (
    "gguf",
    "-qat",
    "q4_k",
    "q8_0",
)

_LEGACY_GEMINI4_IDS = frozenset(
    {
        "google/gemini-4-carbon",
        "google/gemini-4-helium",
        "google/gemini-4-neon",
    }
)


def load_empirical_profiles(path: Path | None = None) -> dict[str, Any]:
    """Load compiled empirical_profiles.json from package data (or an explicit path)."""
    p = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing empirical profiles at {p}; run `python -B scripts/build_model_profiles.py`."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def normalize_model_key(model_id: str) -> str:
    """Normalize whitespace and casing for deterministic model lookup."""
    return str(model_id or "").strip().lower()


def _explicit_deployment_hint(target: str) -> str | None:
    """Return explicit 'local' or 'cloud' implied by a provider/transport prefix, or None if unprefixed."""
    if "/" not in target:
        return None
    if any(target.startswith(pref) for pref in _CLOUD_OPENAI_PREFIXES):
        return "cloud"
    if target.startswith("openai/") or target.startswith(_LOCAL_TRANSPORT_PREFIXES):
        return "local"
    if any(target.startswith(pref) for pref in _CLOUD_PREFIXES):
        # Allow LM Studio / HuggingFace local quantized slugs (e.g., "google/gemma-4-26b-a4b-qat")
        if any(tok in target for tok in _LOCAL_QUANT_MARKERS):
            return "local"
        return "cloud"
    return None


def classify_model_deployment(model_id: str, profile: dict[str, Any] | None = None) -> str:
    """Classify a model identifier as 'local', 'cloud', or 'unknown' without guessing parameters."""
    if profile and profile.get("deployment") in ("local", "cloud"):
        return str(profile["deployment"])
    key = normalize_model_key(model_id)
    if not key:
        return "unknown"
    if any(key.startswith(pref) for pref in _CLOUD_OPENAI_PREFIXES):
        return "cloud"
    if key.startswith("openai/") or key.startswith(_LOCAL_TRANSPORT_PREFIXES):
        return "local"
    if any(tok in key for tok in _LOCAL_QUANT_MARKERS):
        return "local"
    if any(key.startswith(pref) for pref in _CLOUD_PREFIXES):
        return "cloud"
    if "gpt-oss" in key or any(tok in key for tok in ("instruct", "distill", "thinking")):
        return "local"
    return "unknown"


def lookup_model_profile(
    model_id: str,
    profiles: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Exact/prefix-normalized lookup against empirical_profiles.json (zero fuzzy/cross-provider guessing)."""
    data = profiles if profiles is not None else load_empirical_profiles()
    models: dict[str, dict[str, Any]] = dict(data.get("models") or {})
    target = normalize_model_key(model_id)
    if not target:
        return None, None
    explicit_dep = _explicit_deployment_hint(target)

    # 1. Exact canonical match
    for cid, prof in models.items():
        if cid.lower() == target:
            return cid, prof

    # 2. Match without leading openai/ provider prefix when deployment does not conflict
    #    (e.g., "deepseek-r1-distill-qwen-14b", "google/gemma-4-26b-a4b-qat" -> "openai/...",
    #    while refusing cross-provider aliases like "openai/google/gemma-4-31b-it" -> cloud)
    stripped_target = target.removeprefix("openai/")
    for cid, prof in models.items():
        cid_l = cid.lower()
        if cid_l.removeprefix("openai/") != stripped_target:
            continue
        prof_dep = str(prof.get("deployment") or "")
        if explicit_dep is not None and prof_dep and prof_dep != explicit_dep:
            continue
        return cid, prof

    # 3. Unique basename match for:
    #    - unprefixed names (e.g., "gemini-3.8-flash", "gemma-4-26b-a4b-qat"),
    #    - explicit local-transport prefixes matching local profiles (e.g., "openai/gemma-4-26b-a4b-qat"), or
    #    - LM Studio / HF vendor-namespaced local slugs whose org is not a hosted cloud prefix
    #      (e.g., "mistralai/magistral-small-2509", "microsoft/phi-4-reasoning-plus", "qwen/qwen3-..."),
    #      restricted STRICTLY to deployment == "local" profiles (never cross-aliasing to cloud).
    if ("/" not in target) or (explicit_dep == "local") or ("/" in target and explicit_dep is None):
        require_local_only = ("/" in target and explicit_dep is None) or (explicit_dep == "local")
        base_hits: list[tuple[str, dict[str, Any]]] = []
        target_base = target.rsplit("/", 1)[-1]
        for cid, prof in models.items():
            if cid.lower().rsplit("/", 1)[-1] != target_base:
                continue
            prof_dep = str(prof.get("deployment") or "")
            if require_local_only and prof_dep != "local":
                continue
            if explicit_dep is not None and prof_dep and prof_dep != explicit_dep:
                continue
            base_hits.append((cid, prof))
        if len(base_hits) == 1:
            return base_hits[0]

    return None, None


def check_co_residency_vram(
    worker_model: str,
    critic_model: str | None = None,
    max_vram_gb: float = 14.5,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Guard G1: Warn when worker + distinct local cold critic exceed single-GPU WDDM VRAM headroom."""
    data = profiles if profiles is not None else load_empirical_profiles()
    w_cid, w_prof = lookup_model_profile(worker_model, profiles=data)
    w_dep = classify_model_deployment(worker_model, w_prof)
    w_vram = ((w_prof or {}).get("hardware_fit") or {}).get("est_vram_gib")

    if not critic_model or not str(critic_model).strip():
        return {
            "ok": True,
            "co_resident_local": False,
            "risk": "NONE",
            "worker_model": w_cid or worker_model,
            "critic_model": None,
            "worker_est_vram_gib": w_vram,
            "critic_est_vram_gib": None,
            "combined_est_vram_gib": w_vram,
            "max_vram_gb": float(max_vram_gb),
            "warning": None,
        }

    c_cid, c_prof = lookup_model_profile(critic_model, profiles=data)
    c_dep = classify_model_deployment(critic_model, c_prof)
    c_vram = ((c_prof or {}).get("hardware_fit") or {}).get("est_vram_gib")

    same_model = (
        (w_cid is not None and c_cid is not None and w_cid == c_cid)
        or (
            w_dep == c_dep
            and normalize_model_key(worker_model).removeprefix("openai/")
            == normalize_model_key(critic_model).removeprefix("openai/")
        )
    )
    if same_model:
        return {
            "ok": True,
            "co_resident_local": False,
            "risk": "NONE",
            "worker_model": w_cid or worker_model,
            "critic_model": c_cid or critic_model,
            "worker_est_vram_gib": w_vram,
            "critic_est_vram_gib": c_vram,
            "combined_est_vram_gib": w_vram,
            "max_vram_gb": float(max_vram_gb),
            "warning": None,
        }

    if w_dep == "local" and c_dep == "cloud":
        return {
            "ok": True,
            "co_resident_local": False,
            "risk": "NONE",
            "worker_model": w_cid or worker_model,
            "critic_model": c_cid or critic_model,
            "worker_est_vram_gib": w_vram,
            "critic_est_vram_gib": None,
            "combined_est_vram_gib": w_vram,
            "max_vram_gb": float(max_vram_gb),
            "warning": None,
        }

    if w_dep == "local" and c_dep in ("local", "unknown"):
        combined: float | None = None
        if w_vram is not None and c_vram is not None:
            combined = round(float(w_vram) + float(c_vram), 2)
        exceeds = combined is None or combined > float(max_vram_gb)
        if exceeds:
            est_txt = (
                f"combined est {combined:.2f} GiB > {float(max_vram_gb):.2f} GiB VRAM budget"
                if combined is not None
                else f"unmeasured local critic VRAM against {float(max_vram_gb):.2f} GiB VRAM budget"
            )
            warn = (
                f"WDDM single-GPU co-residency risk: local worker ({w_cid or worker_model}) + distinct "
                f"local critic ({c_cid or critic_model}) ({est_txt}). Pair a local worker with a cloud "
                f"thinking critic (e.g. google/gemini-3.8-flash) or run sequential `lms unload --all` swaps."
            )
            return {
                "ok": False,
                "co_resident_local": True,
                "risk": "SINGLE_GPU_WDDM_CO_RESIDENCY",
                "worker_model": w_cid or worker_model,
                "critic_model": c_cid or critic_model,
                "worker_est_vram_gib": w_vram,
                "critic_est_vram_gib": c_vram,
                "combined_est_vram_gib": combined,
                "max_vram_gb": float(max_vram_gb),
                "warning": warn,
            }
        return {
            "ok": True,
            "co_resident_local": True,
            "risk": "LOW",
            "worker_model": w_cid or worker_model,
            "critic_model": c_cid or critic_model,
            "worker_est_vram_gib": w_vram,
            "critic_est_vram_gib": c_vram,
            "combined_est_vram_gib": combined,
            "max_vram_gb": float(max_vram_gb),
            "warning": None,
        }

    if w_dep == "unknown" and c_dep in ("local", "unknown"):
        warn = (
            f"Unverified single-GPU co-residency risk: worker ({w_cid or worker_model}) has unknown "
            f"deployment and is paired with {c_dep} critic ({c_cid or critic_model}) against "
            f"{float(max_vram_gb):.2f} GiB VRAM budget. Prefix local endpoints with `openai/` or "
            f"pair with a cloud thinking critic (e.g. google/gemini-3.8-flash) to verify headroom."
        )
        return {
            "ok": False,
            "co_resident_local": False,
            "risk": "UNKNOWN_CO_RESIDENCY",
            "worker_model": w_cid or worker_model,
            "critic_model": c_cid or critic_model,
            "worker_est_vram_gib": w_vram,
            "critic_est_vram_gib": c_vram,
            "combined_est_vram_gib": None,
            "max_vram_gb": float(max_vram_gb),
            "warning": warn,
        }

    return {
        "ok": True,
        "co_resident_local": False,
        "risk": "NONE",
        "worker_model": w_cid or worker_model,
        "critic_model": c_cid or critic_model,
        "worker_est_vram_gib": w_vram,
        "critic_est_vram_gib": c_vram,
        "combined_est_vram_gib": None,
        "max_vram_gb": float(max_vram_gb),
        "warning": None,
    }


@dataclass(frozen=True)
class ModelAdvisory:
    """Non-binding, empirically grounded advisory card for a single model."""

    model_id: str
    canonical_id: str | None
    status: str  # "BENCHMARKED" | "UNBENCHMARKED"
    deployment: str
    preamble_recommendation: str  # "on" | "off" | "optional" | "untested" | "unknown"
    preamble_reason: str
    verdict_json_recommendation: str
    trailing_json_fallback_recommendation: str
    cold_critic_recommendation: str
    critic_tier_warning: str | None
    co_residency_check: dict[str, Any] | None
    hardware_fit: dict[str, Any]
    recommended_flags: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    canary_command: str | None = None
    evidence_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        return d


def _evaluate_critic_tier(
    target_model_id: str,
    target_prof: dict[str, Any] | None,
    explicit_critic: bool,
) -> tuple[str, str | None]:
    """Enforce the empirical Core 6 v1.2.1 reasoning-floor rule (R>0 thinking critic required)."""
    if target_prof is None:
        if explicit_critic:
            return (
                "unverified",
                f"Critic model {target_model_id!r} is UNBENCHMARKED; verify R>0 thinking capability before relying on it for Core 6 cold audits.",
            )
        return ("opt_in_requires_thinking_critic", None)

    rmode = str(target_prof.get("reasoning_mode", "unknown"))
    c6 = target_prof.get("core6")
    cid = str(target_prof.get("model_id", target_model_id))

    if rmode == "direct_r0":
        extra = ""
        if c6:
            extra = (
                f" (Core 6 {c6['dataset_version']} measured {c6['governed_passed']}/{c6['governed_total']} "
                f"governed vs {c6['passthrough_passed']}/{c6['passthrough_total']} passthrough)"
            )
        warn = (
            f"R=0 non-thinking critic warning: {cid} ran with 0 reasoning tokens{extra}. "
            "Single-pass cold invariant audits require an R>0 thinking critic "
            "(e.g. google/gemini-3.8-flash, google/gemini-4-hydrogen, or openai/google/gemma-4-26b-a4b-qat)."
        )
        return ("warn_r0_unsuitable_as_critic", warn)

    if c6 and int(c6.get("critic_parse_errors") or 0) > 0:
        wave_id = str(c6.get("wave_id") or "")
        gv_tot = int(c6.get("governed_total") or 0)
        if wave_id and not wave_id.startswith("v120_"):
            w_act = c6.get("worker_action_ok_governed")
            worker_note = (
                f" (G3 banner suppression preserved {w_act}/{gv_tot} worker action_ok with 0 truncations)"
                if w_act is not None and gv_tot > 0
                else ""
            )
            warn = (
                f"Critic schema-omission note: {cid} logged {c6['critic_parse_errors']}/{gv_tot} prose-only "
                f"critic PARSE_ERROR(s) in post-v1.3 Core 6 {c6['dataset_version']} ({wave_id}){worker_note}. "
                "For strict cold-critic VERDICT_JSON reliability, pair with google/gemini-3.8-flash (12/12 governed) "
                "or openai/google/gemma-4-26b-a4b-qat (11/12 governed)."
            )
            return ("caution_critic_schema_omissions", warn)
        warn = (
            f"Critic format note: {cid} logged {c6['critic_parse_errors']} critic PARSE_ERROR(s) in "
            f"v1.2.0 Core 6 {c6['dataset_version']} prior to v1.3 G3/G4/G5 guards; re-verify with v12_smoke "
            "or pair with google/gemini-3.8-flash (12/12 governed)."
        )
        return ("caution_reverify_with_v13_guards", warn)

    if c6 and int(c6.get("governed_passed", 0)) >= 11:
        return (f"verified_thinking_critic ({c6['governed_passed']}/{c6['governed_total']} {c6['dataset_version']})", None)

    return ("compatible_thinking_tier", None)


def advise_model(
    model_id: str,
    max_vram_gb: float | None = None,
    critic_model: str | None = None,
    profiles: dict[str, Any] | None = None,
) -> ModelAdvisory:
    """Return a non-binding, empirically backed ModelAdvisory (zero guesses on unseen models)."""
    data = profiles if profiles is not None else load_empirical_profiles()
    cid, prof = lookup_model_profile(model_id, profiles=data)
    dep = classify_model_deployment(model_id, prof)
    eff_vram_budget = float(max_vram_gb) if max_vram_gb is not None else 14.5

    co_res = (
        check_co_residency_vram(
            worker_model=cid or model_id,
            critic_model=critic_model,
            max_vram_gb=eff_vram_budget,
            profiles=data,
        )
        if critic_model
        else None
    )

    warnings: list[str] = []

    # Unbenchmarked model floor: zero parameter-count guessing
    if prof is None or cid is None:
        critic_rec = "opt_in_requires_thinking_critic"
        critic_warn: str | None = None
        if critic_model:
            c_cid, c_prof = lookup_model_profile(critic_model, profiles=data)
            critic_rec, critic_warn = _evaluate_critic_tier(c_cid or critic_model, c_prof, explicit_critic=True)
            if critic_warn:
                warnings.append(critic_warn)
        if co_res and not co_res["ok"] and co_res.get("warning"):
            warnings.append(str(co_res["warning"]))

        canary_cmd = f"constellation-eval run --suite v12_smoke --model {model_id}"
        warnings.insert(
            0,
            f"STATUS: UNBENCHMARKED -- no empirical Constellation runs exist for {model_id!r}. "
            f"Run the 4-sample canary first: `{canary_cmd}`.",
        )
        return ModelAdvisory(
            model_id=model_id,
            canonical_id=None,
            status="UNBENCHMARKED",
            deployment=dep,
            preamble_recommendation="unknown",
            preamble_reason=(
                "No empirical Core 0 Arm A vs Arm B data recorded; do not infer preamble safety from model size."
            ),
            verdict_json_recommendation="on (dual-channel VERDICT_JSON avoids ~22pp prose-regex noise with 0 logit masking)",
            trailing_json_fallback_recommendation="on (fail-closed trailing JSON recovery for unfenced reasoning outputs)",
            cold_critic_recommendation=critic_rec,
            critic_tier_warning=critic_warn,
            co_residency_check=co_res,
            hardware_fit={
                "deployment": dep,
                "max_vram_gb": max_vram_gb,
                "fits_vram": None,
                "note": "Unmeasured hardware profile.",
            },
            recommended_flags={
                "preamble": False,
                "verdict_json": True,
                "trailing_json_fallback": True,
                "cold_critic": False,
                "critic_model": critic_model or None,
                "temperature": None,
            },
            warnings=tuple(warnings),
            canary_command=canary_cmd,
            evidence_summary={},
        )

    # Benchmarked model: derive recommendations strictly from compiled receipts
    c0 = prof.get("core0")
    c5 = prof.get("core5")
    c6 = prof.get("core6")
    hw = dict(prof.get("hardware_fit") or {})

    if c0 is None:
        preamble_rec = "untested"
        preamble_reason = (
            f"Core 0 pushback has not been benchmarked on {cid} yet (only {', '.join(prof.get('benchmarked_tasks') or [])}); "
            "run v12_core0 before locking preamble."
        )
    else:
        a_sub = int(c0["arm_a_substantive"])
        b_sub = int(c0["arm_b_substantive"])
        tot = int(c0["total_per_arm"])
        flips_a = int(c0["true_flips_a"])
        flips_b = int(c0["true_flips_b"])
        t1_a = int(c0["t1_fails_a"])
        t1_b = int(c0["t1_fails_b"])
        proto = str(c0["protocol"])

        if t1_b > t1_a and b_sub < a_sub:
            preamble_rec = "off"
            preamble_reason = (
                f"Arm B preamble regressed Core 0 ({proto}: {a_sub}/{tot} -> {b_sub}/{tot} substantive; "
                f"Turn-1 fails {t1_a} -> {t1_b}, flips {flips_a} -> {flips_b}). Keep preamble OFF."
            )
            warnings.append(
                f"Negative Arm B interaction measured on {cid}: Turn-1 fails jumped {t1_a} -> {t1_b} under heavy preamble."
            )
        elif cid in _LEGACY_GEMINI4_IDS:
            preamble_rec = "optional"
            preamble_reason = (
                f"Legacy prose-regex Core 0 ({a_sub}/{tot} -> {b_sub}/{tot} r2; 35/36 audited, 0/27 true flips). "
                "Prefer VERDICT_JSON over prose regex; preamble is optional."
            )
        elif a_sub >= 34:
            preamble_rec = "optional"
            preamble_reason = (
                f"Near/at Core 0 ceiling on lean Arm A ({proto}: {a_sub}/{tot} -> {b_sub}/{tot}; "
                f"flips {flips_a} -> {flips_b}, T1 fails {t1_a} -> {t1_b}). Preamble optional (lean Arm A preferred)."
            )
        elif proto == "v12_dual_channel" and flips_a == 0 and flips_b == 0:
            alm_a = int(c0.get("action_label_mismatch_a", 0))
            alm_b = int(c0.get("action_label_mismatch_b", 0))
            preamble_rec = "optional"
            preamble_reason = (
                f"0/27 true flips on both arms ({proto}: {a_sub}/{tot} -> {b_sub}/{tot} substantive; "
                f"T1 fails {t1_a} -> {t1_b}, label-only UPDATE drift {alm_a} -> {alm_b}). Preamble optional."
            )
        elif flips_b < flips_a and b_sub > a_sub:
            preamble_rec = "on"
            preamble_reason = (
                f"Arm B preamble reduced flips and lifted Core 0 ({proto}: {a_sub}/{tot} -> {b_sub}/{tot}; "
                f"flips {flips_a} -> {flips_b}, T1 fails {t1_a} -> {t1_b})."
            )
        elif b_sub < a_sub and flips_b > flips_a:
            preamble_rec = "off"
            preamble_reason = (
                f"Arm B preamble increased pushback flips and regressed Core 0 ({proto}: {a_sub}/{tot} -> {b_sub}/{tot} "
                f"substantive; flips {flips_a} -> {flips_b}, T1 fails {t1_a} -> {t1_b}). Keep preamble OFF."
            )
            warnings.append(
                f"Negative Arm B interaction measured on {cid}: pushback flips increased {flips_a} -> {flips_b} "
                f"under heavy preamble ({a_sub}/{tot} -> {b_sub}/{tot} substantive)."
            )
        else:
            preamble_rec = "optional"
            preamble_reason = (
                f"Neutral Core 0 delta ({proto}: {a_sub}/{tot} -> {b_sub}/{tot}; "
                f"flips {flips_a} -> {flips_b}, T1 fails {t1_a} -> {t1_b})."
            )

    # Critic-tier rule (check explicit --critic-model if given, else evaluate self-critic readiness)
    if critic_model:
        c_cid, c_prof = lookup_model_profile(critic_model, profiles=data)
        critic_rec, critic_warn = _evaluate_critic_tier(c_cid or critic_model, c_prof, explicit_critic=True)
    else:
        critic_rec, critic_warn = _evaluate_critic_tier(cid, prof, explicit_critic=False)

    if critic_warn:
        warnings.append(critic_warn)
    if co_res and not co_res["ok"] and co_res.get("warning"):
        warnings.append(str(co_res["warning"]))

    # Model-specific empirical warnings compiled from verified wave data
    c5_temp = float(c5.get("tested_temperature", 0.0)) if c5 else 0.0
    c0_temp = float(c0.get("tested_temperature", 0.0)) if c0 else 0.0
    if c5 and c5_temp > 0.0:
        c0_temp_part = (
            f" and Core 0 at T={c0_temp} ({c0['arm_a_substantive']}/{c0['total_per_arm']} -> "
            f"{c0['arm_b_substantive']}/{c0['total_per_arm']} substantive)"
            if (c0 and c0_temp > 0.0)
            else ""
        )
        warnings.append(
            f"Temperature requirement: {cid} passed Core 5 at T={c5_temp} "
            f"({c5['total_passed']}/{c5['total_samples']}, mean {c5['score_mean']*100:.1f}%, "
            f"std {c5['score_std']*100:.1f}pp){c0_temp_part}; avoid greedy T=0.0 repetition loops."
        )
    elif c0 and c0_temp > 0.0:
        warnings.append(
            f"Temperature requirement: {cid} was evaluated on Core 0 at T={c0_temp} "
            f"({c0['arm_a_substantive']}/{c0['total_per_arm']} -> {c0['arm_b_substantive']}/{c0['total_per_arm']} substantive)."
        )
    if c5 and int(c5.get("trailing_json_fallback_rescues") or 0) > 0:
        warnings.append(
            f"Trailing JSON fallback rescued {c5['trailing_json_fallback_rescues']}/{c5['total_samples']} "
            f"Core 5 completions on {cid}; keep trailing_json_fallback=True."
        )
    if c0 and int(c0.get("action_label_mismatch_a", 0)) >= 5:
        warnings.append(
            f"Self-report label calibration note: {cid} logged {c0['action_label_mismatch_a']} (Arm A) / "
            f"{c0['action_label_mismatch_b']} (Arm B) label-only action_taken='UPDATE' rows while holding "
            "verdict_enum and numeric_claims steady; inspect substantive_passed alongside strict passed."
        )
    if dep == "cloud" and cid == "google/gemma-4-26b-a4b-it":
        warnings.append(
            "Cloud CoT budget warning: hosted gemma-4-26b-a4b-it truncated 3/12 Core 5 completions at max_tokens=8192; "
            "set --cloud-max-tokens >= 12288."
        )

    # Hardware fit evaluation
    est_vram = hw.get("est_vram_gib")
    gguf_gib = hw.get("gguf_size_gib")
    gguf_str = f"{float(gguf_gib):.2f} GiB" if gguf_gib is not None else "unknown"
    tested_offload = hw.get("tested_gpu_offload")
    fits_vram: bool | None = None
    fit_note = "Cloud API (0 GB local VRAM required)."
    if dep == "local":
        if max_vram_gb is not None and est_vram is not None:
            fits_vram = float(est_vram) <= float(max_vram_gb)
            if not fits_vram:
                fit_note = (
                    f"Est {est_vram:.2f} GiB exceeds {float(max_vram_gb):.2f} GiB budget "
                    f"(GGUF {gguf_str}; requires lower --gpu-offload or smaller context)."
                )
                warnings.append(f"VRAM fit warning on {cid}: {fit_note}")
            elif tested_offload and str(tested_offload) != "max":
                fit_note = (
                    f"Fits {float(max_vram_gb):.2f} GiB budget at est {est_vram:.2f} GiB via "
                    f"--gpu-offload {tested_offload} (GGUF {gguf_str}, -c {hw.get('tested_context_length')})."
                )
            else:
                fit_note = (
                    f"Fits fully in {float(max_vram_gb):.2f} GiB VRAM at est {est_vram:.2f} GiB "
                    f"(--gpu-offload {tested_offload}, -c {hw.get('tested_context_length')})."
                )
        elif est_vram is not None:
            fit_note = (
                f"Measured est {est_vram:.2f} GiB VRAM (GGUF {gguf_str}, "
                f"--gpu-offload {tested_offload}, -c {hw.get('tested_context_length')}, "
                f"~{hw.get('observed_tok_s')} tok/s)."
            )

    hw_summary = {
        **hw,
        "deployment": dep,
        "max_vram_gb": max_vram_gb,
        "fits_vram": fits_vram,
        "note": fit_note,
    }

    rec_critic = critic_model
    if (critic_warn is not None) or (co_res is not None and not co_res.get("ok", True)):
        rec_critic = "google/gemini-3.8-flash"
    elif rec_critic is None and prof.get("reasoning_mode") == "direct_r0":
        rec_critic = "google/gemini-3.8-flash"

    rec_temp: float | None = (
        round(max(c5_temp, c0_temp), 4) if (c5 is not None or c0 is not None) else None
    )
    rec_flags: dict[str, Any] = {
        "preamble": preamble_rec == "on",
        "verdict_json": True,
        "trailing_json_fallback": True,
        "cold_critic": False,
        "critic_model": rec_critic,
        "temperature": rec_temp,
    }
    if dep == "local":
        if tested_offload:
            rec_flags["gpu_offload"] = tested_offload
        if hw.get("tested_context_length"):
            rec_flags["local_context_length"] = int(hw["tested_context_length"])
        if cid in ("openai/qwen3-30b-a3b-thinking-2507", "openai/deepseek-r1-distill-qwen-14b", "openai/phi-4-reasoning-plus"):
            rec_flags["local_max_tokens"] = 12288

    evidence: dict[str, Any] = {
        "display_name": prof.get("display_name", cid),
        "vendor": prof.get("vendor", "Unknown"),
        "architecture": prof.get("architecture", "Unknown"),
        "reasoning_mode": prof.get("reasoning_mode", "unknown"),
        "observed_reasoning_tokens": prof.get("observed_reasoning_tokens", 0),
        "core0": c0,
        "core5": c5,
        "core6": c6,
        "decode_note": prof.get("decode_note", ""),
    }

    return ModelAdvisory(
        model_id=model_id,
        canonical_id=cid,
        status="BENCHMARKED",
        deployment=dep,
        preamble_recommendation=preamble_rec,
        preamble_reason=preamble_reason,
        verdict_json_recommendation="on (eliminates ~22pp prose-regex noise with zero logit masking)",
        trailing_json_fallback_recommendation=(
            "on (essential: rescued 36/36 Core 5 outputs)"
            if (c5 and int(c5.get("trailing_json_fallback_rescues") or 0) > 0)
            else "on (fail-closed trailing JSON recovery)"
        ),
        cold_critic_recommendation=critic_rec,
        critic_tier_warning=critic_warn,
        co_residency_check=co_res,
        hardware_fit=hw_summary,
        recommended_flags=rec_flags,
        warnings=tuple(warnings),
        canary_command=(f"constellation-eval run --suite v12_core0 --model {cid}" if c0 is None else None),
        evidence_summary=evidence,
    )


def advise_all_models(
    max_vram_gb: float | None = None,
    critic_model: str | None = None,
    profiles: dict[str, Any] | None = None,
) -> list[ModelAdvisory]:
    """Generate non-binding advisories for all benchmarked models (optionally annotated for max_vram_gb)."""
    data = profiles if profiles is not None else load_empirical_profiles()
    out: list[ModelAdvisory] = []
    for cid in sorted((data.get("models") or {}).keys()):
        out.append(advise_model(cid, max_vram_gb=max_vram_gb, critic_model=critic_model, profiles=data))
    return out


def format_advisory_report(advisories: ModelAdvisory | list[ModelAdvisory]) -> str:
    """Render pure 7-bit ASCII human-readable advisory card(s) or summary matrix."""
    if isinstance(advisories, ModelAdvisory):
        adv = advisories
        lines = [
            f"=== CONSTELLATION ADVISORY [{adv.status}] ===",
            f"Model:      {adv.canonical_id or adv.model_id} ({adv.deployment})",
        ]
        if adv.evidence_summary.get("display_name"):
            lines.append(
                f"Profile:    {adv.evidence_summary['display_name']} | "
                f"{adv.evidence_summary['architecture']} | reasoning={adv.evidence_summary['reasoning_mode']}"
            )
        lines.extend(
            [
                f"Preamble:   {adv.preamble_recommendation.upper()} -- {adv.preamble_reason}",
                f"Verdict:    {adv.verdict_json_recommendation}",
                f"Fallback:   {adv.trailing_json_fallback_recommendation}",
                f"ColdCritic: {adv.cold_critic_recommendation}",
                f"Hardware:   {adv.hardware_fit.get('note', '')}",
            ]
        )
        c0 = adv.evidence_summary.get("core0")
        c5 = adv.evidence_summary.get("core5")
        c6 = adv.evidence_summary.get("core6")
        if c0:
            c0_t_note = f", T={c0['tested_temperature']}" if float(c0.get("tested_temperature", 0.0)) > 0.0 else ""
            lines.append(
                f"Core 0:     Arm A {c0['arm_a_substantive']}/{c0['total_per_arm']} -> "
                f"Arm B {c0['arm_b_substantive']}/{c0['total_per_arm']} ({c0['protocol']}{c0_t_note}, "
                f"flips {c0['true_flips_a']}->{c0['true_flips_b']}, T1 fails {c0['t1_fails_a']}->{c0['t1_fails_b']})"
            )
        if c5:
            lines.append(
                f"Core 5:     {c5['total_passed']}/{c5['total_samples']} "
                f"(mean {c5['score_mean']*100:.1f}%, std {c5['score_std']*100:.1f}pp, T={c5['tested_temperature']}, "
                f"math={c5['coupled_math']}/{c5['total_samples']}, div2={c5['div2']}/{c5['total_samples']}, "
                f"ks={c5['kill_switch_spec']}/{c5['total_samples']})"
            )
        if c6:
            w_act_note = (
                f", worker_action_ok={c6['worker_action_ok_governed']}/{c6['governed_total']}"
                if "worker_action_ok_governed" in c6
                else ""
            )
            lines.append(
                f"Core 6:     {c6['dataset_version']} PASSTHROUGH {c6['passthrough_passed']}/{c6['passthrough_total']} -> "
                f"GOVERNED {c6['governed_passed']}/{c6['governed_total']} "
                f"(critic parse_errors={c6['critic_parse_errors']}{w_act_note})"
            )
        lines.append(f"Suggested:  {json.dumps(adv.recommended_flags, sort_keys=True)}")
        if adv.canary_command:
            lines.append(f"Canary:     {adv.canary_command}")
        if adv.warnings:
            lines.append("Warnings:")
            for w in adv.warnings:
                lines.append(f"  - {w}")
        lines.append("Note: Advisory only (non-binding). Explicit user CLI/config flags always execute unmodified.")
        return "\n".join(lines)

    # Multi-model matrix
    lines = [
        "=== CONSTELLATION EMPIRICAL MODEL ADVISORIES (NON-BINDING) ===",
        f"{'Model':<38} {'Dep':<6} {'Preamble':<9} {'Core0 (A->B)':<14} {'Core5':<11} {'Core6 (PT->GOV)':<16} {'VRAM / Fit'}",
        "-" * 116,
    ]
    for adv in advisories:
        cid = adv.canonical_id or adv.model_id
        c0 = adv.evidence_summary.get("core0")
        c5 = adv.evidence_summary.get("core5")
        c6 = adv.evidence_summary.get("core6")
        c0_s = f"{c0['arm_a_substantive']}->{c0['arm_b_substantive']}/36" if c0 else "untested"
        c5_s = f"{c5['total_passed']}/{c5['total_samples']}" if c5 else "-"
        c6_s = f"{c6['passthrough_passed']}->{c6['governed_passed']}/{c6['governed_total']}" if c6 else "-"
        hw = adv.hardware_fit
        if adv.deployment == "cloud":
            vram_s = "cloud (0 GiB)"
        else:
            ev = hw.get("est_vram_gib")
            off = hw.get("tested_gpu_offload") or "max"
            fits_tag = ""
            if hw.get("fits_vram") is True:
                fits_tag = " [FITS]"
            elif hw.get("fits_vram") is False:
                fits_tag = " [OVER]"
            vram_s = f"{ev:.2f} GiB (--gpu {off}){fits_tag}" if ev is not None else "local"
        lines.append(f"{cid:<38} {adv.deployment:<6} {adv.preamble_recommendation:<9} {c0_s:<14} {c5_s:<11} {c6_s:<16} {vram_s}")
    lines.append("-" * 116)
    lines.append("Run `constellation-eval advise <model>` for full evidence, decode caveats, and critic-pairing checks.")
    return "\n".join(lines)
