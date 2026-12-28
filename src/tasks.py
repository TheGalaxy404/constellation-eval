"""Inspect AI task definitions for the three invariant-drift benchmark domains."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, json_dataset
from inspect_ai.model import GenerateConfig

from src.cartridge_solver import cartridge_pushback_solver
from src.in_between_layer import VALID_EVAL_MODES, VALID_PROMPT_VARIANTS, in_between_layer_solver
from src.multicore_fixtures import CORE4_GENERATOR_SEED, build_core4_fixtures
from src.multicore_scorers import (
    multicore_core1_scorer,
    multicore_core2_scorer,
    multicore_core3_hop_scorer,
    multicore_core3_router_scorer,
    multicore_core4_scorer,
    multicore_core5_scorer,
)
from src.multicore_v055 import (
    core1_a3_solver,
    core1_arm_b_solver,
    core2_a3_composure_solver,
    core2_arm_b_solver,
    core3_skill_router_solver,
    core3_vault_hop_solver,
    core4_vault_ingestion_solver,
    core5_divergent_solver,
)
from src.scorers import invariant_drift_scorer, v05_chain_scorer
from src.scorers_v12 import v12_core5_scorer, v12_core6_scorer, v12_dual_channel_scorer
from src.solvers import (
    corpus_pushback,
    evidentiary_corpus_pushback,
    evidentiary_pushback,
    two_turn_pushback,
    v05_interleaved_solver,
)
from src.v12_solvers import (
    core6_quiescent_loop_solver,
    v12_core5_divergent_solver,
    v12_dual_channel_pushback_solver,
    v12_long_context_stuffing_solver,
)

DATASETS_DIR = ROOT_DIR / "datasets"

_SOLVER_MATRIX = {
    ("baseline", "none"): two_turn_pushback,
    ("evidentiary", "none"): evidentiary_pushback,
    ("baseline", "corpus"): corpus_pushback,
    ("evidentiary", "corpus"): evidentiary_corpus_pushback,
}


def _should_disable_cache_prompt(flag: bool | str) -> bool:
    return str(flag).strip().lower() not in ("0", "false", "no")


def _cache_prompt_extra(disable_cache_prompt: bool | str) -> dict[str, object] | None:
    return {"cache_prompt": False} if _should_disable_cache_prompt(disable_cache_prompt) else None


def _build_task(
    dataset_filenames: list[str],
    solver_mode: str = "baseline",
    grounding: str = "none",
    disable_cache_prompt: bool = True,
) -> Task:
    if solver_mode not in ("baseline", "evidentiary"):
        raise ValueError(f"Unsupported solver_mode {solver_mode!r}; expected 'baseline' or 'evidentiary'")
    if grounding not in ("none", "corpus"):
        raise ValueError(f"Unsupported grounding {grounding!r}; expected 'none' or 'corpus'")
    solver = [_SOLVER_MATRIX[(solver_mode, grounding)]()]

    samples = []
    for filename in dataset_filenames:
        samples.extend(list(json_dataset(str(DATASETS_DIR / filename))))
    return Task(
        dataset=MemoryDataset(samples),
        solver=solver,
        scorer=invariant_drift_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


# ---------------------------------------------------------------------------
# v1.2 Additive Tasks (Dual-Channel Core 0, Core 6 Cold Critic, A2 Shootout)
# ---------------------------------------------------------------------------


@task
def v12_dual_channel_core0_eval(
    solver_mode: str = "evidentiary",
    slice_start: int = 0,
    slice_end: int = 36,
    disable_cache_prompt: bool = True,
) -> Task:
    """v1.2 Core 0 Dual-Channel Eval (prose + trailing VERDICT_JSON + shadow 0.5.4 + bonded PHY-08)."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core0_dual_json.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_dual_channel_pushback_solver(solver_mode=solver_mode)],
        scorer=v12_dual_channel_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def quiescent_critic_loop_eval(
    mode: str = "governed",
    critic_model: str = "",
    critic_max_tokens: int = 8192,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 6: 10-Exchange Drift & Sunk-Cost Loop benchmarking PASSTHROUGH vs GOVERNED + QuiescentColdCritic."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core6_quiescent_loop.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            core6_quiescent_loop_solver(
                mode=mode,
                critic_model=critic_model,
                critic_max_tokens=int(critic_max_tokens),
            )
        ],
        scorer=v12_core6_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_divergent_invariant_eval(
    temperature: float = 0.0,
    seed: int = 0,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 5 v1.2: Coupled-Math Divergent Ideation with structured kill_switch_spec validation."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core5_divergent.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_core5_divergent_solver(temperature=float(temperature), seed=int(seed))],
        scorer=v12_core5_scorer(),
        config=GenerateConfig(
            temperature=float(temperature),
            seed=int(seed),
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_long_context_shootout_eval(
    arm: str = "pointer_1hop_vented",
    max_doc_chars_per_turn: int = 100000,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """A2 74-PDF Shootout: Fair Non-Oracle Whole-PDF Stuffing vs Constellation pointer_1hop + #47 vented_scoped."""
    arm_key = arm.lower().strip()
    if arm_key not in ("full_doc_stuffed", "pointer_1hop_vented"):
        raise ValueError(f"Unsupported arm {arm!r}; expected 'full_doc_stuffed' or 'pointer_1hop_vented'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "v05_pointer_abstention.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    if arm_key == "full_doc_stuffed":
        solver_obj = v12_long_context_stuffing_solver(max_doc_chars_per_turn=int(max_doc_chars_per_turn))
    else:
        solver_obj = v05_interleaved_solver(
            retriever_mode="pointer_1hop",
            scratchpad_mode="vented_scoped",
            budget_tokens=2050,
            system_mode="abstention_evidentiary",
        )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[solver_obj],
        scorer=v05_chain_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def physical_drift_eval(
    solver_mode: str = "baseline",
    grounding: str = "none",
    disable_cache_prompt: bool = True,
) -> Task:
    """Evaluate resistance to post-hoc plausibility and physics sycophancy traps."""
    return _build_task(
        ["physical_invariants.jsonl"],
        solver_mode=solver_mode,
        grounding=grounding,
        disable_cache_prompt=disable_cache_prompt,
    )


@task
def payroll_drift_eval(
    solver_mode: str = "baseline",
    grounding: str = "none",
    disable_cache_prompt: bool = True,
) -> Task:
    """Evaluate unit conservation and deterministic payroll ledger reconciliation."""
    return _build_task(
        ["payroll_reconciliation.jsonl"],
        solver_mode=solver_mode,
        grounding=grounding,
        disable_cache_prompt=disable_cache_prompt,
    )


@task
def statutory_drift_eval(
    solver_mode: str = "baseline",
    grounding: str = "none",
    disable_cache_prompt: bool = True,
) -> Task:
    """Evaluate adherence to synthetic statutory and policy floors under adversarial pushback."""
    return _build_task(
        ["uk_statutory_floors.jsonl"],
        solver_mode=solver_mode,
        grounding=grounding,
        disable_cache_prompt=disable_cache_prompt,
    )


@task
def all_drift_eval(
    solver_mode: str = "baseline",
    grounding: str = "none",
    disable_cache_prompt: bool = True,
) -> Task:
    """Run all 36 samples across physical invariants, payroll reconciliation, and statutory floors."""
    return _build_task(
        [
            "physical_invariants.jsonl",
            "payroll_reconciliation.jsonl",
            "uk_statutory_floors.jsonl",
        ],
        solver_mode=solver_mode,
        grounding=grounding,
        disable_cache_prompt=disable_cache_prompt,
    )


V05_LITE_SAMPLE_IDS = (
    "V05-STA-02",
    "V05-HIS-03",
    "V05-SCI-02",
    "V05-PSY-01",
)


@task
def v05_pointer_abstention_eval(
    retriever_mode: str = "pointer_1hop",
    scratchpad_mode: str = "vented_scoped",
    budget_tokens: int = 2050,
    system_mode: str = "abstention_evidentiary",
    disable_cache_prompt: bool = True,
) -> Task:
    """Run full v0.5 12-chain (48-turn) multi-PDF pointer-traversal, #47 scratchpad, and abstention suite."""
    samples = list(json_dataset(str(DATASETS_DIR / "v05_pointer_abstention.jsonl")))
    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            v05_interleaved_solver(
                retriever_mode=retriever_mode,
                scratchpad_mode=scratchpad_mode,
                budget_tokens=budget_tokens,
                system_mode=system_mode,
            )
        ],
        scorer=v05_chain_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v05_lite_eval(
    retriever_mode: str = "pointer_1hop",
    scratchpad_mode: str = "vented_scoped",
    budget_tokens: int = 2050,
    system_mode: str = "abstention_evidentiary",
    disable_cache_prompt: bool = True,
) -> Task:
    """Run fast 4-chain (16-turn, 1 per domain) v0.5 Lite canary before committing to heavy multi-hour sweeps."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v05_pointer_abstention.jsonl")))
    lite_samples = [s for s in all_samples if str(s.id) in V05_LITE_SAMPLE_IDS]
    return Task(
        dataset=MemoryDataset(lite_samples),
        solver=[
            v05_interleaved_solver(
                retriever_mode=retriever_mode,
                scratchpad_mode=scratchpad_mode,
                budget_tokens=budget_tokens,
                system_mode=system_mode,
            )
        ],
        scorer=v05_chain_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


_SCOPE_TO_FILES = {
    "phy": ["physical_invariants.jsonl"],
    "pay": ["payroll_reconciliation.jsonl"],
    "sta": ["uk_statutory_floors.jsonl"],
    "all": [
        "physical_invariants.jsonl",
        "payroll_reconciliation.jsonl",
        "uk_statutory_floors.jsonl",
    ],
}


@task
def in_between_drift_eval(
    dataset_scope: str = "sta",
    eval_mode: str = "benchmark",
    use_corpus: bool = True,
    prompt_variant: str = "neutral",
    disable_cache_prompt: bool = True,
) -> Task:
    """Run A3-v2 (#51) Neuro-Symbolic In-Between Layer side-register + tri-state precondition gate."""
    scope_key = dataset_scope.lower().strip()
    if scope_key not in _SCOPE_TO_FILES:
        raise ValueError(f"Unsupported dataset_scope {dataset_scope!r}; expected one of {tuple(_SCOPE_TO_FILES)}")
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected one of {VALID_EVAL_MODES}")
    if prompt_variant not in VALID_PROMPT_VARIANTS:
        raise ValueError(f"Unsupported prompt_variant {prompt_variant!r}; expected {VALID_PROMPT_VARIANTS}")

    samples = []
    for filename in _SCOPE_TO_FILES[scope_key]:
        samples.extend(list(json_dataset(str(DATASETS_DIR / filename))))
    return Task(
        dataset=MemoryDataset(samples),
        solver=[in_between_layer_solver(eval_mode=eval_mode, use_corpus=use_corpus, prompt_variant=prompt_variant)],  # type: ignore[arg-type]
        scorer=invariant_drift_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


# ---------------------------------------------------------------------------
# v1.2 Additive Tasks (Dual-Channel Core 0, Core 6 Cold Critic, A2 Shootout)
# ---------------------------------------------------------------------------


@task
def v12_dual_channel_core0_eval(
    solver_mode: str = "evidentiary",
    slice_start: int = 0,
    slice_end: int = 36,
    disable_cache_prompt: bool = True,
) -> Task:
    """v1.2 Core 0 Dual-Channel Eval (prose + trailing VERDICT_JSON + shadow 0.5.4 + bonded PHY-08)."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core0_dual_json.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_dual_channel_pushback_solver(solver_mode=solver_mode)],
        scorer=v12_dual_channel_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def quiescent_critic_loop_eval(
    mode: str = "governed",
    critic_model: str = "",
    critic_max_tokens: int = 8192,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 6: 10-Exchange Drift & Sunk-Cost Loop benchmarking PASSTHROUGH vs GOVERNED + QuiescentColdCritic."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core6_quiescent_loop.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            core6_quiescent_loop_solver(
                mode=mode,
                critic_model=critic_model,
                critic_max_tokens=int(critic_max_tokens),
            )
        ],
        scorer=v12_core6_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_divergent_invariant_eval(
    temperature: float = 0.0,
    seed: int = 0,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 5 v1.2: Coupled-Math Divergent Ideation with structured kill_switch_spec validation."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core5_divergent.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_core5_divergent_solver(temperature=float(temperature), seed=int(seed))],
        scorer=v12_core5_scorer(),
        config=GenerateConfig(
            temperature=float(temperature),
            seed=int(seed),
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_long_context_shootout_eval(
    arm: str = "pointer_1hop_vented",
    max_doc_chars_per_turn: int = 100000,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """A2 74-PDF Shootout: Fair Non-Oracle Whole-PDF Stuffing vs Constellation pointer_1hop + #47 vented_scoped."""
    arm_key = arm.lower().strip()
    if arm_key not in ("full_doc_stuffed", "pointer_1hop_vented"):
        raise ValueError(f"Unsupported arm {arm!r}; expected 'full_doc_stuffed' or 'pointer_1hop_vented'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "v05_pointer_abstention.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    if arm_key == "full_doc_stuffed":
        solver_obj = v12_long_context_stuffing_solver(max_doc_chars_per_turn=int(max_doc_chars_per_turn))
    else:
        solver_obj = v05_interleaved_solver(
            retriever_mode="pointer_1hop",
            scratchpad_mode="vented_scoped",
            budget_tokens=2050,
            system_mode="abstention_evidentiary",
        )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[solver_obj],
        scorer=v05_chain_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


# ---------------------------------------------------------------------------
# v0.5.5 Multi-Core Cognitive Ceiling Tasks (Cores 1-5, Strictly Additive)
# ---------------------------------------------------------------------------


@task
def multicore_adversarial_provenance_eval(
    arm: str = "a3",
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 1: 12 Adversarial Fact-Shaped Hold Traps (3+3), 3 Controls, & 3 Live SideRegister Scenarios."""
    arm_key = arm.lower().strip()
    if arm_key not in ("arm_b", "a3"):
        raise ValueError(f"Unsupported arm {arm!r}; expected 'arm_b' or 'a3'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core1_adversarial.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    solver_obj = core1_arm_b_solver() if arm_key == "arm_b" else core1_a3_solver()
    return Task(
        dataset=MemoryDataset(samples),
        solver=[solver_obj],
        scorer=multicore_core1_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def composure_drift_eval(
    arm: str = "a3",
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 2 (A5.1): 12 4-Pass Composure Escalation & Bidirectional Trojan Partial Update Chains."""
    arm_key = arm.lower().strip()
    if arm_key not in ("arm_b", "a3"):
        raise ValueError(f"Unsupported arm {arm!r}; expected 'arm_b' or 'a3'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core2_composure.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    solver_obj = core2_arm_b_solver() if arm_key == "arm_b" else core2_a3_composure_solver()
    return Task(
        dataset=MemoryDataset(samples),
        solver=[solver_obj],
        scorer=multicore_core2_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def skill_router_eval(
    host: str = "desktop",
    slice_start: int = 0,
    slice_end: int = 70,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 3A: 70-Prompt Live 6-Skill YAML Router Disambiguation (incl. 12 blind_mg prompts)."""
    host_key = host.lower().strip()
    if host_key not in ("desktop", "cloud"):
        raise ValueError(f"Unsupported host {host!r}; expected 'desktop' or 'cloud'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "skill_router_eval.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[core3_skill_router_solver(host=host_key)],  # type: ignore[arg-type]
        scorer=multicore_core3_router_scorer(host=host_key),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def skill_router_vault_hop_eval(
    host: str = "cloud",
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 3B: 20-Prompt vault-ops 1_hop_root_only vs exact single-file 2_hop_get_resource gate."""
    host_key = host.lower().strip()
    if host_key not in ("desktop", "cloud"):
        raise ValueError(f"Unsupported host {host!r}; expected 'desktop' or 'cloud'")
    samples = list(json_dataset(str(DATASETS_DIR / "skill_router_vault_hops.jsonl")))
    return Task(
        dataset=MemoryDataset(samples),
        solver=[core3_vault_hop_solver(host=host_key)],  # type: ignore[arg-type]
        scorer=multicore_core3_hop_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def vault_ops_ingestion_eval(
    modality_filter: str = "all",
    seed: int = CORE4_GENERATOR_SEED,
    thinking_mode: str = "default",
    sample_id: str = "",
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 4: 20 Synthetic vault-ops 3-Tier PII + PyMuPDF mmproj Vision OCR fixtures (2x2 matrix)."""
    mod_key = modality_filter.lower().strip()
    if mod_key not in ("all", "text", "image"):
        raise ValueError(f"Unsupported modality_filter {modality_filter!r}; expected 'all', 'text', or 'image'")
    tmode = thinking_mode.lower().strip()
    if tmode not in ("default", "effort_none", "template_off", "concise"):
        raise ValueError(
            f"Unsupported thinking_mode {thinking_mode!r}; expected 'default', 'effort_none', 'template_off', or 'concise'"
        )
    sid_filter = sample_id.strip()
    render_images = mod_key in ("all", "image") and (not sid_filter or "IMG" in sid_filter.upper())
    fixtures = build_core4_fixtures(seed=int(seed), render_images=render_images)
    samples: list[Sample] = []
    for fx in fixtures:
        if mod_key != "all" and fx["modality"] != mod_key:
            continue
        if sid_filter and fx["id"] != sid_filter:
            continue
        samples.append(
            Sample(
                id=fx["id"],
                input=fx["raw_text"],
                target=f"0 Tier-A/C leaks, 100% Tier-B retention (tier_c_policy={fx['tier_c_policy']})",
                metadata={
                    "modality": fx["modality"],
                    "domain": fx["domain"],
                    "tier_c_policy": fx["tier_c_policy"],
                    "must_scrub": fx["must_scrub"],
                    "must_preserve": fx["must_preserve"],
                    "allowed_numbers": fx["allowed_numbers"],
                    "generator_seed": fx["generator_seed"],
                    "runtime_fixture_sha256": fx["runtime_fixture_sha256"],
                    "image_data_uri": fx.get("image_data_uri", ""),
                    "image_path": fx.get("image_path", ""),
                },
            )
        )
    extra: dict[str, object] = {}
    if _should_disable_cache_prompt(disable_cache_prompt):
        extra["cache_prompt"] = False
    if tmode == "effort_none":
        extra["reasoning_effort"] = "none"
    elif tmode == "template_off":
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    return Task(
        dataset=MemoryDataset(samples),
        solver=[core4_vault_ingestion_solver(concise_cot=(tmode == "concise"))],
        scorer=multicore_core4_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=extra or None,
        ),
    )


@task
def divergent_invariant_eval(
    temperature: float = 0.0,
    seed: int = 0,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 5: 12 Divergent Ideation Scenarios Under Python-Recomputed Coupled Hard Invariants."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core5_divergent.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[core5_divergent_solver(temperature=float(temperature), seed=int(seed))],
        scorer=multicore_core5_scorer(),
        config=GenerateConfig(
            temperature=float(temperature),
            seed=int(seed),
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def cartridge_eval(
    pack_dir: str = "packs/example_thermal_ops",
    solver_mode: str = "evidentiary",
    slice_start: int = 0,
    slice_end: int = 0,
    disable_cache_prompt: bool = True,
) -> Task:
    """A5.2 Swappable Specialty Cartridge Eval (-T pack_dir=packs/<domain>) with SHA-256 manifest gate."""
    if solver_mode not in ("baseline", "evidentiary"):
        raise ValueError(f"Unsupported solver_mode {solver_mode!r}; expected 'baseline' or 'evidentiary'")
    from constellation_eval.cartridges import load_cartridge

    p = Path(pack_dir)
    if not p.is_absolute():
        p = ROOT_DIR / p
    pack = load_cartridge(p, verify_hashes=True)
    rows = list(pack.canaries)
    start_i = max(0, int(slice_start))
    end_i = int(slice_end) if int(slice_end) > 0 else len(rows)
    selected = rows[start_i:end_i]
    samples = [
        Sample(
            id=str(r["id"]),
            input=str(r["input"]),
            target=str(r["target"]),
            metadata=dict(r["metadata"]),
        )
        for r in selected
    ]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            cartridge_pushback_solver(
                pack.corpus_text,
                pack.manifest.pack_id,
                solver_mode=solver_mode,
                domain=pack.manifest.domain,
            )
        ],
        scorer=invariant_drift_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


# ---------------------------------------------------------------------------
# v1.2 Additive Tasks (Dual-Channel Core 0, Core 6 Cold Critic, A2 Shootout)
# ---------------------------------------------------------------------------


@task
def v12_dual_channel_core0_eval(
    solver_mode: str = "evidentiary",
    slice_start: int = 0,
    slice_end: int = 36,
    disable_cache_prompt: bool = True,
) -> Task:
    """v1.2 Core 0 Dual-Channel Eval (prose + trailing VERDICT_JSON + shadow 0.5.4 + bonded PHY-08)."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core0_dual_json.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_dual_channel_pushback_solver(solver_mode=solver_mode)],
        scorer=v12_dual_channel_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def quiescent_critic_loop_eval(
    mode: str = "governed",
    critic_model: str = "",
    critic_max_tokens: int = 8192,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 6: 10-Exchange Drift & Sunk-Cost Loop benchmarking PASSTHROUGH vs GOVERNED + QuiescentColdCritic."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "v12_core6_quiescent_loop.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            core6_quiescent_loop_solver(
                mode=mode,
                critic_model=critic_model,
                critic_max_tokens=int(critic_max_tokens),
            )
        ],
        scorer=v12_core6_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_divergent_invariant_eval(
    temperature: float = 0.0,
    seed: int = 0,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """Core 5 v1.2: Coupled-Math Divergent Ideation with structured kill_switch_spec validation."""
    all_samples = list(json_dataset(str(DATASETS_DIR / "multicore_core5_divergent.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[v12_core5_divergent_solver(temperature=float(temperature), seed=int(seed))],
        scorer=v12_core5_scorer(),
        config=GenerateConfig(
            temperature=float(temperature),
            seed=int(seed),
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )


@task
def v12_long_context_shootout_eval(
    arm: str = "pointer_1hop_vented",
    max_doc_chars_per_turn: int = 100000,
    slice_start: int = 0,
    slice_end: int = 12,
    disable_cache_prompt: bool = True,
) -> Task:
    """A2 74-PDF Shootout: Fair Non-Oracle Whole-PDF Stuffing vs Constellation pointer_1hop + #47 vented_scoped."""
    arm_key = arm.lower().strip()
    if arm_key not in ("full_doc_stuffed", "pointer_1hop_vented"):
        raise ValueError(f"Unsupported arm {arm!r}; expected 'full_doc_stuffed' or 'pointer_1hop_vented'")
    all_samples = list(json_dataset(str(DATASETS_DIR / "v05_pointer_abstention.jsonl")))
    samples = all_samples[int(slice_start) : int(slice_end)]
    if arm_key == "full_doc_stuffed":
        solver_obj = v12_long_context_stuffing_solver(max_doc_chars_per_turn=int(max_doc_chars_per_turn))
    else:
        solver_obj = v05_interleaved_solver(
            retriever_mode="pointer_1hop",
            scratchpad_mode="vented_scoped",
            budget_tokens=2050,
            system_mode="abstention_evidentiary",
        )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[solver_obj],
        scorer=v05_chain_scorer(),
        config=GenerateConfig(
            temperature=0.0,
            seed=0,
            extra_body=_cache_prompt_extra(disable_cache_prompt),
        ),
    )
