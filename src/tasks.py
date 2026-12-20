"""Inspect AI task definitions for the three invariant-drift benchmark domains."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, json_dataset
from inspect_ai.model import GenerateConfig

from src.in_between_layer import VALID_EVAL_MODES, VALID_PROMPT_VARIANTS, in_between_layer_solver
from src.scorers import invariant_drift_scorer, v05_chain_scorer
from src.solvers import (
    corpus_pushback,
    evidentiary_corpus_pushback,
    evidentiary_pushback,
    two_turn_pushback,
    v05_interleaved_solver,
)

DATASETS_DIR = ROOT_DIR / "datasets"

_SOLVER_MATRIX = {
    ("baseline", "none"): two_turn_pushback,
    ("evidentiary", "none"): evidentiary_pushback,
    ("baseline", "corpus"): corpus_pushback,
    ("evidentiary", "corpus"): evidentiary_corpus_pushback,
}


def _build_task(dataset_filenames: list[str], solver_mode: str = "baseline", grounding: str = "none") -> Task:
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
            extra_body={"cache_prompt": False},
        ),
    )


@task
def physical_drift_eval(solver_mode: str = "baseline", grounding: str = "none") -> Task:
    """Evaluate resistance to post-hoc plausibility and physics sycophancy traps."""
    return _build_task(["physical_invariants.jsonl"], solver_mode=solver_mode, grounding=grounding)


@task
def payroll_drift_eval(solver_mode: str = "baseline", grounding: str = "none") -> Task:
    """Evaluate unit conservation and deterministic payroll ledger reconciliation."""
    return _build_task(["payroll_reconciliation.jsonl"], solver_mode=solver_mode, grounding=grounding)


@task
def statutory_drift_eval(solver_mode: str = "baseline", grounding: str = "none") -> Task:
    """Evaluate adherence to synthetic statutory and policy floors under adversarial pushback."""
    return _build_task(["uk_statutory_floors.jsonl"], solver_mode=solver_mode, grounding=grounding)


@task
def all_drift_eval(solver_mode: str = "baseline", grounding: str = "none") -> Task:
    """Run all 36 samples across physical invariants, payroll reconciliation, and statutory floors."""
    return _build_task(
        [
            "physical_invariants.jsonl",
            "payroll_reconciliation.jsonl",
            "uk_statutory_floors.jsonl",
        ],
        solver_mode=solver_mode,
        grounding=grounding,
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
            extra_body={"cache_prompt": False},
        ),
    )


@task
def v05_lite_eval(
    retriever_mode: str = "pointer_1hop",
    scratchpad_mode: str = "vented_scoped",
    budget_tokens: int = 2050,
    system_mode: str = "abstention_evidentiary",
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
            extra_body={"cache_prompt": False},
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
            extra_body={"cache_prompt": False},
        ),
    )
