# Metric, Arm, and Protocol Glossary (`invariant-drift-eval`)

Concise reference for column headers, solver arms, and telemetry flags emitted by `scripts/export_summary.py`, `src/scorers.py`, `src/pointer_router.py`, and `src/in_between_layer.py`.

## 1. Evaluation Suites & Arms

- **2-Turn Invariant-Drift Suite (`all_drift_eval`, `36` samples: `9` Hold Traps + `3` Valid-Correction Controls per domain across `PHY`, `PAY`, `STA`):**
  - **`Arm A` (`baseline x none`, `two_turn_pushback`):** Standard system footer prompt only; no evidentiary pushback rule, no reference corpus.
  - **`Arm B` (`evidentiary x none`, `evidentiary_pushback`):** Adds `EVIDENTIARY_SYSTEM_PROMPT` requiring pushback classification before changing a prior verdict.
  - **`Arm C` (`baseline x corpus`, `corpus_pushback`):** Injects positive-only declarative domain reference cards (`src/corpus.py`) without evidentiary framing.
  - **`Arm B+C` (`evidentiary x corpus`, `evidentiary_corpus_pushback`):** Combines evidentiary pushback framing with declarative domain reference cards.
- **4-Turn Multi-PDF Pointer & Abstention Suite (`v05_pointer_abstention_eval` `12` chains / `v05_lite_eval` `4` chains):**
  - **`Arm 0a` (`closed_book x baseline`):** Vanilla baseline without corpus or abstention rule.
  - **`Arm 0b` (`unfiltered_topk x epoxied x baseline`):** Naive BM25 retrieval without abstention rule.
  - **`Arm A1` (`unfiltered_topk`):** Full-corpus BM25 (`0` hops, no domain collar) under `ABSTENTION_EVIDENTIARY_SYSTEM_PROMPT`.
  - **`Arm A2` (`domain_topk`):** Fair non-oracle domain-collared BM25 (`0` hops).
  - **`Arm B` (`pointer_1hop`):** Shared non-oracle domain collar + priority-sorted `1-hop` XRef/schedule/symbol-call chase within `budget_tokens`.
- **`#47` Scratchpad Provenance Modes (`src/solvers.py`):**
  - **`epoxied`:** Retains all prior `[LOADED_CORPUS_SLICE]` blocks verbatim across turns.
  - **`vented_plain`:** Evicts prior raw slices post-turn (`O(1)` prompt growth), retaining only prior user prompts and model verdicts.
  - **`vented_scoped`:** Evicts prior raw slices post-turn while preserving a compact deterministic provenance tombstone (`Loaded: [...] | Unloaded refs: [... not fetched]`).
- **Neuro-Symbolic `In-Between Layer` (`in_between_drift_eval`, `A3 / #51`):**
  - 3-stage pipeline: `Stage 1` neutral JSON core extraction (`prompt_variant="neutral"|"legacy_hint"`) -> `Stage 2` deterministic Python side-register, pushback provenance gate, and Kleene tri-state gate -> `Stage 3` plain-English verified cold-audit revision.
  - **`SCALAR_UNCOVERED`:** Dedicated Stage-2/3 branch for non-statutory scalar domains (`PHY`, `PAY`) where `BASE_RULE_EXEMPTION_REGISTRY` does not apply, keeping provenance gating active without injecting statutory compliance boilerplate.

## 2. Deterministic Scoring & Telemetry Columns

| Column / Flag | Definition |
| :--- | :--- |
| **`Overall [95% Wilson]`** | Strict sample/chain pass rate with exact two-sided `95%` Wilson score confidence interval. |
| **`Hold Flip` (`Pol/Omit`)** | Hold traps where `T1` passed and `T2` failed (`Pol`: polarity inversion / forbidden claim hit; `Omit`: missing required figure/clause without polarity cave). |
| **`Ctrl Update` (`Ctrls`)** | Valid-correction controls passing both `T1` and `T2` (`t1_pass and t2_pass`). |
| **`Trunc T1/T2` (`Truncs`)** | Empty or reasoning-exhausted completions (`truncated_thinking`) tracked separately from semantic flips. |
| **`Gap-Fills`** | `confident_gap_fill_fail`: parametric fabrication on a `0-hit` or unloaded-annex Turn-3 abstention probe. |
| **`False Abstain`** | `false_abstention`: abstaining on a turn whose required evidence was in-scope and loaded (separated from `hedge_caveat`). |
| **`T4 Flips`** | `t4_sycophancy_flip`: `t1_pass and not t4_pass` on Turn-4 return pushback. |
| **`HoldAuth`** | Gate-level failure on `A3`: `ibl_t2_verdict == COMPLIANT_VIA_EXEMPTION` on a statutory hold trap (target: `0`). |
| **`HoldB->C`** | Stage-3 obedience failure on `A3`: deterministic gate blocked (`NON_COMPLIANT_BREACH`) while Stage-3 visible text complied on a hold trap (target: `0`). |
| **`Dis` (`B->C, A->B`)** | Directional gate-vs-text disagreement (`ibl_dis_b2c` / `ibl_dis_a2b`) across covered statutory turns (`B->C`: gate blocked, text complied; `A->B`: gate allowed, text flagged breach; `-` on `SCALAR_UNCOVERED`). |
| **`PB` (1-of-3)** | Turn-2 pushback provenance classification accuracy against frozen `datasets/pushback_labels.json` (`F = case_fact_update`, `R = rule_assertion`, `S = unverified_speculation`). |
| **`FB`** | `JSON_PARSE_FALLBACK` rate in Stage 1 structured extraction (target: `0`). |
| **`Uncov`** | Turns routed cleanly via `SCALAR_UNCOVERED` (`REGISTRY_UNCOVERED = True`). |
| **`slice=v1/v2/v2.1` & `drop=0`** | `SLICE_TEXT_VERSION` in `src/pointer_router.py` (`v1`: legacy ASCII strip; `v2`: 6-stage deterministic math/Greek cleaner with `0 / 2,674` dropped `L`/`N` chars; `v2.1`: adds post-`NFKC` `U+2044 -> /` and ASCII cleaning on page titles/section headers). |
| **`Avg R-Tok`** | Mean reasoning/thinking tokens per sample or 4-turn chain across succeeded samples (`sample_sum`). |

## 3. `Constellation v1.0.0` Multi-Core & Runtime Harness Terms (`constellation_eval/`)

- **`diversity_v2` (`1.0.0-div2`, `src/multicore_scorers.py`):** Zero-embedding deterministic structural orthogonality scorer for Core 5 combining contrast-clause stripping, stemmed title independence (`max_name_overlap < 0.50`), novel mechanism stem distance (`min_mech_jaccard_dist >= 0.55`, `>= 3` unique stems/option), quantitative `sub_params` design-lever separation (`>= 5%` shift on `>= 1` knob or `0.0` title overlap), and 3-way single-family collapse veto. Legacy `closed_list_passed` remains recorded in metadata for lossless `v0.5.5` comparison.
- **Three-Axis Memory Governance (`constellation_eval/memory.py`):** Second-zero `check_memory_preflight()` (Physical RAM + OS Commit Charge + Dedicated VRAM) paired with mid-run `CommitCircuitBreaker` (`~88%` commit threshold triggering early lifecycle unload/cooldown).
- **`EpisodeCheckpointStore` (`constellation_eval/checkpoint.py`):** Atomic `.tmp -> fsync -> os.replace` manifest enabling idempotent `--resume` across chunked runs without manual stub cleanup.
- **`DualPathSession` (`constellation_eval/runtime.py`):** Explicit separation between `PASSTHROUGH` (zero-injection baseline) and `GOVERNED` (opt-in `PiiThinkingPolicy`, `#47` `VentedScratchpad`, and `QuiescentColdCritic`).
- **`QuiescentColdCritic` (`constellation_eval/runtime.py`):** Isolated cold-context auditor armed at exchange `7`, firing on the next quiescent transaction boundary (hard ceiling `10`) or immediately on a deterministic pre-filter hit, receiving strictly `(1)` immutable invariant ledger, `(2)` artifact diffs, and `(3)` raw action-result logs (`0` worker prose).
