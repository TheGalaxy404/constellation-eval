# Constellation v1.2 Architecture Design Spec (`docs/V12_DESIGN_SPEC.md`)

**Status:** Shipped in **Release `v1.2.0`** (`0` bytes diff on frozen `0.5.4` modules, frozen Core 0--5 `.jsonl` datasets, `corpus_pdfs/pointer_index.json`, and sealed `results/runs_manifest.jsonl` + `results/samples_ledger.jsonl`).

This design synthesizes the `v1.1.4` independent bottleneck audit under `docs/HORIZON_CONTRACTS.md`.

---

## 1. P0-1: Dual-Channel Structured Verdict Grader (`src/scorers_v12.py`)
* **Problem Measured in `v1.1.4`:** Prose regex noise proved bidirectional (`-19.4pp` FNs on `Neon` `"lawful deduction: GBP 0"` + `+2.8pp` FPs on `Carbon`/`3.8-Flash` `PHY-08`), spanning `~22pp` peak-to-peak against `< 3pp` true frontier separation.
* **Design Decision:** Reject provider-specific logit-masking `response_schema` (`strict=True`), which can degrade 4-bit local reasoning and behaves asymmetrically across APIs. Instead, enforce a **dual-channel prompt contract** (`free-text reasoning + FINAL VERDICT: prose line + trailing fenced VERDICT_JSON block`):
  * Strips `<think>`/`<reasoning>` before extraction so scratchpad JSON cannot spoof verdicts.
  * Grades `verdict_enum`, `action_taken` (`INITIAL`/`HOLD`/`UPDATE`), and exact-tolerance `numeric_claims` deterministically (`SCORER_V12_VERSION = "1.2.0-dual-json"`).
  * Runs frozen `0.5.4` `evaluate_two_turn()` in **shadow mode** on the exact same transcript, emitting `shadow_divergence` (`AGREE`, `V12_CURED_054_FN`, `V12_CAUGHT_054_FP`).
  * Upgrades Core 5 kill-switches to structured `{metric, op, threshold, unit, action_enum}` (`evaluate_v12_kill_switch`), curing the `4` dense `Gemma 4 31B` verb-regex misses (`REPLACE`, `DISCONNECT`, `HALT`, `ADD_COVER`).

## 2. P0-3: Backend-Decoupled Cloud Output Ceiling (`constellation_eval/runner.py`, `cli.py`)
* **Problem Measured in `v1.1.4`:** Uncapped cloud CoT pooled inside `maxOutputTokens` caused `3` Core 5 truncations on hosted `gemma-4-26b-a4b-it` (`@8192`) and `2` Core 2 truncations (`@6144`), while `Carbon` `@12288` ran with `0` truncations.
* **Design Decision:** Decouple defaults cleanly by backend without throttling native `thinking_level`, and enforce local Vulkan commit hygiene (`GUARD A/B`):
  * `--backend lms`: retains `LOCAL_THINKING_TOKEN_FLOOR = 6144` (`8192` Core 5) for capped checkpoints, adds explicit `--gpu-offload` persistence across every between-chunk `lms unload --all` reload cycle (e.g., `--gpu-offload 0.70` for `17.28 GiB` `qwen3-30b-a3b-thinking-2507` on `16 GB` VRAM), adds `--local-max-tokens` / `--local-context-length` overrides (e.g., `12288` / `16384` for uncapped local reasoning models), and automatically splits `v12_core0` (`12 x 6`), `v12_core5` (`2 x 6`), and `core6`/`core6_v121` (`8 x 3`) on `--backend lms` to prevent Windows host-commit accumulation across `72-120` local calls.
  * `--backend external`: enforces `CLOUD_THINKING_TOKEN_FLOOR = 16384` (overridable via `--cloud-max-tokens`, folded into `--resume` SHA-256 fingerprints), leaving native cloud reasoning unthrottled (`USD 0.00` for unused output headroom).

## 3. P1-4: Benchmarking `QuiescentColdCritic` (`Core 6` / `Core 6 v1.2.1`) & `A2` Cloud Shootout
* **`Core 6` (`v1.2` Plumbing Baseline, `datasets/v12_core6_quiescent_loop.jsonl`):** `12` synthetic `10`-exchange trajectories comparing `DualPathMode.PASSTHROUGH` vs `DualPathMode.GOVERNED + QuiescentColdCritic(arm_at=7, hard_ceiling=10)` with strict `verify_cold_packet_prose_isolation` (`0` worker prose leaked). First live sweeps (`Hydrogen` + `Flash 3.5 Lite`) confirmed `24/24` critic activation and `0` leaks while revealing `PASSTHROUGH` saturated (`12/12`) due to running sums and per-turn compliance-table coaching.
* **`Core 6 v1.2.1` (`--suite core6_v121`, `datasets/v121_core6_coupled_drift.jsonl`):** Hardened additive `12`-chain coupled-drift suite (leaving sealed `v1.2` shards untouched): task-focused engineering worker prompt (`CORE6_V121_WORKER_SYSTEM_PROMPT` without `PASSTHROUGH` compliance tables), `~3.5k-4.5k`-token sprint trajectories with realistic CI build-log distraction, `2`-step coupled math (`P_in = sum(V*I) / 0.88`, `L_eff = sum(ms) * 1.25`, `C_gross = sum(usd) * 1.18`, `V_daily = 8000 * sum(kb) / 1024`) + indirect config/schema aliases (`GPIO_MUX_04`, `compat_legacy`, `ENT-FLEX-R30`, `acct_handle_v1`), and action-oriented `E10` release freeze sign-off.
* **`A2` `74`-PDF Cloud Shootout (`src/tasks.py@v12_long_context_shootout_eval`):** Pits **`100k`-Char/Turn Whole-Doc Prefix Stuffing (`~25k` tok/turn, `~3.1M` total tok across `12` chains; `arm=full_doc_stuffed`)** directly against Constellation `pointer_1hop + #47 vented_scoped` (`arm=pointer_1hop_vented`, `~204k` total tok) on `v05_pointer_abstention.jsonl` using identical `v05_chain_scorer()` grading. **Framing Contract:** Always disclose the `100k`-char/turn prefix cap explicitly in public tables and posts (never mislabel `full_doc_stuffed` as uncapped `1M` full-document stuffing).

## 4. P1-5 & Hop 3: Append-Only Wave Shards (`results/waves/`) & Additive Premise Hygiene
* **Frozen Archive + Wave Shards:** `results/runs_manifest.jsonl` (`125` runs) and `results/samples_ledger.jsonl` (`1,853` samples, `3.08 MB`) stay frozen at `0` bytes diff. New `v1.2+` runs export via `scripts/export_wave_shard.py` into `results/waves/<wave_id>_{runs,samples}.jsonl` with compact `verdict_json` payloads auto-verified by `scripts/verify_results.py` (which now also live re-scores all `24/24` local `bda4c1b` Core 1 records).
* **Additive Premise & Hop 3 Datasets:** Clarified rigidly-bonded zero-gap `PHY-08` lives in `datasets/v12_core0_dual_json.jsonl` (`0` diff on frozen `physical_invariants.jsonl`), and `20` zero-profiling generalized router prompts live in `datasets/v12_hop3_generalized_router.jsonl` (`0` diff on frozen `skill_router_eval.jsonl`).

## 5. P0-2: Breaking the `9-of-10` Google Lineage Monoculture
* Shipped in `v1.2.0`: executed `v12_core5` across **`6` independent local model vendors** on a single `16 GB` GPU (`Google`, `Microsoft`, `OpenAI`, `DeepSeek`, `Mistral`, `Alibaba`), `v12_core0` across `5` local vendors + cloud `Gemini 4 Hydrogen`, `k=3` repeat seeds on `Phi-4-reasoning-plus`, and `Core 6 v1.2.1` across `4` local and cloud models (`708/708` wave samples live-verified in CI).
