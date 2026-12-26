# Constellation Horizon & Extension-Seam Contract (`HORIZON_CONTRACTS.md`)

> **Two-Pass Cold Audit Rule (`BUS_PROTOCOL.md` Rule 6):** Auditors MUST complete **Pass 1 (Mechanical Receipts)** on raw `git diff`, unit tests, `.eval` archives, and live telemetry **before** opening this file. Read this file strictly for **Pass 2 (Horizon Seam Alignment)** to verify that new public APIs do not box in planned `v1.1+` extension seams.

---

## 1. Locked Empirical Laws & Host Invariants

1. **Local `<thought>` Ceiling (`~4,101` Tokens -> `max_tokens >= 6144` Floor):** Local `Gemma 4 26B A4B` / LM Studio caps internal thinking around `4,096-4,101` tokens (`R == 4,101` observed repeatedly on Core 5). Thinking-enabled structured JSON workloads MUST enforce `max_tokens >= 6144` (`>= 8192` for multi-option synthesis) so generation never truncates before `</thought>`.
2. **Thinking-Mode PII Law:** Zero-leak multimodal PII scrubbing (`scrub_pii = True`) REQUIRES `<thought>` active (`max_tokens >= 6144`; `20/20`, `0/86` leaks vs `6` handle leaks on `C4-IMG-02` at `R = 0`). `reasoning_effort = "none"` (`R = 0`, `~10x` faster, `0` hallucinated digits) is restricted strictly to non-PII OCR/extraction.
3. **Three-Axis Host Commit Governance (Consumer `16 GB` VRAM / `32 GB` RAM):**
   - Measure Windows virtual commit ceilings against `HKLM\...\Memory Management\PagingFiles` configured maximums (e.g. `47.28 GB` on `32 GB RAM + 7000/16000 MB` pagefile), never unexpanded idle `ullTotalPageFile` (`38.49 GB`) alone.
   - LM Studio Vulkan host-commit retention scales with per-call allocation volume (`~+10 MB/call` on `128`-tok calls vs `~+300-450 MB/call` on `4k-8k`-tok thinking/vision calls; `--parallel 1` is neutral).
   - `CommitCircuitBreaker` (`~88%` threshold) MUST act as a **soft between-chunk unload cooldown** (`lms unload --all`), never a hard abort on healthy `43.4-43.7 GB` runs.
4. **Frozen Baseline & Provenance Laws (`SD-01..SD-08`):**
   - Harness-before-weights (`0` weight modification; if OPSD/QLoRA is ever run in Phase 4, retain a mandatory `"don't know"` epistemic-verbalisation slice).
   - Human-triggered bridge/bus operations only (`0` autonomous polling daemons).
   - Deterministic Python verification over freehand math; zero cherry-picking; `0` diff on frozen `src/scorers.py` (`0.5.4`), `src/in_between_layer.py`, `src/solvers.py`, and `corpus_pdfs/pointer_index.json` (`AAE245331AD3...`).

---

## 2. `Constellation v1.0.0` Dual-Path Public Contract

1. **Benchmark & CLI Layer (`src/` + `constellation_eval/{cli,runner,memory,checkpoint}.py`):**
   - Preserves `src/` tasks and historical `inspect eval src/tasks.py@...` / `--rescore` compatibility (`90/90` sealed `v0.5.5` logs).
   - Cross-platform CLI (`python -m constellation_eval preflight|run|inspect|report`) with repo-relative defaults, pluggable `--backend lms|external`, `-M responses_api=false` local seed preservation, unclamped memory overrides, and SHA-256-fingerprinted atomic `--resume`.
   - Core 5 uses zero-embedding deterministic structural orthogonality (`1.0.0-div2`) while retaining legacy `closed_list_passed` in metadata.
2. **Standalone Runtime Middleware Layer (`constellation_eval/{runtime,memory,checkpoint}.py`):**
   - **Hard Isolation Invariant:** `import constellation_eval` MUST load **`0` `inspect_ai` modules**.
   - Clean `DualPathMode` separation (`PASSTHROUGH` zero-injection baseline vs `GOVERNED` opt-in session) composing `PiiThinkingPolicy`, `#47` `VentedScratchpad`, duck-typed `SideRegister` / `deterministic_validator` hooks, and prose-free `QuiescentColdCritic` (`arm=7`, fire on quiescence, `hard_ceiling=10`, deterministic pre-filter).

---

## 3. Target `v1.1+` Extension Seams (`v1.0.0` APIs Must Not Box These In)

1. **Swappable Domain Cartridges (`A5.2`, `-T pack_dir=packs/<domain>`):** External `<=1,200`-token declarative `corpus.txt` cards with a mandatory 3-tier precedence header (`Tier 1 Hard Floor > Tier 2 Signed Primary Record > Tier 3 Default Template`), `canaries.jsonl`, and `manifest.json` SHA-256 gate. `runner.py`, `cli.py`, and `DualPathSession` must allow domain packs to plug in without hardcoding the 4 built-in domains.
2. **Cross-Family Cloud Frontier Parity (`A4(b)`):** Running unaltered greedy `Arm A + Arm B` (`36` samples, `>= 97%` human-vs-regex parity) and multi-core checks across external cloud APIs (`google/gemini-*`, `anthropic/*`, `openai/*`) via `--backend external` with zero local LM Studio or Windows-only assumptions.
3. **Multi-Endpoint Delegation & Cold-Critic Transport:** Cloud/frontier workers delegating private OCR/PII tasks to local MCP (`PiiThinkingPolicy`) and streaming JSON-serializable `QuiescentColdCritic` packets (`immutable_invariant_ledger`, `artifact_deltas`, `action_result_log`; `0` worker prose) to an isolated cold-auditor endpoint.
4. **Retriever Storage Evolution (`P1-3b`, `P1-6`):** Optional SQLite index backend and doc-ID-free blind queries behind existing `PointerIndexCache` / `SideRegister` seams without breaking `SLICE_TEXT_VERSION = "2.1"` or `SCORER_VERSION = "0.5.4"`.
