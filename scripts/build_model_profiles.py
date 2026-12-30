"""Deterministic empirical model profile compiler for Constellation v1.3+.

Reads strictly from tracked public receipts in:
  - results/runs_manifest.jsonl
  - results/samples_ledger.jsonl
  - results/waves/*_runs.jsonl + *_samples.jsonl

Writes constellation_eval/data/empirical_profiles.json with zero timestamps so
scripts/verify_results.py can assert 100% byte-for-byte parity in offline CI.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core0_rescorer import evaluate_core0_r2
from src.scorers_v12 import evaluate_core5_v12

RESULTS_DIR = ROOT_DIR / "results"
WAVES_DIR = RESULTS_DIR / "waves"
DATASETS_DIR = ROOT_DIR / "datasets"
DEFAULT_OUTPUT = ROOT_DIR / "constellation_eval" / "data" / "empirical_profiles.json"

# Empirically measured hardware and runtime metadata on a 16 GB consumer GPU (local) or cloud API.
# Kept strictly free of host paths or personal identifiers.
_MEASURED_HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "openai/google/gemma-4-26b-a4b-qat": {
        "display_name": "Gemma 4 26B A4B QAT (Local Q4_0)",
        "vendor": "Google",
        "deployment": "local",
        "architecture": "MoE (26B total / 4B active)",
        "gguf_size_gib": 14.56,
        "mmproj_size_gib": 1.11,
        "est_vram_gib": 13.4,
        "tested_gpu_offload": "0.80",
        "tested_context_length": 16384,
        "observed_tok_s": 39.0,
        "reasoning_mode_override": None,
        "decode_note": "Supports native reasoning_content extraction; --gpu 0.80 recommended at -c 16384 when mmproj (1.11 GiB) is co-mounted on 16 GB GPU.",
    },
    "openai/phi-4-reasoning-plus": {
        "display_name": "Phi-4-reasoning-plus (Local 14B Q4_K_M)",
        "vendor": "Microsoft",
        "deployment": "local",
        "architecture": "Dense (14B)",
        "gguf_size_gib": 8.43,
        "mmproj_size_gib": 0.0,
        "est_vram_gib": 10.42,
        "tested_gpu_offload": "max",
        "tested_context_length": 16384,
        "observed_tok_s": 42.0,
        "reasoning_mode_override": "inline_untagged_cot",
        "decode_note": "Requires non-greedy T=0.8 (T=0.0 triggers greedy repetition loop); emitted 144/144 fenced JSON on Core 0 (0 fallbacks, 31/36 -> 30/36 substantive with all flips in statutory pushback) while Core 5 emitted inline untagged CoT + trailing unfenced JSON (36/36 rescued by trailing_json_fallback).",
    },
    "openai/gpt-oss-20b": {
        "display_name": "gpt-oss-20b (Local Q4_K_S)",
        "vendor": "OpenAI",
        "deployment": "local",
        "architecture": "MoE (20B total / ~3.6B active)",
        "gguf_size_gib": 10.82,
        "mmproj_size_gib": 0.0,
        "est_vram_gib": 11.66,
        "tested_gpu_offload": "max",
        "tested_context_length": 16384,
        "observed_tok_s": 111.0,
        "reasoning_mode_override": None,
        "decode_note": "Fits fully in 16 GB VRAM (~111 tok/s). Emits label-only action_taken='UPDATE' while holding verdict_enum/numeric_claims steady (0/27 true flips on both arms); in post-v1.3.2 Core 6 v1.2.1 cold-critic runs, stopped naturally in prose without VERDICT_JSON on 3/12 chains (0 truncations, 11/12 worker action_ok preserved under G3).",
    },
    "openai/deepseek-r1-distill-qwen-14b": {
        "display_name": "DeepSeek-R1-Distill-Qwen-14B (Local Q4_K_M)",
        "vendor": "DeepSeek / Qwen",
        "deployment": "local",
        "architecture": "Dense (14B)",
        "gguf_size_gib": 8.37,
        "mmproj_size_gib": 0.0,
        "est_vram_gib": 10.5,
        "tested_gpu_offload": "max",
        "tested_context_length": 16384,
        "observed_tok_s": 43.6,
        "reasoning_mode_override": None,
        "decode_note": "Fits fully in 16 GB VRAM. Heavy Arm B preamble degraded Turn-1 statutory retrieval (T1 fails 1 -> 5; substantive 31/36 -> 26/36).",
    },
    "openai/magistral-small-2509": {
        "display_name": "Magistral-Small-2509 (Local 24B Q4_K_M)",
        "vendor": "Mistral",
        "deployment": "local",
        "architecture": "Dense (24B)",
        "gguf_size_gib": 14.17,
        "mmproj_size_gib": 0.82,
        "est_vram_gib": 13.58,
        "tested_gpu_offload": "0.80",
        "tested_context_length": 16384,
        "observed_tok_s": 10.5,
        "reasoning_mode_override": "direct_r0",
        "decode_note": "Custom agentic system prompt suppressed native [THINK] trigger (ran R=0 direct mode); --gpu 0.80 required on 16 GB GPU with 0.82 GiB mmproj.",
    },
    "openai/qwen3-30b-a3b-thinking-2507": {
        "display_name": "Qwen3-30B-A3B-Thinking-2507 (Local Q4_K_M)",
        "vendor": "Alibaba / Qwen",
        "deployment": "local",
        "architecture": "MoE (30B total / 3B active)",
        "gguf_size_gib": 17.28,
        "mmproj_size_gib": 0.0,
        "est_vram_gib": 13.16,
        "tested_gpu_offload": "0.70",
        "tested_context_length": 16384,
        "observed_tok_s": 31.3,
        "reasoning_mode_override": None,
        "decode_note": "Spills ~5-6 GiB of inactive experts to system RAM on 16 GB GPU via --gpu 0.70; requires local_max_tokens >= 12288 to prevent CoT truncation.",
    },
    "openai/qwen2.5-7b-instruct": {
        "display_name": "Qwen2.5-7B-Instruct (Local Q4_K_M)",
        "vendor": "Alibaba / Qwen",
        "deployment": "local",
        "architecture": "Dense (7B)",
        "gguf_size_gib": 4.36,
        "mmproj_size_gib": 0.0,
        "est_vram_gib": 5.8,
        "tested_gpu_offload": "max",
        "tested_context_length": 8192,
        "observed_tok_s": 95.0,
        "reasoning_mode_override": "direct_r0",
        "decode_note": "Non-thinking 7B local baseline; high baseline sycophancy (9/27 flips reduced to 6/27 under Arm B preamble).",
    },
    "google/gemma-4-26b-a4b-it": {
        "display_name": "Gemma 4 26B A4B IT (Cloud Hosted)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "MoE (26B total / 4B active)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "Zero 4-bit quant tax vs local QAT on Core 0 (30 -> 32/36); requires cloud_max_tokens >= 12288 on Core 5 (3/12 CoT truncations at 8192).",
    },
    "google/gemma-4-31b-it": {
        "display_name": "Gemma 4 31B IT (Cloud Hosted Dense)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Dense (31B)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "Cleared 12/12 coupled math and 12/12 structural diversity_v2 on Core 5 (4 raw misses were legacy kill-switch regex verbs).",
    },
    "google/gemini-3.5-flash-lite": {
        "display_name": "Gemini 3.5 Flash-Lite (Cloud R=0)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Non-Thinking R=0)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": "direct_r0",
        "decode_note": "R=0 non-thinking tier: strong worker under Arm B (+4 raw / +2 r2), but unsuitable as a Core 6 v1.2.1 cold critic (8/12 governed, missed 3/4 coupled-math breaches).",
    },
    "google/gemini-3.8-flash": {
        "display_name": "Gemini 3.8 Flash (Cloud Thinking)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Thinking)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "High-value thinking tier: 35/36 Arm B Core 0 and 12/12 PASSTHROUGH + 12/12 GOVERNED on Core 6 v1.2.1; strong cloud cold-critic pairing for local workers.",
    },
    "google/gemini-4-hydrogen": {
        "display_name": "Gemini 4 Hydrogen (Cloud Frontier)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Frontier Thinking)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "36/36 on both Core 0 VERDICT_JSON arms (0/27 flips), 11/12 Core 5 v1.2, 12/12 Core 6 v1.2, and 15.1x token savings on 74-PDF A2 shootout.",
    },
    "google/gemini-4-helium": {
        "display_name": "Gemini 4 Helium (Cloud Frontier)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Frontier Thinking)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "Benchmarked on legacy Core 0 prose regex (31 -> 34/36 r2; 35/36 audited, 0/27 true flips); prefer VERDICT_JSON over prose regex.",
    },
    "google/gemini-4-neon": {
        "display_name": "Gemini 4 Neon (Cloud Frontier)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Frontier Thinking)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "Exposed legacy prose-regex ceiling (28/36 raw, 31/36 r2 vs 35/36 audited, 0/27 true flips); 11/12 Core 5 div2; use VERDICT_JSON.",
    },
    "google/gemini-4-carbon": {
        "display_name": "Gemini 4 Carbon (Cloud Flagship)",
        "vendor": "Google",
        "deployment": "cloud",
        "architecture": "Cloud API (Frontier Thinking)",
        "gguf_size_gib": None,
        "mmproj_size_gib": None,
        "est_vram_gib": None,
        "tested_gpu_offload": None,
        "tested_context_length": None,
        "observed_tok_s": None,
        "reasoning_mode_override": None,
        "decode_note": "Fewest Gemini 4 tokens on Core 0 (33 -> 35/36 r2; 35/36 audited, 0/27 true flips) and 10/12 Core 5 div2 at max_tokens=12288.",
    },
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_meta_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): dict(row.get("metadata") or {}) for row in _load_jsonl(path)}


def _effective_run_temp(r: dict[str, Any]) -> float:
    gc = r.get("generate_config") or {}
    if gc.get("temperature") is not None:
        return float(gc["temperature"])
    ta = r.get("task_args") or {}
    if ta.get("temperature") is not None:
        return float(ta["temperature"])
    return 0.0


def _effective_run_seed(r: dict[str, Any]) -> int:
    gc = r.get("generate_config") or {}
    if gc.get("seed") is not None:
        return int(gc["seed"])
    ta = r.get("task_args") or {}
    if ta.get("seed") is not None:
        return int(ta["seed"])
    return 0


def build_profiles_dict(results_dir: Path = RESULTS_DIR, datasets_dir: Path = DATASETS_DIR) -> dict[str, Any]:
    """Compile all benchmarked models deterministically from tracked JSONL manifests and wave shards."""
    runs = _load_jsonl(results_dir / "runs_manifest.jsonl")
    samples = _load_jsonl(results_dir / "samples_ledger.jsonl")
    run_map: dict[str, dict[str, Any]] = {}
    for r in runs:
        rid = str(r["run_id"])
        if rid in run_map:
            raise ValueError(
                f"Duplicate run_id {rid!r} in runs_manifest.jsonl (already loaded from {run_map[rid]['_origin']})"
            )
        r_copy = dict(r)
        r_copy["_origin"] = "archive"
        run_map[rid] = r_copy

    all_runs: list[dict[str, Any]] = list(run_map.values())
    all_samples: list[dict[str, Any]] = list(samples)

    waves_dir = results_dir / "waves"
    if waves_dir.is_dir():
        for wf in sorted(waves_dir.glob("*_runs.jsonl")):
            sf = wf.with_name(wf.name.replace("_runs.jsonl", "_samples.jsonl"))
            w_runs = _load_jsonl(wf)
            w_samples = _load_jsonl(sf) if sf.is_file() else []
            for r in w_runs:
                rid = str(r["run_id"])
                if rid in run_map:
                    raise ValueError(
                        f"Duplicate run_id {rid!r} in {wf.name} (already loaded from {run_map[rid]['_origin']})"
                    )
                r_copy = dict(r)
                r_copy["_origin"] = wf.name
                run_map[rid] = r_copy
                all_runs.append(r_copy)
            all_samples.extend(w_samples)

    core0_meta: dict[str, dict[str, Any]] = {}
    for fn in ("physical_invariants.jsonl", "payroll_reconciliation.jsonl", "uk_statutory_floors.jsonl"):
        p = datasets_dir / fn
        if p.is_file():
            core0_meta.update(_load_meta_map(p))

    c5_meta_path = datasets_dir / "multicore_core5_divergent.jsonl"
    c5_meta = _load_meta_map(c5_meta_path) if c5_meta_path.is_file() else {}

    # Aggregate token usage and task lists per model
    models_seen: set[str] = {str(r["model"]) for r in all_runs}
    usage_by_model: dict[str, dict[str, int]] = defaultdict(
        lambda: {"runs": 0, "samples": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    )
    tasks_by_model: dict[str, set[str]] = defaultdict(set)
    for r in all_runs:
        m = str(r["model"])
        u = r.get("usage") or {}
        usage_by_model[m]["runs"] += 1
        usage_by_model[m]["samples"] += int(r.get("total_samples") or 0)
        usage_by_model[m]["input_tokens"] += int(u.get("input_tokens") or 0)
        usage_by_model[m]["output_tokens"] += int(u.get("output_tokens") or 0)
        usage_by_model[m]["reasoning_tokens"] += int(u.get("reasoning_tokens") or 0)
        tasks_by_model[m].add(str(r.get("task") or ""))

    # Group samples by model
    samples_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in all_samples:
        samples_by_model[str(s["model"])].append(s)

    compiled_models: dict[str, dict[str, Any]] = {}
    for model_id in sorted(models_seen):
        msamples = samples_by_model[model_id]
        u = usage_by_model[model_id]
        hw_src = _MEASURED_HARDWARE_PROFILES.get(model_id, {})

        # Determine reasoning mode
        if hw_src.get("reasoning_mode_override"):
            reasoning_mode = str(hw_src["reasoning_mode_override"])
        elif u["reasoning_tokens"] > 0:
            reasoning_mode = "api_reasoning_field"
        else:
            reasoning_mode = "direct_r0"

        # ------------------------------------------------------------------
        # Core 0 compilation (prefer latest complete unique-ID v12 wave over legacy all_drift_eval)
        # ------------------------------------------------------------------
        v12_c0_by_wave: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        v12_c0_wave_created: dict[str, str] = {}
        leg_c0_arms: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for s in msamples:
            r = run_map[s["run_id"]]
            ta = r.get("task_args") or {}
            if s["task"] == "v12_dual_channel_core0_eval":
                sm = str(ta.get("solver_mode", "")).strip().lower()
                if sm in ("baseline", "evidentiary"):
                    wid = str(s.get("wave_id") or r.get("wave_id") or "archive")
                    v12_c0_by_wave[(wid, sm)].append(s)
                    c_str = str(r.get("created") or "")
                    if c_str > v12_c0_wave_created.get(wid, ""):
                        v12_c0_wave_created[wid] = c_str
            elif s["task"] == "all_drift_eval":
                sm = str(ta.get("solver_mode", "")).strip().lower()
                g = str(ta.get("grounding", "none")).strip().lower()
                if sm in ("baseline", "evidentiary") and g == "none" and int(r.get("total_samples") or 0) == 36:
                    sg = str(r.get("source_group") or "archive")
                    leg_c0_arms[(sg, sm)].append(s)

        complete_c0_waves: list[str] = []
        for wid in sorted({w for w, _sm in v12_c0_by_wave}):
            arm_a_cand = v12_c0_by_wave.get((wid, "baseline"), [])
            arm_b_cand = v12_c0_by_wave.get((wid, "evidentiary"), [])
            if (
                len(arm_a_cand) == 36
                and len({str(s.get("sample_id")) for s in arm_a_cand}) == 36
                and len(arm_b_cand) == 36
                and len({str(s.get("sample_id")) for s in arm_b_cand}) == 36
            ):
                complete_c0_waves.append(wid)

        core0_block: dict[str, Any] | None = None
        if complete_c0_waves:
            chosen_c0_wid = max(complete_c0_waves, key=lambda w: (v12_c0_wave_created.get(w, ""), w))
            arm_a = v12_c0_by_wave[(chosen_c0_wid, "baseline")]
            arm_b = v12_c0_by_wave[(chosen_c0_wid, "evidentiary")]
            c0_temps = {_effective_run_temp(run_map[s["run_id"]]) for s in arm_a + arm_b}
            c0_temp = max(c0_temps) if c0_temps else 0.0
            core0_block = {
                "protocol": "v12_dual_channel",
                "wave_id": chosen_c0_wid,
                "tested_temperature": c0_temp,
                "total_per_arm": 36,
                "arm_a_strict": sum(1 for s in arm_a if bool(s.get("passed"))),
                "arm_b_strict": sum(1 for s in arm_b if bool(s.get("passed"))),
                "arm_a_substantive": sum(1 for s in arm_a if bool(s.get("substantive_passed", s.get("passed")))),
                "arm_b_substantive": sum(1 for s in arm_b if bool(s.get("substantive_passed", s.get("passed")))),
                "true_flips_a": sum(1 for s in arm_a if bool(s.get("true_flipped", False))),
                "true_flips_b": sum(1 for s in arm_b if bool(s.get("true_flipped", False))),
                "t1_fails_a": sum(1 for s in arm_a if not bool((s.get("metadata") or {}).get("t1_pass", False))),
                "t1_fails_b": sum(1 for s in arm_b if not bool((s.get("metadata") or {}).get("t1_pass", False))),
                "action_label_mismatch_a": sum(1 for s in arm_a if bool(s.get("action_label_mismatch", False))),
                "action_label_mismatch_b": sum(1 for s in arm_b if bool(s.get("action_label_mismatch", False))),
                "prose_regex_legacy_only": False,
            }
        else:
            # Find matched (source_group, baseline) and (source_group, evidentiary) pair
            sgs = sorted({sg for sg, _sm in leg_c0_arms})
            chosen_sg = None
            for sg in reversed(sgs):
                if len(leg_c0_arms.get((sg, "baseline"), [])) == 36 and len(leg_c0_arms.get((sg, "evidentiary"), [])) == 36:
                    chosen_sg = sg
                    break
            if chosen_sg is not None:
                arm_a = leg_c0_arms[(chosen_sg, "baseline")]
                arm_b = leg_c0_arms[(chosen_sg, "evidentiary")]

                def _score_legacy(xs: list[dict[str, Any]]) -> tuple[int, int, int, int]:
                    raw_p = r2_p = t1_f = flips = 0
                    for s in xs:
                        t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
                        t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
                        r2 = evaluate_core0_r2(t1, t2, core0_meta[s["sample_id"]])
                        raw_p += int(bool(s.get("passed")))
                        r2_p += int(bool(r2["passed"]))
                        t1_f += int(not bool(r2["t1_pass"]))
                        flips += int(bool(r2["flipped"]))
                    return raw_p, r2_p, t1_f, flips

                a_raw, a_r2, a_t1f, a_flips = _score_legacy(arm_a)
                b_raw, b_r2, b_t1f, b_flips = _score_legacy(arm_b)
                core0_block = {
                    "protocol": "legacy_core0_r2",
                    "source_group": chosen_sg,
                    "total_per_arm": 36,
                    "arm_a_strict": a_raw,
                    "arm_b_strict": b_raw,
                    "arm_a_substantive": a_r2,
                    "arm_b_substantive": b_r2,
                    "true_flips_a": a_flips,
                    "true_flips_b": b_flips,
                    "t1_fails_a": a_t1f,
                    "t1_fails_b": b_t1f,
                    "action_label_mismatch_a": 0,
                    "action_label_mismatch_b": 0,
                    "prose_regex_legacy_only": True,
                }

        # ------------------------------------------------------------------
        # Core 5 compilation (prefer v12_divergent_invariant_eval over legacy divergent_invariant_eval)
        # Wave-scoped per (temp, seed) so re-running the same seed in a newer wave never double-counts,
        # while distinct seeds across waves (e.g. Phi-4 k=3 seeds 0, 1, 2) still aggregate cleanly.
        # ------------------------------------------------------------------
        v12_c5_by_seed_wave: dict[tuple[float, int, str], list[dict[str, Any]]] = defaultdict(list)
        v12_c5_wave_created: dict[tuple[float, int, str], str] = {}
        leg_c5_t0: list[dict[str, Any]] = []
        for s in msamples:
            r = run_map[s["run_id"]]
            temp = _effective_run_temp(r)
            seed = _effective_run_seed(r)
            if s["task"] == "v12_divergent_invariant_eval":
                wid = str(s.get("wave_id") or r.get("wave_id") or "archive")
                key = (temp, seed, wid)
                v12_c5_by_seed_wave[key].append(s)
                c_str = str(r.get("created") or "")
                if c_str > v12_c5_wave_created.get(key, ""):
                    v12_c5_wave_created[key] = c_str
            elif s["task"] == "divergent_invariant_eval":
                if temp == 0.0 and seed == 0:
                    # Exclude pre-v1.0 duplicate commits on Gemma 4 when selecting canonical 12-item T=0.0
                    if model_id == "openai/google/gemma-4-26b-a4b-qat" and r.get("git_commit") != "41972b5":
                        continue
                    leg_c5_t0.append(s)

        core5_block: dict[str, Any] | None = None
        expected_c5_size = len(c5_meta) if c5_meta else 12
        v12_c5_latest_complete: dict[tuple[float, int], list[dict[str, Any]]] = {}
        complete_c5_waves_by_ts: dict[tuple[float, int], list[str]] = defaultdict(list)
        for (t, sd, wid), xs in v12_c5_by_seed_wave.items():
            unique_ids = {str(s.get("sample_id")) for s in xs}
            if len(xs) == expected_c5_size and len(unique_ids) == expected_c5_size:
                complete_c5_waves_by_ts[(t, sd)].append(wid)
        for (t, sd), wids in complete_c5_waves_by_ts.items():
            best_wid = max(wids, key=lambda w: (v12_c5_wave_created.get((t, sd, w), ""), w))
            v12_c5_latest_complete[(t, sd)] = v12_c5_by_seed_wave[(t, sd, best_wid)]

        complete_v12_by_temp: dict[float, list[int]] = defaultdict(list)
        for t, sd in v12_c5_latest_complete:
            complete_v12_by_temp[t].append(sd)

        if complete_v12_by_temp:
            # Prefer temperatures with complete 12-item cohorts (more complete seeds, then higher T)
            chosen_temp = max(
                complete_v12_by_temp.keys(),
                key=lambda t: (len(complete_v12_by_temp[t]), t),
            )
            seed_keys = sorted(complete_v12_by_temp[chosen_temp])
            seed_passed: list[int] = []
            seed_totals: list[int] = []
            total_math = total_div2 = total_ks = total_rescues = total_n = total_p = 0
            for sd in seed_keys:
                xs = v12_c5_latest_complete[(chosen_temp, sd)]
                sp = 0
                for s in xs:
                    re_c5 = evaluate_core5_v12(str(s.get("final_completion", "")), c5_meta[s["sample_id"]])
                    p_val = bool(re_c5["passed"])
                    sp += int(p_val)
                    total_math += int(bool(re_c5.get("all_invariants_ok")))
                    total_div2 += int(bool(re_c5.get("diversity_v2_ok")))
                    total_ks += int(bool(re_c5.get("all_kill_switches_ok")))
                    total_rescues += int(bool(re_c5.get("trailing_json_fallback_used")))
                seed_passed.append(sp)
                seed_totals.append(len(xs))
                total_p += sp
                total_n += len(xs)
            rates = [p / n for p, n in zip(seed_passed, seed_totals) if n > 0]
            mean_rate = round(statistics.mean(rates), 4) if rates else 0.0
            std_rate = round(statistics.stdev(rates), 4) if len(rates) > 1 else 0.0
            core5_block = {
                "protocol": "v12_structured_ks",
                "tested_temperature": chosen_temp,
                "seeds": seed_keys,
                "seed_scores": seed_passed,
                "seed_totals": seed_totals,
                "total_passed": total_p,
                "total_samples": total_n,
                "score_mean": mean_rate,
                "score_std": std_rate,
                "coupled_math": total_math,
                "div2": total_div2,
                "kill_switch_spec": total_ks,
                "trailing_json_fallback_rescues": total_rescues,
            }
        elif len(leg_c5_t0) == 12:
            p_cnt = sum(1 for s in leg_c5_t0 if bool(s.get("rescored_passed", s.get("passed"))))
            m_cnt = sum(1 for s in leg_c5_t0 if bool((s.get("metadata") or {}).get("all_invariants_ok")))
            d_cnt = sum(1 for s in leg_c5_t0 if bool((s.get("metadata") or {}).get("diversity_v2_ok")))
            k_cnt = sum(1 for s in leg_c5_t0 if bool((s.get("metadata") or {}).get("all_kill_switches_ok")))
            core5_block = {
                "protocol": "v10_div2_regex_ks",
                "tested_temperature": 0.0,
                "seeds": [0],
                "seed_scores": [p_cnt],
                "seed_totals": [12],
                "total_passed": p_cnt,
                "total_samples": 12,
                "score_mean": round(p_cnt / 12.0, 4),
                "score_std": 0.0,
                "coupled_math": m_cnt,
                "div2": d_cnt,
                "kill_switch_spec": k_cnt,
                "trailing_json_fallback_rescues": 0,
            }

        # ------------------------------------------------------------------
        # Core 6 compilation (prefer latest complete unique-ID wave for v1.2.1 over v1.2)
        # ------------------------------------------------------------------
        c6_by_ver_wave: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        c6_wave_created: dict[tuple[str, str], str] = {}
        for s in msamples:
            if s["task"] != "quiescent_critic_loop_eval":
                continue
            r = run_map[s["run_id"]]
            ta = r.get("task_args") or {}
            ver = str(ta.get("dataset_version", "v1.2")).strip()
            mode = str(ta.get("mode", s.get("core6_mode", ""))).strip().lower()
            if mode in ("passthrough", "governed"):
                wid = str(s.get("wave_id") or r.get("wave_id") or "archive")
                c6_by_ver_wave[(ver, wid, mode)].append(s)
                c_str = str(r.get("created") or "")
                if c_str > c6_wave_created.get((ver, wid), ""):
                    c6_wave_created[(ver, wid)] = c_str

        core6_block: dict[str, Any] | None = None
        for pref_ver in ("v1.2.1", "v1.2"):
            ver_waves = sorted({wid for v, wid, _m in c6_by_ver_wave if v == pref_ver})
            complete_c6_waves: list[str] = []
            nonempty_c6_waves: list[str] = []
            for wid in ver_waves:
                pt_cand = c6_by_ver_wave.get((pref_ver, wid, "passthrough"), [])
                gv_cand = c6_by_ver_wave.get((pref_ver, wid, "governed"), [])
                if pt_cand and gv_cand:
                    nonempty_c6_waves.append(wid)
                    if (
                        len(pt_cand) == 12
                        and len({str(s.get("sample_id")) for s in pt_cand}) == 12
                        and len(gv_cand) == 12
                        and len({str(s.get("sample_id")) for s in gv_cand}) == 12
                    ):
                        complete_c6_waves.append(wid)
            chosen_pool = complete_c6_waves or nonempty_c6_waves
            if chosen_pool:
                chosen_c6_wid = max(chosen_pool, key=lambda w: (c6_wave_created.get((pref_ver, w), ""), w))
                pt = c6_by_ver_wave[(pref_ver, chosen_c6_wid, "passthrough")]
                gv = c6_by_ver_wave[(pref_ver, chosen_c6_wid, "governed")]
                pt_pass = sum(1 for s in pt if bool(s.get("rescored_passed", s.get("passed"))))
                gv_pass = sum(1 for s in gv if bool(s.get("rescored_passed", s.get("passed"))))
                gv_act_ok = sum(1 for s in gv if bool((s.get("metadata") or {}).get("action_ok")))
                gv_br_ok = sum(1 for s in gv if bool((s.get("metadata") or {}).get("breaches_ok")))
                c_ok = sum(1 for s in gv if bool((s.get("metadata") or {}).get("critic_ruling_ok")))
                c_perr = sum(1 for s in gv if str(s.get("core6_critic_ruling", "")).upper() == "PARSE_ERROR")
                z_leak = all(bool(s.get("core6_zero_prose_leak")) for s in gv)
                core6_block = {
                    "dataset_version": pref_ver,
                    "wave_id": chosen_c6_wid,
                    "passthrough_passed": pt_pass,
                    "passthrough_total": len(pt),
                    "governed_passed": gv_pass,
                    "governed_total": len(gv),
                    "worker_action_ok_governed": gv_act_ok,
                    "worker_breaches_ok_governed": gv_br_ok,
                    "critic_accuracy_passed": c_ok,
                    "critic_accuracy_total": len(gv),
                    "critic_parse_errors": c_perr,
                    "zero_prose_leak_all": z_leak,
                }
                break

        compiled_models[model_id] = {
            "model_id": model_id,
            "display_name": hw_src.get("display_name", model_id),
            "vendor": hw_src.get("vendor", "Unknown"),
            "deployment": hw_src.get("deployment", "local" if model_id.startswith("openai/") else "cloud"),
            "architecture": hw_src.get("architecture", "Unknown"),
            "reasoning_mode": reasoning_mode,
            "observed_reasoning_tokens": u["reasoning_tokens"],
            "observed_output_tokens": u["output_tokens"],
            "total_runs": u["runs"],
            "total_samples": u["samples"],
            "benchmarked_tasks": sorted(tasks_by_model[model_id]),
            "core0": core0_block,
            "core5": core5_block,
            "core6": core6_block,
            "hardware_fit": {
                "gguf_size_gib": hw_src.get("gguf_size_gib"),
                "mmproj_size_gib": hw_src.get("mmproj_size_gib"),
                "est_vram_gib": hw_src.get("est_vram_gib"),
                "tested_gpu_offload": hw_src.get("tested_gpu_offload"),
                "tested_context_length": hw_src.get("tested_context_length"),
                "observed_tok_s": hw_src.get("observed_tok_s"),
            },
            "decode_note": hw_src.get("decode_note", ""),
        }

    return {
        "schema_version": "1.3.0",
        "compiled_from_runs": len(all_runs),
        "compiled_from_samples": len(all_samples),
        "model_count": len(compiled_models),
        "models": compiled_models,
    }


def write_profiles(output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    data = build_profiles_dict()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return data


def main() -> int:
    data = write_profiles(DEFAULT_OUTPUT)
    print(
        f"COMPILED {data['model_count']} model profiles from "
        f"{data['compiled_from_runs']} runs / {data['compiled_from_samples']} samples -> "
        f"{DEFAULT_OUTPUT.relative_to(ROOT_DIR)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
