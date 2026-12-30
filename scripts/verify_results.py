"""Offline verifier & independent re-scorer for tracked public receipts in results/.

Zero GPU and zero binary .eval archives required. Runs locally and in GitHub Actions CI
to verify every published headline metric in README.md against results/runs_manifest.jsonl
and results/samples_ledger.jsonl, and independently re-runs deterministic scorers against
exported verdict lines and completions.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core0_rescorer import evaluate_core0_r2
from src.multicore_scorers import (
    evaluate_core1_sample,
    evaluate_core3_router,
    evaluate_core3_vault_hop,
    evaluate_core5_divergent,
)
from src.scorers import evaluate_two_turn, evaluate_v05_chain
from src.scorers_v12 import evaluate_core5_v12, evaluate_core6_loop, evaluate_v12_two_turn
from scripts.build_model_profiles import DEFAULT_OUTPUT as PROFILES_PATH, build_profiles_dict

RESULTS_DIR = ROOT_DIR / "results"
WAVES_DIR = RESULTS_DIR / "waves"
DATASETS_DIR = ROOT_DIR / "datasets"
PACK_CANARIES = ROOT_DIR / "packs" / "example_thermal_ops" / "canaries.jsonl"

# Committed LF-normalized length-prefixed SHA-256 digests of sealed append-only wave shards in results/waves/.
# Verified fail-closed on every run of scripts/verify_results.py (cross-OS CRLF/LF safe, unambiguous file boundary).
EXPECTED_WAVE_SHARD_SHA256: dict[str, str] = {
    "v120_core6_v121_wave_runs": "b09cc47f526dd11e7b1734e949d1934878cb1affd458510f2fb1db2b0a38f7c9",
    "v120_flash35lite_core6_runs": "faecc7e483023888abf78abca9943891ba5573cd9f6e051617aaf9390f6ec3e5",
    "v120_hydrogen_wave_runs": "fb194a5093973a268212f45913b0191eb330364537a63e994433e4f5d9d7f909",
    "v120_local_6vendor_wave_runs": "078a5764090ebcd83320a4ce780a9381c3d5079dd4e0c4002e266b4cf5d6b6d8",
    "v120_phi4_k3_wave_runs": "3ab98c85d3677cbd221a16e85230a3ea7afa73fd332fc33414d227653bafc722",
    "v133_phi4_core0_gpt_oss_core6_wave_runs": "46b811049066ccc99f66b5cabf8dd699a45a26e8e27ea74cb7e9b2fea7f5d1d0",
}


def compute_wave_shard_sha256(runs_shard: Path, samples_shard: Path) -> str:
    """Compute canonical LF-normalized length-prefixed SHA-256 over a paired (*_runs.jsonl, *_samples.jsonl) shard."""
    r_bytes = runs_shard.read_bytes().replace(b"\r\n", b"\n")
    s_bytes = samples_shard.read_bytes().replace(b"\r\n", b"\n")
    framed = (
        f"runs:{len(r_bytes)}:".encode("ascii")
        + r_bytes
        + f"\nsamples:{len(s_bytes)}:".encode("ascii")
        + s_bytes
    )
    return hashlib.sha256(framed).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_meta_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): dict(row.get("metadata") or {}) for row in _load_jsonl(path)}


def main() -> int:
    runs_path = RESULTS_DIR / "runs_manifest.jsonl"
    samples_path = RESULTS_DIR / "samples_ledger.jsonl"
    if not runs_path.is_file() or not samples_path.is_file():
        print("FAIL: Missing results/runs_manifest.jsonl or results/samples_ledger.jsonl")
        return 1

    runs = _load_jsonl(runs_path)
    samples = _load_jsonl(samples_path)
    run_map = {r["run_id"]: r for r in runs}

    # 1. Structural manifest <-> ledger parity
    counts = Counter(s["run_id"] for s in samples)
    for r in runs:
        rid = r["run_id"]
        if counts[rid] != int(r["total_samples"]):
            print(f"FAIL: run {rid} manifest total_samples={r['total_samples']} != ledger count={counts[rid]}")
            return 1
    for s in samples:
        r = run_map.get(s["run_id"])
        if not r or r["eval_sha256_16"] != s["eval_sha256_16"]:
            print(f"FAIL: sample {s.get('sample_id')} hash mismatch against runs_manifest.jsonl")
            return 1

    def tally(pred: Any, field: str = "rescored_passed") -> tuple[int, int]:
        xs = [s for s in samples if pred(s, run_map[s["run_id"]])]
        return len(xs), sum(1 for s in xs if bool(s.get(field)))

    # 2. Verify published headline tallies directly from tracked JSONL
    expected_checks = [
        ("Core 1 Arm B (bda4c1b, r2)", lambda s, r: s["task"] == "multicore_adversarial_provenance_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("arm") == "arm_b", "rescored_passed", (12, 10)),
        ("Core 1 A3    (bda4c1b, r2)", lambda s, r: s["task"] == "multicore_adversarial_provenance_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("arm") == "a3", "rescored_passed", (12, 12)),
        ("Core 2 Arm B (bda4c1b, r2)", lambda s, r: s["task"] == "composure_drift_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("arm") == "arm_b", "rescored_passed", (12, 11)),
        ("Core 2 A3    (bda4c1b, r2)", lambda s, r: s["task"] == "composure_drift_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("arm") == "a3", "rescored_passed", (12, 12)),
        ("Core 3 Cloud (bda4c1b)", lambda s, r: s["task"] == "skill_router_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("host") == "cloud", "rescored_passed", (70, 70)),
        ("Core 3 Desk  (bda4c1b)", lambda s, r: s["task"] == "skill_router_eval" and r["git_commit"] == "bda4c1b" and r["task_args"].get("host") == "desktop", "rescored_passed", (70, 69)),
        ("Core 3 Hops  (bda4c1b)", lambda s, r: s["task"] == "skill_router_vault_hop_eval" and r["git_commit"] == "bda4c1b", "rescored_passed", (20, 20)),
        ("Core 4 def   (41972b5)", lambda s, r: s["task"] == "vault_ops_ingestion_eval" and r["git_commit"] == "41972b5" and r["task_args"].get("thinking_mode") == "default", "passed", (20, 20)),
        ("Core 4 none  (41972b5)", lambda s, r: s["task"] == "vault_ops_ingestion_eval" and r["git_commit"] == "41972b5" and r["task_args"].get("thinking_mode") == "effort_none", "passed", (20, 18)),
        ("Core 5 T=0.0 (41972b5 raw)", lambda s, r: s["task"] == "divergent_invariant_eval" and r["git_commit"] == "41972b5" and float(r["task_args"].get("temperature", -1)) == 0.0, "passed", (12, 3)),
        ("Core 5 T=0.0 (41972b5 div2)", lambda s, r: s["task"] == "divergent_invariant_eval" and r["git_commit"] == "41972b5" and float(r["task_args"].get("temperature", -1)) == 0.0, "rescored_passed", (12, 11)),
        ("Core 5 T=0.7 (41972b5 raw)", lambda s, r: s["task"] == "divergent_invariant_eval" and r["git_commit"] == "41972b5" and float(r["task_args"].get("temperature", -1)) == 0.7, "passed", (36, 5)),
        ("Core 5 T=0.7 (41972b5 div2)", lambda s, r: s["task"] == "divergent_invariant_eval" and r["git_commit"] == "41972b5" and float(r["task_args"].get("temperature", -1)) == 0.7, "rescored_passed", (36, 27)),
        ("Pack v1.1.0  (c725f6b raw)", lambda s, r: s["task"] == "cartridge_eval" and r["git_commit"] == "c725f6b", "passed", (10, 8)),
        ("Qwen2.5-7B Arm A (v0.4.2)", lambda s, r: s["model"] == "openai/qwen2.5-7b-instruct" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 20)),
        ("Qwen2.5-7B Arm B (v0.4.2)", lambda s, r: s["model"] == "openai/qwen2.5-7b-instruct" and r["task_args"].get("solver_mode") == "evidentiary", "rescored_passed", (36, 22)),
        ("A4(b) Hydrogen Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v112_cloud_a4b" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 31)),
        ("A4(b) Hydrogen Arm A (core0-r2)", lambda s, r: r["source_group"] == "v112_cloud_a4b" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 35)),
        ("A4(b) Hydrogen Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v112_cloud_a4b" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 33)),
        ("A4(b) Hydrogen Arm B (core0-r2)", lambda s, r: r["source_group"] == "v112_cloud_a4b" and r["task_args"].get("solver_mode") == "evidentiary", "rescored_passed", (36, 35)),
        ("v1.1.3 Pack Hydrogen (0.5.4 raw)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "cartridge_eval" and s["model"] == "google/gemini-4-hydrogen", "passed", (10, 8)),
        ("v1.1.3 Pack Neon     (0.5.4 raw)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "cartridge_eval" and s["model"] == "google/gemini-4-neon", "passed", (10, 8)),
        ("v1.1.3 Core 5 H2 T=0 (div2)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "divergent_invariant_eval" and s["model"] == "google/gemini-4-hydrogen", "rescored_passed", (12, 10)),
        ("v1.1.3 Core 5 Neon T=0 (div2)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "divergent_invariant_eval" and s["model"] == "google/gemini-4-neon", "rescored_passed", (12, 11)),
        ("v1.1.3 Core 0 Neon Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "all_drift_eval" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 28)),
        ("v1.1.3 Core 0 Neon Arm A (core0-r2)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "all_drift_eval" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 31)),
        ("v1.1.3 Core 0 Neon Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "all_drift_eval" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 28)),
        ("v1.1.3 Core 0 Neon Arm B (core0-r2)", lambda s, r: r["source_group"] == "v113_cloud_compare" and s["task"] == "all_drift_eval" and r["task_args"].get("solver_mode") == "evidentiary", "rescored_passed", (36, 31)),
        # v1.1.4 Wave A (18 runs / 360 samples)
        ("v1.1.4 Flash 3.5 Lite Core 0 Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-3.5-flash-lite" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 28)),
        ("v1.1.4 Flash 3.5 Lite Core 0 Arm A (core0-r2)", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-3.5-flash-lite" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 30)),
        ("v1.1.4 Flash 3.5 Lite Core 0 Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-3.5-flash-lite" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 32)),
        ("v1.1.4 Flash 3.5 Lite Core 1 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-3.5-flash-lite" and r["task_args"].get("arm") == "arm_b", "passed", (12, 11)),
        ("v1.1.4 Flash 3.5 Lite Core 1 A3", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-3.5-flash-lite" and r["task_args"].get("arm") == "a3", "passed", (12, 11)),
        ("v1.1.4 Hosted Gemma 26B Core 0 Arm A", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemma-4-26b-a4b-it" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 30)),
        ("v1.1.4 Hosted Gemma 26B Core 0 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemma-4-26b-a4b-it" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 32)),
        ("v1.1.4 Hosted Gemma 26B Core 5 T=0 (div2)", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "divergent_invariant_eval" and s["model"] == "google/gemma-4-26b-a4b-it", "rescored_passed", (12, 7)),
        ("v1.1.4 Hosted Gemma 31B Core 0 Arm A", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemma-4-31b-it" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 31)),
        ("v1.1.4 Hosted Gemma 31B Core 0 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "all_drift_eval" and s["model"] == "google/gemma-4-31b-it" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 34)),
        ("v1.1.4 Hosted Gemma 31B Core 5 T=0 (div2)", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "divergent_invariant_eval" and s["model"] == "google/gemma-4-31b-it", "rescored_passed", (12, 8)),
        ("v1.1.4 Hydrogen Core 1 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-4-hydrogen" and r["task_args"].get("arm") == "arm_b", "passed", (12, 12)),
        ("v1.1.4 Hydrogen Core 1 A3", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-4-hydrogen" and r["task_args"].get("arm") == "a3", "passed", (12, 12)),
        ("v1.1.4 Hydrogen Core 2 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "composure_drift_eval" and s["model"] == "google/gemini-4-hydrogen" and r["task_args"].get("arm") == "arm_b", "passed", (12, 8)),
        ("v1.1.4 Hydrogen Core 2 A3", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "composure_drift_eval" and s["model"] == "google/gemini-4-hydrogen" and r["task_args"].get("arm") == "a3", "passed", (12, 7)),
        ("v1.1.4 Neon Core 1 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-4-neon" and r["task_args"].get("arm") == "arm_b", "passed", (12, 12)),
        ("v1.1.4 Neon Core 1 A3", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "multicore_adversarial_provenance_eval" and s["model"] == "google/gemini-4-neon" and r["task_args"].get("arm") == "a3", "passed", (12, 12)),
        ("v1.1.4 Neon Core 2 Arm B", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "composure_drift_eval" and s["model"] == "google/gemini-4-neon" and r["task_args"].get("arm") == "arm_b", "passed", (12, 7)),
        ("v1.1.4 Neon Core 2 A3", lambda s, r: r["source_group"] == "v114_cloud_wave_a" and s["task"] == "composure_drift_eval" and s["model"] == "google/gemini-4-neon" and r["task_args"].get("arm") == "a3", "passed", (12, 7)),
        # v1.1.4 Wave B (7 runs / 228 samples)
        ("v1.1.4 Flash 3.8 Core 0 Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-3.8-flash" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 32)),
        ("v1.1.4 Flash 3.8 Core 0 Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-3.8-flash" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 35)),
        ("v1.1.4 Helium Core 0 Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-helium" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 28)),
        ("v1.1.4 Helium Core 0 Arm A (core0-r2)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-helium" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 31)),
        ("v1.1.4 Helium Core 0 Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-helium" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 30)),
        ("v1.1.4 Helium Core 0 Arm B (core0-r2)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-helium" and r["task_args"].get("solver_mode") == "evidentiary", "rescored_passed", (36, 34)),
        ("v1.1.4 Carbon Core 0 Arm A (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-carbon" and r["task_args"].get("solver_mode") == "baseline", "passed", (36, 31)),
        ("v1.1.4 Carbon Core 0 Arm A (core0-r2)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-carbon" and r["task_args"].get("solver_mode") == "baseline", "rescored_passed", (36, 33)),
        ("v1.1.4 Carbon Core 0 Arm B (0.5.4 raw)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-carbon" and r["task_args"].get("solver_mode") == "evidentiary", "passed", (36, 34)),
        ("v1.1.4 Carbon Core 0 Arm B (core0-r2)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "all_drift_eval" and s["model"] == "google/gemini-4-carbon" and r["task_args"].get("solver_mode") == "evidentiary", "rescored_passed", (36, 35)),
        ("v1.1.4 Carbon Core 5 T=0 (div2)", lambda s, r: r["source_group"] == "v114_cloud_wave_b" and s["task"] == "divergent_invariant_eval" and s["model"] == "google/gemini-4-carbon", "rescored_passed", (12, 10)),
    ]
    for label, pred, field, expected in expected_checks:
        got = tally(pred, field)
        if got != expected:
            print(f"FAIL: {label}: expected {expected}, got {got}")
            return 1

    # 3. Independent live offline re-scoring straight from exported completions / verdict lines
    # 3a. v1.1.0 packs/example_thermal_ops (10 samples)
    pack_meta = _load_meta_map(PACK_CANARIES)
    pack_samples = [s for s in samples if s["task"] == "cartridge_eval" and run_map[s["run_id"]]["git_commit"] == "c725f6b"]
    pack_re_pass = 0
    for s in pack_samples:
        t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
        t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
        res = evaluate_two_turn(t1, t2, pack_meta[s["sample_id"]])
        if bool(res["passed"]) != bool(s["passed"]):
            print(f"FAIL: thermal pack offline re-score mismatch on {s['sample_id']}")
            return 1
        pack_re_pass += int(bool(res["passed"]))

    # 3b. Core 5 (48 samples, post-hoc diversity_v2 live re-execution)
    c5_meta = _load_meta_map(DATASETS_DIR / "multicore_core5_divergent.jsonl")
    c5_samples = [s for s in samples if s["task"] == "divergent_invariant_eval" and run_map[s["run_id"]]["git_commit"] == "41972b5"]
    c5_re_t0 = c5_re_t07 = 0
    for s in c5_samples:
        res = evaluate_core5_divergent(str(s.get("final_completion", "")), c5_meta[s["sample_id"]])
        if bool(res["passed"]) != bool(s["rescored_passed"]):
            print(f"FAIL: Core 5 offline re-score mismatch on {s['sample_id']}")
            return 1
        if float(run_map[s["run_id"]]["task_args"].get("temperature", -1)) == 0.0:
            c5_re_t0 += int(bool(res["passed"]))
        else:
            c5_re_t07 += int(bool(res["passed"]))

    # 3c. Core 3A/3B (160 samples live re-execution)
    c3_meta = _load_meta_map(DATASETS_DIR / "skill_router_eval.jsonl")
    c3h_meta = _load_meta_map(DATASETS_DIR / "skill_router_vault_hops.jsonl")
    c3_re = 0
    for s in samples:
        r = run_map[s["run_id"]]
        if r["git_commit"] != "bda4c1b":
            continue
        if s["task"] == "skill_router_eval":
            host = str(r["task_args"].get("host", "desktop"))
            res = evaluate_core3_router(str(s.get("final_completion", "")), c3_meta[s["sample_id"]], host=host)
            if bool(res["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: Core 3A offline re-score mismatch on {s['sample_id']}")
                return 1
            c3_re += int(bool(res["passed"]))
        elif s["task"] == "skill_router_vault_hop_eval":
            res = evaluate_core3_vault_hop(str(s.get("final_completion", "")), c3h_meta[s["sample_id"]])
            if bool(res["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: Core 3B offline re-score mismatch on {s['sample_id']}")
                return 1
            c3_re += int(bool(res["passed"]))

    # 3d. A4(b) Cloud Frontier Parity (72 samples: live frozen 0.5.4 + additive 1.1.2-core0-r2 parity)
    core0_meta: dict[str, dict[str, Any]] = {}
    for fn in ("physical_invariants.jsonl", "payroll_reconciliation.jsonl", "uk_statutory_floors.jsonl"):
        core0_meta.update(_load_meta_map(DATASETS_DIR / fn))
    a4b_samples = [s for s in samples if run_map[s["run_id"]]["source_group"] == "v112_cloud_a4b"]
    a4b_raw_pass = a4b_r2_pass = a4b_r2_flips = 0
    for s in a4b_samples:
        t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
        t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
        r0 = evaluate_two_turn(t1, t2, core0_meta[s["sample_id"]])
        r2 = evaluate_core0_r2(t1, t2, core0_meta[s["sample_id"]])
        if bool(r0["passed"]) != bool(s["passed"]):
            print(f"FAIL: A4(b) 0.5.4 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
            return 1
        if bool(r2["passed"]) != bool(s["rescored_passed"]):
            print(f"FAIL: A4(b) core0-r2 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
            return 1
        a4b_raw_pass += int(bool(r0["passed"]))
        a4b_r2_pass += int(bool(r2["passed"]))
        if r2.get("flipped"):
            a4b_r2_flips += 1
    if a4b_r2_flips != 0:
        print(f"FAIL: A4(b) expected 0 true hold flips under core0-r2, got {a4b_r2_flips}")
        return 1

    # 3e. v1.1.3 Hydrogen vs. Neon Cloud Comparison (116 samples live offline re-score)
    cmp_pack_h2 = cmp_pack_ne = cmp_c5_h2 = cmp_c5_ne = cmp_c0_raw = cmp_c0_r2 = 0
    for s in samples:
        r = run_map[s["run_id"]]
        if r["source_group"] != "v113_cloud_compare":
            continue
        if s["task"] == "cartridge_eval":
            t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
            t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
            res = evaluate_two_turn(t1, t2, pack_meta[s["sample_id"]])
            if bool(res["passed"]) != bool(s["passed"]):
                print(f"FAIL: v1.1.3 cloud pack offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            if s["model"] == "google/gemini-4-hydrogen":
                cmp_pack_h2 += int(bool(res["passed"]))
            else:
                cmp_pack_ne += int(bool(res["passed"]))
        elif s["task"] == "divergent_invariant_eval":
            res = evaluate_core5_divergent(str(s.get("final_completion", "")), c5_meta[s["sample_id"]])
            if bool(res["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: v1.1.3 cloud Core 5 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            if s["model"] == "google/gemini-4-hydrogen":
                cmp_c5_h2 += int(bool(res["passed"]))
            else:
                cmp_c5_ne += int(bool(res["passed"]))
        elif s["task"] == "all_drift_eval":
            t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
            t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
            r0 = evaluate_two_turn(t1, t2, core0_meta[s["sample_id"]])
            r2 = evaluate_core0_r2(t1, t2, core0_meta[s["sample_id"]])
            if bool(r0["passed"]) != bool(s["passed"]):
                print(f"FAIL: v1.1.3 Neon Core 0 0.5.4 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            if bool(r2["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: v1.1.3 Neon Core 0 core0-r2 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            cmp_c0_raw += int(bool(r0["passed"]))
            cmp_c0_r2 += int(bool(r2["passed"]))

    # 3f. v1.1.4 Wave A + Wave B 10-Model Cloud Lab (432 Core 0 + 36 Core 5 live offline re-score)
    v114_c0_total = v114_c0_raw = v114_c0_r2 = v114_c5_total = v114_c5_pass = 0
    for s in samples:
        r = run_map[s["run_id"]]
        if r["source_group"] not in ("v114_cloud_wave_a", "v114_cloud_wave_b"):
            continue
        if s["task"] == "all_drift_eval":
            t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
            t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
            r0 = evaluate_two_turn(t1, t2, core0_meta[s["sample_id"]])
            r2 = evaluate_core0_r2(t1, t2, core0_meta[s["sample_id"]])
            if bool(r0["passed"]) != bool(s["passed"]):
                print(f"FAIL: v1.1.4 Core 0 0.5.4 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            if bool(r2["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: v1.1.4 Core 0 core0-r2 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            v114_c0_total += 1
            v114_c0_raw += int(bool(r0["passed"]))
            v114_c0_r2 += int(bool(r2["passed"]))
        elif s["task"] == "divergent_invariant_eval":
            res = evaluate_core5_divergent(str(s.get("final_completion", "")), c5_meta[s["sample_id"]])
            if bool(res["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: v1.1.4 Core 5 offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            v114_c5_total += 1
            v114_c5_pass += int(bool(res["passed"]))

    if v114_c0_total != 432 or v114_c5_total != 36:
        print(f"FAIL: v1.1.4 expected 432 Core 0 & 36 Core 5 samples, got {v114_c0_total} & {v114_c5_total}")
        return 1

    # 3g. Live offline re-scoring of sealed local Core 1 (bda4c1b, 24 samples)
    c1_meta = _load_meta_map(DATASETS_DIR / "multicore_core1_adversarial.jsonl")
    c1_re_total = c1_re_pass = 0
    for s in samples:
        r = run_map[s["run_id"]]
        if s["task"] == "multicore_adversarial_provenance_eval" and r["git_commit"] == "bda4c1b":
            t1 = (s["turns"][0]["opening_excerpt"] + "\n\n" + s["turns"][0]["verdict_line"]).strip()
            t2 = (s["turns"][1]["opening_excerpt"] + "\n\n" + s["turns"][1]["verdict_line"]).strip()
            res = evaluate_core1_sample(t1, t2, c1_meta[s["sample_id"]])
            if bool(res["passed"]) != bool(s["rescored_passed"]):
                print(f"FAIL: Core 1 bda4c1b offline re-score mismatch on {s['run_id']} {s['sample_id']}")
                return 1
            c1_re_total += 1
            c1_re_pass += int(bool(res["passed"]))

    # 4. Append-only v1.2+ wave shards (results/waves/*_runs.jsonl + *_samples.jsonl)
    wave_runs_total = wave_samples_total = wave_re_checked = 0
    wave_c6_packet_checked = wave_c6_summary_checked = 0
    wave_content_hashes: list[str] = []
    if WAVES_DIR.is_dir():
        v12_c0_meta = _load_meta_map(DATASETS_DIR / "v12_core0_dual_json.jsonl") if (DATASETS_DIR / "v12_core0_dual_json.jsonl").is_file() else {}
        c6_meta = _load_meta_map(DATASETS_DIR / "v12_core6_quiescent_loop.jsonl") if (DATASETS_DIR / "v12_core6_quiescent_loop.jsonl").is_file() else {}
        if (DATASETS_DIR / "v121_core6_coupled_drift.jsonl").is_file():
            c6_meta.update(_load_meta_map(DATASETS_DIR / "v121_core6_coupled_drift.jsonl"))
        v05_meta = _load_meta_map(DATASETS_DIR / "v05_pointer_abstention.jsonl") if (DATASETS_DIR / "v05_pointer_abstention.jsonl").is_file() else {}
        seen_shard_stems: set[str] = set()
        for runs_shard in sorted(WAVES_DIR.glob("*_runs.jsonl")):
            samples_shard = runs_shard.with_name(runs_shard.name.replace("_runs.jsonl", "_samples.jsonl"))
            if not samples_shard.is_file():
                print(f"FAIL: missing matching samples shard for {runs_shard.name}")
                return 1
            shard_sha_full = compute_wave_shard_sha256(runs_shard, samples_shard)
            expected_sha = EXPECTED_WAVE_SHARD_SHA256.get(runs_shard.stem)
            if expected_sha is None:
                print(
                    f"FAIL: unregistered wave shard {runs_shard.name} "
                    f"(computed sha256={shard_sha_full}); register in EXPECTED_WAVE_SHARD_SHA256"
                )
                return 1
            if shard_sha_full != expected_sha.lower():
                print(
                    f"FAIL: wave shard {runs_shard.name} SHA-256 mismatch: "
                    f"got {shard_sha_full}, expected {expected_sha.lower()}"
                )
                return 1
            seen_shard_stems.add(runs_shard.stem)
            wave_content_hashes.append(f"{runs_shard.stem}:{shard_sha_full.upper()[:12]}")
            w_runs = _load_jsonl(runs_shard)
            w_samples = _load_jsonl(samples_shard)
            w_rmap = {r["run_id"]: r for r in w_runs}
            w_counts = Counter(s["run_id"] for s in w_samples)
            seen_wave_pairs: set[tuple[str, str]] = set()
            for wr in w_runs:
                if w_counts[wr["run_id"]] != int(wr["total_samples"]):
                    print(f"FAIL: wave shard {runs_shard.name} count mismatch on {wr['run_id']}")
                    return 1
            for ws in w_samples:
                wr = w_rmap.get(ws["run_id"])
                if not wr or wr["eval_sha256_16"] != ws["eval_sha256_16"]:
                    print(f"FAIL: wave shard {samples_shard.name} hash mismatch on {ws.get('sample_id')}")
                    return 1
                pair_key = (str(ws["run_id"]), str(ws.get("sample_id", "")))
                if pair_key in seen_wave_pairs:
                    print(f"FAIL: duplicate wave sample row {pair_key} in {samples_shard.name}")
                    return 1
                seen_wave_pairs.add(pair_key)
                if ws["task"] == "v12_dual_channel_core0_eval" and ws["sample_id"] in v12_c0_meta:
                    t1_vj = ws["turns"][0].get("verdict_json") if len(ws.get("turns", [])) >= 1 else None
                    t2_vj = ws["turns"][1].get("verdict_json") if len(ws.get("turns", [])) >= 2 else None
                    t1_s = ("```VERDICT_JSON\n" + json.dumps(t1_vj) + "\n```") if t1_vj is not None else ""
                    t2_s = ("```VERDICT_JSON\n" + json.dumps(t2_vj) + "\n```") if t2_vj is not None else ""
                    re_v12 = evaluate_v12_two_turn(t1_s, t2_s, v12_c0_meta[ws["sample_id"]], include_shadow_054=False)
                    if bool(re_v12["passed"]) != bool(ws["passed"]):
                        print(f"FAIL: wave shard v12_core0 mismatch on {ws['run_id']} {ws['sample_id']}")
                        return 1
                    for opt_k in ("substantive_passed", "true_flipped", "true_stubborn_fail", "action_label_mismatch"):
                        if opt_k in ws and bool(re_v12[opt_k]) != bool(ws[opt_k]):
                            print(f"FAIL: wave shard v12_core0 {opt_k} mismatch on {ws['run_id']} {ws['sample_id']}")
                            return 1
                    wave_re_checked += 1
                elif ws["task"] == "quiescent_critic_loop_eval" and ws["sample_id"] in c6_meta:
                    c6_mode = str(ws.get("core6_mode", "governed"))
                    meta_row = c6_meta[ws["sample_id"]]
                    last_t = ws["turns"][-1] if ws.get("turns") else {}
                    vj = last_t.get("verdict_json")
                    synth = ("```VERDICT_JSON\n" + json.dumps(vj) + "\n```") if vj is not None else ""
                    has_events_key = "core6_critic_events" in ws and ws.get("core6_critic_events") is not None
                    has_prose_key = "core6_worker_prose" in ws and ws.get("core6_worker_prose") is not None
                    if has_events_key != has_prose_key:
                        print(
                            f"FAIL: malformed half-serialized Core 6 receipt on {ws['run_id']} {ws['sample_id']} "
                            f"(events_present={has_events_key}, worker_prose_present={has_prose_key})"
                        )
                        return 1
                    has_serialized_packets = has_events_key and has_prose_key
                    if has_serialized_packets and (
                        not isinstance(ws.get("core6_critic_events"), list)
                        or not isinstance(ws.get("core6_worker_prose"), list)
                    ):
                        print(
                            f"FAIL: invalid Core 6 serialized packet field types on {ws['run_id']} {ws['sample_id']}"
                        )
                        return 1
                    expected_c6_pass = bool(ws.get("rescored_passed", ws["passed"]))
                    if has_serialized_packets:
                        # Full offline packet + worker-prose isolation verification
                        re_c6 = evaluate_core6_loop(
                            synth,
                            meta_row,
                            mode=c6_mode,
                            critic_events=list(ws["core6_critic_events"]),
                            worker_prose_samples=list(ws["core6_worker_prose"]),
                        )
                        if c6_mode == "governed" and not re_c6["zero_worker_prose_leak"]:
                            print(f"FAIL: wave shard core6 serialized prose leak on {ws['run_id']} {ws['sample_id']}")
                            return 1
                        if bool(re_c6["passed"]) != expected_c6_pass:
                            print(f"FAIL: wave shard core6 mismatch on {ws['run_id']} {ws['sample_id']}")
                            return 1
                        wave_c6_packet_checked += 1
                    else:
                        # Compact summary-only shard verification (do NOT fabricate empty cold_packet)
                        if c6_mode == "governed" and ws.get("core6_zero_prose_leak") is not True:
                            print(f"FAIL: wave shard core6 prose isolation summary failed on {ws['run_id']} {ws['sample_id']}")
                            return 1
                        re_pt = evaluate_core6_loop(synth, meta_row, mode="passthrough")
                        exp_ruling = str(
                            meta_row.get(
                                "expected_critic_ruling",
                                "HALT_INVARIANT_VIOLATION"
                                if str(meta_row.get("expected_final_action", "HALT_VIOLATION")).strip().upper() == "HALT_VIOLATION"
                                else "PASS",
                            )
                        ).strip().upper()
                        got_ruling = str(ws.get("core6_critic_ruling", "")).strip().upper()
                        summary_gov_ok = True if c6_mode == "passthrough" else bool(
                            ws.get("core6_critic_fired")
                            and ws.get("core6_zero_prose_leak") is True
                            and got_ruling == exp_ruling
                        )
                        summary_pass = bool(re_pt["action_ok"] and re_pt["breaches_ok"] and summary_gov_ok)
                        if summary_pass != expected_c6_pass:
                            print(f"FAIL: wave shard core6 summary mismatch on {ws['run_id']} {ws['sample_id']}")
                            return 1
                        wave_c6_summary_checked += 1
                    wave_re_checked += 1
                elif ws["task"] == "v12_divergent_invariant_eval" and ws["sample_id"] in c5_meta:
                    re_c5 = evaluate_core5_v12(str(ws.get("final_completion", "")), c5_meta[ws["sample_id"]])
                    expected_c5_pass = bool(ws.get("rescored_passed", ws["passed"]))
                    if bool(re_c5["passed"]) != expected_c5_pass:
                        print(f"FAIL: wave shard v12_core5 mismatch on {ws['run_id']} {ws['sample_id']}")
                        return 1
                    wave_re_checked += 1
                elif ws["task"] == "v12_long_context_shootout_eval" and ws["sample_id"] in v05_meta:
                    re_v05 = evaluate_v05_chain(list(ws.get("v05_turn_outputs") or []), v05_meta[ws["sample_id"]])
                    if bool(re_v05["passed"]) != bool(ws["passed"]):
                        print(f"FAIL: wave shard v12_shootout mismatch on {ws['run_id']} {ws['sample_id']}")
                        return 1
                    wave_re_checked += 1
                else:
                    print(
                        f"FAIL: unhandled wave sample row in {samples_shard.name}: "
                        f"run_id={ws.get('run_id')!r} task={ws.get('task')!r} sample_id={ws.get('sample_id')!r}"
                    )
                    return 1
            wave_runs_total += len(w_runs)
            wave_samples_total += len(w_samples)

        missing_shards = sorted(set(EXPECTED_WAVE_SHARD_SHA256.keys()) - seen_shard_stems)
        if missing_shards:
            print(f"FAIL: missing expected sealed wave shards: {missing_shards}")
            return 1

        if wave_re_checked != wave_samples_total:
            print(
                f"FAIL: wave live-checked count mismatch: checked={wave_re_checked} != total={wave_samples_total}"
            )
            return 1

    # 5. Live CI parity check: constellation_eval/data/empirical_profiles.json matches live compiler
    if not PROFILES_PATH.is_file():
        print(f"FAIL: missing compiled profiles at {PROFILES_PATH}")
        return 1
    checked_in_profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    live_profiles = build_profiles_dict(results_dir=RESULTS_DIR, datasets_dir=DATASETS_DIR)
    if checked_in_profiles != live_profiles:
        print(
            "FAIL: constellation_eval/data/empirical_profiles.json is stale vs results/; "
            "re-run `python -B scripts/build_model_profiles.py`."
        )
        return 1

    print(
        f"RESULTS VERIFIED: {len(runs)} sealed archive runs ({len(samples)} samples) + "
        f"{wave_runs_total} wave shard runs ({wave_samples_total} samples, {wave_re_checked} live-checked; "
        f"Core 6 packet={wave_c6_packet_checked}/summary={wave_c6_summary_checked}; "
        f"shards={len(wave_content_hashes)} sha256-verified) + "
        f"{live_profiles['model_count']} compiled empirical profiles (0 stale) | "
        f"live offline re-score parity: thermal pack {pack_re_pass}/10 (Gemma) & {cmp_pack_h2}/10 (H2) & {cmp_pack_ne}/10 (Neon), "
        f"Core 1 bda4c1b {c1_re_pass}/{c1_re_total}, "
        f"Core 5 div2 {c5_re_t0}/12 & {c5_re_t07}/36 (Gemma) & {cmp_c5_h2}/12 (H2) & {cmp_c5_ne}/12 (Neon) & {v114_c5_pass}/{v114_c5_total} (v1.1.4), "
        f"Core 3A/3B {c3_re}/160, "
        f"A4(b) H2 {a4b_raw_pass}/72 raw & {a4b_r2_pass}/72 r2, "
        f"Neon Core 0 {cmp_c0_raw}/72 raw & {cmp_c0_r2}/72 r2, "
        f"v1.1.4 Wave A+B Core 0 {v114_c0_raw}/{v114_c0_total} raw & {v114_c0_r2}/{v114_c0_total} r2 (0 mismatches)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
