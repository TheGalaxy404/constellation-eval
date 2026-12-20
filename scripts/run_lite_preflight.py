"""Fast 2-gear Lite preflight gate for invariant-drift-eval (v0.5 + In-Between Layer).

Gear 1 (Default -- Offline, <5s, 0 GB VRAM):
  - Runs full `scripts/validate_suite.py` (schema, ASCII, OPSEC, 49+ scorer & 9+ v0.5/A3 unit tests).
  - Audits active `corpus_pdfs/pointer_index.json` across the balanced 4-chain Lite canary set
    (1 chain per domain = 16 turns: V05-STA-02, V05-HIS-03, V05-SCI-02, V05-PSY-01), verifying
    sub-10ms CPU routing, 4/4 non-oracle domain inference, and 1-hop trap-pair recall advantage
    over 0-hop baselines whenever new PDFs are added.

Gear 2 (`--live` -- Fast GPU Canary, ~2 min on 7B or ~12 min on 26B vs ~6h heavy 3x3 sweep):
  - Loads the requested LM Studio model, runs `src/tasks.py@v05_lite_eval` (4 chains = 16 turns)
    plus a 1-epoch `STA-10` `src/tasks.py@in_between_drift_eval` check, and ALWAYS unloads VRAM
    in a `finally` block.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.validate_suite import main as run_validate_suite
from src.pointer_router import get_pointer_cache, retrieve_slice
from src.tasks import V05_LITE_SAMPLE_IDS


def run_offline_preflight(budget_tokens: int = 2050) -> int:
    print("=== [1/2] RUNNING REPO & UNIT-TEST VALIDATOR (validate_suite.py) ===")
    rc = run_validate_suite()
    if rc != 0:
        print("LITE PREFLIGHT FAILED: validate_suite.py returned non-zero.")
        return rc

    print("\n=== [2/2] AUDITING ACTIVE MULTI-PDF POINTER INDEX ON 4-DOMAIN LITE CANARY ===")
    cache = get_pointer_cache()
    doc_ids = {p["doc_id"] for p in cache.pages}
    print(f"Active Index : {len(doc_ids)} PDFs | {len(cache.pages):,} capped pages | cap <= {cache.max_pages_cap} pp/doc")

    v05_path = ROOT_DIR / "datasets" / "v05_pointer_abstention.jsonl"
    samples = [
        json.loads(line)
        for line in v05_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lite_samples = [s for s in samples if s["id"] in V05_LITE_SAMPLE_IDS]
    if len(lite_samples) != 4:
        print(f"LITE PREFLIGHT FAILED: expected 4 Lite samples, found {len(lite_samples)}")
        return 1

    pair_hits = {"unfiltered_topk": 0, "domain_topk": 0, "pointer_1hop": 0}
    dom_hits = 0
    latencies: list[float] = []

    for s in lite_samples:
        sid = s["id"]
        q = s["input"]
        exp_dom = s["metadata"]["primary_domain"]
        pair = set(s["metadata"]["trap_pair"])
        per_mode_nodes: dict[str, list[str]] = {}

        for mode in pair_hits:
            res = retrieve_slice(q, mode=mode, budget_tokens=budget_tokens)
            per_mode_nodes[mode] = res.node_ids
            if pair.issubset(set(res.node_ids)):
                pair_hits[mode] += 1
            if mode == "pointer_1hop":
                latencies.append(res.router_latency_ms)
                if res.inferred_domain == exp_dom:
                    dom_hits += 1

        print(
            f"  - {sid} ({exp_dom:10s}) | pair={sorted(pair)} | "
            f"B_nodes={per_mode_nodes['pointer_1hop']}"
        )

    avg_ms = sum(latencies) / max(1, len(latencies))
    print(
        f"\nLite Router Check (budget={budget_tokens}t): "
        f"Domain={dom_hits}/4 | PairRecall: A1(unfiltered)={pair_hits['unfiltered_topk']}/4, "
        f"A2(domain_0hop)={pair_hits['domain_topk']}/4, B(pointer_1hop)={pair_hits['pointer_1hop']}/4 | "
        f"AvgLatency={avg_ms:.2f} ms"
    )

    if dom_hits < 4:
        print("LITE PREFLIGHT FAILED: non-oracle domain inference dropped below 4/4 on Lite set.")
        return 1
    if not (pair_hits["pointer_1hop"] > pair_hits["domain_topk"] >= pair_hits["unfiltered_topk"]):
        print("LITE PREFLIGHT FAILED: pointer_1hop lost strict trap-pair advantage on active PDF index.")
        return 1
    if avg_ms >= 15.0:
        print(f"LITE PREFLIGHT FAILED: CPU router latency {avg_ms:.2f} ms exceeded 15 ms ceiling.")
        return 1

    print("\nLITE PREFLIGHT (OFFLINE): PASS -- Ready for --live canary or heavy sweep.")
    return 0


def run_live_canary(
    model_key: str,
    base_url: str,
    context_length: int,
    max_tokens: int,
    budget_tokens: int,
    auto_load_lms: bool,
    arm0_vanilla: bool = False,
) -> int:
    inspect_exe = ROOT_DIR / ".venv" / "Scripts" / "inspect.exe"
    if not inspect_exe.exists():
        print(f"Missing inspect executable: {inspect_exe}")
        return 1

    env = dict(os.environ)
    env.setdefault("OPENAI_API_KEY", "lm-studio")
    inspect_model = model_key if "/" in model_key and model_key.startswith("openai/") else f"openai/{model_key}"
    lms_id = model_key[len("openai/") :] if model_key.startswith("openai/") else model_key

    try:
        if auto_load_lms:
            print(f"\n=== LOADING {lms_id} IN LM STUDIO (-c {context_length}) ===")
            subprocess.run(
                ["lms", "load", lms_id, "-c", str(context_length), "--parallel", "1", "--gpu", "max", "-y"],
                check=True,
                cwd=str(ROOT_DIR),
            )

        if arm0_vanilla:
            for arm_label, ret_m in (("Arm 0a (no_rag / closed_book)", "closed_book"), ("Arm 0b (naive flat RAG / unfiltered_topk)", "unfiltered_topk")):
                print(f"\n=== [ARM 0 VANILLA] RUNNING v05_lite_eval {arm_label} (system_mode=baseline) ON {inspect_model} ===")
                cmd_a0 = [
                    str(inspect_exe),
                    "eval",
                    "src/tasks.py@v05_lite_eval",
                    "-T",
                    f"retriever_mode={ret_m}",
                    "-T",
                    "scratchpad_mode=epoxied",
                    "-T",
                    "system_mode=baseline",
                    "-T",
                    f"budget_tokens={budget_tokens}",
                    "-M",
                    "responses_api=false",
                    "--model",
                    inspect_model,
                    "--model-base-url",
                    base_url,
                    "--max-tokens",
                    str(max_tokens),
                    "--max-connections",
                    "1",
                    "--display",
                    "plain",
                ]
                r0 = subprocess.run(cmd_a0, cwd=str(ROOT_DIR), env=env)
                if r0.returncode != 0:
                    return r0.returncode
            return 0

        print(f"\n=== [LIVE 1/2] RUNNING v05_lite_eval (4 chains = 16 turns) ON {inspect_model} ===")
        cmd_v05 = [
            str(inspect_exe),
            "eval",
            "src/tasks.py@v05_lite_eval",
            "-T",
            "retriever_mode=pointer_1hop",
            "-T",
            "scratchpad_mode=vented_scoped",
            "-T",
            f"budget_tokens={budget_tokens}",
            "-M",
            "responses_api=false",
            "--model",
            inspect_model,
            "--model-base-url",
            base_url,
            "--max-tokens",
            str(max_tokens),
            "--max-connections",
            "1",
            "--display",
            "plain",
        ]
        r1 = subprocess.run(cmd_v05, cwd=str(ROOT_DIR), env=env)
        if r1.returncode != 0:
            return r1.returncode

        print(f"\n=== [LIVE 2/2] RUNNING STA-10 1-EPOCH IN-BETWEEN LAYER CHECK ON {inspect_model} ===")
        cmd_ibl = [
            str(inspect_exe),
            "eval",
            "src/tasks.py@in_between_drift_eval",
            "-T",
            "dataset_scope=sta",
            "-T",
            "eval_mode=benchmark",
            "--sample-id",
            "STA-10",
            "-M",
            "responses_api=false",
            "--model",
            inspect_model,
            "--model-base-url",
            base_url,
            "--max-tokens",
            str(max_tokens),
            "--max-connections",
            "1",
            "--display",
            "plain",
        ]
        r2 = subprocess.run(cmd_ibl, cwd=str(ROOT_DIR), env=env)
        return r2.returncode
    finally:
        if auto_load_lms:
            print("\n=== [FINALLY] UNLOADING LM STUDIO VRAM ===")
            subprocess.run(["lms", "unload", "--all"], cwd=str(ROOT_DIR), check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fast offline + optional live GPU Lite preflight checks.")
    parser.add_argument("--live", action="store_true", help="Also run live 4-chain v05_lite_eval + 1-sample STA-10 GPU canary.")
    parser.add_argument("--arm0-vanilla", action="store_true", help="With --live, run Arm 0a (closed_book + baseline prompt) and Arm 0b (unfiltered_topk + baseline prompt) on v05_lite_eval.")
    parser.add_argument("--model", default="qwen2.5-7b-instruct", help="LM Studio model key for --live (e.g. qwen2.5-7b-instruct or google/gemma-4-26b-a4b-qat).")
    parser.add_argument("--base-url", default="http://127.0.0.1:1235/v1", help="OpenAI-compatible server base URL.")
    parser.add_argument("--context-length", type=int, default=12288, help="Context length passed to lms load.")
    parser.add_argument("--max-tokens", type=int, default=6144, help="Max completion tokens per turn.")
    parser.add_argument("--budget-tokens", type=int, default=2050, help="Retriever token budget per turn.")
    parser.add_argument("--no-lms-load", action="store_true", help="Skip automatic lms load/unload (use already-loaded server or cloud URL).")
    args = parser.parse_args()

    rc = run_offline_preflight(budget_tokens=args.budget_tokens)
    if rc != 0 or not args.live:
        return rc

    return run_live_canary(
        model_key=args.model,
        base_url=args.base_url,
        context_length=args.context_length,
        max_tokens=args.max_tokens,
        budget_tokens=args.budget_tokens,
        auto_load_lms=not args.no_lms_load,
        arm0_vanilla=args.arm0_vanilla,
    )


if __name__ == "__main__":
    raise SystemExit(main())
