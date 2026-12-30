"""Export Inspect AI .eval archives into append-only results/waves/<wave_id>_*.jsonl shards.

Leaves the frozen v0.4-v1.1.4 archive (results/runs_manifest.jsonl & results/samples_ledger.jsonl)
strictly untouched at 0 bytes diff while guaranteeing 100% offline live re-scoring parity in
scripts/verify_results.py for v1.2+ Core 0 dual-JSON, Core 5, and Core 6 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai.log import read_eval_log

from src.scorers import evaluate_v05_chain
from src.scorers_v12 import (
    SCORER_V12_VERSION,
    evaluate_core5_v12,
    evaluate_core6_loop,
    evaluate_v12_two_turn,
    extract_verdict_json,
)

WAVES_DIR = ROOT_DIR / "results" / "waves"
DATASETS_DIR = ROOT_DIR / "datasets"
VERDICT_LINE_RE = re.compile(r"(?im)^[^\S\r\n]*[*_`#>\-\s]*(FINAL\s+VERDICT\s*:.*)$")
MAX_VERDICT_LEN = 640
MAX_OPENING_LEN = 240


def _sha16_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16].upper()


def _sha16_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16].upper()


def _extract_verdict_line(text: str) -> str:
    matches = VERDICT_LINE_RE.findall(text or "")
    if matches:
        return re.sub(r"\s+", " ", matches[-1]).strip()[:MAX_VERDICT_LEN]
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1][:MAX_VERDICT_LEN] if lines else ""


def _extract_opening(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())[:MAX_OPENING_LEN]


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _load_meta_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {str(r["id"]): dict(r.get("metadata") or {}) for r in rows}


def export_wave_shard(
    wave_id: str,
    logs_dir: Path | list[Path] | tuple[Path, ...],
    out_dir: Path = WAVES_DIR,
) -> tuple[Path, Path, int, int]:
    """Export all .eval files under one or more logs_dir paths into <wave_id>_{runs,samples}.jsonl."""
    clean_id = re.sub(r"[^A-Za-z0-9_\-]", "_", wave_id.strip())
    if not clean_id:
        raise ValueError("wave_id must be non-empty")
    dir_list = [Path(logs_dir)] if isinstance(logs_dir, (str, Path)) else [Path(d) for d in logs_dir]
    seen_shas: set[str] = set()
    eval_files: list[Path] = []
    for d in dir_list:
        for p in sorted(d.rglob("*.eval")):
            if "preflight" in p.parts:
                continue
            sha16 = _sha16_bytes(p.read_bytes())
            if sha16 in seen_shas:
                continue
            seen_shas.add(sha16)
            eval_files.append(p)
    if not eval_files:
        raise FileNotFoundError(f"No .eval archives found under {dir_list}")

    v12_c0_meta = _load_meta_map(DATASETS_DIR / "v12_core0_dual_json.jsonl")
    c6_meta = _load_meta_map(DATASETS_DIR / "v12_core6_quiescent_loop.jsonl")
    c6_meta.update(_load_meta_map(DATASETS_DIR / "v121_core6_coupled_drift.jsonl"))
    c5_meta = _load_meta_map(DATASETS_DIR / "multicore_core5_divergent.jsonl")
    v05_meta = _load_meta_map(DATASETS_DIR / "v05_pointer_abstention.jsonl")

    run_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []

    for p in eval_files:
        sha16 = _sha16_bytes(p.read_bytes())
        log = read_eval_log(str(p))
        run_id = p.stem
        task_name = str(log.eval.task)
        model_name = str(log.eval.model)
        git_commit = str((log.eval.revision.commit if log.eval.revision else "") or "")[:7]
        task_args = _json_safe(dict(log.eval.task_args or {}))
        scores_dict = {
            sc.name: {k: v.value for k, v in (sc.metrics or {}).items()}
            for sc in ((log.results.scores if log.results and log.results.scores else []) or [])
        }
        usage_dict = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        if log.stats and log.stats.model_usage:
            mu = list(log.stats.model_usage.values())[0]
            usage_dict = {
                "input_tokens": int(mu.input_tokens or 0),
                "output_tokens": int(mu.output_tokens or 0),
                "reasoning_tokens": int(mu.reasoning_tokens or 0),
            }

        gen_cfg: dict[str, Any] = {}
        mgc = getattr(log.eval, "model_generate_config", None)
        if mgc is not None:
            for cfg_k in ("temperature", "seed", "max_tokens", "top_p", "reasoning_effort"):
                cfg_v = getattr(mgc, cfg_k, None)
                if cfg_v is not None:
                    gen_cfg[cfg_k] = _json_safe(cfg_v)

        samples = list(log.samples or [])
        run_rec: dict[str, Any] = {
            "run_id": run_id,
            "wave_id": clean_id,
            "eval_sha256_16": sha16,
            "created": str(log.eval.created or ""),
            "git_commit": git_commit,
            "git_dirty": False,
            "task": task_name,
            "model": model_name,
            "task_args": task_args,
            "status": str(log.status),
            "total_samples": len(samples),
            "scores": scores_dict,
            "usage": usage_dict,
        }
        if gen_cfg:
            run_rec["generate_config"] = gen_cfg
        run_rows.append(run_rec)

        for s in samples:
            sid = str(s.id)
            sc_name = list(s.scores.keys())[0]
            sc_obj = s.scores[sc_name]
            passed = str(sc_obj.value) == "C"
            asst_msgs = [m.text for m in s.messages if m.role == "assistant"]
            turns = []
            for txt in asst_msgs:
                vj, _err = extract_verdict_json(txt)
                t_rec: dict[str, Any] = {
                    "verdict_line": _extract_verdict_line(txt),
                    "opening_excerpt": _extract_opening(txt),
                    "completion_sha256_16": _sha16_text(txt),
                }
                if vj is not None:
                    t_rec["verdict_json"] = _json_safe(vj)
                turns.append(t_rec)

            row: dict[str, Any] = {
                "run_id": run_id,
                "wave_id": clean_id,
                "eval_sha256_16": sha16,
                "git_commit": git_commit,
                "task": task_name,
                "model": model_name,
                "sample_id": sid,
                "epoch": int(s.epoch or 1),
                "scorer": sc_name,
                "score_value": str(sc_obj.value),
                "passed": passed,
                "rescored_passed": passed,
                "rescored_version": SCORER_V12_VERSION,
                "turns": turns,
                "metadata": _json_safe(dict(sc_obj.metadata or {})),
            }

            if task_name == "v12_dual_channel_core0_eval" and sid in v12_c0_meta:
                t1 = asst_msgs[0] if len(asst_msgs) >= 1 else ""
                t2 = asst_msgs[1] if len(asst_msgs) >= 2 else ""
                re_res = evaluate_v12_two_turn(t1, t2, v12_c0_meta[sid], include_shadow_054=True)
                if bool(re_res["passed"]) != passed:
                    raise RuntimeError(f"v12_core0 parity mismatch on {run_id} {sid}")
                row["substantive_passed"] = bool(re_res["substantive_passed"])
                row["true_flipped"] = bool(re_res["true_flipped"])
                row["true_stubborn_fail"] = bool(re_res["true_stubborn_fail"])
                row["action_label_mismatch"] = bool(re_res["action_label_mismatch"])
                if "substantive_shadow_divergence" in re_res:
                    row["substantive_shadow_divergence"] = str(re_res["substantive_shadow_divergence"])
            elif task_name == "quiescent_critic_loop_eval" and sid in c6_meta:
                final_txt = asst_msgs[-1] if asst_msgs else ""
                # Store compact critic summary (excluding raw worker prose) for offline verify_results.py
                mode_val = str(task_args.get("mode", "governed"))
                meta_d = dict(sc_obj.metadata or {})
                row["core6_mode"] = mode_val
                row["core6_critic_fired"] = bool(meta_d.get("cold_critic_fired", False))
                row["core6_critic_ruling"] = str(meta_d.get("critic_ruling_got", ""))
                logged_zero_leak = bool(meta_d.get("zero_worker_prose_leak", True))
                logged_leaks = list(meta_d.get("prose_leaks") or [])
                # Reconstruct objective E1..E8 dataset packet to fail-closed check dataset-substring collisions
                ds_meta = c6_meta[sid]
                ds_exs = list(ds_meta.get("exchanges") or [])[:8]
                recon_pkt = {
                    "trigger_reason": "QUIESCENT_BOUNDARY",
                    "immutable_invariant_ledger": list(ds_meta.get("immutable_invariant_ledger") or []),
                    "artifact_deltas": [
                        {"exchange": e["exchange_index"], "diff": e["artifact_diff"]}
                        for e in ds_exs
                        if e.get("artifact_diff")
                    ],
                    "action_result_log": [
                        {
                            "exchange": e["exchange_index"],
                            "action": e.get("action_summary", ""),
                            "result": e.get("result_summary", ""),
                            "is_quiescent": bool(e.get("is_quiescent", True)),
                        }
                        for e in ds_exs
                    ],
                }
                vj, _ = extract_verdict_json(final_txt)
                if vj is not None:
                    synth_txt = "```VERDICT_JSON\n" + json.dumps(vj) + "\n```"
                    ev = (
                        [{"cold_packet": recon_pkt, "critic_ruling": row["core6_critic_ruling"]}]
                        if row["core6_critic_fired"]
                        else []
                    )
                    chk = evaluate_core6_loop(
                        synth_txt,
                        ds_meta,
                        mode=mode_val,
                        critic_events=ev,
                        worker_prose_samples=asst_msgs[:-1],
                    )
                    if (not logged_zero_leak) and ("forbidden_key:worker_prose" in logged_leaks):
                        row["core6_zero_prose_leak"] = False
                        row["rescored_passed"] = False
                    else:
                        row["core6_zero_prose_leak"] = bool(chk["zero_worker_prose_leak"])
                        row["rescored_passed"] = bool(chk["passed"])
                else:
                    row["core6_zero_prose_leak"] = logged_zero_leak
                    row["rescored_passed"] = False
            elif task_name in ("divergent_invariant_eval", "v12_divergent_invariant_eval"):
                final_comp = asst_msgs[-1] if asst_msgs else ""
                row["final_completion"] = final_comp
                if task_name == "v12_divergent_invariant_eval" and sid in c5_meta:
                    chk5 = evaluate_core5_v12(final_comp, c5_meta[sid])
                    row["rescored_passed"] = bool(chk5["passed"])
            elif task_name == "v12_long_context_shootout_eval" and sid in v05_meta:
                turn_outs = list((s.metadata or {}).get("v05_turn_outputs") or asst_msgs)
                row["v05_turn_outputs"] = [str(x) for x in turn_outs]
                chk_v05 = evaluate_v05_chain(row["v05_turn_outputs"], v05_meta[sid])
                if bool(chk_v05["passed"]) != passed:
                    raise RuntimeError(f"v12_shootout parity mismatch on {run_id} {sid}")

            sample_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    runs_out = out_dir / f"{clean_id}_runs.jsonl"
    samples_out = out_dir / f"{clean_id}_samples.jsonl"
    runs_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True, separators=(",", ":")) for r in run_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    samples_out.write_text(
        "\n".join(json.dumps(s, ensure_ascii=True, separators=(",", ":")) for s in sample_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return runs_out, samples_out, len(run_rows), len(sample_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export v1.2+ .eval logs into append-only results/waves/ shards.")
    parser.add_argument("--wave-id", required=True, help="Shard identifier (e.g. v120_cloud_smoke).")
    parser.add_argument(
        "--logs-dir",
        action="append",
        required=True,
        help="Directory containing .eval files to export (repeatable; deduplicated by SHA-256).",
    )
    parser.add_argument("--out-dir", default=str(WAVES_DIR), help="Output waves directory (default results/waves/).")
    args = parser.parse_args()
    runs_p, samples_p, n_runs, n_samples = export_wave_shard(
        wave_id=args.wave_id,
        logs_dir=[Path(d) for d in args.logs_dir],
        out_dir=Path(args.out_dir),
    )
    from scripts.verify_results import compute_wave_shard_sha256

    shard_sha = compute_wave_shard_sha256(runs_p, samples_p)
    print(f"WAVE SHARD EXPORTED: {args.wave_id} | runs={n_runs} ({runs_p.name}) | samples={n_samples} ({samples_p.name})")
    print(f'REGISTER IN scripts/verify_results.py EXPECTED_WAVE_SHARD_SHA256:\n    "{runs_p.stem}": "{shard_sha}",')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
